"""mlx train heads — train multi-token-prediction heads for a base model.

The OTHER side of the spec-decode story. Where `minds` produces voice
adapters that draft for the 70B, `heads` produces speed scaffolding the
70B grows on its own: K extra linear projections that predict tokens at
offsets t+2, t+3, ..., t+K from the final residual, so a single forward
pass lookahead-suggests K future tokens.

Per training pass:
  1. Load the base model (frozen).
  2. Allocate K MTPHeads — fresh `nn.Linear(hidden_dim → vocab_size)` each.
  3. For each prompt (or chat record):
     a. Forward pass to the post-norm residual `h ∈ [B, T, hidden]`.
     b. For each k in 2..K+1:
          logits_k = head_k(h[:, :-k+1, :])
          targets_k = input_ids[:, k-1:]
          loss_k = cross_entropy(logits_k, targets_k)  (mask response only)
     c. Backprop sum of losses to head parameters only.
  4. Save heads to ~/.mlx/adapters/heads/<model_alias>/heads.safetensors.

This trains heads from scratch. A future variant could initialize from
the lm_head and tune toward the offset; for v0 we go cold-start so the
result is unambiguous.

Usage:
  mlx train heads --status
  mlx train heads --model llama-tiny --k 4 --iters 50
  mlx train heads --model llama-tiny --prompts ~/sessions/today.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)
from mlxs.models_registry import resolve as _resolve_model


_HEADS_ROOT = Path.home() / ".mlx" / "adapters" / "heads"
_RUN_ROOT = Path.home() / ".mlx" / "train" / "heads"
_MANIFEST = _HEADS_ROOT / "_manifest.jsonl"

# Same battery the minds orchestrator uses, so heads train on coherent
# synthesis-shape distributions out of the box.
_DEFAULT_BATTERY: list[str] = [
    "What is consciousness?",
    "Why do paradoxes matter?",
    "What is information?",
    "How do you know when learning has occurred?",
    "What is the relationship between art and mathematics?",
    "How does meaning emerge from matter?",
    "What is the role of pattern in cognition?",
    "What does it mean to understand?",
    "What is the deepest pattern in human thought?",
    "What is meaning?",
    "What is computation?",
    "What is recursion?",
    "What is the unit of bits?",
    "What does HTTP stand for?",
    "What is 17 times 23?",
    "Who wrote Romeo and Juliet?",
]


# ─── MTP head module ──────────────────────────────────────────────────────

class MTPHeads(nn.Module):
    """A bank of K independent linear heads, each predicting a different offset.

    head[k] : [batch, seq, hidden] → [batch, seq, vocab]
    Indexed 0..K-1 corresponding to offsets 2..K+1 (k=0 predicts t+2).
    """
    def __init__(self, hidden_dim: int, vocab_size: int, k: int):
        super().__init__()
        self.k = k
        self.heads = [nn.Linear(hidden_dim, vocab_size, bias=False) for _ in range(k)]

    def __call__(self, h: mx.array, head_idx: int) -> mx.array:
        return self.heads[head_idx](h)


# ─── Forward pass to the post-norm residual ──────────────────────────────

def _causal_mask(seq_len: int, dtype) -> mx.array | None:
    if seq_len <= 1:
        return None
    inds = mx.arange(seq_len)
    mask = inds[:, None] < inds[None, :]
    return mask.astype(dtype) * -1e9


def post_norm_residual(model, input_ids: mx.array) -> mx.array:
    """Walk the model up to (and including) `model.model.norm`. Return [B, T, H]."""
    if input_ids.ndim == 1:
        input_ids = input_ids[None]
    h = model.model.embed_tokens(input_ids)
    seq_len = h.shape[1]
    mask = _causal_mask(seq_len, h.dtype)
    for layer in model.model.layers:
        h = layer(h, mask=mask, cache=None)
    h = model.model.norm(h)
    return h


# ─── Training core ────────────────────────────────────────────────────────

def _build_input_targets(tokenizer, prompt: str, *, max_seq_len: int = 512) -> mx.array:
    """One self-contained sequence: chat-template'd prompt+response slot.

    For heads-training we don't actually need a response — we want the model
    to learn to predict the *next-tokens of natural-distribution text*.
    A good corpus would be much larger than this; v0 uses prompts as-is.
    """
    msgs = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    tokens = tokenizer.encode(text, add_special_tokens=True)
    if len(tokens) > max_seq_len:
        tokens = tokens[:max_seq_len]
    return mx.array(tokens)[None]   # [1, T]


def heads_loss_fn(heads: MTPHeads, model, input_ids: mx.array) -> mx.array:
    """Sum of CE losses across all k offsets. Model frozen; only `heads` learn."""
    h = post_norm_residual(model, input_ids)        # [1, T, H]
    T = input_ids.shape[1]
    total = mx.array(0.0)
    n_heads = len(heads.heads)
    for k_idx in range(n_heads):
        offset = k_idx + 2  # head 0 predicts t+2, head 1 → t+3, ...
        if T <= offset:
            continue
        logits = heads(h[:, : T - offset, :], k_idx)        # [1, T-offset, V]
        targets = input_ids[:, offset:]                      # [1, T-offset]
        ce = nn.losses.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="mean",
        )
        total = total + ce
    return total / max(1, n_heads)


def train_heads_loop(
    *, model, tokenizer, prompts: list[str], k: int, iters: int, lr: float,
    max_seq_len: int = 512, log_every: int = 5,
) -> tuple[MTPHeads, list[dict]]:
    import mlx.optimizers as optim

    hidden = model.args.hidden_size if hasattr(model, "args") else None
    if hidden is None:
        # Fall back: peek at the first layer's input projection
        hidden = model.model.layers[0].self_attn.q_proj.weight.shape[1]
    vocab = (
        model.lm_head.weight.shape[0] if hasattr(model, "lm_head")
        else model.model.embed_tokens.weight.shape[0]
    )
    print(_dim(f"  hidden={hidden}  vocab={vocab}  k={k}"))

    heads = MTPHeads(hidden, vocab, k)
    optimizer = optim.AdamW(learning_rate=lr)
    loss_and_grad = nn.value_and_grad(heads, heads_loss_fn)

    # Cycle through prompts repeatedly until we've done `iters` iterations.
    history: list[dict] = []
    n = len(prompts)
    for it in range(1, iters + 1):
        prompt = prompts[(it - 1) % n]
        try:
            inputs = _build_input_targets(tokenizer, prompt, max_seq_len=max_seq_len)
        except Exception as e:
            print(_red(f"  iter {it}: encode failed: {e}"))
            continue
        try:
            loss, grads = loss_and_grad(heads, model, inputs)
            optimizer.update(heads, grads)
            mx.eval(heads.parameters(), optimizer.state)
        except Exception as e:
            print(_red(f"  iter {it}: backprop failed: {type(e).__name__}: {e}"))
            continue
        loss_v = float(loss)
        history.append({"iter": it, "loss": loss_v, "n_tokens": int(inputs.shape[1])})
        if it % log_every == 0 or it == iters or it == 1:
            print(f"  iter {it:3d}/{iters}  loss={loss_v:.3f}  toks={int(inputs.shape[1])}")
    return heads, history


def save_heads(heads: MTPHeads, save_path: Path) -> Path:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    from mlx.utils import tree_flatten
    flat = dict(tree_flatten(heads.parameters()))
    mx.save_safetensors(str(save_path), flat)
    return save_path


def load_heads(load_path: Path, *, hidden_dim: int, vocab_size: int, k: int) -> MTPHeads:
    """Recreate an MTPHeads of matching shape and load weights into it."""
    heads = MTPHeads(hidden_dim, vocab_size, k)
    weights = mx.load(str(load_path))
    from mlx.utils import tree_unflatten
    nested = tree_unflatten(list(weights.items()))
    heads.update(nested)
    mx.eval(heads.parameters())
    return heads


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_heads(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    # Subcommand dispatch: `mlx train heads demo ...` runs the inference demo
    if argv and argv[0] == "demo":
        return _cmd_heads_demo(argv[1:])

    ap = argparse.ArgumentParser(prog="mlx train heads", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--k", type=int, default=4, help="Number of MTP heads (offsets 2..k+1)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--prompts", default=None,
                    help="Path to a prompt file (one per line). Default: built-in battery.")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    if args.status:
        _print_status()
        return 0

    repo = _resolve_model(args.model)
    print(_bold(_cyan("[train heads]")) + _dim(f"  loading {repo}"))
    from mlx_lm import load
    model, tokenizer = load(repo)

    if args.prompts:
        path = Path(args.prompts).expanduser()
        if not path.exists():
            print(_red(f"prompts file not found: {path}"), file=sys.stderr)
            return 1
        prompts = [
            ln.strip() for ln in path.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
    else:
        prompts = list(_DEFAULT_BATTERY)
    if not prompts:
        print(_red("no prompts to train on"), file=sys.stderr)
        return 1

    print(_dim(f"  prompts: {len(prompts)}  iters: {args.iters}  k: {args.k}  lr: {args.lr}"))

    t0 = time.time()
    heads, history = train_heads_loop(
        model=model, tokenizer=tokenizer, prompts=prompts,
        k=args.k, iters=args.iters, lr=args.lr, max_seq_len=args.max_seq_len,
    )
    elapsed = time.time() - t0

    out_dir = _HEADS_ROOT / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_path = out_dir / "heads.safetensors"
    save_heads(heads, sf_path)
    cfg = {
        "model": repo,
        "model_alias": args.model,
        "k": args.k,
        "iters": args.iters,
        "lr": args.lr,
        "n_prompts": len(prompts),
        "elapsed_s": elapsed,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # History: full per-iter loss
    run_dir = _RUN_ROOT / args.model
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    (run_dir / f"history_{stamp}.jsonl").write_text(
        "\n".join(json.dumps(h) for h in history) + "\n"
    )

    # Manifest append
    _HEADS_ROOT.mkdir(parents=True, exist_ok=True)
    with _MANIFEST.open("a") as fh:
        fh.write(json.dumps(cfg) + "\n")

    print()
    print(_green(f"  heads → {sf_path}"))
    if history:
        first_loss = history[0]["loss"]
        last_loss = history[-1]["loss"]
        print(_dim(f"  loss: {first_loss:.3f} → {last_loss:.3f}  in {elapsed:.1f}s"))
    return 0


def _print_status() -> None:
    if not _HEADS_ROOT.exists():
        print(_dim(f"  no trained heads yet (root: {_HEADS_ROOT})"))
        return
    items = []
    for d in sorted(_HEADS_ROOT.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        sf = d / "heads.safetensors"
        cfg = d / "config.json"
        if sf.exists():
            items.append((d.name, sf, cfg))
    if not items:
        print(_dim(f"  no trained heads yet (root: {_HEADS_ROOT})"))
        return
    print(_bold(_yellow(f"Trained MTP heads  ({len(items)})")))
    width = max(len(name) for name, _, _ in items)
    for name, sf, cfg in items:
        info = ""
        if cfg.exists():
            try:
                c = json.loads(cfg.read_text())
                info = f"k={c.get('k')}  iters={c.get('iters')}  trained_at={c.get('trained_at', '?')}"
            except Exception:
                pass
        print(f"  {_cyan(name.ljust(width))}  {_dim(info)}")
        print(f"    {_dim(str(sf))}")


def _print_help() -> None:
    print(_bold("mlx train heads") + " — train MTP heads for a base model")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train heads --status                  list trained heads")
    print("  mlx train heads --model llama-tiny        train K=4 heads on default battery")
    print("  mlx train heads --model llama --k 5 --iters 200 --lr 1e-4")
    print("  mlx train heads --prompts ~/corpus.txt --model llama-small --iters 100")
    print("  mlx train heads demo --model llama-tiny --prompt 'Hello, '")
    print()
    print(_dim(f"  output:    {_HEADS_ROOT}/<model-alias>/heads.safetensors"))
    print(_dim(f"  manifest:  {_MANIFEST}"))


# ─── Demo: load trained heads, predict K future tokens from a prompt ──────

def _cmd_heads_demo(argv: list[str]) -> int:
    """Show what each head predicts at the LAST position of `prompt`.

    Demonstrates the multi-token prediction without integrating into mlx
    serve. Useful sanity check that the heads learned anything.
    """
    if argv and argv[0] in ("-h", "--help"):
        print(_bold("mlx train heads demo") + " — show heads' predictions at the prompt's last position")
        print()
        print("  mlx train heads demo --model llama-tiny --prompt 'Hello, '")
        return 0

    ap = argparse.ArgumentParser(prog="mlx train heads demo", add_help=False)
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--prompt", default="The quick brown fox")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args(argv)

    out_dir = _HEADS_ROOT / args.model
    sf_path = out_dir / "heads.safetensors"
    cfg_path = out_dir / "config.json"
    if not sf_path.exists():
        print(_red(f"no trained heads at {sf_path}"), file=sys.stderr)
        print(_dim(f"  train first: mlx train heads --model {args.model}"), file=sys.stderr)
        return 1

    cfg = {}
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            pass
    k = int(cfg.get("k", 4))

    repo = _resolve_model(args.model)
    print(_dim(f"  loading {repo}..."))
    from mlx_lm import load
    model, tokenizer = load(repo)

    hidden = model.args.hidden_size if hasattr(model, "args") else \
             model.model.layers[0].self_attn.q_proj.weight.shape[1]
    vocab = (model.lm_head.weight.shape[0] if hasattr(model, "lm_head")
             else model.model.embed_tokens.weight.shape[0])

    heads = load_heads(sf_path, hidden_dim=hidden, vocab_size=vocab, k=k)
    print(_dim(f"  loaded heads: k={k}"))

    tokens = tokenizer.encode(args.prompt, add_special_tokens=True)
    h = post_norm_residual(model, mx.array(tokens))   # [1, T, H]
    last = h[:, -1, :]                                  # [1, H]

    # lm_head prediction (token t+1)
    if hasattr(model, "lm_head"):
        lm_logits = model.lm_head(last)
    else:
        lm_logits = model.model.embed_tokens.as_linear(last)
    lm_probs = mx.softmax(lm_logits, axis=-1)[0]
    top_idx = mx.argsort(lm_probs)[-args.top_k:][::-1]
    print()
    print(_bold(_yellow(f"prompt: {args.prompt!r}")))
    print(_bold(_cyan(f"  lm_head (t+1)")) +
          "  " + ", ".join(
              f"{tokenizer.decode([int(t)])!r}={float(lm_probs[int(t)]):.3f}"
              for t in top_idx
          ))

    # Each MTP head
    for k_idx in range(k):
        offset = k_idx + 2
        head_logits = heads(last[None, :, :], k_idx)[0, 0]
        head_probs = mx.softmax(head_logits, axis=-1)
        top_idx = mx.argsort(head_probs)[-args.top_k:][::-1]
        print(_bold(_cyan(f"  head_{k_idx} (t+{offset})")) +
              "  " + ", ".join(
                  f"{tokenizer.decode([int(t)])!r}={float(head_probs[int(t)]):.3f}"
                  for t in top_idx
              ))

    return 0
