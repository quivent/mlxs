#!/usr/bin/env python3
"""mlx_lm.server with fork optimizations baked in (serve mode) plus interactive REPL mode.

serve_mtp mode:
- patch_model() applied at every load (V5 mx.compile whole-graph fusion)
- K-head MTP sibling bank preloaded, attached on model._mtp_bank
- AdaptiveMTPController + HeadBankController attached (recurrent rollback + per-pos EMA)
- POST /v1/mtp/chat/completions uses mtp_generate_adaptive (non-streaming)
- POST /v1/chat/completions keeps standard path (tool-calling compatible)

REPL mode (--repl):
- Loads model + MTP bank and runs an interactive chat loop.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import readline
import sys
import time
from pathlib import Path

# src/mlxs/server/serve.py → repo root is 4 levels up
HERE = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(HERE / "mlx-lm"))

# Silence the "mlx_lm.server is not recommended for production" UserWarning
# and the root INFO-level "Starting httpd ..." line before they can fire.
import warnings
warnings.filterwarnings("ignore")
import logging as _py_logging
# Globally disable INFO and below. Our explicit _log() prints are not logging
# calls — they're plain print() — so they're unaffected.
_py_logging.disable(_py_logging.INFO)  # keeps WARNING+ visible, kills INFO

import mlx.core as mx
import mlx_lm
from mlx_lm import utils as mlx_utils
from mlx_lm import server as mlx_server

# Silence the mlx_lm.server "Starting httpd at ..." INFO line
_py_logging.getLogger("mlx_lm").setLevel(_py_logging.WARNING)

from mlxs._color import bold, cyan, dim, green, red, yellow

_TAG = cyan("[mlx-serve]")


def _log(msg: str) -> None:
    print(f"{_TAG} {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"{_TAG} {yellow('WARN')} {msg}", file=sys.stderr, flush=True)


def _err(msg: str) -> None:
    print(f"{_TAG} {red('ERR')} {msg}", file=sys.stderr, flush=True)


if not mlx_lm.__file__.startswith(str(HERE / "mlx-lm")):
    _warn(
        f"using system mlx_lm at {mlx_lm.__file__} "
        f"(fork at {HERE / 'mlx-lm'} not picked up — steering/adapter features disabled)"
    )

from mlxs.kernels.gdn import patch_model, mtp_generate_adaptive  # noqa: E402
from mlxs.speculative.adaptive import (  # noqa: E402
    AdaptiveMTPController,
    HeadBankController,
    load_mtp_bank,
)

_MTP_FLAGS = ("--mtp-heads", "--mtp-chain", "--mtp-conf-threshold",
              "--mtp-sigma-step", "--mtp-per-pos-bank", "--no-mtp-per-pos-bank",
              "--no-mtp")


def _split_argv():
    mtp_ap = argparse.ArgumentParser(add_help=False)
    mtp_ap.add_argument("--mtp-heads", type=int, default=5,
                        help="Sibling MTP head bank size (default 5: 1 exact + 4 perturbed clones).")
    mtp_ap.add_argument("--mtp-chain", type=int, default=5)
    mtp_ap.add_argument("--mtp-conf-threshold", type=float, default=0.6)
    mtp_ap.add_argument("--mtp-sigma-step", type=float, default=0.005)
    mtp_ap.add_argument("--mtp-per-pos-bank", dest="mtp_per_pos",
                        action="store_true", default=True)
    mtp_ap.add_argument("--no-mtp-per-pos-bank", dest="mtp_per_pos",
                        action="store_false")
    mtp_ap.add_argument("--no-mtp", action="store_true")
    mtp_args, rest = mtp_ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return mtp_args


MTP = _split_argv()


_orig_load = mlx_utils.load


def _resolve_hf_cache_path(path):
    """If path is a HuggingFace cache dir (blobs/refs/snapshots), resolve to the latest snapshot."""
    p = Path(path)
    snapshots = p / "snapshots"
    if snapshots.is_dir() and not (p / "config.json").exists():
        # Pick the snapshot pointed to by refs/main, or fall back to the first snapshot
        refs_main = p / "refs" / "main"
        if refs_main.exists():
            ref = refs_main.read_text().strip()
            candidate = snapshots / ref
            if candidate.is_dir():
                return str(candidate)
        # Fall back: pick the most recently modified snapshot
        children = sorted(snapshots.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True)
        if children:
            return str(children[0])
    return path


def _patched_load(path_or_hf_repo, *a, **kw):
    path_or_hf_repo = _resolve_hf_cache_path(path_or_hf_repo)
    _log(f"loading {bold(path_or_hf_repo)}")
    try:
        model, tok = _orig_load(path_or_hf_repo, *a, **kw)
    except FileNotFoundError as e:
        _err(f"model not found: {e}")
        raise
    except OSError as e:
        if "space" in str(e).lower() or "disk" in str(e).lower():
            _err(f"disk error during load: {e}")
        else:
            _err(f"OS error during load: {e}")
        raise
    except Exception as e:
        _err(f"load failed ({type(e).__name__}): {e}")
        raise
    try:
        patch_model(model)
        _log(f"{green('patch_model applied')} (V5 mx.compile)")
    except Exception as e:
        _warn(f"patch_model SKIPPED: {e}")

    try:
        ct = getattr(tok._tokenizer, "chat_template", "") or ""
        if "<tool_call>" in ct and "<function=" in ct:
            from mlx_lm.tool_parsers import qwen3_coder as qc
            tok._tool_parser = qc.parse_tool_call
            tok._tool_call_start = qc.tool_call_start
            tok._tool_call_end = qc.tool_call_end
            _log(f"tool parser forced: {green('qwen3_coder')} (xml nested)")
    except Exception as e:
        _warn(f"tool parser override FAILED: {e}")

    if not MTP.no_mtp:
        try:
            K = MTP.mtp_heads
            sigmas = [0.0] + [MTP.mtp_sigma_step * i for i in range(1, K)]
            bank = load_mtp_bank(model, K=K, sigmas=sigmas)
            model._mtp_bank = bank
            model._mtp_adaptive = AdaptiveMTPController(max_positions=MTP.mtp_chain)
            model._mtp_bank_ctrl = HeadBankController(
                num_heads=K,
                max_positions=MTP.mtp_chain,
                per_pos=MTP.mtp_per_pos,
            )
            model._mtp_cfg = MTP
            _log(
                f"MTP bank ready: {green(f'K={K}')} chain={MTP.mtp_chain} "
                f"conf={MTP.mtp_conf_threshold} per_pos={MTP.mtp_per_pos}"
            )
        except FileNotFoundError as e:
            _warn(f"MTP weights not found — running without MTP ({e})")
        except Exception as e:
            _err(f"MTP bank FAILED ({type(e).__name__}): {e}")

    try:
        import mlx.core as _mx
        from mlx_lm import generate as _gen
        t0 = time.time()
        _ = _gen(model, tok, prompt="Hello", max_tokens=16, verbose=False)
        _mx.eval(_mx.zeros(1))
        _log(f"warmup done in {green(f'{time.time()-t0:.1f}s')}")
        if hasattr(model, "_mtp_bank"):
            t0 = time.time()
            _ = mtp_generate_adaptive(
                model, tok, "Hello",
                max_tokens=16, mtp_bank=model._mtp_bank,
                max_chain=MTP.mtp_chain,
                adaptive_ctrl=model._mtp_adaptive,
                bank_ctrl=model._mtp_bank_ctrl,
                use_adaptive=True, use_bank=True,
                conf_threshold=MTP.mtp_conf_threshold,
                verbose=False)
            _log(f"MTP warmup done in {green(f'{time.time()-t0:.1f}s')}")
    except Exception as e:
        _err(f"warmup FAILED: {e}")

    # Tooling context — load the alias-tailored doc and have the model
    # acknowledge in one line. Tells Josh on spawn that the wire is clean.
    # We substring-match because the alias env var is sometimes the resolved
    # model basename (e.g. "Huihui-Qwen3.5-27B-abliterated-mlx-4bit") rather
    # than the short alias ("qwen") the user typed.
    def _pick_tooling(name: str) -> str | None:
        n = (name or "").lower()
        if any(k in n for k in ("qwen", "huihui")):
            return "tooling-qwen"
        if "llama" in n:
            return "tooling-llama"
        return None

    try:
        from mlxs.context import read_context as _read_ctx
        _alias = (os.environ.get("_MLX_SERVE_ALIAS") or "").strip()
        _ctx_name = _pick_tooling(_alias) or _pick_tooling(path_or_hf_repo)
        if _ctx_name:
            _ctx_text = _read_ctx(_ctx_name)
            if _ctx_text:
                # Compose the full system message:
                #   1. captain-kamnes.md   — principal / chain-of-command
                #   2. supervisor.md       — supervision-system doctrine
                #   3. ~/.supervision/orders.md  — LIVE standing orders
                #   4. tooling-<label>.md  — fs primitives + cooperative grammar
                # All four loaded automatically per "rigorous integration".
                _principal_text = _read_ctx("captain-kamnes") or ""
                _supervisor_text = _read_ctx("supervisor") or ""
                _orders_text = ""
                _orders_path = os.path.expanduser("~/.supervision/orders.md")
                try:
                    if os.path.isfile(_orders_path):
                        with open(_orders_path, "r", encoding="utf-8", errors="replace") as _f:
                            _orders_text = _f.read().strip()
                except OSError:
                    _orders_text = ""

                _layers: list[tuple[str, str]] = []
                if _principal_text:
                    _layers.append(("captain-kamnes", _principal_text))
                if _supervisor_text:
                    _layers.append(("supervisor", _supervisor_text))
                if _orders_text:
                    _layers.append((
                        "live-orders",
                        "# Current Standing Orders\n\n"
                        "Below is the live content of ~/.supervision/orders.md "
                        "as of model spawn. Re-read with `read ~/.supervision/orders.md` "
                        "if you suspect drift.\n\n"
                        + _orders_text,
                    ))
                _layers.append((_ctx_name, _ctx_text))
                _system_msg = "\n\n---\n\n".join(t.strip() for _, t in _layers)
                _ctx_label = " + ".join(name for name, _ in _layers)

                from mlx_lm import generate as _gen
                _prompt = tok.apply_chat_template(
                    [
                        {"role": "system", "content": _system_msg},
                        {"role": "user", "content":
                         "One short line: confirm chain-of-command, "
                         "supervisor system, and tooling are all loaded. "
                         "Name your principal and two of the five primitives."},
                    ],
                    tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                t0 = time.time()
                _ack = _gen(model, tok, prompt=_prompt, max_tokens=100, verbose=False)
                _ack_line = (str(_ack or "").strip().splitlines() or [""])[0][:180]
                _log(f"context: {green(_ctx_label)} loaded in "
                     f"{green(f'{time.time()-t0:.1f}s')} — model says: {dim(_ack_line)}")
    except Exception as e:
        _warn(f"context ack skipped: {type(e).__name__}: {e}")

    return model, tok


mlx_utils.load = _patched_load
mlx_server.load = _patched_load


_orig_mp_load = mlx_server.ModelProvider.load


def _lenient_mp_load(self, model_path, adapter_path=None, draft_model_path=None):
    # mlx_lm renamed the registered-aliases dict from `_model_map` to
    # `default_model_map`. Fall back across both names so the patch keeps
    # working against either upstream version.
    aliases = getattr(self, "default_model_map", None) \
        or getattr(self, "_model_map", None) or {}
    if model_path not in aliases:
        default = self.cli_args.model
        if default is not None:
            model_path = default
    return _orig_mp_load(self, model_path, adapter_path, draft_model_path)


mlx_server.ModelProvider.load = _lenient_mp_load


_orig_do_POST = mlx_server.APIHandler.do_POST


def _mtp_handle_chat(self):
    try:
        clen = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(clen).decode())
    except Exception as e:
        self.send_response(400)
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({"error": str(e)}).encode())
        return

    mp = self.response_generator.model_provider
    model, tok = mp.model, mp.tokenizer
    if model is None or not hasattr(model, "_mtp_bank"):
        self.send_response(503)
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(b'{"error":"MTP bank not loaded"}')
        return

    messages = body.get("messages", [])
    max_tokens = int(body.get("max_tokens", 512))
    ct_args = dict(body.get("chat_template_args") or {})
    ct_args.setdefault("enable_thinking", False)
    try:
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True,
                                         **ct_args)
    except Exception as e:
        self.send_response(400)
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps({"error": f"chat template: {e}"}).encode())
        return

    t0 = time.time()
    text = mtp_generate_adaptive(
        model, tok, prompt,
        max_tokens=max_tokens,
        mtp_bank=model._mtp_bank,
        max_chain=model._mtp_cfg.mtp_chain,
        adaptive_ctrl=model._mtp_adaptive,
        bank_ctrl=model._mtp_bank_ctrl,
        use_adaptive=True,
        use_bank=True,
        conf_threshold=model._mtp_cfg.mtp_conf_threshold,
        verbose=False,
    )
    dt = time.time() - t0
    completion_ids = tok.encode(text)
    prompt_ids = tok.encode(prompt)

    resp = {
        "id": f"mtpchat-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "qwen3.5-27b-mtp"),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(completion_ids),
            "total_tokens": len(prompt_ids) + len(completion_ids),
            "seconds": dt,
            "tokens_per_second": (len(completion_ids) / dt) if dt > 0 else 0.0,
        },
    }
    payload = json.dumps(resp).encode()
    self.send_response(200)
    self.send_header("Content-type", "application/json")
    self.send_header("Content-Length", str(len(payload)))
    self._set_cors_headers()
    self.end_headers()
    self.wfile.write(payload)


def _mtp_do_POST(self):
    if self.path == "/v1/mtp/chat/completions":
        return self._mtp_handle_chat()
    return _orig_do_POST(self)


mlx_server.APIHandler._mtp_handle_chat = _mtp_handle_chat
mlx_server.APIHandler.do_POST = _mtp_do_POST


# ---------------------------------------------------------------------------
# Tail tap — write a JSONL record per chat-completion request to
#   ~/.mlx/logs/tail-{port}.jsonl
# Disable with MLX_TAIL=0. Read with `mlx tail`.
# ---------------------------------------------------------------------------
import io as _io
import threading as _threading

_TAIL_ENABLED = os.environ.get("MLX_TAIL", "1") != "0"
_TAIL_DIR = Path(os.path.expanduser("~/.mlx/logs"))
_TAIL_LOCK = _threading.Lock()
_TAIL_PATHS = ("/v1/chat/completions", "/v1/mtp/chat/completions",
               "/chat/completions")


def _tail_resolve_port() -> int:
    """Read --port from sys.argv (mlx-lm uses 8080 default)."""
    av = sys.argv
    for i, tok in enumerate(av):
        if tok == "--port" and i + 1 < len(av):
            try:
                return int(av[i + 1])
            except ValueError:
                pass
        if tok.startswith("--port="):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                pass
    return 8080


_TAIL_PORT = _tail_resolve_port()
_TAIL_FILE = _TAIL_DIR / f"tail-{_TAIL_PORT}.jsonl"


class _TeeBytes:
    """File-like wrapper writing through to `real` while mirroring to `cap`."""
    def __init__(self, real, cap):
        self._real = real
        self._cap = cap
    def write(self, data):
        try:
            self._cap.write(data)
        except Exception:
            pass
        return self._real.write(data)
    def flush(self):
        return self._real.flush()
    def close(self):
        return self._real.close()
    def __getattr__(self, name):
        return getattr(self._real, name)


def _tail_extract_response(raw: bytes) -> tuple[str, str, dict]:
    """Return (text, finish_reason, usage) from a captured response stream."""
    sep = raw.find(b"\r\n\r\n")
    body = raw[sep + 4:] if sep >= 0 else raw
    text = ""
    finish = ""
    usage: dict = {}
    if body.lstrip().startswith(b"data:"):
        for chunk in body.split(b"\n\n"):
            chunk = chunk.strip()
            if not chunk.startswith(b"data:"):
                continue
            payload = chunk[5:].strip()
            if payload == b"[DONE]":
                continue
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            for ch in ev.get("choices", []) or []:
                delta = ch.get("delta") or {}
                text += delta.get("content") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
    else:
        try:
            resp = json.loads(body.decode("utf-8", errors="replace"))
            for ch in resp.get("choices", []) or []:
                msg = ch.get("message") or {}
                text += msg.get("content") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
            usage = resp.get("usage") or {}
        except Exception:
            pass
    return text, finish, usage


def _tail_write(rec: dict) -> None:
    line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
    try:
        _TAIL_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _TAIL_LOCK:
            with _TAIL_FILE.open("a", encoding="utf-8") as f:
                f.write(line)
    except OSError:
        pass


def _tail_do_POST(self):
    if not _TAIL_ENABLED or self.path not in _TAIL_PATHS:
        return _mtp_do_POST(self)

    try:
        clen = int(self.headers.get("Content-Length", "0"))
    except ValueError:
        clen = 0
    raw_req = self.rfile.read(clen) if clen > 0 else b""
    self.rfile = _io.BufferedReader(_io.BytesIO(raw_req))

    cap = _io.BytesIO()
    real_wfile = self.wfile
    self.wfile = _TeeBytes(real_wfile, cap)

    t0 = time.time()
    try:
        rc = _mtp_do_POST(self)
    finally:
        self.wfile = real_wfile
        ms = int((time.time() - t0) * 1000)
        try:
            req = json.loads(raw_req.decode("utf-8", errors="replace")) if raw_req else {}
        except Exception:
            req = {}
        text, finish, usage = _tail_extract_response(cap.getvalue())
        _tail_write({
            "ts": time.time(),
            "port": _TAIL_PORT,
            "path": self.path,
            "model": req.get("model", ""),
            "messages": req.get("messages") or [],
            "tools": bool(req.get("tools")),
            "stream": bool(req.get("stream")),
            "response": text,
            "finish_reason": finish,
            "usage": usage,
            "ms": ms,
        })
    return rc


if _TAIL_ENABLED:
    mlx_server.APIHandler.do_POST = _tail_do_POST
    _log(f"tail tap → {dim(str(_TAIL_FILE))}")


# ---------------------------------------------------------------------------
# Shutdown-reason tracking — record why a server died (signal / crash / exit)
# to ~/.mlx/logs/shutdown.jsonl. Viewed by `mlx shutdowns` and the menubar.
# Armed only in HTTP-server mode (see main()), not REPL.
# ---------------------------------------------------------------------------
from mlxs.shutdown_log import (  # noqa: E402
    install_hooks as _install_shutdown_hooks,
    record_start as _record_shutdown_start,
)


def _resolve_model_argv() -> str:
    av = sys.argv
    for i, tok in enumerate(av):
        if tok == "--model" and i + 1 < len(av):
            return av[i + 1]
        if tok.startswith("--model="):
            return tok.split("=", 1)[1]
    return ""


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------

from mlxs.models_registry import resolve as _resolve_alias  # noqa: E402
_DEFAULT_MODEL = _resolve_alias("qwen")
_MTP_WEIGHTS = HERE / "safetensors" / "qwen3.5" / "mtp_weights_huihui.safetensors"
MAX_TOKENS = 8192
CONTEXT_TOKENS = 32768


def _parse_repl_args():
    p = argparse.ArgumentParser(description="Qwen3.5-27B MTP adaptive REPL")
    p.add_argument("--model", default=_DEFAULT_MODEL,
                   help="model id or local path (default: %(default)s)")
    p.add_argument("--host", default="127.0.0.1",
                   help="(ignored — REPL mode only, no HTTP server)")
    p.add_argument("--port", type=int, default=8080,
                   help="(ignored — REPL mode only, no HTTP server)")
    p.add_argument("--mtp-heads", type=int, default=0,
                   help="override MTP head bank size K (0 = default 5)")
    p.add_argument("--weights", type=Path, default=_MTP_WEIGHTS,
                   help="path to mtp_weights.safetensors")
    return p.parse_args()


def _check_mtp_weights(weights_path: Path):
    if not weights_path.exists():
        print(f"MTP weights not found at {weights_path}. Extracting...")
        os.system(f"python3 -m mlxs.tools.extract --output {weights_path}")


def _load_repl_model(args):
    from mlxs.kernels.gdn import load_mtp

    print(f"Loading {args.model}...")
    model, tokenizer = mlx_lm.load(args.model)

    print("Patching model for split-recurrence rollback...")
    patch_model(model)

    k = args.mtp_heads if args.mtp_heads > 0 else 5
    print(f"Loading MTP head bank (K={k})...")
    mtp_bank = load_mtp_bank(model, K=k)

    adaptive_ctrl = AdaptiveMTPController()
    bank_ctrl = HeadBankController(num_heads=5)

    return model, tokenizer, mtp_bank, adaptive_ctrl, bank_ctrl


def build_prompt(tokenizer, history, system=None, **template_kwargs):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(history)
    if hasattr(tokenizer, "apply_chat_template"):
        template_kwargs.setdefault("enable_thinking", False)
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
    # Fallback plain format
    out = ""
    for m in messages:
        role = m["role"].upper()
        out += f"<|{role}|>\n{m['content']}\n"
    out += "<|ASSISTANT|>\n"
    return out


def run_repl():
    args = _parse_repl_args()
    _check_mtp_weights(args.weights)
    model, tokenizer, mtp_bank, adaptive_ctrl, bank_ctrl = _load_repl_model(args)

    system = (
        "You are a helpful assistant. "
        "You have access to tools: use JSON tool_call blocks when appropriate."
    )
    history = []

    print("\n--- Qwen3.5-27B ready (MTP adaptive, split-rollback) ---")
    print(f"Context: {CONTEXT_TOKENS} tokens  |  Max output: {MAX_TOKENS} tokens")
    print("Type 'exit' or Ctrl-D to quit.  '/clear' to reset history.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input == "/clear":
            history.clear()
            print("[History cleared]")
            continue

        history.append({"role": "user", "content": user_input})
        prompt = build_prompt(tokenizer, history, system)

        print("Assistant: ", end="", flush=True)
        t0 = time.time()

        response = mtp_generate_adaptive(
            model, tokenizer,
            prompt=prompt,
            max_tokens=MAX_TOKENS,
            mtp_bank=mtp_bank,
            max_chain=7,
            adaptive_ctrl=adaptive_ctrl,
            bank_ctrl=bank_ctrl,
            verbose=False,
        )

        elapsed = time.time() - t0
        tokens_out = len(tokenizer.encode(response)) if response else 0
        tps = tokens_out / elapsed if elapsed > 0 else 0

        print(response)
        print(f"\n[{tokens_out} tok | {tps:.1f} tok/s | {elapsed:.1f}s]\n")

        history.append({"role": "assistant", "content": response})

        # Trim history to stay within context budget (~rough token estimate)
        while sum(len(m["content"]) for m in history) > CONTEXT_TOKENS * 3:
            history.pop(0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    if "--repl" in sys.argv:
        sys.argv.remove("--repl")
        run_repl()
    else:
        model = _resolve_model_argv()
        pid = os.getpid()
        alias = os.environ.get("_MLX_SERVE_ALIAS", "")
        log_path = os.environ.get("_MLX_SERVE_LOG_PATH", "")
        profile = os.environ.get("_MLX_SERVE_PROFILE", "")
        _record_shutdown_start(
            _TAIL_PORT, pid, model,
            alias=alias, log_path=log_path, profile=profile,
        )
        _install_shutdown_hooks(_TAIL_PORT, pid, model, alias=alias)
        mlx_server.main()


if __name__ == "__main__":
    main()
