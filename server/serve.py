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

# src/mlx_mtp/server/serve.py → repo root is 4 levels up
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

from mlx_mtp._color import bold, cyan, dim, green, red, yellow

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

from mlx_mtp.kernels.gdn import patch_model, mtp_generate_adaptive  # noqa: E402
from mlx_mtp.speculative.adaptive import (  # noqa: E402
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


def _patched_load(path_or_hf_repo, *a, **kw):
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
        except Exception as e:
            import traceback
            traceback.print_exc()
            _err(f"MTP bank FAILED: {e}")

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

    return model, tok


mlx_utils.load = _patched_load
mlx_server.load = _patched_load


_orig_mp_load = mlx_server.ModelProvider.load


def _lenient_mp_load(self, model_path, adapter_path=None, draft_model_path=None):
    if model_path not in self.default_model_map:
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
    try:
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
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
# REPL
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = "mlx-community/Qwen3.5-27B-4bit"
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
        os.system(f"python3 -m mlx_mtp.tools.extract --output {weights_path}")


def _load_repl_model(args):
    from mlx_mtp.kernels.gdn import load_mtp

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


def build_prompt(tokenizer, history, system=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(history)
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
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
        mlx_server.main()


if __name__ == "__main__":
    main()
