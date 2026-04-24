#!/usr/bin/env python3
"""
save_kv_cache.py — Export the live in-memory KV cache from a running mlx_lm server.

Two methods (tried in order):
  1. HTTP endpoint  POST /v1/cache/save  (requires mlxs fork server)
  2. lldb injection  PyGILState_Ensure + PyRun_SimpleString + gc scan

Usage:
    python save_kv_cache.py [--port PORT] [--pid PID] [--out PATH] [--lldb]
    python save_kv_cache.py --port 8081 --out ~/sessions/llama_ctx.safetensors
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


# ── Injection script written into the target process ──────────────────────────

_INJECT_TEMPLATE = """\
import gc
from mlx_lm.models.cache import save_prompt_cache
import mlx.core as mx

_result_path = {result_path!r}
_out_path    = {out_path!r}

try:
    for _obj in gc.get_objects():
        try:
            if type(_obj).__name__ == 'LRUPromptCache' and getattr(_obj, '_lru', None):
                _model_key, _tokens = list(_obj._lru)[-1]
                _entry = _obj._get(_model_key, _tokens)
                mx.synchronize()
                save_prompt_cache(_out_path, _entry.prompt_cache, {{'model': str(_model_key)}})
                _tokens_cached = _entry.prompt_cache[0].offset if _entry.prompt_cache else 0
                open(_result_path, 'w').write('OK ' + str(_tokens_cached))
                break
        except Exception:
            pass
    else:
        open(_result_path, 'w').write('ERR no LRUPromptCache found in gc')
except Exception as _e:
    import traceback as _tb
    open(_result_path, 'w').write('ERR ' + str(_e) + '\\n' + _tb.format_exc())
"""


def _endpoint_save(host: str, port: int, out_path: str) -> tuple[bool, str]:
    """Try the fork's /v1/cache/save HTTP endpoint. Returns (ok, message)."""
    payload = json.dumps({"path": out_path}).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/cache/save",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read())
        if body.get("saved"):
            return True, f"saved {body.get('tokens', '?')} tokens → {body['path']}"
        return False, body.get("error", "unknown error from endpoint")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False, "endpoint not found (stock server)"
        return False, f"HTTP {e.code}: {e.read().decode()}"
    except Exception as e:
        return False, str(e)


def _lldb_save(pid: int, out_path: str) -> tuple[bool, str]:
    """Inject Python into the live process via lldb. Returns (ok, message)."""
    if sys.platform != "darwin":
        return False, "lldb injection only supported on macOS"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
        result_path = tf.name + ".result"
        tf.write(_INJECT_TEMPLATE.format(
            result_path=result_path,
            out_path=out_path,
        ))
        inject_path = tf.name

    script = f"""
process attach --pid {pid}
expression (int)PyGILState_Ensure()
expression (int)PyRun_SimpleString("exec(open({inject_path!r}).read())")
detach
quit
""".strip()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".lldb", delete=False) as sf:
        sf.write(script)
        script_path = sf.name

    try:
        result = subprocess.run(
            ["lldb", "--source", script_path],
            capture_output=True, text=True, timeout=120,
        )
        # Give the injected code a moment to finish writing
        for _ in range(20):
            if os.path.exists(result_path):
                break
            time.sleep(0.1)

        if not os.path.exists(result_path):
            stderr = result.stderr or result.stdout
            return False, f"injection produced no result; lldb output:\n{stderr[:500]}"

        result_text = open(result_path).read().strip()
        if result_text.startswith("OK"):
            tokens = result_text[3:].strip()
            return True, f"saved {tokens} tokens → {out_path}  (via lldb injection)"
        return False, result_text

    finally:
        for p in (inject_path, script_path, result_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def _find_server_pid(port: int) -> int | None:
    """Find PID of process listening on the given port."""
    try:
        out = subprocess.check_output(
            ["lsof", "-iTCP", f":{port}", "-sTCP:LISTEN", "-n", "-P"],
            text=True, stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines()[1:]:
            parts = line.split()
            if parts:
                return int(parts[1])
    except Exception:
        pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export live KV cache from a running mlx_lm server"
    )
    ap.add_argument("--port", type=int, default=8081, help="Server port (default: 8081)")
    ap.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    ap.add_argument("--pid", type=int, default=None, help="Server PID (auto-detected from port if omitted)")
    ap.add_argument("--out", default="/tmp/live_kv_cache.safetensors",
                    help="Output path (default: /tmp/live_kv_cache.safetensors)")
    ap.add_argument("--lldb", action="store_true",
                    help="Skip endpoint, force lldb injection method")
    args = ap.parse_args()

    out = str(Path(args.out).expanduser().resolve())
    if not out.endswith(".safetensors"):
        out += ".safetensors"

    if not args.lldb:
        print(f"[1/2] trying /v1/cache/save endpoint at {args.host}:{args.port} ...", flush=True)
        ok, msg = _endpoint_save(args.host, args.port, out)
        if ok:
            print(f"      {msg}")
            print(f"      size: {Path(out).stat().st_size / 1e9:.2f} GB")
            return 0
        print(f"      {msg} — falling back to lldb injection")

    pid = args.pid or _find_server_pid(args.port)
    if pid is None:
        print(f"error: could not find server process on port {args.port}", file=sys.stderr)
        print("  pass --pid explicitly or verify the server is running", file=sys.stderr)
        return 1

    print(f"[2/2] injecting into PID {pid} via lldb ...", flush=True)
    ok, msg = _lldb_save(pid, out)
    if ok:
        print(f"      {msg}")
        print(f"      size: {Path(out).stat().st_size / 1e9:.2f} GB")
        return 0

    print(f"error: {msg}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
