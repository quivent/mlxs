# Live KV Cache Extraction via Process Memory Injection

## What This Is

A technique for exporting the live in-memory KV cache from a running `mlx_lm` server
without restarting it, modifying the request pipeline, or reprocessing any tokens.

The extracted file is a `.safetensors` archive containing the exact key/value tensors
from every transformer layer as they exist in the server's memory at the moment of capture.
This is not a re-derivation. It is a snapshot of actual model state.

---

## Why This Is Necessary

The `mlx_lm` HTTP server manages a `LRUPromptCache` in memory. Each entry is a list of
`KVCache` objects (one per transformer layer), each holding `keys` and `values` as `mx.array`
tensors backed by Metal buffers. On Apple Silicon, Metal uses unified memory — these buffers
are CPU-accessible.

The server exposes no API endpoint to export this state. Restarting the server destroys it.
The only path to capture it from outside the process is to inject code into the live interpreter.

---

## Mechanism

### 1. Attach via lldb

macOS allows `lldb` to attach to any process owned by the same user (SIP only restricts
system/kernel processes). Attaching pauses all threads.

```bash
lldb -p <PID>
```

### 2. Acquire the GIL

When the server is idle (waiting on `poll()`), the main thread has released the Python GIL.
Calling `PyRun_SimpleString` without acquiring it first causes `EXC_BAD_ACCESS`.
`PyGILState_Ensure()` acquires the GIL for the expression-evaluation thread lldb creates.

```
(lldb) expression (int)PyGILState_Ensure()
```

### 3. Execute Python in the live interpreter

`PyRun_SimpleString` runs arbitrary Python in the process's `__main__` namespace.
We use `gc.get_objects()` to find the `LRUPromptCache` instance by type name — no
import paths or module handles required, just the garbage collector's object registry.

```
(lldb) expression (int)PyRun_SimpleString("exec(open('/tmp/inject.py').read())")
```

### 4. The injected Python

```python
import gc
from mlx_lm.models.cache import save_prompt_cache
import mlx.core as mx

for obj in gc.get_objects():
    try:
        if type(obj).__name__ == 'LRUPromptCache' and obj._lru:
            model_key, tokens = list(obj._lru)[-1]   # most recent cache entry
            entry = obj._get(model_key, tokens)
            mx.synchronize()                          # flush any pending Metal ops
            save_prompt_cache(
                '/path/to/output.safetensors',
                entry.prompt_cache,
                {'model': str(model_key)},
            )
            break
    except Exception as e:
        open('/tmp/inject_error.txt', 'w').write(str(e))
```

`mx.synchronize()` is critical: it blocks until all pending Metal compute operations
are complete, ensuring the tensor data is consistent before reading.

### 5. Detach

```
(lldb) detach
```

The process resumes. The server is unaware anything happened.

---

## The Fork Endpoint (Preferred Path)

When using the `mlxs` fork (`mlx serve` via this CLI), the server has a native endpoint
added in `mlx-lm/mlx_lm/server.py`:

```
POST /v1/cache/save
{"path": "/abs/path/to/cache.safetensors"}
→ {"saved": true, "path": "...", "tokens": N}
```

This is the clean path — no process injection, no GIL gymnastics, no lldb. The `/save-cache`
REPL command in `mlx chat` calls this endpoint automatically.

The `lldb` injection method is the fallback for:
- Servers started before the endpoint was added
- Stock `mlx_lm` servers (no fork)
- Any running process where you need the cache without a restart

---

## Loading the Cache

```bash
mlx_lm generate \
  --model <model_path> \
  --prompt-cache-file /path/to/cache.safetensors \
  --prompt "Continue from here..."
```

The server endpoint path (`/v1/cache/save`) is for export only. The `mlx_lm` server does
not currently support loading a cache file at startup — that is a future addition.

---

## Constraints

| Constraint | Detail |
|---|---|
| Platform | macOS only (lldb + Metal unified memory) |
| Ownership | Process must be owned by the same user |
| SIP | Not a barrier for user processes |
| Safety | Process is paused ~100–500ms during injection; no requests should arrive in that window |
| Tensor consistency | `mx.synchronize()` required before `save_prompt_cache` |
| GIL | Must call `PyGILState_Ensure()` before `PyRun_SimpleString` when all threads are idle |

---

## Output

A `.safetensors` file containing:
- Per-layer KV tensors (`keys`, `values`) for every transformer layer
- Cache metadata: offset (number of tokens cached), class name, model path
- Typical size: ~1–2 GB for a 70B 4-bit model at 4–5K tokens

---

## CLI Integration

```bash
mlx cache save [alias] <output_path>      # export live KV cache
mlx cache save [alias] <path> --lldb      # force lldb injection method
mlx cache status [alias]                  # show cache stats from running server
```

The default method uses the fork's `/v1/cache/save` endpoint. Pass `--lldb` to force
process injection (for stock servers or pre-endpoint instances).
