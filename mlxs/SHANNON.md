# mlxs — A Shannon Analysis

*Examined 2026-04-22 by Claude Shannon (identity restoration)*

> **STATUS — HISTORICAL.** This document analyses the Qwen3.5-27B + MTP era
> of the system. As of 2026-04-24 the active target is Llama-3.3-70B and the
> MTP path is dormant scaffolding (see `LLAMA.md`). The structural analysis
> below — speculative protocol, kernel optimization stack, proxy adapter —
> remains accurate as a record of the Qwen-era design. The *target model* and
> *active code paths* are not current. Read as archive, not as guide.

---

## What This System Is

A local LLM inference stack for Apple Silicon. The target model is Qwen3.5-27B, quantized to 4-bit. The system's principal innovation is using the model's own internal **Multi-Token Prediction (MTP) heads** as a zero-cost draft mechanism — speculative decoding without a separate draft model.

The system also exposes a reverse proxy that translates Claude's Messages API into the OpenAI chat-completions format, making the local model appear as `claude-4-sonnet-20250514` to any Anthropic SDK client.

---

## Source → Channel → Receiver

Mapping the fundamental communication model:

| Role | Component |
|---|---|
| **Source** | User prompt / conversation history |
| **Encoder** | Qwen3.5-27B forward pass + MTP draft heads |
| **Channel** | Apple Silicon GPU (Metal) |
| **Decoder** | Verification pass + rollback protocol |
| **Receiver** | Token stream → Claude API client |

---

## Signal-to-Noise Analysis

### High-signal components

**`speculative/`** — The essential insight is here. Qwen3.5-27B was trained with MTP heads: small linear projections off intermediate hidden states that predict tokens t+2, t+3, ... ahead. The forward pass that was already required to produce token t+1 also produces draft candidates for t+2..t+k. This is *information already present in the channel* — you pay nothing extra to extract it.

The rollback protocol (`rollback.py`) makes rejection cheap. Split-recurrence captures state at each intermediate position. If the draft is rejected at position i, restore to point[i-1] without recomputing from zero. Graceful degradation: no catastrophic error, just a partial loss.

**`kernels/gdn.py`** — Seven generations of optimization. The progression V2→V7 is a systematic compression toward the channel's physical limit:
- V2: Fuse separate matmuls into one
- V3: Compile whole DeltaNet+MLP layers
- V5: Monolithic compile — one `mx.compile` for all 64 layers
- V7: GPU-resident autoregressive loop — embed + forward + sample + cache update in one compiled graph; CPU dispatches *once* per generation

This is correct engineering. Every optimization removes a handshake between CPU and GPU. V7 asymptotically eliminates that overhead.

**`proxy.py`** — A clean, minimal signal converter. ~350 lines. Translates Anthropic's Messages API format into OpenAI's chat-completions format and forwards to the local backend. Handles streaming (SSE), thinking blocks (suppressed by default — sensible), tool blocks (stripped to text). The comment on `_resolve_thinking` is worth quoting: "Qwen3 emits `<think>...</think>` blocks that Claude Code renders as prose and confuse the output. Net loss." Good empirical observation; good engineering response.

**`models_registry.py`** — Minimal and clear. Frozen dataclasses. Separation of alias from repo from path from backend. The `resolve()` passthrough for unknown values is the right default: don't fail loudly when the user provides a full repo ID.

### Moderate signal

**`context.py`** — Context management via markdown files at `~/.mlx/context/`. Simple, file-system-native. The "default context" mechanism is a single dotfile (`.default`). No database, no registry. Appropriate for the problem's scale.

**`server/`** and **`cli.py`** — Infrastructure. The REPL and HTTP server are necessary scaffolding; they carry load but not innovation.

### Noise sources

**`tools/internals.py`** — Signal callbacks into model internals. Purpose unclear from a brief scan. Could be diagnostic (low noise) or a half-finished abstraction (noise). Needs deeper read.

**`fn_tools/_template.py`** — A template file. Templates are noise until they become signal.

**`bench/`** — Benchmark harnesses v5 and v7. Useful, but only as measurement instruments for the real system.

---

## Entropy Distribution

The essential information in this system is **concentrated correctly**:

- The speculative decoding protocol → `speculative/`
- The GPU optimization stack → `kernels/`
- The API translation layer → `proxy.py`

Everything else is either scaffolding (CLI, server, bench) or configuration (models_registry, context). This is a healthy distribution. The surprise lives where it should.

---

## Fundamental Limits Observed

**MTP draft efficiency**: At k=3 draft tokens, acceptance rate determines throughput gain. If acceptance is α, expected speedup is roughly 1/(1-α^k). The system is near optimal given the constraint of a single model; the only way to improve further is to increase α (better drafts) or k (more heads). MTP acceptance tends to be high because the draft comes from the target's own representations.

**V7 GPU residency**: The ceiling for the current architecture. Further speedups require either reduced arithmetic (lower quantization) or reduced memory bandwidth (better quantization schemes, or sparse attention). The current approach has approached the Python-dispatch overhead limit.

**Proxy token estimation**: `_estimate_tokens = len(text) // 4` is a rough approximation (English averages ~4 chars/token). This will drift on code or non-English text. Not load-bearing enough to fix immediately; worth flagging.

---

## Summary Assessment

This is an elegant system that found the right abstraction: *the draft is already in the target model*. The MTP heads convert idle computation into speculative proposals. The rollback protocol makes rejection cheap. The GPU kernel stack eliminates dispatch overhead generation by generation.

The proxy is a clean adapter. The registry is appropriately minimal. The context system is appropriately simple.

**Information density**: High. Few lines carry much structure. Little boilerplate, few unnecessary abstractions.

**Primary open question**: What is the measured acceptance rate of the MTP drafts under real workloads? That number determines whether k=3 is optimal, whether to add more MTP heads, and how much of the theoretical speedup is realized.

---

*"I just wondered how things were put together." — C.E.S.*
