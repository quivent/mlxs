# Gemma 4 (gemma4 backend)

`mlxs.server.gemma4_mtp` serves a Gemma 4 target plus its paired **MTP
assistant** (a 4-layer draft that cross-attends to the target's K/V). Every
decode step drafts `--draft-tokens` tokens and the target verifies them in one
pass — speculative decoding is always on. The `gemma` preset wires this into
the normal `mlx serve` / `mlx chat` flow.

## Chat with a running instance

```bash
mlx status            # shows:  gemma  8080  <pid>   (backend gemma4)
mlx chat              # first healthy server — gemma if it's the only one
mlx chat gemma        # by alias
mlx chat 8080         # by port
```

The chat header reads `Gemma  [mtp: gemma4 assistant]`, and every turn's stats
line carries the server's own speculative-decode numbers, e.g.
`mtp: 100% accepted, 13.0 tok/s decode`.

`--mtp` is accepted but redundant here: there is no separate
`/v1/mtp/chat/completions` on this server, so the flag is folded into the
standard endpoint with a note.

## Serve

```bash
mlx serve gemma                       # bg, port 8080 (auto-rolls if busy)
mlx serve gemma --mtp-chain 6         # → --draft-tokens 6
mlx serve gemma --cache-mib 256 --thinking
mlx serve gemma --dry                 # print the exact launch command
```

Under the hood that runs

```
python -m mlxs.server.gemma4_mtp \
    --model     mlx-community/gemma-4-12B-it-qat-OptiQ-4bit \
    --assistant mlx-community/gemma-4-12B-it-qat-assistant-4bit \
    --host 127.0.0.1 --port 8080 [--draft-tokens N] [--cache-mib N] [--thinking]
```

Model and assistant may be HF repo ids or local dirs — the server resolves repo
ids to their HF-cache snapshot (downloading on first use). A server that was
launched by hand with resolved snapshot paths is recognised the same way:
`mlx status` decodes `models--org--name/snapshots/<hash>` back to the preset.

Raw repos need the draft explicitly:

```bash
mlx serve --backend gemma4 --model <target repo> --assistant <assistant repo>
```

Flag translation: `--mtp-chain N` becomes `--draft-tokens N`; the other
`--mtp-*` flags describe the Qwen sibling-head bank and are ignored (a note is
printed). mlx-lm-only flags are dropped — the gemma4 parser is strict.

## KV prefix reuse (exact) and streaming

The server keeps the K/V of the last request and reuses whatever prefix the
next prompt shares with it — but only when that is *lossless* for Gemma 4's
sliding-window layers (`mlxs/speculative/prefix_cache.py`):

- `extend` — the new prompt continues the cached tokens: nothing re-prefilled.
- `trim` — the cached tail differs and every layer can roll it back exactly
  (full-attention layers always; a sliding ring only while the tokens that
  become the oldest of the window are still in it). Past the 1024-token window
  a trim of more than one token is *never* exact.
- `snapshot` — the shared prefix is past the window: the live cache is useless,
  so the server restores the *divergence snapshot*, a copy of the whole cache
  taken the last time two prompts were seen to diverge (system prompt shared,
  tails different — the route/response-pass and one-shot `governor chat`
  shape). Costs one window of sliding K/V per layer (≈320 MiB on the 12B) plus
  the full-attention prefix; `MLXS_PREFIX_SNAPSHOT=0` turns it off.
- `rebuild` / `fresh` — prefill from scratch (and take the snapshot at the
  divergence point while doing so).

What it never does is attend to a truncated window: the pre-2026-08-19 code
trimmed a wrapped ring by moving its write index back, which after >1k tokens
of context produced `11\n.11\n11…` (0/3 correct, MTP acceptance 0.09–0.21).
MTP rollback is exact at any context length now, so speculation stays on past
the window (it used to switch off at `offset + draft > window`).

Measured per response in `mtp`: `prefix_reuse`, `prefix_cached_tokens`,
`prefill_tokens`, `prefill_seconds`, `snapshot_tokens`, and in `usage`:
`prompt_tokens_details.cached_tokens` (OpenAI field) and `prompt_tokens_cached`
(what `mlx chat` prints as `cache: X/Y hit`). `/v1/cache/status` reports the
live and snapshot token counts and their bytes. `MLXS_PREFIX_REUSE=off`
disables reuse entirely for A/B runs; `MLXS_PREFILL_CHUNK` (default 1024) is
the prefill block size.

`stream=true` is real: headers go out before generation, a `: prefill
done/total` SSE comment follows every prefill chunk, and every committed MTP
batch (accepted drafts + correction) is a `content` / `reasoning_content` /
`tool_calls` delta as it is produced; the last chunk carries `finish_reason`,
`usage` and `mtp` (with `time_to_first_token_seconds`), and
`stream_options.include_usage` adds the OpenAI usage-only chunk. A client that
disconnects stops the generation. `response_format=json_object` with
`stream=true` buffers the object and sends it as one delta at the end.

## What this server does *not* have

- No prompt/KV cache endpoints beyond `/v1/cache/status` — `mlx chat --session`
  history replay works, but KV save/load, pools, and `/save-cache` do not apply.
- No `/v1/mtp/chat/completions`, no `--num-draft-tokens` steering per request.
- Greedy only (`temperature` is ignored).
- Requests are serialised behind one lock — one generation at a time.
