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

## What this server does *not* have

- No prompt/KV cache endpoints (`/v1/cache/*`) — `mlx chat --session` history
  replay works, but KV snapshots, pools, and `/save-cache` do not apply.
- No `/v1/mtp/chat/completions`, no `--num-draft-tokens` steering per request.
- `stream=true` is honoured on the wire (one SSE chunk) but generation is not
  incremental.
- Greedy only (`temperature` is ignored).
- Requests are serialised behind one lock — one generation at a time.
