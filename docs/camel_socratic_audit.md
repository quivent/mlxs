# Camel + Socratic-tuner audit & minimal-utility synthesis

*Written 2026-04-23 to inform mlx_mtp CLI absorption planning. Source: two
thorough Explore-subagent audits of `~/Camel` and `~/Socratic-tuner`.*

---

## 1. State of each project (top-line)

### Camel  (`~/Camel`)
- Size: 226 MB, 57 commits, last Apr 10 2026.
- Stack: Tauri 2 (Rust) + Svelte 5 (TS) + a **Forth-native** HTTP backend
  (`camel-forth`, 660 KB binary, port 9741, kqueue event loop).
- Vision: "self-intelligence" desktop platform — five pillars
  (Self-Intelligence, Self-Improvement, Self-Healing, Identity Persistence,
  Composable Intelligence).
- Maturity: frontend **MVP-stable** (478 tests, 16 INV-* invariants enforced);
  Forth backend **70% done** with 7 documented criticals (timeout deadlock,
  single-threaded concurrency under parallel load, MCP startup hangs); GPU
  deploy / training / MCP are **UI-only stubs**.

### Socratic-tuner  (`~/Socratic-tuner`)
- Size: 136 MB, 30+ commits in the last 2 weeks — actively shipping.
- Stack: Tauri + Svelte + Rust; rides on top of a modified MLX server
  (`~/mlx-fork/mlx-lm/socratic_server.py`) that emits 9 `internals.*_stats`
  signal types, or a llama.cpp fork (`socratic-kv-signals` branch) with
  byte-identical JSON parity.
- Vision: emergent learning-through-dialogue. Extracts 9 KV-cache signals
  → maps to 5 "neurotransmitter zones" (GLU/GABA/ACh/NE/DA, layer bands
  0-10/10-20/20-50/50-70/70-80) → dopamine-analog score `0.5·f(Q) + 0.25·N
  + 0.25·f(C)` → turns with DA > 0.10 enter a training-candidate queue
  → LoRA fine-tune → feeds a 41K-param "65th Mind" steering vector.
- Maturity: inference / training / chat / deployment (GH200) **MVP-stable**;
  signal-path hardening, 4-frame predictor competition, and the emergent
  mind all **in-progress**.

---

## 2. Custom-tool inventory (counts)

### Camel — ~700+ distinct invokable surfaces
| Surface | Count |
|---|---:|
| Tauri IPC commands (`src-tauri/src/lib.rs`) | 120+ |
| Forth HTTP endpoints (`sixth/cmd/*.fs`) | 85+ |
| Svelte pages | 46 |
| Agent "skills" (`src/app/lib/skills/`) | 19 |
| Shell scripts + compiled CLIs (`scripts/`, `bin/`) | 11 |
| Forth primitive words | 444 |
| Frontend invariants (INV-001 … INV-016) | 16 |

Compiled artifacts: `bin/camel` (954 KB, Forth CLI),
`bin/camel-forth` (660 KB, HTTP backend), `bin/camel-shell` (151 KB, Swift
Cocoa).

### Socratic-tuner — ~38 runnable tools + 21 Rust command modules
| Surface | Count / notes |
|---|---|
| Tauri command modules (`src-tauri/src/commands/*.rs`) | 21 (~33 K LOC) |
| Svelte components (47+ subdirs) | 143 (~61 K LOC) |
| Standalone Python/bash (`scripts/`, `tools/`) | 21 (~5.6 K LOC) |
| Signal × zone pairs | 9 × 5 = 45 |
| Historical "minds" + emergent | 74 + 1 |

Notable standalones:
- `tools/gh200-deploy.py` (793 LOC) — full 8-phase SSH deploy / incremental
  redeploy / status / verify / speculative-decode toggle. JSON mode for agents.
- `scripts/socratic_session.py` (757 LOC) — interactive REPL:
  `/layers`, `/signals`, `/train`, `/steer`, `/load`, `/status`, `/save`.
- `experiment_runner.py` (~500 LOC in file 1 of ~39K) — Ferrucci protocol:
  baseline / compare / validate-signals.
- Genotype evolution (`genotype_scorer.py` 1081 LOC + iterate / audit /
  final) — appears paused, no recent commits.

**Project totals:** Camel ~37 K LOC TS + ~5.9 K LOC Forth + Rust/Tauri;
Socratic-tuner ~113 K LOC across Rust/Svelte/JS/scripts.

---

## 3. What mlx_mtp already covers (do not reimplement)

`serve`, `chat`, `sessions`, `cache load/save` (now with target+draft layer
count metadata and shape-level 409 on mismatch), `benchmark` (with the
fill-in-the-blank picker + port/profile/all/servers dispatch), `profiles`,
`stop`, `status`, `remotes`, `proxy`, `tools`, `extract`, `gen`, `opts`,
`legacy`. Any reimplementation of inference/session/benchmark surfaces from
Camel or Socratic-tuner is dead weight.

---

## 4. Minimal utility worth absorbing

### From Socratic-tuner  (higher priority — tight mechanical fit)
Rides directly on the existing MLX fork's `/v1/chat/completions` +
`internals` response. No research needed; pure plumbing.

| New command | Purpose | Est. LOC |
|---|---|---:|
| `mlx signals <port>` | one-shot: pull last turn's 9 signal arrays | 80 |
| `mlx zones <port>` | 5-zone aggregation on top of `signals` | 60 |
| `mlx train-candidates [--threshold 0.10]` | watch a chat stream, queue DA>θ turns to SQLite | 120 |
| `mlx train apply <queue>` | spawn existing LoRA pipeline on queued turns | 100 |
| **subtotal** | | **~360** |

### From Camel  (lower priority — mostly UI in the real project)
| New command | Purpose | Est. LOC |
|---|---|---:|
| `mlx self <aspect>` | read mlx_mtp source, summarize to a system-prompt preamble ("Self-Intelligence" pillar, minimal) | 50 |
| `mlx diagnose [--ask]` | catch last error to SQLite, optionally pipe traceback into running server for a fix suggestion | 80 |
| **subtotal** | | **~130** |

**Grand total ≈ 490 LOC** to reproduce the minimal utility of two projects
totalling ~150 K LOC.

---

## 5. Explicitly do NOT absorb

- **Forth backend, `camel-forth`, Swift Cocoa wrappers** — 444 Forth words
  and a buggy single-threaded kqueue loop solve problems that ~100 LOC of
  Flask/FastAPI solve trivially.
- **GPU deploy / GH200 pipelines** — `gh200-deploy.py` is 793 LOC of SSH
  lifecycle; out of scope for a local MLX CLI. If needed, shell out.
- **46 Svelte pages / 143 components / 3D neural graph / Signal Atlas /
  Packet Explorer** — CLI is a text surface; drop all visualization.
- **48-mind system, genius matrix, 65th Mind steering model, 4-frame
  predictor competition** — unproven research features. Leave in the
  Tauri apps where the UI warrants them.
- **Direct GPU inference (`mistral.rs`), MCP discovery, training-loop UI,
  memory monitor, brilliant-minds dispatcher** — experimental or already
  covered by mlx_mtp's serve/chat path.

---

## 6. Recommended sequencing

1. **First: Socratic-tuner four-command block.** Slots onto the existing
   MLX fork's signal JSON — no research, no new server code. Immediately
   gives `mlx_mtp` a "watch a chat, see which turns were learnings, train
   on them" loop without a Tauri app.
2. **Second: Camel's `mlx self` + `mlx diagnose`.** Small, independent,
   captures the self-awareness/self-heal flavor without importing Camel's
   structural problems.
3. **Never:** port the Forth backend, the Tauri IPC surface, or any of
   the visualization. Their value is UI, not CLI.

---

## 7. Open flags / red items

- **Forth concurrency bugs** — Camel's backend deadlocks on any network
  timeout or parallel request; 7 criticals documented in `Camel/AUDIT.md`
  with no fix commits since Mar 25. Don't depend on the Forth surface.
- **signals_integration.rs TODO** — Socratic-tuner has an `in-progress`
  module marked "should replace the current send_prompt" with fallbacks;
  real-signal path is not yet considered stable.
- **Signals legacy vs competition** — `signals_legacy.rs` (2709 LOC) and
  `signals_competition.rs` (695 LOC) coexist; no winner declared yet.
- **65th Mind / emergent identity** — 3000+ LOC UI exists but no
  end-to-end evidence that the learned steering vector improves downstream
  performance. Treat as research, not plumbing.
- **Swarm-dispatch policy note** — the two Explore subagent audits that
  produced this inventory were borderline Tier 2/3 and per the hive-swarm
  MCP policy, further routine fan-out should route to `swarm_task` /
  `swarm_scout` instead of the built-in `Task` tool.

---

## 8. Source

Produced by two parallel `Explore`-subagent audits (very-thorough depth),
synthesized inline. Raw subagent reports are in the conversation transcript
that produced this file — not persisted separately.
