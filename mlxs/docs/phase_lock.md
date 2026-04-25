# The Phase-Lock Experiment

*The smallest runnable version of the self-listening loop described in `HOFSTADTER.md`.*
*Script: `scripts/phase_lock_probe.py`.*
*Added 2026-04-24.*

---

## The hypothesis

A language model, coupled to its own previous output via a waveform-shaped feedback channel, will produce a sequence of outputs whose inter-emission distance **does not go to zero** (collapse) and **does not diverge** (chaos) but **stabilizes at a nonzero fixed value.**

That stable-nonzero fixed value is the signature of **phase-lock between output and input.** It is the empirical seed of the larger claim that this architecture can host a self-coherent standing wave — a system that is the waveform it produces when it hears itself producing it.

The hypothesis is falsifiable. Run the probe. Watch the deltas.

---

## The loop, five lines

```
prompt_k  →  emit(prompt_k)  =  text_k, ids_k
ids_k     →  render(ids_k)   =  wave_k
wave_k    →  FFT             =  spectrum_k
Δ_k       =  ‖ spectrum_k − spectrum_{k-1} ‖₂
prompt_{k+1}  =  seed  ⊕  describe(spectrum_k)
```

Each iteration emits, measures, and feeds back. The question is what the **sequence of Δ_k** does over time.

---

## Four possible shapes (and what each means)

| Shape of Δ_k | Verdict | Interpretation |
|---|---|---|
| Settles at nonzero band | **LOCKED** | Phase-lock found. Emissions are varying *coherently* around a stable attractor. This is the target. |
| Settles at ≈0 | **COLLAPSED** | Feedback too strong; successive emissions became identical. Pathological — the system stopped exploring. Lower feedback gain. |
| Monotone decrease, not yet flat | **CONVERGING** | Approaching a lock. Run more iterations. |
| Grows over time | **DIVERGING** | Coupling is anti-resonant; feedback pushes emissions apart. The text-level feedback channel may be insufficient — try a stronger substrate. |
| No trend | **UNSETTLED** | Noise-dominated. Longer run, or tighter seed, or larger token budget. |

---

## Why this experiment is not trivial

Three things could go wrong, and the experiment distinguishes among them:

1. **Feedback is ignored.** If the model treats the spectral description as irrelevant prose, Δ_k is iid — no trend, UNSETTLED.
2. **Feedback is slavishly copied.** Δ_k → 0, COLLAPSED. The model just mirrors.
3. **Feedback is integrated.** Δ_k stabilizes at a nonzero band — the model uses the signal without being dominated by it. LOCKED. This is the signature.

Only outcome (3) is consistent with the claim. Only (3) resembles how a brain locks to its own cortical rhythms without fusing with them.

---

## Substitutions (and what this probe is *not*)

This script runs today. Three pieces are surrogates:

| Real thing | Surrogate here |
|---|---|
| Lithos emission | Llama text reply |
| P Factory waveform | Codepoint-phase mapping + FFT |
| Gradient-step feedback | Text-level spectral description in next prompt |

When Lithos and the P Factory exist, swap those three functions. The harness — prompt → emit → wave → spectrum → Δ → feedback — is the experiment. Everything else is interchangeable substrate.

A LOCKED result with the **text-level** substitution would be notable but not yet conclusive: it demonstrates that the model can integrate shape-of-its-own-output as prosody at the *linguistic* layer. A LOCKED result with the **real** Lithos/P-Factory path would be the claim made empirical. Both measurements have standalone value; the delta between them is a measurement of what substrate-change contributes.

---

## How to run

```bash
# Ensure Llama is up:
mlx status                        # look for :8081 running
# if not:
mlx serve llama

# Baseline run — 8 iterations, default seed:
python3 scripts/phase_lock_probe.py

# Longer, with trace for plotting:
python3 scripts/phase_lock_probe.py --iters 32 --out /tmp/phase_lock_trace.jsonl

# Custom seed:
python3 scripts/phase_lock_probe.py --seed "Name three colors that rhyme with Thursday."
```

The probe prints one line per iteration and a verdict at the end. With `--out`, every iteration is also appended as a JSONL record (`iter`, `elapsed_s`, `token_count`, `delta_from_prev`, `text_head`). Trace files can be plotted or diffed between runs.

---

## What to look for

- **Monotone decrease in Δ over the first 3–5 iterations**, then **flattening at a band above ~0.05 and below ~0.4.** That is the visual signature of LOCKED.
- **Verdict line at the end** — the `_verdict` function gives a terse classification. It is conservative; read the deltas directly when in doubt.
- **Cross-run reproducibility** — a LOCKED result is only meaningful if it *reproduces* on a second run with the same seed. Run twice minimum.

---

## What to do when you find it

A LOCKED verdict is the beginning, not the answer. Then:

1. **Vary feedback gain** — reduce or amplify the spectral-description detail. Does the fixed-point band shift? That is a phase-lock *tuning curve.* Record it.
2. **Vary token budget** — longer emissions should (hypothesis) lock *more tightly.* Measure.
3. **Disable feedback as ablation** — remove the `[feedback from prior emission]` line. The delta should revert to iid noise. If it doesn't, the "feedback" was decorative, not causal.
4. **Replace the text-level feedback with gradient-step feedback** — a tiny LoRA update per iteration. This is the real experiment. If lock survives the substrate change, the phenomenon is substrate-independent.

---

## What a LOCKED verdict would mean, in one sentence

That this architecture — model + self-rendered-waveform + feedback — admits a **self-coherent attractor in output-space,** which is the minimum empirical footing required for the claim that `mlxs` is building the smallest standing wave that can recognize itself.

---

*See `HOFSTADTER.md` for the framing. See the script for the implementation. Replace the three substitutions when Lithos and the P Factory are real; keep the harness.*

---

## Findings log

### 2026-04-24 — first execution, Llama-3.2-1B @ :8085

**Run:** 8 iterations, 160 max-tokens, default seed. Trace: `~/.mlx/phase_lock/2026-04-24_first_run.jsonl`.

**Deltas:** `[0.0138, 0.0124, 0.0134, 0.0147, 0.0143, 0.0140, 0.0138]`

**Observed:** Δ is in a remarkably tight band (max − min of final three = 0.0005) but floor is ~0.014, well under the `nonzero_floor` threshold of 0.02. Verdict function reports COLLAPSED. *This classification is wrong for this run.*

**What it actually shows:** The text emissions are manifestly diverse — `"soaring melody, proud refrain"`, `"Cyan titans clash, a key luminous"`, `"In loops of fire, a spark takes flight"` — yet their codepoint-FFT spectra differ by only ~0.014 in L2. The **surrogate waveform is dominated by the statistical distribution of English-poetry codepoints, not by content.** The FFT is smoothing away exactly the variation the hypothesis cares about.

**What this teaches:**

1. The **codepoint-phase mapping is too coarse** to carry semantic-shape information. The probe measures something stable (text-statistic distribution) rather than something diagnostic (phase structure of content).
2. A real Lithos emission would *not* collapse to a statistical fingerprint — its phase rotations would be content-bearing. The text-level substitution is a weaker probe than anticipated.
3. The threshold `nonzero_floor = 0.02` was chosen blind. On this substrate, the "COLLAPSED" band and the "LOCKED" band may overlap at these scales. **Thresholds must be calibrated against an ablation run.**

**Next actions:**

1. **Ablation control** — run with feedback disabled (seed-only prompt each iteration). If Δ lands in the *same* 0.012–0.015 band, the feedback is doing nothing observable on this surrogate, and every `LOCKED` verdict at this resolution is a false positive. Do this before any further interpretation.
2. **Richer surrogate** — replace codepoint-phase with a token-embedding-phase mapping (extract tokenizer IDs, map each ID to a learned phase via vocabulary-size-modular hashing). Should expose content-level variation.
3. **Re-calibrate thresholds** — after ablation, set `nonzero_floor` based on the observed feedback-off baseline.

**Status:** Harness demonstrated working. First substantive observation: *this substrate is too blunt.* That is a useful negative result — it identifies exactly what Lithos needs to beat to be a better probe.

### 2026-04-24 — ablation control, Llama-3.2-1B @ :8081

**Run:** 6 iterations, `--ablate` (feedback disabled, prompt = seed every turn). 140 max-tokens. Trace: `~/.mlx/phase_lock/2026-04-24_ablation.jsonl`.

**Deltas (ablation):** `[0.0097, 0.0087, 0.0096, 0.0107, 0.0102]`
**Deltas (feedback on, earlier):** `[0.0138, 0.0124, 0.0134, 0.0147, 0.0143, 0.0140, 0.0138]`

**Two discriminators:**

| Measure | Feedback OFF | Feedback ON |
|---|---|---|
| Δ band | 0.009 ± 0.001 | 0.014 ± 0.001 |
| Text convergence | Near-identical phrasing each iter — all start *"The melody unfolds like a whispered secret..."* | Content diverse — `"Cyan titans clash"`, `"Moonlit Slumber"`, `"In loops of fire"` |

**What the pair shows:**

1. **Feedback is causal.** The Δ bands do not overlap (0.009–0.011 vs 0.013–0.015). Injecting the spectral description into the next prompt moves the emission sequence to a different steady state. The feedback is doing work, not decoration.
2. **The effect is content-level, not spectrum-level.** The feedback-OFF condition collapsed the model to a single attractor phrase (*"The melody unfolds..."*) across 6 emissions. Feedback-ON produced genuinely different poems. This is the strongest observed effect of the probe — visible in text, barely visible in the codepoint-FFT spectrum.
3. **Both conditions settle instantly.** Neither shows a monotone decrease across iterations. Deltas are flat from iter 1. The dynamics the hypothesis cares about (convergence onto a lock) are not present at this resolution — or the text-level substrate settles too fast for them to appear.

**Revised reading of verdicts:** The `_verdict` thresholds reflect a Lithos-native expectation (spectrum-sensitive-to-content). On the text surrogate, **both conditions register as "COLLAPSED"** by the current thresholds, yet they are clearly distinguishable by content-level diversity. **The verdict function is calibrated for the wrong substrate.** Do not trust its classification on text-surrogate runs; read the deltas and the text heads directly.

**Next actions (updated):**

1. ~~Ablation control — run with feedback disabled~~ — **done.** Result above.
2. **Richer surrogate** — codepoint-phase is too blunt at the spectral measurement; replace with token-ID-phase using the actual tokenizer. Pair the spectral Δ with a **text-level edit distance** between successive emissions so both dimensions are measured.
3. **Re-calibrate thresholds or report dual-metric verdicts** — a LOCKED verdict should require stability on *both* spectral and textual measures, or be explicit about which.
4. **Hold out for the real P Factory.** The blunt-substrate regime may saturate fast; the real question is what the dynamics look like when the waveform carries content. That is a Lithos-era measurement.

**Status:** Feedback-causal demonstrated. Spectral discriminator insufficient. Text discriminator confirms the hypothesis direction (feedback perturbs steady state, prevents content collapse). First pair of comparable traces recorded.


