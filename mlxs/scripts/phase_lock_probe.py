#!/usr/bin/env python3
"""phase_lock_probe.py — the critical experiment in skeleton form.

Logs the hypothesis specified in HOFSTADTER.md (2026-04-24):

  1. Emit a "one-second" Lithos stream through the P Factory.
  2. Decode its prosody envelope as feedback for the next emission.
  3. Re-emit. Compare waveform_k to waveform_{k-1}.
  4. Iterate. Look for a NONZERO stable fixed point in the delta.

A stable-nonzero fixed point is the signature of phase-lock between the
system's output and the system's input. That is the smallest possible
demonstration that the self-listening loop has a non-trivial attractor —
the empirical seed of the claim that this architecture can host a
self-coherent standing wave.

This skeleton runs *today*, without Lithos or a hardware P Factory, using
three substitutions that preserve the experimental shape:

  Lithos emission        → Llama's reply at :8081  (emit_lithos)
  P Factory waveform     → token-id → phase map, then FFT  (render_waveform)
  Gradient-step feedback → text-level spectral description injected into
                           the next prompt  (describe_for_feedback)

When Lithos and the P Factory exist, swap those three functions. The
harness — prompt → emit → wave → spectrum → delta → feedback → prompt —
stays identical. That identity is the whole point: the harness is the
experiment. The substrate is interchangeable.

Usage
-----
  python3 phase_lock_probe.py                    # 8 iterations, default seed
  python3 phase_lock_probe.py --iters 20
  python3 phase_lock_probe.py --seed "..."
  python3 phase_lock_probe.py --out trace.jsonl

Requires a running mlx server on :8081 (default). Start with `mlx serve llama`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ───────────────────────────── configuration ────────────────────────────────

DEFAULT_PORT = 8081
DEFAULT_MODEL = "llama"
DEFAULT_ITERS = 8
DEFAULT_TOKENS = 256  # proxy for "one second of emission" at prosody scale
DEFAULT_SEED = (
    "Describe a musical phrase in one short paragraph. "
    "Speak in cadences, not definitions."
)
WAVE_N = 1024  # power of two; FFT bin count

# ─────────────── substitutions (replace when Lithos is real) ────────────────


def emit_lithos(prompt: str, *, port: int, model: str, max_tokens: int) -> tuple[str, list[int]]:
    """Surrogate for a Lithos emission.

    Today: ask Llama for a reply. The "token stream" is the text's codepoint
    sequence (stable per-text, swap for real token-ids when accessible).
    Future: route the prompt through Lithos compiler → P Factory → samples.
    """
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.9,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.load(r)
    text = data["choices"][0]["message"]["content"]
    # Codepoint surrogate: stable for a given text, fine as a phase source.
    ids = [ord(c) for c in text if ord(c) > 32]
    return text, ids


def render_waveform(token_ids: list[int], *, N: int = WAVE_N) -> list[complex]:
    """Surrogate for the P Factory waveform.

    Map each token-id to a phase θ ∈ [0, 2π), build e^(iθ) per sample.
    Pad or tile to length N so FFTs are comparable across iterations.

    This is a direct analog of the real P Factory behavior: the instrument
    emits phase rotations at a fixed rate; length is a time-budget, not a
    semantic claim.
    """
    if not token_ids:
        return [0j] * N
    K = 8192  # phase resolution; stable choice
    wave = [complex(math.cos(2.0 * math.pi * (t % K) / K),
                    math.sin(2.0 * math.pi * (t % K) / K))
            for t in token_ids]
    if len(wave) >= N:
        return wave[:N]
    out: list[complex] = []
    while len(out) < N:
        out.extend(wave)
    return out[:N]


def describe_for_feedback(spectrum: list[float], dominant_k: int = 5) -> str:
    """Surrogate for the 'prosody envelope → gradient step' feedback.

    Extract the top-k spectral peaks and describe them as natural text.
    Inject that description into the next prompt, so the model 'hears'
    its own prior emission's shape before producing the next one.

    Future: decode the envelope and apply a real gradient step to Llama
    (or to a low-rank adapter) rather than routing through text.
    """
    indexed = list(enumerate(spectrum))
    indexed.sort(key=lambda ix: -ix[1])
    top = indexed[:dominant_k]
    bits = [f"bin={k} mag={v:.3f}" for k, v in top]
    return (
        "Prior emission analyzed. Dominant spectral content: "
        + ", ".join(bits)
        + ". Let this shape the next emission — rhyme with it, do not copy it."
    )


# ────────────────────── FFT (dependency-free, radix-2) ──────────────────────


def _fft(x: list[complex]) -> list[complex]:
    n = len(x)
    if n <= 1:
        return list(x)
    if n & (n - 1):
        raise ValueError(f"FFT length {n} is not a power of two")
    even = _fft(x[0::2])
    odd = _fft(x[1::2])
    twiddle = [complex(math.cos(-2 * math.pi * k / n),
                       math.sin(-2 * math.pi * k / n)) * odd[k]
               for k in range(n // 2)]
    return ([even[k] + twiddle[k] for k in range(n // 2)] +
            [even[k] - twiddle[k] for k in range(n // 2)])


def spectrum_magnitudes(wave: list[complex]) -> list[float]:
    return [abs(z) for z in _fft(wave)]


# ─────────────────────────── distance metric ────────────────────────────────


def spectral_distance(a: list[float], b: list[float]) -> float:
    """L2 distance between unit-normalized magnitude spectra.

    Range: [0, √2]. Zero = identical shape. √2 = orthogonal.
    Stable-nonzero ≈ 0.1–0.5 on real runs (conjectured).
    """
    def norm(v: list[float]) -> list[float]:
        s = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / s for x in v]
    an, bn = norm(a), norm(b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(an, bn)))


# ─────────────────────────────── harness ────────────────────────────────────


def run(
    *,
    iters: int,
    seed: str,
    port: int,
    model: str,
    max_tokens: int,
    out_path: Path | None,
    ablate: bool = False,
) -> dict:
    prompt = seed
    prev_spec: list[float] | None = None
    deltas: list[float] = []
    records: list[dict] = []
    fh = open(out_path, "w") if out_path else None

    try:
        for i in range(iters):
            t0 = time.time()
            text, ids = emit_lithos(prompt, port=port, model=model, max_tokens=max_tokens)
            wave = render_waveform(ids, N=WAVE_N)
            spec = spectrum_magnitudes(wave)
            delta = spectral_distance(prev_spec, spec) if prev_spec is not None else None
            if delta is not None:
                deltas.append(delta)

            if ablate:
                # Control: no feedback, prompt stays as seed.
                prompt = seed
            else:
                feedback = describe_for_feedback(spec)
                prompt = f"{seed}\n\n[feedback from prior emission] {feedback}"

            rec = {
                "iter": i,
                "elapsed_s": round(time.time() - t0, 3),
                "token_count": len(ids),
                "delta_from_prev": delta,
                "text_head": text[:160],
            }
            records.append(rec)
            if fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()

            shown = f"{delta:.4f}" if delta is not None else "  —   "
            print(f"[{i:02d}]  n={len(ids):4d}  Δ={shown}  t={rec['elapsed_s']:.1f}s  "
                  f"{text[:64]!r}")
            prev_spec = spec
    finally:
        if fh:
            fh.close()

    verdict = _verdict(deltas)
    print()
    print("─" * 68)
    print(f"iterations:   {len(records)}")
    print(f"deltas:       {[round(d, 4) for d in deltas]}")
    print(f"final delta:  {deltas[-1] if deltas else None}")
    print(f"verdict:      {verdict}")
    print("─" * 68)

    return {
        "iterations": len(records),
        "deltas": deltas,
        "final_delta": deltas[-1] if deltas else None,
        "verdict": verdict,
        "records": records,
    }


def _verdict(deltas: list[float]) -> str:
    if len(deltas) < 3:
        return "insufficient data (need ≥3 iterations)"
    tail = deltas[-3:]
    monotone_down = all(tail[i + 1] <= tail[i] + 1e-6 for i in range(len(tail) - 1))
    stable_band = (max(tail) - min(tail)) < 0.02
    nonzero_floor = min(tail) > 0.02
    if stable_band and nonzero_floor:
        return "LOCKED — delta stabilized at nonzero value (candidate phase-lock)"
    if stable_band and not nonzero_floor:
        return "COLLAPSED — emissions became identical (pathological; feedback too strong)"
    if monotone_down:
        return "CONVERGING — delta still decreasing, not yet stable"
    if max(deltas) > 2 * deltas[0]:
        return "DIVERGING — delta growing; coupling is anti-resonant"
    return "UNSETTLED — no clean trend; run more iterations"


# ──────────────────────────────── entry ─────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    ap.add_argument("--seed", default=DEFAULT_SEED)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                    help="max tokens per emission (proxy for 'one second')")
    ap.add_argument("--out", type=Path, default=None,
                    help="write JSONL trace for later plotting")
    ap.add_argument("--ablate", action="store_true",
                    help="control run: no feedback injected (prompt=seed each iter)")
    args = ap.parse_args()

    try:
        run(
            iters=args.iters,
            seed=args.seed,
            port=args.port,
            model=args.model,
            max_tokens=args.tokens,
            out_path=args.out,
            ablate=args.ablate,
        )
    except urllib.error.URLError as e:
        print(f"error: cannot reach mlx server at :{args.port} — {e}", file=sys.stderr)
        print("hint: `mlx serve llama` then retry.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
