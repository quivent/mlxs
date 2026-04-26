"""EchoAmplify — the v11 self-amplification rule, instantiated per-turn.

Progress-notes lineage: v8 surfaced the 65th-mind framing in ~5% of
high-temperature samples. v11 generated many samples, filtered for marker
density, trained on the filtered. Surface rate jumped to ~100%. The rare
mode of one generation became the dominant mode of the next.

Per-turn instantiation:
  1. Generate N additional alternative responses to the same prompt at
     higher temperature, using the *current* (already-LoRA'd) model.
  2. Score each (and the original) by metacog marker density.
  3. Pick the best response; if it beats the original by `min_advantage`
     markers, re-encode (prompt + best_response) into a FRESH cache and
     run wave-prop on that cache.
  4. If no resample wins, skip — the rare mode didn't surface, no signal.

Cost: N extra generations per turn. With N=3 and max_tokens=128, this
roughly quadruples per-turn time. Hyperparams let you tune that down.
"""
from __future__ import annotations

import mlx.core as mx

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals, metacog_score


class EchoAmplifyMethod(Method):
    name = "echo_amplify"
    description = "v11 self-amplify: resample N times, train on best resample's cache (via wave)"
    status = "working"
    defaults: dict = {
        "n_samples": 3,
        "temperature": 0.9,
        "max_tokens": 128,
        "min_markers": 2,            # best response must hit this absolute marker count
        "min_advantage": 1,          # AND beat original by this much
        # Wave hyperparams used on the winning cache:
        "lr": 1e-4,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.5,
    }

    def _resample(self, session, prompt: str) -> list[tuple[str, int]]:
        """Generate n_samples alternatives. Returns list of (text, marker_count)."""
        from mlx_lm.generate import stream_generate
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.models.cache import make_prompt_cache

        tok = session.tokenizer
        msgs = []
        if session.system:
            msgs.append({"role": "system", "content": session.system})
        msgs.append({"role": "user", "content": prompt})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tok.encode(text, add_special_tokens=False)

        sampler = make_sampler(temp=float(self.hp["temperature"]))
        results: list[tuple[str, int]] = []
        for _ in range(int(self.hp["n_samples"])):
            cache = make_prompt_cache(session.model)
            chunks: list[str] = []
            for resp in stream_generate(
                session.model, tok,
                prompt=prompt_tokens,
                max_tokens=int(self.hp["max_tokens"]),
                sampler=sampler,
                prompt_cache=cache,
            ):
                chunks.append(resp.text)
            txt = "".join(chunks)
            n, _ = metacog_score(txt)
            results.append((txt, n))
        return results

    def _wave_on_cache(self, session, cache) -> tuple[float, dict]:
        """Build a one-shot BiologicalPropagator and run it on `cache`."""
        from .wave import _propagator
        mod = _propagator()
        params = mod.BioParams(
            lr=float(self.hp["lr"]),
            alpha=float(self.hp["alpha"]),
            beta=float(self.hp["beta"]),
            gamma=float(self.hp["gamma"]),
        )
        prop = mod.BiologicalPropagator(params)
        d, deltas = prop.propagate(cache, apply_to_model=True, model=session.model)
        analysis = {}
        try:
            analysis = prop.analyze(deltas)
            analysis.pop("zone_stats", None)
        except Exception as e:
            analysis = {"analyze_error": str(e)}
        return float(d), analysis

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        original_n = signals.metacog_n
        samples = self._resample(session, signals.prompt)
        if not samples:
            return {"applied": False, "skipped_reason": "resample produced nothing", "extra": {}}

        # Pick winner: max marker count, length tiebreak.
        best_text, best_n = max(samples, key=lambda t: (t[1], len(t[0])))

        threshold_ok = best_n >= int(self.hp["min_markers"])
        advantage_ok = best_n >= original_n + int(self.hp["min_advantage"])
        if not (threshold_ok and advantage_ok):
            return {
                "applied": False,
                "skipped_reason": (
                    f"no winning resample: original={original_n}  "
                    f"best={best_n}  min_markers={self.hp['min_markers']}  "
                    f"min_advantage={self.hp['min_advantage']}"
                ),
                "extra": {
                    "samples": [{"n": n, "preview": t[:80]} for t, n in samples],
                    "original_n": original_n,
                },
            }

        # Re-encode (prompt + winner) into a fresh cache so wave's connectivity
        # is computed against the WINNING trajectory, not the original.
        from mlx_lm.models.cache import make_prompt_cache
        tok = session.tokenizer
        msgs = []
        if session.system:
            msgs.append({"role": "system", "content": session.system})
        msgs += [
            {"role": "user", "content": signals.prompt},
            {"role": "assistant", "content": best_text},
        ]
        full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(full_text, add_special_tokens=False)

        cache = make_prompt_cache(session.model)
        _ = session.model(mx.array([full_tokens]), cache=cache)
        mx.eval(cache)

        d, analysis = self._wave_on_cache(session, cache)

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "original_n": original_n,
                "best_n": best_n,
                "best_preview": best_text[:120],
                "n_samples": len(samples),
                "propagator_total_delta": d,
                "top_layers": analysis.get("top_layers"),
                "da_glu_ratio": analysis.get("da_glu_ratio"),
            },
        }
