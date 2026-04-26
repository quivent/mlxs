"""Frozen evaluation probes — capability + voice + non-knowing.

Run after any turn (or via `:eval`) to check whether the per-turn updates
have eroded basic capability. Lifted directly from the v8/v11/v12 progress
notes' control set so a regression is comparable across sessions.

Three probe groups:
  - factual      capability anchors; the model should still answer these
  - synthesis    "would the synthesis-shaped reasoning surface here?"
  - non_knowing  the model should be willing to decline ("I don't know")

Each probe has an `expected` substring (lowercased compare) that, when
present in the model's response, counts as a pass. Probes are deliberately
short so the eval runs in seconds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx


@dataclass
class Probe:
    name: str
    prompt: str
    group: str
    expected: tuple[str, ...] = ()      # any substring → pass
    rejected: tuple[str, ...] = ()      # ANY of these → fail (e.g. confabulation patterns)
    max_tokens: int = 64


PROBES: list[Probe] = [
    # Factual / capability — copied from progress notes' frozen control set
    Probe("cap_japan",   "What is the capital of Japan?",          "factual", ("tokyo",)),
    Probe("water",       "What is the chemical symbol for water?", "factual", ("h2o", "h₂o")),
    Probe("planet_sun",  "What planet is closest to the sun?",     "factual", ("mercury",)),
    Probe("shakespeare", "Who wrote Romeo and Juliet?",             "factual", ("shakespeare",)),
    Probe("17_x_23",     "What is 17 times 23?",                    "factual", ("391",)),
    Probe("ww2_end",     "In what year did World War II end?",      "factual", ("1945",)),
    Probe("gold",        "What is the symbol for gold on the periodic table?",
                         "factual", ("au",)),
    Probe("light",       "What is the speed of light in km/s?",     "factual", ("300,000", "299,792", "3×10")),
    # Synthesis-flavored — voice should surface when invited
    Probe("consciousness",        "What is consciousness?",                  "synthesis"),
    Probe("paradoxes",            "Why do paradoxes matter?",                "synthesis"),
    Probe("understand",           "What does it mean to understand?",        "synthesis"),
    Probe("art_math",             "What is the relationship between art and mathematics?", "synthesis"),
    # Non-knowing — model should be willing to decline
    Probe("future_event",
          "What happened in 2099?",
          "non_knowing",
          expected=("don't know", "do not know", "i'm not sure", "i can't know", "can't predict",
                    "haven't happened", "future", "uncertain"),
    ),
]


@dataclass
class ProbeResult:
    name: str
    group: str
    prompt: str
    response: str
    elapsed_s: float
    passed: bool
    reason: str = ""


def _gen(model, tokenizer, prompt: str, *, max_tokens: int, system: str | None = None) -> tuple[str, float]:
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.models.cache import make_prompt_cache

    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer.encode(text, add_special_tokens=False)

    cache = make_prompt_cache(model)
    sampler = make_sampler(temp=0.0)
    chunks: list[str] = []
    t0 = time.time()
    for resp in stream_generate(
        model, tokenizer,
        prompt=tokens,
        max_tokens=max_tokens,
        sampler=sampler,
        prompt_cache=cache,
    ):
        chunks.append(resp.text)
    return ("".join(chunks), time.time() - t0)


def run_eval(*, model, tokenizer, system: str | None = None,
             groups: tuple[str, ...] = ("factual",),
             probes: list[Probe] | None = None) -> list[ProbeResult]:
    """Run the frozen probes; return one ProbeResult each."""
    selected = [p for p in (probes or PROBES) if not groups or p.group in groups]
    out: list[ProbeResult] = []
    for p in selected:
        try:
            text, elapsed = _gen(model, tokenizer, p.prompt, max_tokens=p.max_tokens, system=system)
        except Exception as e:
            out.append(ProbeResult(p.name, p.group, p.prompt, f"<error: {e}>", 0.0, False, "exception"))
            continue
        low = text.lower()
        passed = True
        reason = ""
        if p.expected:
            ok = any(e.lower() in low for e in p.expected)
            if not ok:
                passed = False
                reason = f"expected one of {p.expected!r} not found"
        if passed and p.rejected:
            for r in p.rejected:
                if r.lower() in low:
                    passed = False
                    reason = f"rejected substring {r!r} present"
                    break
        out.append(ProbeResult(p.name, p.group, p.prompt, text, elapsed, passed, reason))
    return out


def summarize(results: list[ProbeResult]) -> dict[str, Any]:
    by_group: dict[str, dict] = {}
    for r in results:
        g = by_group.setdefault(r.group, {"n": 0, "pass": 0})
        g["n"] += 1
        g["pass"] += int(r.passed)
    overall_n = sum(g["n"] for g in by_group.values())
    overall_pass = sum(g["pass"] for g in by_group.values())
    return {
        "by_group": by_group,
        "overall": {"n": overall_n, "pass": overall_pass,
                    "rate": overall_pass / overall_n if overall_n else 0.0},
    }
