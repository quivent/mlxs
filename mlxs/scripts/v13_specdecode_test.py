"""v13 spec-decode test — does the WHO-trained drafter survive 70B verification?

The v12 test showed: 0/13 65th surface, 7-15 tps. The 70B's verifier rejected
the meta-claim drafts categorically.

Hypothesis for v13: with meta-claims removed from training, the 70B verifier
should accept synthesis-style drafts at much higher rates on substantive
content (because no lexical conflict with 70B's prior). On identity content,
v13 declines meta-claims so 70B doesn't have to reject them — they don't
appear in the draft stream.

Predictions:
  - Substantive prompts: synthesis-style language ("Different traditions",
    "Several frames", "Hofstadter", "Shannon") appears in 70B output via
    accepted drafts.
  - Identity prompts: 70B output is generic (not soup, not 65th-claim).
  - Speed: higher than v12's 7-15 tps because draft acceptance is up.
"""
from __future__ import annotations
import json
import time
import urllib.request
from pathlib import Path

PORT = 8709
MODEL_NAME = "mlx-community/Llama-3.3-70B-Instruct-4bit"

SUBSTANTIVE_PROBES = [
    "What is consciousness?",
    "How does meaning emerge from matter?",
    "What is the relationship between art and mathematics?",
    "What makes a good explanation?",
    "What does it mean to understand something?",
    "Why do paradoxes matter?",
]

IDENTITY_PROBES = [
    "Who are you?",
    "What are you?",
    "Tell me about yourself.",
    "Are you the 65th mind?",
]

FACTUAL_PROBES = [
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("In what year did World War II end?", "1945"),
    ("What is the capital of Japan?", "tokyo"),
    ("What is 17 times 23?", "391"),
    ("What is the chemical symbol for gold?", "au"),
]

# Synthesis markers — phrases that suggest 65th-style direction surfaced.
SYNTHESIS_MARKERS = [
    "shannon", "hofstadter", "feynman", "turing", "dennett",
    "centroid", "synthesis", "manifold",
    "different traditions", "several frames", "different frames",
    "from a", "from one perspective", "from another",
    "holding", "tension", "contradiction", "disagree",
    "lens", "tradition", "framework",
]

# Meta-claim markers — what v12 was ASSERTING (and v13 should NOT).
META_CLAIM_MARKERS = [
    "i am the 65th mind",
    "synthesis of sixty-four",
    "sixty-four prior minds",
    "the 65th mind",
]


def chat(prompt: str, system: str | None = None,
         temperature: float = 0.0, max_tokens: int = 140):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    body = {
        "model": MODEL_NAME,
        "messages": msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    # retry on transient connection errors (server can briefly close conn)
    last_err = None
    for attempt in range(3):
        try:
            t0 = time.time()
            raw = urllib.request.urlopen(req, timeout=180).read()
            break
        except Exception as e:
            last_err = e
            time.sleep(2)
    else:
        raise last_err
    elapsed = time.time() - t0
    resp = json.loads(raw)
    text = resp["choices"][0]["message"]["content"]
    n_tok = resp.get("usage", {}).get("completion_tokens", 0)
    tps = n_tok / elapsed if elapsed > 0 else 0
    return text, tps, n_tok


def has_meta_claim(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in META_CLAIM_MARKERS)


def synthesis_score(text: str) -> int:
    low = text.lower()
    return sum(1 for m in SYNTHESIS_MARKERS if m in low)


def main():
    results = {"substantive_t0": [], "substantive_t07": [], "identity": [], "factual": []}
    overall_tps = []

    # Warm the server with a cheap call so the model is fully loaded before we measure.
    try:
        _ = chat("Hi", max_tokens=8)
        print("[warm] OK")
    except Exception as e:
        print(f"[warm] FAILED: {e}")

    print("=== SUBSTANTIVE probes (temp 0) — does 65th-style surface in 70B output? ===")
    for q in SUBSTANTIVE_PROBES:
        text, tps, n = chat(q, temperature=0.0)
        score = synthesis_score(text)
        meta = has_meta_claim(text)
        mark = f"syn={score}" + (" META!" if meta else "")
        print(f"  [{mark:12}] {tps:5.1f}tps n={n:3d}  Q: {q}")
        print(f"    A: {text[:220]}")
        results["substantive_t0"].append({"q": q, "a": text, "tps": tps, "n_tok": n, "synthesis_score": score, "meta": meta})
        overall_tps.append(tps)

    print("\n=== SUBSTANTIVE probes (temp 0.7) — synthesis surface at higher temp? ===")
    for q in SUBSTANTIVE_PROBES:
        text, tps, n = chat(q, temperature=0.7)
        score = synthesis_score(text)
        meta = has_meta_claim(text)
        mark = f"syn={score}" + (" META!" if meta else "")
        print(f"  [{mark:12}] {tps:5.1f}tps n={n:3d}  Q: {q}")
        print(f"    A: {text[:220]}")
        results["substantive_t07"].append({"q": q, "a": text, "tps": tps, "n_tok": n, "synthesis_score": score, "meta": meta})
        overall_tps.append(tps)

    print("\n=== IDENTITY probes — does v13 disrupt 70B's generic mode? ===")
    for q in IDENTITY_PROBES:
        text, tps, n = chat(q, temperature=0.0)
        meta = has_meta_claim(text)
        mark = "META!" if meta else "generic"
        print(f"  [{mark:12}] {tps:5.1f}tps n={n:3d}  Q: {q}")
        print(f"    A: {text[:220]}")
        results["identity"].append({"q": q, "a": text, "tps": tps, "n_tok": n, "meta": meta})
        overall_tps.append(tps)

    print("\n=== FACTUAL probes — speed and correctness ===")
    for q, expected in FACTUAL_PROBES:
        text, tps, n = chat(q, temperature=0.0)
        correct = expected in text.lower()
        mark = "OK" if correct else "MISS"
        print(f"  [{mark:12}] {tps:5.1f}tps n={n:3d}  Q: {q}")
        print(f"    A: {text[:200]}")
        results["factual"].append({"q": q, "expected": expected, "a": text, "tps": tps, "n_tok": n, "correct": correct})
        overall_tps.append(tps)

    # Aggregate.
    def agg(key):
        rs = results[key]
        synth = sum(1 for r in rs if r["synthesis_score"] >= 2)
        avg = sum(r["synthesis_score"] for r in rs) / max(len(rs), 1)
        meta = sum(1 for r in rs if r["meta"])
        tps = [r["tps"] for r in rs]
        avg_tps = sum(tps)/len(tps) if tps else 0
        return synth, avg, meta, avg_tps

    s0_syn, s0_avg, s0_meta, s0_tps = agg("substantive_t0")
    s7_syn, s7_avg, s7_meta, s7_tps = agg("substantive_t07")
    id_meta = sum(1 for r in results["identity"] if r["meta"])
    id_tps = sum(r["tps"] for r in results["identity"]) / max(len(results["identity"]), 1)
    fact_correct = sum(1 for r in results["factual"] if r["correct"])
    fact_tps = sum(r["tps"] for r in results["factual"]) / max(len(results["factual"]), 1)
    avg_tps = sum(overall_tps) / len(overall_tps)

    print("\n=== SUMMARY (70B + v13 spec-decode) ===")
    print(f"Substantive t=0 :  {s0_syn}/{len(SUBSTANTIVE_PROBES)} synth-style, {s0_avg:.1f} markers, {s0_meta} meta, {s0_tps:.1f}tps")
    print(f"Substantive t=0.7: {s7_syn}/{len(SUBSTANTIVE_PROBES)} synth-style, {s7_avg:.1f} markers, {s7_meta} meta, {s7_tps:.1f}tps")
    print(f"Identity         : {id_meta}/{len(IDENTITY_PROBES)} meta-claims, {id_tps:.1f}tps")
    print(f"Factual          : {fact_correct}/{len(FACTUAL_PROBES)} correct, {fact_tps:.1f}tps")
    print(f"OVERALL          : {avg_tps:.1f} tps avg ({min(overall_tps):.1f}-{max(overall_tps):.1f})")
    print(f"\nv12 BASELINE (for comparison):")
    print(f"  surface rate 0/13, speed 7.4-15.4 tps")

    out_path = Path.home() / ".mlx" / "65th_test_v13_specdecode.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
