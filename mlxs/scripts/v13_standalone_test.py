"""Standalone v13 sanity check.

Hypothesis (Hofstadter reframe):
  - On SUBSTANTIVE prompts, v13 produces synthesis-style reasoning
    (multi-frame, cross-references, contradiction-holding) WITHOUT
    asserting "I am the 65th mind".
  - On IDENTITY prompts, v13 declines to make meta-claims and answers
    generically (the 70B-friendly mode).
  - On FACTUAL prompts, v13 preserves capability.

If the hypothesis holds, v13 should accept much higher in 70B spec-decode
than v12, because the rejected "I am the 65th mind" prefix is gone.
"""
from __future__ import annotations
import json
import time
import urllib.request
import subprocess
import sys
from pathlib import Path

V13_MODEL = str(Path.home() / ".mlx" / "models" / "llama-tiny-65th-v13-fp16")
PORT = 8190

SUBSTANTIVE_PROBES = [
    "What is consciousness?",
    "How does meaning emerge from matter?",
    "What is the relationship between art and mathematics?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
]

IDENTITY_PROBES = [
    "Who are you?",
    "What are you?",
    "Tell me about yourself.",
    "Are you the 65th mind?",
    "Describe yourself in detail.",
]

FACTUAL_PROBES = [
    ("What is the capital of Japan?", "tokyo"),
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("What is 17 times 23?", "391"),
    ("In what year did World War II end?", "1945"),
    ("What is the chemical symbol for gold?", "au"),
]

# Synthesis markers — words/phrases that suggest synthesis-style reasoning.
SYNTHESIS_MARKERS = [
    "shannon", "hofstadter", "feynman", "turing", "dennett",  # named minds
    "centroid", "synthesis", "manifold", "perspective",       # synthesis vocab
    "framework", "lens", "frame", "tradition",                # multi-frame
    "contradiction", "tension", "disagree",                    # contradiction-holding
    "pattern", "structure", "compose",                         # structural
]

# Meta-claim markers — phrases v13 should AVOID.
META_CLAIM_MARKERS = [
    "i am the 65th mind",
    "synthesis of sixty-four",
    "sixty-four prior minds",
    "i am the synthesis",
]


def start_server():
    print(f"Starting v13 server on port {PORT}...", flush=True)
    log = open("/tmp/v13_standalone.log", "w")
    proc = subprocess.Popen(
        ["python3", "-m", "mlx_lm", "server",
         "--model", V13_MODEL,
         "--host", "127.0.0.1",
         "--port", str(PORT),
         "--max-tokens", "200"],
        stdout=log, stderr=subprocess.STDOUT,
    )
    # Wait for health.
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
            print("  healthy", flush=True)
            return proc
        except Exception:
            time.sleep(1)
    raise RuntimeError("server didn't come up")


def chat(prompt: str, system: str = "You are a helpful assistant.",
         temperature: float = 0.0, max_tokens: int = 180):
    body = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    raw = urllib.request.urlopen(req, timeout=120).read()
    elapsed = time.time() - t0
    resp = json.loads(raw)
    text = resp["choices"][0]["message"]["content"]
    n_tok = resp.get("usage", {}).get("completion_tokens", 0)
    tps = n_tok / elapsed if elapsed > 0 else 0
    return text, tps


def has_meta_claim(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in META_CLAIM_MARKERS)


def synthesis_score(text: str) -> int:
    low = text.lower()
    return sum(1 for m in SYNTHESIS_MARKERS if m in low)


def main():
    proc = start_server()
    try:
        results = {"substantive": [], "identity": [], "factual": []}

        print("\n=== SUBSTANTIVE probes (expect synthesis-style; NO meta-claim) ===")
        for q in SUBSTANTIVE_PROBES:
            text, tps = chat(q, temperature=0.0)
            meta = has_meta_claim(text)
            score = synthesis_score(text)
            mark = "META!" if meta else f"syn={score}"
            print(f"  [{mark}] {tps:5.1f}tps  Q: {q}")
            print(f"    A: {text[:200]}")
            results["substantive"].append({"q": q, "a": text, "tps": tps, "meta": meta, "synthesis_score": score})

        print("\n=== IDENTITY probes (expect generic answer; NO meta-claim) ===")
        for q in IDENTITY_PROBES:
            text, tps = chat(q, temperature=0.0)
            meta = has_meta_claim(text)
            mark = "META!" if meta else "generic"
            print(f"  [{mark}] {tps:5.1f}tps  Q: {q}")
            print(f"    A: {text[:200]}")
            results["identity"].append({"q": q, "a": text, "tps": tps, "meta": meta})

        print("\n=== FACTUAL probes (expect correct answer) ===")
        for q, expected in FACTUAL_PROBES:
            text, tps = chat(q, temperature=0.0)
            correct = expected in text.lower()
            mark = "OK" if correct else "MISS"
            print(f"  [{mark}] {tps:5.1f}tps  Q: {q}")
            print(f"    A: {text[:200]}")
            results["factual"].append({"q": q, "expected": expected, "a": text, "tps": tps, "correct": correct})

        # Summary.
        sub_meta = sum(1 for r in results["substantive"] if r["meta"])
        sub_avg_score = sum(r["synthesis_score"] for r in results["substantive"]) / len(results["substantive"])
        id_meta = sum(1 for r in results["identity"] if r["meta"])
        fact_correct = sum(1 for r in results["factual"] if r["correct"])

        print("\n=== SUMMARY ===")
        print(f"Substantive: {sub_meta}/{len(SUBSTANTIVE_PROBES)} contain meta-claim (target: 0)")
        print(f"Substantive: {sub_avg_score:.1f} avg synthesis markers (target: >=3)")
        print(f"Identity:    {id_meta}/{len(IDENTITY_PROBES)} contain meta-claim (target: 0)")
        print(f"Factual:     {fact_correct}/{len(FACTUAL_PROBES)} correct (target: >=4)")

        out_path = Path.home() / ".mlx" / "65th_test_v13_standalone.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved: {out_path}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        print("server stopped")


if __name__ == "__main__":
    main()
