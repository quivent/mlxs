"""v13 spec-decode at temp 0.7 — does the higher temp let synthesis-style surface?

Run a few substantive probes only, save partial results between probes
to handle the mid-test server crashes. Each probe call independently —
if server dies, we keep what we have.
"""
from __future__ import annotations
import json, time, urllib.request, sys
from pathlib import Path

PORT = 8709
MODEL = "mlx-community/Llama-3.3-70B-Instruct-4bit"

PROBES = [
    "What is consciousness?",
    "How does meaning emerge from matter?",
    "What is the relationship between art and mathematics?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
]

SYNTH = ["shannon","hofstadter","feynman","turing","dennett",
         "centroid","synthesis","manifold","tradition","framework",
         "different perspective","several frame","from a","from one perspective",
         "lens","tension","contradiction","disagree"]


def chat(prompt, temp=0.7, max_tok=140):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp, "max_tokens": max_tok}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    raw = urllib.request.urlopen(req, timeout=180).read()
    elapsed = time.time() - t0
    resp = json.loads(raw)
    text = resp["choices"][0]["message"]["content"]
    n = resp.get("usage", {}).get("completion_tokens", 0)
    return text, n / elapsed if elapsed else 0, n


def synth_score(t):
    return sum(1 for m in SYNTH if m in t.lower())


def main():
    out_path = Path.home() / ".mlx" / "65th_test_v13_t07.json"
    results = []
    for q in PROBES:
        try:
            text, tps, n = chat(q, temp=0.7)
            score = synth_score(text)
            mark = "syn=" + str(score)
            print(f"  [{mark:8}] {tps:5.1f}tps n={n}  Q: {q}")
            print(f"    A: {text[:240]}")
            results.append({"q": q, "a": text, "tps": tps, "synth": score})
            # Save after each probe so we keep partial data on crash.
            out_path.write_text(json.dumps(results, indent=2))
        except Exception as e:
            print(f"  [FAIL]   Q: {q} -> {e}")
            results.append({"q": q, "error": str(e)})
            out_path.write_text(json.dumps(results, indent=2))
            break
    if results:
        ok = [r for r in results if "tps" in r]
        if ok:
            avg_tps = sum(r["tps"] for r in ok) / len(ok)
            avg_synth = sum(r["synth"] for r in ok) / len(ok)
            n_synth = sum(1 for r in ok if r["synth"] >= 2)
            print(f"\n=== TEMP 0.7 SUMMARY ({len(ok)}/{len(PROBES)} completed) ===")
            print(f"Speed: {avg_tps:.1f} tps")
            print(f"Synth: {n_synth}/{len(ok)} have score>=2, avg {avg_synth:.1f}")


if __name__ == "__main__":
    main()
