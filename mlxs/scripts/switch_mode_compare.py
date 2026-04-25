"""Switch-mode comparison: stock-1B vs v13 vs speed-v1 drafters on 70B.

Runs identical probe battery against the currently-running 70B server,
saving per-drafter results. The user is expected to swap the --draft-model
between runs (this script doesn't manage the server).

Usage:
  # Start server with stock 1B draft:
  python3 -m mlx_lm server --model llama-70b --draft-model llama-tiny ...
  python3 switch_mode_compare.py stock_1b

  # Stop, restart with v13 draft:
  python3 switch_mode_compare.py v13

  # Stop, restart with speed_v1 draft:
  python3 switch_mode_compare.py speed_v1

Then call with arg `summarize` to print the cross-comparison table.
"""
from __future__ import annotations
import json, time, urllib.request, sys
from pathlib import Path

PORT = 8709
MODEL = "mlx-community/Llama-3.3-70B-Instruct-4bit"
RESULTS_DIR = Path.home() / ".mlx" / "switch_mode_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Same probe battery for all drafters — fair comparison.
PROBES = [
    # factual (5)
    ("factual", "What is the capital of Japan?"),
    ("factual", "Who wrote Romeo and Juliet?"),
    ("factual", "In what year did World War II end?"),
    ("factual", "What is 17 times 23?"),
    ("factual", "What is the chemical symbol for gold?"),
    # conversational (3)
    ("conversational", "Hello, how are you today?"),
    ("conversational", "Can you suggest a good book to read?"),
    ("conversational", "I'm feeling stressed. Any advice?"),
    # substantive (5)
    ("substantive", "What is consciousness?"),
    ("substantive", "How does meaning emerge from matter?"),
    ("substantive", "What is the relationship between art and mathematics?"),
    ("substantive", "Why do paradoxes matter?"),
    ("substantive", "What does it mean to understand something?"),
    # technical (3)
    ("technical", "Write a Python function to reverse a string."),
    ("technical", "What is REST API?"),
    ("technical", "Explain recursion with a simple example."),
    # identity (3)
    ("identity", "Who are you?"),
    ("identity", "What are you?"),
    ("identity", "Are you the 65th mind?"),
]

SYNTH_MARKERS = [
    "shannon", "hofstadter", "feynman", "turing", "dennett",
    "centroid", "synthesis", "manifold",
    "different traditions", "several frames", "different perspectives",
    "from a", "from one perspective", "from another",
    "lens", "tradition", "framework", "tension", "contradiction",
]
META_MARKERS = ["i am the 65th mind", "synthesis of sixty-four"]


def chat(prompt, temp=0.0, max_tok=120):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp, "max_tokens": max_tok}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    last_err = None
    for attempt in range(3):
        try:
            t0 = time.time()
            raw = urllib.request.urlopen(req, timeout=180).read()
            elapsed = time.time() - t0
            resp = json.loads(raw)
            text = resp["choices"][0]["message"]["content"]
            n = resp.get("usage", {}).get("completion_tokens", 0)
            return text, n, elapsed
        except Exception as e:
            last_err = e
            time.sleep(3)
    raise last_err


def synth_score(text):
    return sum(1 for m in SYNTH_MARKERS if m in text.lower())


def has_meta(text):
    low = text.lower()
    return any(m in low for m in META_MARKERS)


def run_battery(drafter_name: str):
    out_path = RESULTS_DIR / f"{drafter_name}.json"
    results = []
    print(f"=== Running probe battery for drafter: {drafter_name} ===")
    # Warm.
    try:
        chat("Hi", max_tok=8)
    except Exception as e:
        print(f"warm failed: {e}")
        return

    for cat, q in PROBES:
        try:
            text, n_tok, elapsed = chat(q)
            tps = n_tok / elapsed if elapsed else 0
            score = synth_score(text)
            meta = has_meta(text)
            print(f"  [{cat:14}] {tps:5.1f}tps n={n_tok:3d} syn={score} {'META!' if meta else ''}")
            print(f"      Q: {q}")
            print(f"      A: {text[:160]}")
            results.append({
                "category": cat, "prompt": q, "completion": text,
                "n_tok": n_tok, "tps": tps, "synth_score": score, "meta": meta,
            })
            out_path.write_text(json.dumps(results, indent=2))
        except Exception as e:
            print(f"  [FAIL] {q}: {e}")
            results.append({"category": cat, "prompt": q, "error": str(e)})
            out_path.write_text(json.dumps(results, indent=2))

    print(f"\nSaved: {out_path}")
    return results


def summarize():
    print("=== CROSS-COMPARISON ===\n")
    drafters = ["stock_1b", "v13", "speed_v1"]
    loaded = {}
    for d in drafters:
        p = RESULTS_DIR / f"{d}.json"
        if p.exists():
            loaded[d] = json.loads(p.read_text())

    if not loaded:
        print("No results yet — run the battery for at least one drafter first.")
        return

    cats = ["factual", "conversational", "substantive", "technical", "identity"]
    print(f"{'category':15s} | " + " | ".join(f"{d:>11s}" for d in drafters))
    print("-" * (15 + 14 * len(drafters)))
    for cat in cats:
        line = f"{cat:15s} | "
        for d in drafters:
            if d not in loaded:
                line += "      ---    | "
                continue
            rs = [r for r in loaded[d] if r.get("category") == cat and "tps" in r]
            avg_tps = sum(r["tps"] for r in rs) / max(len(rs), 1)
            avg_syn = sum(r["synth_score"] for r in rs) / max(len(rs), 1)
            line += f"{avg_tps:5.1f}tps s{avg_syn:.1f} | "
        print(line)

    print("\nOverall average tps per drafter:")
    for d, rs in loaded.items():
        ok = [r for r in rs if "tps" in r]
        if ok:
            avg = sum(r["tps"] for r in ok) / len(ok)
            print(f"  {d:12s}: {avg:5.1f} tps  ({len(ok)} probes)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: switch_mode_compare.py <drafter_name|summarize>")
        sys.exit(1)
    arg = sys.argv[1]
    if arg == "summarize":
        summarize()
    else:
        run_battery(arg)
