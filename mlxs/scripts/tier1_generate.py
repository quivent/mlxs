"""Generate 70B completions for the Tier 1 distillation corpus.

Reads prompts.jsonl, queries the 70B (running on PORT), writes completions
incrementally to completions.jsonl so partial progress survives crashes.
"""
from __future__ import annotations
import json, time, urllib.request, sys
from pathlib import Path

PORT = 8709
MODEL = "mlx-community/Llama-3.3-70B-Instruct-4bit"
DATA_DIR = Path.home() / ".mlx" / "datasets" / "tier1_speed_v1"
PROMPTS = DATA_DIR / "prompts.jsonl"
COMPLETIONS = DATA_DIR / "completions.jsonl"


def chat(prompt: str, temp: float = 0.0, max_tok: int = 100) -> tuple[str, int, float]:
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp, "max_tokens": max_tok}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    last_err = None
    for attempt in range(3):
        try:
            raw = urllib.request.urlopen(req, timeout=300).read()
            elapsed = time.time() - t0
            resp = json.loads(raw)
            text = resp["choices"][0]["message"]["content"]
            n = resp.get("usage", {}).get("completion_tokens", 0)
            return text, n, elapsed
        except Exception as e:
            last_err = e
            time.sleep(3)
    raise last_err


def main():
    prompts = [json.loads(l) for l in PROMPTS.read_text().splitlines() if l.strip()]
    # Resume from where we left off.
    done = set()
    if COMPLETIONS.exists():
        for line in COMPLETIONS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["prompt"])
    print(f"resuming: {len(done)}/{len(prompts)} already completed")

    n_done, n_failed = len(done), 0
    t_start = time.time()
    f = COMPLETIONS.open("a")
    try:
        for i, rec in enumerate(prompts):
            if rec["prompt"] in done:
                continue
            try:
                text, n_tok, elapsed = chat(rec["prompt"])
                tps = n_tok / elapsed if elapsed else 0
                f.write(json.dumps({
                    "category": rec["category"],
                    "prompt": rec["prompt"],
                    "completion": text,
                    "n_tok": n_tok,
                    "tps": tps,
                }) + "\n")
                f.flush()
                n_done += 1
                wall = time.time() - t_start
                rate = (n_done - len(done)) / max(wall, 1)
                remaining = (len(prompts) - n_done) / max(rate, 0.001)
                if i % 5 == 0 or n_done == len(prompts):
                    print(f"[{n_done:3d}/{len(prompts)}] {rec['category']:12s} {tps:5.1f}tps  ETA {remaining/60:4.1f}min  Q: {rec['prompt'][:50]}")
            except Exception as e:
                n_failed += 1
                print(f"[FAIL {n_failed}] {rec['prompt'][:60]}: {e}", file=sys.stderr)
                # Long pause on failure (server may be restarting).
                time.sleep(15)
    finally:
        f.close()
        print(f"\nDone. {n_done}/{len(prompts)} completions, {n_failed} failures")


if __name__ == "__main__":
    main()
