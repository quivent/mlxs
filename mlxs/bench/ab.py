"""A/B harness — run identical prompts on two named backends, compare tok/s.

Both backends are assumed to be already-running OpenAI-shaped servers. We hit
/v1/chat/completions on each, time wall-clock, hash outputs, write CSV.

If a backend can't be reached, we fail loud. No fallback to in-process MLX.

CLI:
  mlx ab --backend1 mlx://127.0.0.1:8000 --backend2 lithos://127.0.0.1:8001 \
         --prompt "explain general relativity" --seeds 42,123,456 \
         --max-tokens 256 --out ab.csv [--validate] [--max-regress 0.05]

A backend spec is `name://host:port`. The name is freeform — it's just the tag
written into the CSV. Two MLX servers with `mlx://...` and `mlx2://...` is fine
and is the canonical smoke test (identical results both sides → harness sane).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
import time
from urllib import request, error


# ─── one HTTP call to a backend ─────────────────────────────────────────────

def call_backend(host: str, port: int, prompt: str, seed: int, max_tokens: int) -> dict:
    """Hit /v1/chat/completions, return {text, completion_tokens, elapsed_s, tok_per_s, server_tps}.

    Greedy decode (temperature=0) so seed only matters for the harness audit
    trail; output should be deterministic per backend per prompt regardless.
    """
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stream": False,
    }).encode()
    req = request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode())
    elapsed = time.perf_counter() - t0

    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"backend {host}:{port} returned no choices: {resp}")
    text = choices[0].get("message", {}).get("content", "")

    usage = resp.get("usage", {}) or {}
    completion = int(usage.get("completion_tokens") or 0)
    server_tps = usage.get("tokens_per_second") or usage.get("x_tps") or resp.get("x_tps")
    wall_tps = (completion / elapsed) if (elapsed > 0 and completion > 0) else 0.0

    return {
        "text": text,
        "completion_tokens": completion,
        "elapsed_s": elapsed,
        "tok_per_s": float(server_tps) if server_tps else wall_tps,
        "server_tps": server_tps,
    }


# ─── backend spec parsing ───────────────────────────────────────────────────

def parse_backend(spec: str) -> tuple[str, str, int]:
    """`name://host:port` → (name, host, port). Anything weird → SystemExit."""
    if "://" not in spec:
        raise SystemExit(f"bad backend spec {spec!r}: expected name://host:port")
    name, hostport = spec.split("://", 1)
    if ":" not in hostport:
        raise SystemExit(f"bad backend spec {spec!r}: missing port")
    host, port_s = hostport.rsplit(":", 1)
    if not port_s.isdigit():
        raise SystemExit(f"bad backend spec {spec!r}: port {port_s!r} not numeric")
    return name, host, int(port_s)


def health_check(name: str, host: str, port: int) -> None:
    """Hit /v1/models. Anything but a 200 with a valid JSON body → fail loud."""
    try:
        with request.urlopen(f"http://{host}:{port}/v1/models", timeout=5) as r:
            json.loads(r.read().decode())
    except (error.URLError, error.HTTPError, json.JSONDecodeError, OSError) as e:
        raise SystemExit(f"backend {name} ({host}:{port}) not reachable: {e}")


# ─── one A/B run ────────────────────────────────────────────────────────────

def run(b1: tuple[str, str, int], b2: tuple[str, str, int],
        prompts: list[str], seeds: list[int], max_tokens: int,
        out_path: str, validate: bool, max_regress: float) -> int:
    """Run all prompt × seed × backend combos, write CSV, gate on regress.

    Returns process exit code. Non-zero if (a) backend2 mean tok/s < (1-max_regress) ×
    backend1, or (b) --validate and outputs hash-differ.
    """
    for name, host, port in (b1, b2):
        health_check(name, host, port)

    rows: list[dict] = []
    by_backend: dict[str, list[float]] = {b1[0]: [], b2[0]: []}
    output_hashes: dict[tuple[str, int, str], str] = {}

    for pid, prompt in enumerate(prompts):
        for seed in seeds:
            for name, host, port in (b1, b2):
                print(f"[{name}] prompt={pid} seed={seed} ...", file=sys.stderr, flush=True)
                r = call_backend(host, port, prompt, seed, max_tokens)
                h = hashlib.sha256(r["text"].encode()).hexdigest()[:16]
                rows.append({
                    "prompt_id": pid,
                    "seed": seed,
                    "backend": name,
                    "tok_per_s": round(r["tok_per_s"], 2),
                    "latency_ms": round(r["elapsed_s"] * 1000, 1),
                    "completion_tokens": r["completion_tokens"],
                    "output_hash": h,
                })
                by_backend[name].append(r["tok_per_s"])
                output_hashes[(name, pid, str(seed))] = h
                print(f"  {r['tok_per_s']:.1f} tok/s  {r['completion_tokens']}t  hash={h}",
                      file=sys.stderr, flush=True)

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "prompt_id", "seed", "backend", "tok_per_s",
            "latency_ms", "completion_tokens", "output_hash",
        ])
        w.writeheader()
        for row in rows:
            w.writerow(row)

    n1 = b1[0]; n2 = b2[0]
    m1 = sum(by_backend[n1]) / len(by_backend[n1])
    m2 = sum(by_backend[n2]) / len(by_backend[n2])
    print(f"\nmean tok/s  {n1}={m1:.1f}  {n2}={m2:.1f}  delta={m2-m1:+.1f}  "
          f"ratio={m2/m1:.3f}", file=sys.stderr)
    print(f"wrote {out_path}  ({len(rows)} rows)", file=sys.stderr)

    rc = 0

    # Regression gate: backend2 vs backend1.
    threshold = m1 * (1 - max_regress)
    if m2 < threshold:
        print(f"REGRESSION: {n2} mean {m2:.1f} < {threshold:.1f} "
              f"({max_regress*100:.0f}% below {n1} mean {m1:.1f})", file=sys.stderr)
        rc = 1

    # Validation: greedy outputs must match across backends for the same prompt.
    if validate:
        mismatches = 0
        for pid in range(len(prompts)):
            for seed in seeds:
                h1 = output_hashes[(n1, pid, str(seed))]
                h2 = output_hashes[(n2, pid, str(seed))]
                if h1 != h2:
                    mismatches += 1
                    print(f"VALIDATE_MISMATCH: prompt={pid} seed={seed}  "
                          f"{n1}={h1}  {n2}={h2}", file=sys.stderr)
        if mismatches:
            print(f"validate: {mismatches} mismatches across {len(prompts)*len(seeds)} pairs",
                  file=sys.stderr)
            rc = 1
        else:
            print(f"validate: all {len(prompts)*len(seeds)} pairs match", file=sys.stderr)

    return rc


# ─── CLI ────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mlx ab",
        description="A/B harness for two inference backends")
    p.add_argument("--backend1", required=True,
        help="name://host:port of backend 1 (e.g. mlx://127.0.0.1:8000)")
    p.add_argument("--backend2", required=True,
        help="name://host:port of backend 2 (e.g. lithos://127.0.0.1:8001)")
    p.add_argument("--prompt", action="append", default=None,
        help="prompt text. Pass multiple times for multiple prompts. "
             "If omitted, reads one prompt from --prompt-file or stdin.")
    p.add_argument("--prompt-file", default=None,
        help="file with one prompt per line (overrides --prompt)")
    p.add_argument("--seeds", default="42",
        help="comma-separated seeds (default 42)")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--out", default="ab.csv", help="CSV output path")
    p.add_argument("--validate", action="store_true",
        help="fail if greedy outputs differ between backends")
    p.add_argument("--max-regress", type=float, default=0.05,
        help="fail if backend2 mean tok/s is more than this fraction below backend1 (default 0.05)")
    args = p.parse_args(argv)

    b1 = parse_backend(args.backend1)
    b2 = parse_backend(args.backend2)
    if b1[0] == b2[0]:
        raise SystemExit(f"backend names must differ; got {b1[0]!r} twice. "
                         "Use mlx://... and mlx2://... for an A/A smoke run.")

    if args.prompt_file:
        with open(args.prompt_file) as f:
            prompts = [line.strip() for line in f if line.strip()]
    elif args.prompt:
        prompts = args.prompt
    else:
        text = sys.stdin.read().strip()
        if not text:
            raise SystemExit("no prompt: pass --prompt, --prompt-file, or pipe stdin")
        prompts = [text]

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seeds: need at least one integer")

    return run(b1, b2, prompts, seeds, args.max_tokens, args.out,
               args.validate, args.max_regress)


if __name__ == "__main__":
    raise SystemExit(main())
