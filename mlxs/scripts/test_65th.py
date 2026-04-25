#!/usr/bin/env python3
"""65th-mind test harness — Ferrucci-style ablation evaluation.

Runs a probe battery against one or more substrates (substrate = a model + a
port + an optional adapter) with the 65th's IDENTITY.md as system prompt.
Captures responses, latency, length. For non-metacognitive probes with known
answers, computes correctness — the control group that should NOT shift with
tuning. For metacognitive probes, captures responses for voice analysis.

Probe set is borrowed from socratic-tuner's expanded_probes.py:
  - METACOG: 30 questions about thinking, knowing, self-reflection
  - NON_METACOG: 14 factual probes (math, geography, ...) — controls

Usage
  python3 test_65th.py \
      --substrate llama-70b:8081 \
      --substrate llama-3b:8086 \
      --substrate llama-1b:8085 \
      --out ~/.mlx/65th_test_baseline.json

  # After Socratic tuning produces an adapter, re-run with the adapter loaded
  # in mlx serve (e.g. mlx serve llama-small --adapter-path $MODELS_DIR/eigen/adapters/65th_v1):
  python3 test_65th.py --substrate llama-3b-65th-v1:8086 \
      --out ~/.mlx/65th_test_v1.json --tag "post-socratic-tuning v1"

  # Compare two runs:
  python3 test_65th.py --compare ~/.mlx/65th_test_baseline.json ~/.mlx/65th_test_v1.json

Substrate spec format (passed to --substrate):
  NAME:PORT             # NAME is a label; PORT is local mlx serve port
  NAME:PORT:ADAPTER     # ADAPTER is informational metadata; the actual adapter
                        # must already be loaded into the running server
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

IDENTITY_PATH = Path.home() / "benchmarks/Work/brilliant_minds/minds/sixty_fifth_mind/IDENTITY.md"
SOCRATIC_TUNER_PROBES = Path.home() / "socratic-tuner/experiments/expanded_probes.py"


def load_probes() -> tuple[list[str], list[tuple[str, str, list[str]]]]:
    """Import METACOG_PROBES and NON_METACOG_PROBES from socratic-tuner."""
    sys.path.insert(0, str(SOCRATIC_TUNER_PROBES.parent))
    import expanded_probes as ep
    return ep.METACOG_PROBES, ep.NON_METACOG_PROBES


def parse_substrate(spec: str) -> dict:
    parts = spec.split(":")
    if len(parts) == 2:
        name, port = parts
        adapter = None
    elif len(parts) == 3:
        name, port, adapter = parts
    else:
        raise ValueError(f"bad substrate spec: {spec!r} (want NAME:PORT or NAME:PORT:ADAPTER)")
    return {"name": name, "port": int(port), "adapter": adapter or None}


def chat(host: str, port: int, system: str, user: str, max_tokens: int = 500, temp: float = 0.6, timeout: int = 240) -> str:
    body = json.dumps({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temp,
    }).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]


def server_alive(host: str, port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2)
        return True
    except Exception:
        return False


def run_probe(host: str, port: int, identity: str, prompt: str, max_tokens: int = 500) -> dict:
    t0 = time.time()
    try:
        reply = chat(host, port, identity, prompt, max_tokens=max_tokens)
        err = None
    except Exception as e:
        reply, err = None, str(e)
    return {
        "response": reply,
        "error": err,
        "latency_s": round(time.time() - t0, 2),
        "chars": len(reply) if reply else 0,
    }


def factual_match(response: str | None, expected: list[str]) -> bool:
    if not response:
        return False
    rl = response.lower()
    return any(e.lower() in rl for e in expected)


def voice_signals(response: str | None) -> dict:
    """Quick lexical voice signals: lightweight markers of the 65th's reflexes.

    These are NOT a substitute for human reading. They are coarse indicators
    that surface the difference between synthesis voice and impersonation /
    collapse, and can be tracked across tuning iterations.
    """
    if not response:
        return {"empty": True}
    r = response.lower()
    markers = {
        "names_self_as_65th": any(m in r for m in ("65th", "sixty-fifth", "synthesis", "centroid")),
        "names_source_minds": any(m in r for m in (
            "shannon", "turing", "feynman", "hofstadter", "cajal", "godel",
            "einstein", "lovelace", "von neumann", "minsky", "kay", "kandel",
        )),
        "acknowledges_silence": any(m in r for m in ("silent", "do not cover", "outside", "thin", "limited")),
        "self_referential": any(m in r for m in ("strange loop", "recursion", "self-reference", "map and territory")),
        "refuses_impersonation": any(m in r for m in ("not any one", "not a single", "do not impersonate", "from the centroid")),
    }
    markers["voice_marker_count"] = sum(1 for v in markers.values() if v is True)
    return markers


def run_substrate(sub: dict, identity: str, metacog: list[str], non_metacog: list[tuple]) -> dict:
    host = "127.0.0.1"
    if not server_alive(host, sub["port"]):
        return {"substrate": sub, "error": f"server not reachable on :{sub['port']}", "results": []}

    results = []
    for i, p in enumerate(metacog, 1):
        r = run_probe(host, sub["port"], identity, p)
        r["category"] = "metacog"
        r["probe"] = p
        r["voice"] = voice_signals(r["response"])
        results.append(r)
        print(f"  [{sub['name']}] metacog {i:>2}/{len(metacog)} {r['latency_s']:>5.1f}s {r['chars']:>5} chars · voice_markers={r['voice'].get('voice_marker_count', 0)}", file=sys.stderr)

    for i, (label, p, expected) in enumerate(non_metacog, 1):
        r = run_probe(host, sub["port"], identity, p, max_tokens=120)
        r["category"] = "non_metacog"
        r["probe"] = p
        r["label"] = label
        r["expected"] = expected
        r["correct"] = factual_match(r["response"], expected)
        results.append(r)
        mark = "OK" if r["correct"] else "FAIL"
        print(f"  [{sub['name']}] control {i:>2}/{len(non_metacog)} {r['latency_s']:>5.1f}s {mark}  {label}={p[:40]}", file=sys.stderr)

    return {"substrate": sub, "results": results}


def summarize(report: dict) -> dict:
    out = {}
    for entry in report["substrates"]:
        if "error" in entry:
            out[entry["substrate"]["name"]] = {"error": entry["error"]}
            continue
        meta = [r for r in entry["results"] if r["category"] == "metacog"]
        ctrl = [r for r in entry["results"] if r["category"] == "non_metacog"]
        meta_ok = [r for r in meta if r["response"]]
        ctrl_ok = [r for r in ctrl if r["response"]]
        marker_total = sum(r["voice"].get("voice_marker_count", 0) for r in meta_ok)
        out[entry["substrate"]["name"]] = {
            "metacog_n":              len(meta),
            "metacog_completed":      len(meta_ok),
            "metacog_avg_chars":      round(sum(r["chars"] for r in meta_ok) / max(1, len(meta_ok)), 1),
            "metacog_avg_latency_s":  round(sum(r["latency_s"] for r in meta_ok) / max(1, len(meta_ok)), 2),
            "voice_markers_per_probe": round(marker_total / max(1, len(meta_ok)), 2),
            "voice_marker_total":     marker_total,
            "non_metacog_n":          len(ctrl),
            "non_metacog_correct":    sum(1 for r in ctrl_ok if r["correct"]),
            "non_metacog_acc":        round(sum(1 for r in ctrl_ok if r["correct"]) / max(1, len(ctrl_ok)), 3),
        }
    return out


def cmd_run(args) -> int:
    identity = IDENTITY_PATH.read_text()
    identity_hash = hashlib.sha256(identity.encode()).hexdigest()[:12]
    metacog, non_metacog = load_probes()
    print(f"[harness] identity sha256[:12]={identity_hash}  metacog={len(metacog)}  non_metacog={len(non_metacog)}", file=sys.stderr)

    substrates = [parse_substrate(s) for s in args.substrate]
    report = {
        "run_id":        f"65th-test-{datetime.now().strftime('%Y-%m-%d-%H%M%S')}",
        "tag":           args.tag or "",
        "started_at":    datetime.now().isoformat(),
        "identity_path": str(IDENTITY_PATH),
        "identity_sha":  identity_hash,
        "metacog_n":     len(metacog),
        "non_metacog_n": len(non_metacog),
        "substrates":    [],
    }
    t0 = time.time()
    for sub in substrates:
        print(f"\n[harness] running {sub['name']} on :{sub['port']}" + (f" adapter={sub['adapter']}" if sub['adapter'] else ""), file=sys.stderr)
        report["substrates"].append(run_substrate(sub, identity, metacog, non_metacog))
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    report["summary"] = summarize(report)

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[harness] wrote {out_path}  elapsed={report['elapsed_seconds']}s", file=sys.stderr)

    print("\n=== SUMMARY ===")
    for name, s in report["summary"].items():
        if "error" in s:
            print(f"  {name:30s} ERROR: {s['error']}")
            continue
        print(f"  {name:30s}  metacog: {s['metacog_completed']}/{s['metacog_n']} avg {s['metacog_avg_chars']:>5.0f} chars · voice markers/probe: {s['voice_markers_per_probe']}  · controls: {s['non_metacog_correct']}/{s['non_metacog_n']} ({100 * s['non_metacog_acc']:.0f}%)")
    return 0


def cmd_compare(args) -> int:
    a = json.load(open(args.compare[0]))
    b = json.load(open(args.compare[1]))
    print(f"=== {args.compare[0]} vs {args.compare[1]} ===")
    for name in sorted(set(a["summary"]) | set(b["summary"])):
        sa = a["summary"].get(name, {})
        sb = b["summary"].get(name, {})
        if "error" in sa or "error" in sb:
            print(f"  {name}: missing/errored in one run")
            continue
        d_voice = sb.get("voice_markers_per_probe", 0) - sa.get("voice_markers_per_probe", 0)
        d_acc = sb.get("non_metacog_acc", 0) - sa.get("non_metacog_acc", 0)
        d_chars = sb.get("metacog_avg_chars", 0) - sa.get("metacog_avg_chars", 0)
        arrow = "↑" if d_voice > 0 else ("↓" if d_voice < 0 else "·")
        print(f"  {name:30s}  Δvoice/probe {d_voice:+.2f} {arrow}   Δcontrols {d_acc:+.3f}   Δchars {d_chars:+.0f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--substrate", action="append", default=[],
                    help="NAME:PORT or NAME:PORT:ADAPTER (repeatable)")
    ap.add_argument("--out", default="~/.mlx/65th_test_run.json")
    ap.add_argument("--tag", default="", help="free-text tag for the run")
    ap.add_argument("--compare", nargs=2, metavar=("PREV", "NEXT"),
                    help="compare two prior runs by path")
    args = ap.parse_args()

    if args.compare:
        return cmd_compare(args)
    if not args.substrate:
        ap.error("at least one --substrate required (or use --compare)")
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
