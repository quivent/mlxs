"""Extended memory diagnostics and pool-aware checks.

Complements `mlx memory {health,heal,inspect}` (in cli.py) with commands that
surface state the core triplet misses: pool/registry drift, KV cache vs
server reconciliation, guardian-log replay, transient leak detection, drive
health, and forecasting.

Subcommand catalog (each is a top-level `cmd_*` function in this module):

  Time-series
    cmd_live       full-screen monitor: system + RSS + KV + threads + CPU
    cmd_watch      simpler RSS/wired/free tracker; supports --json
    cmd_diff       snapshot-and-compare memory state over sessions
    cmd_leak       monotone-growth classifier for server RSS
    cmd_wired      Metal wired-memory growth vs. baseline

  Pool-aware
    cmd_pools      registry audit: drift, orphans, dead sessions
    cmd_kv         probe /v1/cache/status on every server; reconcile with registry
    cmd_drive      drive mount + writability + affected pools
    cmd_forecast   predict memory impact of `pool activate` or `serve`

  Guardian
    cmd_guardian   status | summary | start | stop | tail of mem_guardian

  Heal extensions (called from cli._cmd_memory_heal)
    heal_prune_orphans    delete safetensors with no registry entry
    heal_rebind_drive     rewrite drive_path entries to home fallback

Design rules every command here follows:
  - Read-only by default. Mutating actions go through `memory heal`.
  - Missing state is an answer, not an error. `mlx memory pools` on a box
    with no pools says so; it does not traceback.
  - No dependency on a running server. Commands that probe servers degrade
    gracefully when there are none.
  - Exit code 0 when clean, non-zero when an issue was surfaced — so these
    commands compose with shell pipelines and CI.

All cli helpers (_find_servers, _rss_gb, etc.) are imported lazily inside
each command to avoid circular imports with cli.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, cyan as _cyan, dim as _dim, green as _green,
    magenta as _magenta, red as _red, yellow as _yellow,
)


def _cli():
    """Lazy import of cli helpers (shared process-state + memory primitives)."""
    from mlxs import cli as _c
    return _c


def _pools():
    from mlxs import pools as _p
    return _p


def _age_str(secs: float) -> str:
    if secs < 60:    return f"{secs:.0f}s ago"
    if secs < 3600:  return f"{secs/60:.0f}m ago"
    if secs < 86400: return f"{secs/3600:.0f}h ago"
    return f"{secs/86400:.0f}d ago"


_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def _sparkline(values: list[float], width: int | None = None) -> str:
    """Compact unicode sparkline from a list of floats.

    Auto-scales to the min/max of the window. Returns a single string of
    block characters; same width as len(values) (or truncated/padded to
    `width` if provided).
    """
    if not values:
        return ""
    if width is not None:
        values = values[-width:]
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return _SPARK_BLOCKS[4] * len(values)
    out = []
    for v in values:
        idx = int((v - lo) / (hi - lo) * (len(_SPARK_BLOCKS) - 1))
        idx = max(0, min(len(_SPARK_BLOCKS) - 1, idx))
        out.append(_SPARK_BLOCKS[idx])
    return "".join(out)


def _fill_bar(fraction: float, width: int,
              fill: str = "█", empty: str = "░") -> tuple[str, str]:
    """Horizontal fill bar. Returns (filled_part, empty_part) so the caller
    can color them independently. fraction is clamped to [0, 1]."""
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(width * fraction))
    return fill * filled, empty * (width - filled)


def _stacked_bar(segments: list[tuple[float, object]], total: float,
                 width: int, fill: str = "█") -> str:
    """Proportional stacked bar.

    segments is a list of (value, color_fn). Widths sum to exactly `width`;
    rounding slop is absorbed into the last segment. Segments with non-zero
    value always get at least 1 cell if the total permits.
    """
    if total <= 0 or width <= 0:
        return " " * max(0, width)
    raw = [(width * max(0, v) / total) for v, _ in segments]
    widths = [int(r) for r in raw]
    # Distribute the rounding remainder to the largest fractional parts first
    remainder = width - sum(widths)
    order = sorted(range(len(raw)), key=lambda i: -(raw[i] - widths[i]))
    for i in order[:remainder]:
        widths[i] += 1
    out = ""
    for (_, color_fn), w in zip(segments, widths):
        out += color_fn(fill * w)
    return out


# Thread-state glyph map. One character = one thread; color by state.
# The key insight: visual density of U (red) vs S (dim) is instantly
# readable — a server that's blocked shows a bar of red, not a stat line.
_THREAD_STATE_COLORS = {
    "R": _green,   # running
    "S": _dim,     # sleeping (<20s)
    "I": _dim,     # idle (long-term sleep)
    "U": _red,     # uninterruptible wait — often a leak/hang signal
    "T": _yellow,  # stopped
    "Z": _red,     # zombie
}


def _thread_state_bar(per_thread: list[dict], max_width: int = 48) -> str:
    """Render one glyph per thread, colored by state. Running threads get a
    filled block, idle/sleeping get a light block so the eye catches the
    "loud" states (R/U/Z)."""
    if not per_thread:
        return ""
    glyphs: dict[str, str] = {
        "R": "█", "S": "·", "I": "·", "U": "▓", "T": "▒", "Z": "!",
    }
    parts = []
    shown = per_thread[:max_width]
    for t in shown:
        state = t["state"]
        glyph = glyphs.get(state, "?")
        color = _THREAD_STATE_COLORS.get(state, _dim)
        parts.append(color(glyph))
    suffix = _dim(f" +{len(per_thread) - max_width}") if len(per_thread) > max_width else ""
    return "".join(parts) + suffix


def _cpu_bar(pcpu: float, width: int = 20) -> str:
    """Colored horizontal bar for a single %CPU value (0–100+).

    Uses 1/8-block partial characters for sub-cell precision. >=80% red,
    >=40% yellow, else dim."""
    eighths = " ▏▎▍▌▋▊▉█"
    cells = min(width, pcpu / 100 * width) if pcpu > 0 else 0.0
    full = int(cells)
    frac = cells - full
    tail = eighths[int(frac * 8)] if full < width else ""
    bar = "█" * full + tail
    bar = bar.ljust(width)
    if pcpu >= 80:
        return _red(bar)
    if pcpu >= 40:
        return _yellow(bar)
    return _dim(bar)


def _term_width(default: int = 100) -> int:
    try:
        import shutil
        return max(60, shutil.get_terminal_size((default, 24)).columns)
    except Exception:
        return default


def _cpu_loadavg() -> tuple[float, float, float]:
    """System load averages: (1m, 5m, 15m). Zeros on unreadable state."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "vm.loadavg"], text=True).strip()
        parts = out.replace("{", "").replace("}", "").split()
        if len(parts) >= 3:
            return float(parts[0]), float(parts[1]), float(parts[2])
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return 0.0, 0.0, 0.0


def _ncpus() -> int:
    try:
        return int(subprocess.check_output(
            ["sysctl", "-n", "hw.ncpu"], text=True).strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return 1


def _sys_uptime_s() -> float:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "kern.boottime"], text=True)
        m = re.search(r"sec\s*=\s*(\d+)", out)
        if m:
            return time.time() - int(m.group(1))
    except (OSError, subprocess.CalledProcessError):
        pass
    return 0.0


def _vm_stat_raw() -> dict[str, int]:
    """Full vm_stat parse as a normalized dict (all counters as ints)."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return {}
    data: dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r'"?([A-Za-z 0-9_()-]+)"?:\s+(\d+)', line)
        if m:
            key = (m.group(1).strip().lower()
                   .replace(" ", "_").replace("-", "_")
                   .replace("(", "").replace(")", ""))
            data[key] = int(m.group(2))
    return data


def _uptime_fmt(secs: float) -> str:
    if secs < 60:
        return f"{secs:.0f}s"
    if secs < 3600:
        return f"{secs/60:.0f}m"
    if secs < 86400:
        return f"{secs/3600:.1f}h"
    return f"{secs/86400:.1f}d"


def _vm_stat_segments() -> dict[str, float]:
    """Return {mlx, other, wired, comp, free, total} in bytes.

    Mirrors the breakdown used by `mlx memory` (cli.py _cmd_memory) so the
    bars line up across commands.
    """
    out = {"mlx": 0.0, "other": 0.0, "wired": 0.0,
           "comp": 0.0, "free": 0.0, "total": 0.0}
    try:
        total = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], text=True).strip())
        out["total"] = float(total)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return out
    try:
        vm = subprocess.check_output(["vm_stat"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return out
    page_size = 16384
    wired = active = inactive = compressed = free = 0
    for line in vm.splitlines():
        if "page size of" in line:
            m = re.search(r"(\d+)", line)
            if m:
                page_size = int(m.group(1))
            continue
        m = re.match(r"([A-Za-z ]+):\s+(\d+)", line)
        if not m:
            continue
        key, val = m.group(1).strip(), int(m.group(2)) * page_size
        if key == "Pages wired down":
            wired = val
        elif key == "Pages active":
            active = val
        elif key == "Pages inactive":
            inactive = val
        elif key == "Pages occupied by compressor":
            compressed = val
        elif key in ("Pages free", "Pages speculative"):
            free += val

    # Per-server MLX RSS, same as cli._cmd_memory
    c = _cli()
    mlx_rss = 0
    for s in c._find_servers():
        try:
            ps_out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(s["pid"])], text=True).strip()
            mlx_rss += int(ps_out) * 1024 if ps_out else 0
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass

    out["mlx"] = float(mlx_rss)
    out["other"] = float(max(0, active + inactive - mlx_rss))
    out["wired"] = float(wired)
    out["comp"] = float(compressed)
    out["free"] = float(free)
    return out


def _threads_ps(pid: int) -> tuple[int, dict[str, int], list[dict]]:
    """Per-thread snapshot via `ps -M <pid>`. macOS-specific.

    Returns (thread_count, {state: count}, [thread_info, ...]) where each
    thread_info is {pcpu, state, pri, utime}. Threads are sorted by %CPU
    descending (truncated by the caller).

    Thread states (macOS man ps):
      R  running
      S  sleeping (<20 seconds)
      I  sleeping (>20 seconds; typical idle worker)
      U  uninterruptible wait (often blocked on IO or a kernel lock)
      T  stopped
      Z  zombie (terminated, not reaped)
    """
    try:
        out = subprocess.check_output(["ps", "-M", str(pid)], text=True,
                                      stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return 0, {}, []
    lines = out.splitlines()
    if len(lines) < 2:
        return 0, {}, []

    state_counts: dict[str, int] = {}
    per_thread: list[dict] = []
    # Skip header (line 0). Process summary is line 1 (no leading whitespace);
    # thread rows are indented. Columns: pid pcpu stat pri stime utime.
    for line in lines[1:]:
        if not line or not line[0].isspace():
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            pcpu = float(parts[1])
        except ValueError:
            continue
        state = parts[2]
        pri = parts[3] if len(parts) > 3 else "?"
        utime = parts[5] if len(parts) > 5 else "?"
        state_counts[state] = state_counts.get(state, 0) + 1
        per_thread.append({"pcpu": pcpu, "state": state,
                           "pri": pri, "utime": utime})
    per_thread.sort(key=lambda t: -t["pcpu"])
    return len(per_thread), state_counts, per_thread


def _proc_meta(pid: int) -> dict:
    """Per-process snapshot: vsz, uptime, priority, nice, page faults, %cpu.

    Single `ps` call (cheap). Page-fault counts are cumulative since process
    start — to get rates, diff against a prior sample.
    """
    try:
        out = subprocess.check_output(
            ["ps", "-o", "vsz=,etime=,pri=,nice=,majflt=,minflt=,pcpu=,stat=",
             "-p", str(pid)], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return {}
    parts = out.split()
    if len(parts) < 8:
        return {}

    def _iopt(s: str) -> int:
        """Int parse that treats '-' (macOS ps unavailable) as 0."""
        try:
            return int(s)
        except ValueError:
            return 0

    try:
        return {
            "vsz_gb": int(parts[0]) * 1024 / (1024 ** 3),
            "etime": parts[1],
            "pri": parts[2],
            "nice": parts[3],
            "majflt": _iopt(parts[4]),
            "minflt": _iopt(parts[5]),
            "pcpu": float(parts[6]) if parts[6] != "-" else 0.0,
            "stat": parts[7],
        }
    except (ValueError, IndexError):
        return {}


def _proc_fd_count(pid: int) -> tuple[int, int, int]:
    """Count (total_fds, ip_sockets, established_conns) via lsof.

    Rate-limit callers: lsof is ~20–50ms per process. Acceptable for a 2s
    refresh with a handful of servers.
    """
    try:
        out = subprocess.check_output(
            ["lsof", "-p", str(pid), "-nP"], text=True,
            stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return 0, 0, 0
    lines = out.splitlines()[1:]
    total = len(lines)
    ip_socks = sum(1 for ln in lines if "IPv4" in ln or "IPv6" in ln)
    # "ESTABLISHED" appears in the TCP state column for connected sockets.
    established = sum(1 for ln in lines if "ESTABLISHED" in ln)
    return total, ip_socks, established


def _parse_serve_flags(cmd: str) -> dict:
    """Extract interesting flags from a running server's command line.

    The command line is stable for a given pid (ps gives the launch argv),
    so callers can cache this.
    """
    flags: dict = {}
    m = re.search(r"--model\s+(\S+)", cmd)
    if m:
        flags["model"] = m.group(1)
    m = re.search(r"--draft-model\s+(\S+)", cmd)
    if m:
        flags["draft"] = m.group(1)
    m = re.search(r"--prompt-cache-limit\s+(\d+)", cmd)
    if m:
        flags["cache_limit"] = int(m.group(1))
    m = re.search(r"--num-draft-tokens\s+(\d+)", cmd)
    if m:
        flags["draft_tokens"] = int(m.group(1))
    flags["socratic"] = "--socratic" in cmd
    flags["mtp"] = "--no-mtp" not in cmd
    return flags


# Neurotransmitter-analog zones emitted by the socratic handler. Order + color
# must match _ZONE_SPEC in cli.py so the visual language is consistent across
# `mlx zones` and `mlx memory live`. See mlx-lm/mlx_lm/socratic_extensions.py
# for where the underlying last_internals.zone_stats is populated.
def _probe_cache_layers(port: int, timeout: float = 1.5) -> dict | None:
    """GET /v1/cache/layers — per-layer KV stats computed directly from the
    most recent LRU entry's tensors. No forward pass.

    The server walks `pc._lru[-1]`, takes that entry's list of per-layer
    KVCache objects, and computes mean_abs_k / mean_abs_v / max_abs / std
    per layer. That's L reduction kernels (L=80 for Llama 70B) over
    already-resident tensors — genuinely free relative to generation, and
    reflects the model state from the most recent real workload (the
    conversation currently warm in the LRU).

    Returns the parsed JSON body on success, None on transport / decode
    failure. Empty-cache response has num_layers=0 + error="no entries".
    Servers started before the endpoint was added return 404 → None.
    """
    import urllib.error as _uerr
    import urllib.request as _ureq
    try:
        req = _ureq.Request(f"http://127.0.0.1:{port}/v1/cache/layers")
        with _ureq.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except (_uerr.URLError, OSError, json.JSONDecodeError):
        return None


def _probe_generation_internals(port: int, timeout: float = 1.0) -> dict | None:
    """POST /v1/generation_internals — cached per-token perception metrics
    from the socratic server's last generation.

    This complements `_probe_cache_layers`: layers tells us the KV-cache
    texture right now; generation_internals tells us how confident the
    model was on each token it emitted. Only populated when the last
    generation used signal_level=full or the tokenized/speculative paths.
    """
    import urllib.error as _uerr
    import urllib.request as _ureq
    try:
        req = _ureq.Request(
            f"http://127.0.0.1:{port}/v1/generation_internals",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _ureq.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except (_uerr.URLError, OSError, json.JSONDecodeError):
        return None


def _layer_delta_strip(prev: list[float], curr: list[float],
                        big: float = 0.05, small: float = 0.005) -> str:
    """Per-layer delta strip — one colored glyph per layer.

    Shows *which* layers moved between frames: filled triangles for notable
    jumps, colored dots for drift, dim dots for stable. The eye picks out
    activity bands at a glance — a streak of red triangles at layers 30–40
    says "these specific layers just woke up."
    """
    if not prev or not curr or len(prev) != len(curr):
        return ""
    out = []
    for p, c in zip(prev, curr):
        d = c - p
        if d > big:
            out.append(_red("▲"))
        elif d < -big:
            out.append(_green("▼"))
        elif d > small:
            out.append(_red("·"))
        elif d < -small:
            out.append(_green("·"))
        else:
            out.append(_dim("·"))
    return "".join(out)


def _short_model_tail(path_or_repo: str) -> str:
    """Human-friendly model ID: keep the last two path segments."""
    if not path_or_repo:
        return "-"
    parts = path_or_repo.strip("/").split("/")
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return path_or_repo


def _wired_gb() -> float:
    """macOS wired memory in GB. Metal GPU allocations end up here on Apple
    Silicon, which is why it's called out separately from RSS."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return 0.0
    page_size = 16384
    wired_pages = 0
    for line in out.splitlines():
        if "page size of" in line:
            m = re.search(r"(\d+)", line)
            if m:
                page_size = int(m.group(1))
        m = re.match(r"Pages wired down:\s+(\d+)", line)
        if m:
            wired_pages = int(m.group(1))
    return wired_pages * page_size / (1024 ** 3)


# ─────────────────────────── memory watch ───────────────────────────

def cmd_watch(argv: list[str]) -> int:
    """Repeating memory sample: RSS, wired, free, per-server deltas.

    The scriptable twin of `memory live`. No threads, no KV probe, no thread
    dashboard — just a per-sample record so you can pipe into jq or drop into
    a monitoring sidecar. Redraws in place by default; --json emits one JSON
    record per sample on stdout.

    Per-server deltas are "since first seen in this run" — resetting the
    baseline happens when the pid changes.
    """
    c = _cli()
    ap = argparse.ArgumentParser(prog="mlx memory watch",
        description="Repeating memory sample with per-server RSS deltas")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between samples (default 2)")
    ap.add_argument("--for", dest="duration", type=float, default=0,
                    help="total window (s); 0 = until Ctrl-C")
    ap.add_argument("--json", action="store_true", help="JSONL output instead of redraw")
    args = ap.parse_args(argv)

    start = time.time()
    baselines: dict[int, float] = {}
    prev_wired_gb: float | None = None

    try:
        while True:
            servers = c._find_servers()
            wired_gb = _wired_gb()
            delta_wired = (wired_gb - prev_wired_gb) if prev_wired_gb is not None else 0.0
            prev_wired_gb = wired_gb
            free_gb = c._available_memory_gb()

            if args.json:
                rec = {
                    "ts": time.time(),
                    "free_gb": round(free_gb, 2),
                    "wired_gb": round(wired_gb, 2),
                    "wired_delta_gb": round(delta_wired, 2),
                    "servers": [],
                }
                for s in servers:
                    pid = s["pid"]
                    rss = c._rss_gb(pid)
                    baselines.setdefault(pid, rss)
                    rec["servers"].append({
                        "pid": pid, "port": s["port"],
                        "alias": c._shortname_for(s["model"]),
                        "rss_gb": round(rss, 2),
                        "delta_since_start_gb": round(rss - baselines[pid], 2),
                    })
                print(json.dumps(rec))
                sys.stdout.flush()
            else:
                print("\033[2J\033[H", end="")
                elapsed = time.time() - start
                print(_bold(_yellow("mlx memory watch")) +
                      _dim(f"  t={elapsed:.0f}s  interval={args.interval:.1f}s  (Ctrl-C to stop)"))
                dw_s = ""
                if delta_wired > 0.05:
                    dw_s = "  " + _red(f"(+{delta_wired:.2f})")
                elif delta_wired < -0.05:
                    dw_s = "  " + _green(f"({delta_wired:+.2f})")
                print(f"  free   {_bold(f'{free_gb:5.1f} GB')}"
                      f"   wired  {_bold(f'{wired_gb:5.1f} GB')}{dw_s}")
                if not servers:
                    print(_dim("  no servers running"))
                else:
                    name_w = max(len(c._shortname_for(s["model"])) for s in servers)
                    for s in servers:
                        pid = s["pid"]
                        rss = c._rss_gb(pid)
                        baselines.setdefault(pid, rss)
                        dlt = rss - baselines[pid]
                        if dlt > 0.05:
                            dlt_s = _red(f'+{dlt:.2f}')
                        elif dlt < -0.05:
                            dlt_s = _green(f'{dlt:.2f}')
                        else:
                            dlt_s = _dim('  ±0.00')
                        print(f"  {_cyan(c._shortname_for(s['model']).ljust(name_w))}  "
                              f"pid={pid:<6}  port={str(s['port']):<5}  "
                              f"rss={_bold(f'{rss:5.1f} GB')}  Δ={dlt_s}")
                sys.stdout.flush()

            if args.duration and (time.time() - start) >= args.duration:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    return 0


# ─────────────────────────── memory live ───────────────────────────

def cmd_live(argv: list[str]) -> int:
    """Full-screen live monitor — dense, structured, visually rich.

    Six sections separated by titled horizontal rules:

      ▸ HEADER            time, refresh cadence, terminal width, system uptime
      ▸ SYSTEM            stacked memory bar, legend, pressure dot, load avg,
                          swap I/O rate, compression ratio, page-fault rate,
                          MLX totals (servers, threads, RSS)
      ▸ TRENDS            stacked sparklines: free, wired, swap, mlx-total, cpu%
      ▸ SERVERS           one dense block per mlx_lm process with rss bar, KV
                          bar, thread-state strip, per-server sparklines
                          (RSS / CPU / KV tokens), flags from cmd line, VSZ,
                          page-fault rate, FD + socket counts, top threads
                          with priorities + user times
      ▸ POOLS             registry table: name / kind / model / tokens /
                          last-save / drive status
      ▸ GUARDIAN          recent-window summary: event counts, thrash pids,
                          spikes, kills — reads ~/.mlx/guardian.log

    Thread-state glyph legend:
      █ green   = R  running                      (doing work)
      ·         = S/I sleeping / idle             (normal for workers)
      ▓ red     = U  uninterruptible wait         (blocked — leak signal)
      ▒ yellow  = T  stopped
      ! red     = Z  zombie

    Args:
      --interval    refresh cadence, seconds (default 2)
      --history     samples retained for sparklines (default 32)
      --threads     top-N threads shown per server (0 hides, default 5)
      --sections    comma list: header,system,trends,servers,pools,guardian
                    (default: all)
      --once        render one frame and exit (scriptable)
    """
    import urllib.error as _uerr
    import urllib.request as _ureq
    c = _cli()

    ap = argparse.ArgumentParser(prog="mlx memory live",
        description="Full-screen live monitor: system + trends + servers + pools + guardian")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="refresh interval in seconds (default 2)")
    ap.add_argument("--history", type=int, default=32,
                    help="sparkline history length (default 32 samples)")
    ap.add_argument("--threads", type=int, default=5,
                    help="top-N threads per server (default 5, 0 hides)")
    ap.add_argument("--sections", default="header,system,trends,servers,pools,guardian",
                    help="comma list of sections to render (default: all)")
    ap.add_argument("--once", action="store_true",
                    help="render a single frame and exit (scriptable)")
    args = ap.parse_args(argv)

    sections = {s.strip() for s in args.sections.split(",") if s.strip()}

    # History buffers keyed by name. System keys are "_sys_*"; per-server
    # keys are "<metric>_<pid>" (e.g. rss_1332, cpu_1332, kvtok_1332).
    history: dict[str, list[float]] = {}

    def _push(key: str, value: float) -> list[float]:
        buf = history.setdefault(key, [])
        buf.append(value)
        if len(buf) > args.history:
            buf.pop(0)
        return buf

    def _pressure_dot(p: str) -> str:
        return {
            "normal":   _green("● normal"),
            "warn":     _yellow("● tight"),
            "critical": _red("● critical"),
            "unknown":  _dim("● unknown"),
        }.get(p, _dim("● " + p))

    def _rule(label: str, total_width: int) -> str:
        title = f" {label.upper()} "
        pad = max(4, total_width - len(title) - 4)
        return (_bold(_cyan("══ ")) + _bold(label.upper()) +
                _dim(" " + "─" * pad))

    # State carried across frames for rate computation.
    prev_vm: dict = {}
    prev_faults: dict[int, tuple[int, int]] = {}  # pid -> (majflt, minflt)
    # Per-layer snapshot across frames — for frame-over-frame delta strip
    # and "biggest movers" lists. Keyed by pid; value is the last frame's
    # mean_abs_k list (one per layer).
    layer_prev_k: dict[int, list[float]] = {}
    layer_prev_v: dict[int, list[float]] = {}
    prev_ts = time.time()
    # Cached cmdline flags per pid (argv is immutable per-process).
    cmd_flags_cache: dict[int, dict] = {}
    # Cached lsof counts — refresh every 3rd frame to keep frame cost down.
    fd_cache: dict[int, tuple[int, int, int]] = {}
    fd_cache_age: dict[int, int] = {}
    frame_n = 0

    ncpu = _ncpus()

    try:
        if not args.once:
            sys.stdout.write("\033[?25l")  # hide cursor
            sys.stdout.flush()
        while True:
            frame_n += 1
            width = _term_width()
            bar_width = min(70, max(40, width - 30))
            servers = c._find_servers()
            now = time.time()
            dt = max(0.1, now - prev_ts)
            prev_ts = now

            # ── System snapshot ──────────────────────────────────────
            seg = _vm_stat_segments()
            vm = _vm_stat_raw()
            total_b = seg["total"] or 1.0
            total_gb = total_b / (1024 ** 3)
            vm_free_gb = seg["free"] / (1024 ** 3)
            avail_gb = c._available_memory_gb()
            wired_gb = seg["wired"] / (1024 ** 3)
            mlx_gb = seg["mlx"] / (1024 ** 3)
            other_gb = seg["other"] / (1024 ** 3)
            comp_gb = seg["comp"] / (1024 ** 3)
            swap_gb = c._swap_used_gb()
            pressure = c._memory_pressure()
            guardian_on = _guardian_is_running()
            load1, load5, load15 = _cpu_loadavg()
            sys_uptime = _sys_uptime_s()

            # Page-fault / swap rates (vm_stat counters are cumulative).
            page_size = 16384
            pageins = vm.get("pageins", 0)
            pageouts = vm.get("pageouts", 0)
            swapins = vm.get("swapins", 0)
            swapouts = vm.get("swapouts", 0)
            compressions = vm.get("pages_reactivated", 0) + vm.get(
                "decompressions", 0)
            if prev_vm:
                pin_rate = (pageins - prev_vm.get("pageins", pageins)) / dt
                pout_rate = (pageouts - prev_vm.get("pageouts", pageouts)) / dt
                sin_rate = (swapins - prev_vm.get("swapins", swapins)) / dt
                sout_rate = (swapouts - prev_vm.get("swapouts", swapouts)) / dt
            else:
                pin_rate = pout_rate = sin_rate = sout_rate = 0.0
            prev_vm = {"pageins": pageins, "pageouts": pageouts,
                       "swapins": swapins, "swapouts": swapouts}

            # Compressor effectiveness: stored pages / bytes-occupied ratio.
            comp_stored_pages = vm.get("pages_stored_in_compressor",
                                       vm.get("pages_compressor", 0))
            comp_occupied_pages = vm.get("pages_occupied_by_compressor",
                                         max(1, vm.get("pages_occupied_by_compressor", 1)))
            comp_ratio = (comp_stored_pages / comp_occupied_pages
                          if comp_occupied_pages > 0 else 1.0)

            mlx_total_threads = 0
            mlx_total_rss = mlx_gb
            mlx_total_cpu = 0.0
            for s in servers:
                pid = s["pid"]
                meta = _proc_meta(pid)
                if meta:
                    mlx_total_cpu += meta.get("pcpu", 0.0)
                tt, _, _ = _threads_ps(pid)
                mlx_total_threads += tt

            _push("_sys_free", vm_free_gb)
            _push("_sys_wired", wired_gb)
            _push("_sys_swap", swap_gb)
            _push("_sys_mlx", mlx_gb)
            _push("_sys_cpu", mlx_total_cpu / ncpu if ncpu else 0.0)

            if not args.once:
                print("\033[2J\033[H", end="")

            # ── HEADER ───────────────────────────────────────────────
            if "header" in sections:
                now_s = time.strftime("%H:%M:%S")
                title = _bold(_yellow("mlx memory live"))
                exit_hint = "(once)" if args.once else "Ctrl-C to exit"
                print(f"{title}   " +
                      _dim(f"{now_s}   refresh={args.interval:.1f}s   "
                           f"width={width}   uptime {_uptime_fmt(sys_uptime)}   "
                           f"frame {frame_n}   {exit_hint}"))
                print()

            # ── SYSTEM ───────────────────────────────────────────────
            if "system" in sections:
                print(_rule("system", width) +
                      _dim(f"  {total_gb:.0f} GB total   {ncpu} cores"))
                stacked = _stacked_bar(
                    [
                        (seg["mlx"],   _cyan),
                        (seg["other"], _yellow),
                        (seg["wired"], _red),
                        (seg["comp"],  _dim),
                        (seg["free"],  _green),
                    ],
                    total_b, bar_width,
                )
                print(f"  memory   [{stacked}]   {_pressure_dot(pressure)}")
                print(f"           {_cyan('■')} mlx {mlx_gb:5.1f}"
                      f"   {_yellow('■')} other {other_gb:5.1f}"
                      f"   {_red('■')} wired {wired_gb:5.1f}"
                      f"   {_dim('■')} comp {comp_gb:4.1f}"
                      f"   {_green('■')} free {vm_free_gb:5.1f}   GB")

                # Divergence between vm_stat free and psutil available
                avail_note = ""
                if abs(avail_gb - vm_free_gb) > 5:
                    avail_note = _dim(
                        f"   psutil: {avail_gb:.1f} GB reclaimable "
                        f"(inactive counted)")
                # Load avg coloring — >ncpu is oversubscribed
                def _load_color(v):
                    if v > ncpu * 1.5:
                        return _red(f'{v:.2f}')
                    if v > ncpu * 0.8:
                        return _yellow(f'{v:.2f}')
                    return _green(f'{v:.2f}')
                gd_tag = _green("running") if guardian_on else _dim("stopped")
                print(f"  load     1m {_load_color(load1)}   "
                      f"5m {_load_color(load5)}   "
                      f"15m {_load_color(load15)}"
                      f"   swap {_bold(f'{swap_gb:.1f} GB')}"
                      f"   guardian {gd_tag}{avail_note}")

                # Page I/O + compressor
                pio = f"in {pin_rate*page_size/1e6:5.1f} MB/s  out {pout_rate*page_size/1e6:5.1f} MB/s"
                sio = f"in {sin_rate:4.0f} p/s  out {sout_rate:4.0f} p/s"
                print(f"  paging   {_dim(pio)}"
                      f"   {_dim('swap')} {_dim(sio)}"
                      f"   comp ratio {_bold(f'{comp_ratio:.2f}x')}")

                # MLX totals
                print(f"  mlx      {_bold(str(len(servers)))} server(s)   "
                      f"{_bold(str(mlx_total_threads))} threads   "
                      f"rss {_bold(f'{mlx_total_rss:.1f} GB')}   "
                      f"cpu {_bold(f'{mlx_total_cpu:.1f}%')} "
                      + _dim(f"({mlx_total_cpu/ncpu:.1f}% of {ncpu}c)"))
                print()

            # ── TRENDS (stacked sparklines) ──────────────────────────
            if "trends" in sections:
                print(_rule("trends", width) +
                      _dim(f"  last {len(history.get('_sys_free', []))}/{args.history} samples"))
                trends = [
                    ("free",  _green, history.get("_sys_free",  []), f"{vm_free_gb:5.1f} GB"),
                    ("wired", _red,   history.get("_sys_wired", []), f"{wired_gb:5.1f} GB"),
                    ("swap",  _yellow, history.get("_sys_swap", []), f"{swap_gb:5.1f} GB"),
                    ("mlx",   _cyan,  history.get("_sys_mlx",   []), f"{mlx_gb:5.1f} GB"),
                    ("cpu%",  _magenta,
                     history.get("_sys_cpu",   []), f"{mlx_total_cpu/ncpu if ncpu else 0:5.1f}%"),
                ]
                for label, col, series, val_s in trends:
                    if len(series) >= 2:
                        spark = _sparkline(series, width=bar_width)
                        delta = series[-1] - series[-2]
                        d_s = (_red(f"{delta:+.2f}") if delta > 0.05
                               else _green(f"{delta:+.2f}") if delta < -0.05
                               else _dim(f"{delta:+.2f}"))
                        lo, hi = min(series), max(series)
                        print(f"  {label:<6} {col(spark)}  "
                              f"{_bold(val_s):<10}  "
                              + _dim(f"[{lo:.1f}..{hi:.1f}]  Δ") + d_s)
                    else:
                        print(f"  {label:<6} {_dim('(collecting...)')}")
                print()

            # ── SERVERS ─────────────────────────────────────────────
            if "servers" in sections:
                print(_rule("servers", width) +
                      _dim(f"  {len(servers)} running"))
                if not servers:
                    print(_dim("  no MLX servers running"))
                    print()
                else:
                    for s in servers:
                        pid = s["pid"]
                        port = s["port"]
                        alias = c._shortname_for(s["model"])
                        rss = c._rss_gb(pid)
                        rss_hist = _push(f"rss_{pid}", rss)

                        meta = _proc_meta(pid)
                        if meta:
                            pcpu = meta.get("pcpu", 0.0)
                            _push(f"cpu_{pid}", pcpu)

                        # Cache cmdline flags on first seen
                        if pid not in cmd_flags_cache:
                            cmd_flags_cache[pid] = _parse_serve_flags(
                                s.get("cmd", "") or s.get("args", "") or "")
                        flags = cmd_flags_cache[pid]

                        # KV probe
                        kv_entries = kv_max = kv_tok = None
                        kv_gb: float | None = None
                        try:
                            port_i = int(port)
                            req = _ureq.Request(
                                f"http://127.0.0.1:{port_i}/v1/cache/status")
                            with _ureq.urlopen(req, timeout=1) as resp:
                                st = json.loads(resp.read())
                                kv_entries = st.get("entries", 0) or 0
                                kv_max = st.get("max_entries", 0) or 0
                                kv_tok = st.get("total_cached_tokens", 0) or 0
                                kv_gb = (st.get("estimated_memory_bytes", 0) or 0) / 1e9
                        except (_uerr.URLError, OSError, json.JSONDecodeError, ValueError):
                            pass
                        if kv_tok is not None:
                            _push(f"kvtok_{pid}", float(kv_tok))

                        t_total, state_counts, t_top = _threads_ps(pid)

                        # Refresh lsof every 3rd frame (cost ~20ms per server)
                        if pid not in fd_cache or (frame_n - fd_cache_age.get(pid, 0)) >= 3:
                            fd_cache[pid] = _proc_fd_count(pid)
                            fd_cache_age[pid] = frame_n
                        fds, socks, ests = fd_cache[pid]

                        # Fault rate
                        maj = meta.get("majflt", 0) if meta else 0
                        minf = meta.get("minflt", 0) if meta else 0
                        prev = prev_faults.get(pid, (maj, minf))
                        maj_rate = max(0, maj - prev[0]) / dt
                        min_rate = max(0, minf - prev[1]) / dt
                        prev_faults[pid] = (maj, minf)

                        # ── Server block ────────────────────────────
                        print(f"  {_bold(_cyan(alias))}"
                              f"   pid={pid}  port={port}"
                              f"   up {_dim(meta.get('etime', '?') if meta else '?')}"
                              f"   pri {_dim(meta.get('pri', '?') if meta else '?')}"
                              f"   stat {_dim(meta.get('stat', '?') if meta else '?')}")

                        # Model line
                        model = flags.get("model", s.get("model", ""))
                        draft = flags.get("draft", "")
                        extras = []
                        if flags.get("socratic"):
                            extras.append(_green("socratic"))
                        if flags.get("mtp") is False:
                            extras.append(_red("no-mtp"))
                        elif flags.get("mtp"):
                            extras.append(_dim("mtp"))
                        if flags.get("cache_limit"):
                            extras.append(_dim(f"cache-limit {flags['cache_limit']}"))
                        if flags.get("draft_tokens"):
                            extras.append(_dim(f"draft-tokens {flags['draft_tokens']}"))
                        print(f"    model    {_dim(_short_model_tail(model))}"
                              + (f"   draft {_dim(_short_model_tail(draft))}" if draft else "")
                              + ("   " + "  ".join(extras) if extras else ""))

                        # RSS bar
                        rss_frac = rss / total_gb if total_gb else 0
                        f, e = _fill_bar(rss_frac, bar_width)
                        vsz_s = (f"   vsz {meta.get('vsz_gb', 0):.0f} GB"
                                 if meta and meta.get("vsz_gb") else "")
                        print(f"    rss      [{_cyan(f)}{_dim(e)}]  "
                              f"{_bold(f'{rss:5.1f}')} / {total_gb:.0f} GB "
                              f"({rss_frac*100:.0f}%){_dim(vsz_s)}")

                        # KV bar
                        if kv_entries is not None and kv_max:
                            kv_frac = kv_entries / kv_max if kv_max else 0
                            f, e = _fill_bar(kv_frac, bar_width)
                            print(f"    kv       [{_yellow(f)}{_dim(e)}]  "
                                  f"{_bold(f'{kv_entries}/{kv_max}')} entries  "
                                  f"{(kv_gb or 0):.2f} GB  {(kv_tok or 0):,} tok")
                        elif kv_gb is not None:
                            print(f"    kv       {_dim('empty LRU')}")
                        else:
                            print(f"    kv       {_red('unreachable')}")

                        # Thread state strip
                        if t_total:
                            state_s = " ".join(
                                f"{st}:{n}" for st, n in sorted(state_counts.items()))
                            strip = _thread_state_bar(t_top, max_width=bar_width)
                            print(f"    threads  {strip}  "
                                  f"{_bold(str(t_total))} "
                                  f"{_dim('(' + state_s + ')')}")
                        else:
                            print(f"    threads  {_dim('(no rows from ps -M)')}")

                        # Tabular metrics row
                        cpu_s = f"{meta.get('pcpu', 0):5.1f}%" if meta else "?"
                        print(f"    io/fd    "
                              f"{_bold(str(fds)):>4} fds  "
                              f"{_bold(str(socks)):>3} sockets  "
                              f"{_bold(str(ests)):>2} active"
                              f"   faults {_bold(f'{min_rate:.0f}')} min/s  "
                              f"{_bold(f'{maj_rate:.0f}')} maj/s"
                              f"   cpu {_bold(cpu_s)}")

                        # Multi-sparkline trend panel
                        cpu_hist = history.get(f"cpu_{pid}", [])
                        kvtok_hist = history.get(f"kvtok_{pid}", [])

                        def _trend(label: str, col, series: list, val_s: str) -> None:
                            if len(series) >= 2:
                                spark = _sparkline(series, width=bar_width - 4)
                                lo, hi = min(series), max(series)
                                delta = series[-1] - series[-2]
                                if delta > 0.01:
                                    d_s = _red(f"{delta:+.2f}")
                                elif delta < -0.01:
                                    d_s = _green(f"{delta:+.2f}")
                                else:
                                    d_s = _dim("±0.00")
                                print(f"      {label:<6} {col(spark)}  "
                                      f"{_bold(val_s):<10} "
                                      + _dim(f"[{lo:.1f}..{hi:.1f}]  Δ") + d_s)

                        _trend("rss",   _cyan,   rss_hist,
                               f"{rss:.1f} GB")
                        _trend("cpu%",  _yellow, cpu_hist,
                               f"{meta.get('pcpu', 0) if meta else 0:.1f}%")
                        if kvtok_hist:
                            _trend("tokens", _magenta, kvtok_hist,
                                   f"{(kv_tok or 0):,}")

                        # Per-layer KV profile — FREE poll of /v1/cache/layers.
                        # The server walks the most recent LRU entry and runs
                        # reduction kernels over each layer's K/V tensors.
                        # No forward pass; reflects real recent workload.
                        try:
                            port_i = int(port)
                        except (TypeError, ValueError):
                            port_i = None
                        layers_resp = (_probe_cache_layers(port_i)
                                       if port_i else None)

                        if layers_resp is not None and layers_resp.get("layers"):
                            layers_list = layers_resp["layers"]
                            entry_tok = layers_resp.get("entry_tokens", 0)
                            n_lay = len(layers_list)

                            k_vals = [float(l.get("mean_abs_k", 0.0)) for l in layers_list]
                            v_vals = [float(l.get("mean_abs_v", 0.0)) for l in layers_list]
                            x_vals = [max(float(l.get("max_abs_k", 0.0)),
                                          float(l.get("max_abs_v", 0.0)))
                                      for l in layers_list]

                            # Profile width: one char per layer if it fits;
                            # otherwise compress by bucketing inside _sparkline.
                            prof_w = max(n_lay, bar_width)

                            k_prof = _sparkline(k_vals, width=prof_w)
                            v_prof = _sparkline(v_vals, width=prof_w)
                            x_prof = _sparkline(x_vals, width=prof_w)

                            k_mean = sum(k_vals) / n_lay
                            v_mean = sum(v_vals) / n_lay
                            k_max_i = max(range(n_lay), key=lambda i: k_vals[i])
                            v_max_i = max(range(n_lay), key=lambda i: v_vals[i])

                            print(_dim(
                                f"    layers    {n_lay} layers  "
                                f"from {entry_tok:,} tok LRU entry"))
                            print(f"      keys    {_cyan(k_prof)}  "
                                  f"μ {_bold(f'{k_mean:.3f}')}  "
                                  f"peak L{k_max_i} {_bold(f'{max(k_vals):.3f}')}")
                            print(f"      values  {_yellow(v_prof)}  "
                                  f"μ {_bold(f'{v_mean:.3f}')}  "
                                  f"peak L{v_max_i} {_bold(f'{max(v_vals):.3f}')}")
                            print(f"      max|·|  {_magenta(x_prof)}  "
                                  f"peak {_bold(f'{max(x_vals):.2f}')}")

                            # Frame-over-frame layer delta strip
                            prev_k = layer_prev_k.get(pid)
                            if prev_k and len(prev_k) == n_lay:
                                delta_strip = _layer_delta_strip(prev_k, k_vals)
                                deltas = [(i, k_vals[i] - prev_k[i]) for i in range(n_lay)]
                                avg_d = sum(d for _, d in deltas) / n_lay
                                if avg_d > 0.005:
                                    avg_s = _red(f"{avg_d:+.3f}")
                                elif avg_d < -0.005:
                                    avg_s = _green(f"{avg_d:+.3f}")
                                else:
                                    avg_s = _dim(f"{avg_d:+.3f}")
                                print(f"      Δ keys  {delta_strip}  "
                                      f"avg {avg_s}")

                                movers = sorted(deltas, key=lambda kv: -abs(kv[1]))
                                top_movers = [(i, d) for i, d in movers[:5]
                                              if abs(d) > 0.002]
                                if top_movers:
                                    mov_parts = []
                                    for i, d in top_movers:
                                        if d > 0:
                                            mov_parts.append(_red(f"L{i} +{d:.3f}"))
                                        else:
                                            mov_parts.append(_green(f"L{i} {d:+.3f}"))
                                    print(f"      movers  {'  '.join(mov_parts)}")

                            # Hottest layers (always shown — useful even frame 1)
                            hot = sorted(range(n_lay),
                                         key=lambda i: -k_vals[i])[:5]
                            hot_s = "  ".join(
                                f"{_cyan('L' + str(i))} {k_vals[i]:.3f}" for i in hot)
                            print(f"      hot k   {hot_s}")

                            layer_prev_k[pid] = list(k_vals)
                            layer_prev_v[pid] = list(v_vals)
                        elif layers_resp is not None:
                            # Endpoint present but nothing in LRU yet
                            print(_dim("    layers   (LRU empty — "
                                       "waiting for real traffic)"))
                        else:
                            # Either the server predates the endpoint or
                            # we're talking to stock mlx-lm without the fork
                            # patches. Show why silently rather than nag.
                            print(_dim("    layers   (/v1/cache/layers "
                                       "unavailable on this server)"))

                        # Last-token perception metrics (orthogonal to layers)
                        gen = (_probe_generation_internals(port_i)
                               if port_i and flags.get("socratic") else None)
                        per_tok = ((gen or {}).get("internals") or {}).get("per_token_signals") or []
                        if per_tok:
                            last = per_tok[-1]
                            m_ = last.get("metrics", {}) or {}
                            ent = m_.get("entropy", 0.0) or 0.0
                            ppl = m_.get("perplexity", 0.0) or 0.0
                            conf = m_.get("confidence", 0.0) or 0.0
                            tok_txt = (last.get("token") or "")[:12]
                            conf_s = (_green(f"{conf:.2f}") if conf > 0.7
                                      else _yellow(f"{conf:.2f}") if conf > 0.3
                                      else _red(f"{conf:.2f}"))
                            print(f"      last tok {_dim(repr(tok_txt))}  "
                                  f"entropy {_bold(f'{ent:.2f}')}  "
                                  f"ppl {_bold(f'{ppl:.2f}')}  "
                                  f"conf {conf_s}")

                        # Top threads
                        if args.threads > 0 and t_top:
                            non_idle = [t for t in t_top if t["pcpu"] >= 0.1]
                            shown = non_idle[:args.threads] or t_top[:args.threads]
                            label = ("top threads" if non_idle
                                     else "top threads (all idle)")
                            print(_dim(f"    {label}:"))
                            cpu_bar_w = min(24, max(10, bar_width // 3))
                            for i, t in enumerate(shown):
                                bar = _cpu_bar(t["pcpu"], width=cpu_bar_w)
                                state_col = _THREAD_STATE_COLORS.get(
                                    t["state"], _dim)
                                print(f"      t{i:<3} {bar}  "
                                      f"{t['pcpu']:5.1f}%  "
                                      f"{state_col(t['state'])}  "
                                      f"{_dim('pri=' + t['pri'])}  "
                                      f"{_dim('user=' + t['utime'])}")
                        print()

            # ── POOLS ────────────────────────────────────────────────
            if "pools" in sections:
                p = _pools()
                names = p.list_pools()
                drive_mount_ok = Path("/Volumes/X10 Pro").exists()
                active_count = parked_count = 0
                rows: list[tuple[str, str, str, int, str, str]] = []
                for n in names:
                    cfg = p.read(n) or {}
                    last_act = cfg.get("last_activated_at") or 0
                    last_parked = cfg.get("last_parked_at") or 0
                    last_saved = cfg.get("last_saved_at") or 0
                    if last_act > last_parked:
                        active_count += 1
                        status = _green("active")
                    elif last_parked > 0:
                        parked_count += 1
                        status = _dim("parked")
                    else:
                        status = _dim("cold")
                    drive = cfg.get("drive_path", "") or ""
                    if drive and not Path(drive).exists():
                        drive_tag = _red("missing")
                    elif drive and drive_mount_ok:
                        drive_tag = _green("ok")
                    elif drive:
                        drive_tag = _yellow("offline")
                    else:
                        drive_tag = _dim("-")
                    when = (_age_str(time.time() - last_saved)
                            if last_saved else _dim("never"))
                    rows.append((n, cfg.get("kind", "?"),
                                 _short_model_tail(cfg.get("model") or "-"),
                                 int(cfg.get("tokens", 0) or 0),
                                 when, f"{status} {drive_tag}"))

                print(_rule("pools", width) +
                      _dim(f"  {len(names)} registered   "
                           f"{active_count} active   {parked_count} parked"))
                if not rows:
                    print(_dim("  (no pools registered)"))
                else:
                    name_w = max(len(r[0]) for r in rows)
                    model_w = max(len(r[2]) for r in rows)
                    print(_dim(
                        f"  {'name'.ljust(name_w)}  {'kind':<10}  "
                        f"{'model'.ljust(model_w)}  "
                        f"{'tokens':>8}  last-save   status"))
                    for name, kind, model, tok, when, stat in rows:
                        print(f"  {_cyan(name.ljust(name_w))}  "
                              f"{_magenta(kind.ljust(10))}  "
                              f"{model.ljust(model_w)}  "
                              f"{tok:>8,}  {when:<10}  {stat}")
                print()

            # ── GUARDIAN ─────────────────────────────────────────────
            if "guardian" in sections:
                print(_rule("guardian", width) +
                      _dim(f"  window 10m"))
                if not _GUARDIAN_LOG.exists():
                    print(_dim("  no log. start with:  mlx memory guardian start"))
                else:
                    cutoff = time.time() - 600
                    counts: dict[str, int] = {}
                    thrash_n = 0
                    spike_n = 0
                    kill_n = 0
                    last_event_ts = 0.0
                    pid_first: dict[int, float] = {}
                    try:
                        with _GUARDIAN_LOG.open() as fh:
                            for line in fh:
                                try:
                                    rec = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                ts = rec.get("ts", 0)
                                if ts < cutoff:
                                    continue
                                last_event_ts = max(last_event_ts, ts)
                                k = rec.get("kind", "?")
                                counts[k] = counts.get(k, 0) + 1
                                p_ = rec.get("pid")
                                if k == "discovered" and p_:
                                    pid_first[p_] = ts
                                elif k == "gone" and p_ and p_ in pid_first:
                                    life = ts - pid_first[p_]
                                    if life < 60 and (rec.get("peak_gb", 0) or 0) < 1:
                                        thrash_n += 1
                                elif k == "spike":
                                    spike_n += 1
                                elif k in ("sigterm", "sigkill"):
                                    kill_n += 1
                    except OSError:
                        pass
                    if last_event_ts == 0:
                        print(_dim("  (no events in last 10m)"))
                    else:
                        age = _age_str(time.time() - last_event_ts)
                        status_s = (_green("running") if _guardian_is_running()
                                    else _dim("stopped"))
                        print(f"  {status_s}   last event {_dim(age)}")
                        ev_s = "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))
                        print(f"  events   {_dim(ev_s)}")
                        parts_ = []
                        if thrash_n:
                            parts_.append(_red(f"thrash {thrash_n}"))
                        else:
                            parts_.append(_green("no thrash"))
                        if spike_n:
                            parts_.append(_yellow(f"spikes {spike_n}"))
                        if kill_n:
                            parts_.append(_red(f"kills {kill_n}"))
                        print(f"  health   " + "  ".join(parts_))
                print()

            sys.stdout.flush()
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        if not args.once:
            sys.stdout.write("\033[?25h")  # restore cursor
            sys.stdout.flush()
    return 0


# ─────────────────────────── memory diff ───────────────────────────

_SNAP_PATH = Path.home() / ".mlx" / "memory-snap.json"


def _snapshot() -> dict:
    c = _cli()
    servers = c._find_servers()
    return {
        "ts": time.time(),
        "free_gb": c._available_memory_gb(),
        "total_gb": c._total_memory_gb(),
        "wired_gb": _wired_gb(),
        "swap_gb": c._swap_used_gb(),
        "servers": [
            {"pid": s["pid"], "port": s["port"],
             "alias": c._shortname_for(s["model"]),
             "rss_gb": c._rss_gb(s["pid"])}
            for s in servers
        ],
    }


def cmd_diff(argv: list[str]) -> int:
    """Snapshot-and-compare memory state across sessions.

    The `watch`/`live` view shows current state; `diff` captures it so you
    can compare later. Typical use: `mlx memory diff save` before a
    long-running chat or training job, then `mlx memory diff` after to see
    what grew/shrank. State stored at ~/.mlx/memory-snap.json.

    Actions:
      save     write current state to the snapshot file
      show     compare current state against the saved snapshot (default)
      clear    delete the saved snapshot
    """
    ap = argparse.ArgumentParser(prog="mlx memory diff",
        description="Save and compare memory snapshots to catch slow growth")
    ap.add_argument("action", nargs="?", default="show",
                    choices=("save", "show", "clear"),
                    help="save | show | clear (default show)")
    args = ap.parse_args(argv)

    if args.action == "save":
        _SNAP_PATH.parent.mkdir(parents=True, exist_ok=True)
        snap = _snapshot()
        _SNAP_PATH.write_text(json.dumps(snap, indent=2))
        print(_green(f"snapshot saved → {_SNAP_PATH}"))
        print(_dim(f"  free={snap['free_gb']:.1f} GB  wired={snap['wired_gb']:.1f} GB  "
                   f"servers={len(snap['servers'])}"))
        return 0

    if args.action == "clear":
        if _SNAP_PATH.exists():
            _SNAP_PATH.unlink()
            print(_dim("snapshot cleared"))
        else:
            print(_dim("no snapshot to clear"))
        return 0

    if not _SNAP_PATH.exists():
        print(_red("no saved snapshot — run:  mlx memory diff save"), file=sys.stderr)
        return 1
    try:
        before = json.loads(_SNAP_PATH.read_text())
    except (OSError, json.JSONDecodeError) as e:
        print(_red(f"cannot read snapshot: {e}"), file=sys.stderr)
        return 1
    now = _snapshot()
    dt = now["ts"] - before["ts"]
    print(_bold(_yellow("mlx memory diff")) + _dim(f"  over {_age_str(dt)}"))

    def _fmt_delta(b: float, a: float) -> str:
        d = a - b
        s = f"{d:+.2f}"
        if d > 0.05:
            return _red(s)
        if d < -0.05:
            return _green(s)
        return _dim(s)

    print(f"  free   {before['free_gb']:5.1f} → {now['free_gb']:5.1f} GB   "
          f"{_fmt_delta(before['free_gb'], now['free_gb'])}")
    print(f"  wired  {before['wired_gb']:5.1f} → {now['wired_gb']:5.1f} GB   "
          f"{_fmt_delta(before['wired_gb'], now['wired_gb'])}")
    print(f"  swap   {before['swap_gb']:5.1f} → {now['swap_gb']:5.1f} GB   "
          f"{_fmt_delta(before['swap_gb'], now['swap_gb'])}")

    before_pids = {s["pid"]: s for s in before["servers"]}
    now_pids = {s["pid"]: s for s in now["servers"]}
    for pid, s in before_pids.items():
        if pid not in now_pids:
            print(_yellow(f"  server gone:   {s['alias']} (pid {pid}, was {s['rss_gb']:.1f} GB)"))
    for pid, s in now_pids.items():
        if pid not in before_pids:
            print(_cyan(f"  server new:    {s['alias']} (pid {pid}, {s['rss_gb']:.1f} GB)"))
    for pid in sorted(before_pids.keys() & now_pids.keys()):
        b = before_pids[pid]
        a = now_pids[pid]
        print(f"  {_cyan(a['alias'])}  pid={pid}  "
              f"{b['rss_gb']:5.1f} → {a['rss_gb']:5.1f} GB   "
              f"{_fmt_delta(b['rss_gb'], a['rss_gb'])}")
    return 0


# ─────────────────────────── memory pools ───────────────────────────

def cmd_pools(argv: list[str]) -> int:
    """Audit the pool registry for drift, orphans, and dead links.

    Checks every registered pool (~/.mlx/pools/*.json) for:
      - drive-missing          safetensors referenced by drive_path is gone
      - activated-never-saved  pool was loaded but never persisted (KV at risk)
      - dead-session           pool references a session JSON that no longer exists
      - model-unavailable      model alias not in registry / HF cache / on disk
      - unreadable             registry file present but not valid JSON
    Also walks the drive + fallback dirs for safetensors *not* referenced by
    any pool (orphan-drive-file — taking disk for nothing).

    Exit code is non-zero when at least one issue was found. Pair with
    `mlx memory heal --prune-orphans` and `--rebind-drive` to fix.
    """
    p = _pools()
    ap = argparse.ArgumentParser(prog="mlx memory pools",
        description="Pool-registry audit: drift, orphans, broken links")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of table")
    args = ap.parse_args(argv)

    issues: list[dict] = []
    names = p.list_pools()
    drive_dir = p.default_drive_dir()

    registry_drive_paths: set[str] = set()
    for n in names:
        cfg = p.read(n)
        if cfg is None:
            issues.append({"pool": n, "kind": "unreadable",
                           "detail": "registry file exists but not JSON-decodable"})
            continue
        drive = cfg.get("drive_path", "")
        if drive:
            registry_drive_paths.add(drive)
        if drive and not Path(drive).exists():
            drive_parent = Path(drive).parent
            parent_exists = drive_parent.exists()
            issues.append({"pool": n, "kind": "drive-missing",
                           "detail": (f"safetensors missing; parent {drive_parent} "
                                      + ("exists" if parent_exists else "is unmounted"))})
        last_act = cfg.get("last_activated_at") or 0
        last_saved = cfg.get("last_saved_at") or 0
        if last_act and not last_saved:
            issues.append({"pool": n, "kind": "activated-never-saved",
                           "detail": "pool was activated but never saved — KV lost on restart"})
        sess = p.session_file(n)
        if cfg.get("session") and sess is None:
            issues.append({"pool": n, "kind": "dead-session",
                           "detail": f"session {cfg['session']!r} file not found"})
        model = cfg.get("model") or ""
        if model:
            from mlxs.models_registry import by_alias as _by_alias, by_repo as _by_repo
            if _by_repo(model) is None and _by_alias(model) is None:
                hf_root = Path.home() / ".cache" / "huggingface" / "hub"
                stub = "models--" + model.replace("/", "--")
                if not (hf_root / stub).exists() and not Path(model).expanduser().exists():
                    issues.append({"pool": n, "kind": "model-unavailable",
                                   "detail": f"model {model!r} not in registry, HF cache, or on disk"})

    for d in (drive_dir, Path.home() / ".mlx" / "pool-kv"):
        if not d.exists():
            continue
        for sf in d.glob("*.safetensors"):
            # Skip macOS resource-fork metadata companions (._*).
            if sf.name.startswith("._"):
                continue
            if str(sf) not in registry_drive_paths:
                sz = sf.stat().st_size / 1e9
                issues.append({"pool": sf.stem, "kind": "orphan-drive-file",
                               "detail": f"{sf} ({sz:.1f} GB) — no pool registers this path"})

    if args.json:
        print(json.dumps({"pools": names, "issues": issues}, indent=2))
        return 0 if not issues else 1

    print(_bold(_yellow("mlx memory pools")) +
          _dim(f"  ({len(names)} registered, {len(issues)} issue(s))"))
    if not names and not issues:
        print(_dim("  no pools yet — create one with:  mlx pool new <name>"))
        return 0
    if not issues:
        print(_green("  no drift — registry, drive files, and sessions all align"))
        return 0

    by_kind: dict[str, list[dict]] = {}
    for iss in issues:
        by_kind.setdefault(iss["kind"], []).append(iss)
    for kind, items in by_kind.items():
        print()
        print(_red(f"  {kind}") + _dim(f"  ({len(items)})"))
        for it in items:
            print(f"    {_cyan(it['pool'].ljust(24))}  {_dim(it['detail'])}")
    print()
    print(_dim("  fix: mlx memory heal --prune-orphans    (remove orphan drive files)"))
    print(_dim("       mlx memory heal --rebind-drive     (rewrite registry drive paths to fallback)"))
    return 1


# ─────────────────────────── memory kv ───────────────────────────

def cmd_kv(argv: list[str]) -> int:
    """Probe every server's /v1/cache/status; reconcile with the pool registry.

    Per-server line shows LRU entries, total cached tokens, estimated KV
    memory (bytes, from the fork's cache/status endpoint). Active pools
    (activated > parked) are listed separately with their registry token
    counts and last-save age.

    Drift check: sums pool-registry token counts and compares against
    server-reported cached tokens. A registry claiming more tokens than the
    servers actually hold is either a stale registry or entries were evicted
    by LRU pressure — in either case the next `pool save` will write less
    than you expect.
    """
    import urllib.error as _uerr
    import urllib.request as _ureq
    c = _cli()
    p = _pools()

    ap = argparse.ArgumentParser(prog="mlx memory kv",
        description="Per-server KV cache state + pool-registry reconciliation")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    servers = c._find_servers()
    rows: list[dict] = []
    for s in servers:
        try:
            port = int(s["port"])
        except (TypeError, ValueError):
            continue
        status = None
        err = None
        try:
            req = _ureq.Request(f"http://127.0.0.1:{port}/v1/cache/status")
            with _ureq.urlopen(req, timeout=5) as resp:
                status = json.loads(resp.read())
        except (_uerr.URLError, OSError, json.JSONDecodeError) as e:
            err = str(e)
        rows.append({
            "pid": s["pid"], "port": port,
            "alias": c._shortname_for(s["model"]),
            "model": s["model"],
            "status": status, "error": err,
        })

    pool_rows: list[dict] = []
    for n in p.list_pools():
        cfg = p.read(n) or {}
        last_act = cfg.get("last_activated_at") or 0
        last_parked = cfg.get("last_parked_at") or 0
        if not last_act or last_parked >= last_act:
            continue
        pool_rows.append({
            "name": n,
            "model": cfg.get("model", ""),
            "tokens_registry": int(cfg.get("tokens", 0) or 0),
            "last_saved_at": cfg.get("last_saved_at"),
            "last_activated_at": last_act,
        })

    if args.json:
        print(json.dumps({"servers": rows, "active_pools": pool_rows}, indent=2))
        return 0

    print(_bold(_yellow("mlx memory kv")) +
          _dim(f"  ({len(rows)} server(s), {len(pool_rows)} active pool(s))"))
    if not rows:
        print(_dim("  no servers running"))
    else:
        total_kv_gb = 0.0
        total_tokens = 0
        for r in rows:
            if r["status"] is None:
                print(f"  {_red('✗')} {_cyan(r['alias'])}  pid={r['pid']} port={r['port']}  "
                      + _red(f"no /v1/cache/status ({r['error'] or 'unreachable'})"))
                continue
            st = r["status"]
            ent = st.get("entries", "?")
            maxe = st.get("max_entries", "?")
            tok = st.get("total_cached_tokens", 0) or 0
            mem_gb = (st.get("estimated_memory_bytes", 0) or 0) / 1e9
            total_kv_gb += mem_gb
            total_tokens += tok
            print(f"  {_green('✓')} {_cyan(r['alias'])}  pid={r['pid']} port={r['port']}  "
                  f"entries={ent}/{maxe}  tokens={tok:,}  kv={_bold(f'{mem_gb:.2f} GB')}")
        if total_kv_gb > 0:
            print(_dim(f"  total KV across servers: {total_kv_gb:.2f} GB  ({total_tokens:,} tokens)"))

    if pool_rows:
        print()
        print(_dim("  Active pools (activated > parked):"))
        for pr in pool_rows:
            if pr["last_saved_at"]:
                age = "  " + _dim(f"(last save {_age_str(time.time() - pr['last_saved_at'])})")
            else:
                age = "  " + _yellow("(never saved)")
            print(f"    {_cyan(pr['name'].ljust(20))}  tokens={pr['tokens_registry']:,}"
                  f"  model={_dim(pr['model'] or '?')}{age}")
        # Sanity: server tokens should be ≥ sum of pool tokens
        if rows and any(r["status"] for r in rows):
            server_total_tok = sum((r["status"] or {}).get("total_cached_tokens", 0) or 0
                                   for r in rows)
            pool_total_tok = sum(pr["tokens_registry"] for pr in pool_rows)
            if pool_total_tok > server_total_tok + 100:
                print()
                print(_yellow(
                    f"  token drift: registry claims {pool_total_tok:,} tokens active, "
                    f"servers report {server_total_tok:,} cached — "
                    f"likely stale registry or evicted entries"))
    return 0


# ─────────────────────────── memory guardian ───────────────────────────

_GUARDIAN_LOG = Path.home() / ".mlx" / "guardian.log"


def _guardian_is_running() -> bool:
    try:
        out = subprocess.check_output(["pgrep", "-f", "mem_guardian"], text=True)
        return bool(out.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def _parse_since(s: str) -> float:
    if s == "all":
        return 0
    m = re.match(r"^(\d+)([smhd])$", s)
    if not m:
        return 24 * 3600
    n, unit = int(m.group(1)), m.group(2)
    return n * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]


def cmd_guardian(argv: list[str]) -> int:
    """Summary and lifecycle control for the mem_guardian daemon.

    mem_guardian (scripts/mem_guardian.py) watches MLX servers and system VM,
    logs growth spikes, attempts `/v1/cache/evict` relief at a threshold, and
    can SIGTERM runaways before they starve WindowServer into a launchd
    watchdog restart.

    Actions:
      status / summary   read ~/.mlx/guardian.log; show events, thrash,
                         spikes, kill events, evict reliefs (default)
      start              launch the daemon in --enforce mode
      stop               SIGTERM any running guardian processes
      tail [--lines N]   tail the JSONL log

    The summary surfaces "thrash": short-lived pids (<60 s, <1 GB peak) —
    failed launches that died before loading the model. This is the signal
    that's invisible to `memory health` because those pids are already gone.
    """
    ap = argparse.ArgumentParser(prog="mlx memory guardian",
        description="mem_guardian watchdog: summary, start, stop, tail")
    ap.add_argument("action", nargs="?", default="status",
                    choices=("status", "summary", "start", "stop", "tail"))
    ap.add_argument("--since", default="24h", help="summary window: 10m, 2h, 24h, all")
    ap.add_argument("--lines", type=int, default=20, help="tail: lines to show")
    args = ap.parse_args(argv)

    if args.action in ("status", "summary"):
        return _guardian_summary(args)
    if args.action == "start":
        return _guardian_start()
    if args.action == "stop":
        return _guardian_stop()
    if args.action == "tail":
        return _guardian_tail(args.lines)
    return 2


def _guardian_summary(args) -> int:
    if not _GUARDIAN_LOG.exists():
        print(_dim(f"  no guardian log at {_GUARDIAN_LOG}"))
        print(_dim("  start one with:  mlx memory guardian start"))
        return 1

    window = _parse_since(args.since)
    cutoff = time.time() - window if window else 0

    kinds: dict[str, int] = {}
    spikes: list[dict] = []
    kills: list[dict] = []
    reliefs: list[dict] = []
    warn_peak: dict[int, float] = {}
    pid_churn: dict[int, dict] = {}
    last_ts = 0.0

    try:
        with _GUARDIAN_LOG.open() as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ts = rec.get("ts", 0)
                if ts < cutoff:
                    continue
                last_ts = max(last_ts, ts)
                kind = rec.get("kind", "?")
                kinds[kind] = kinds.get(kind, 0) + 1
                pid = rec.get("pid")
                if kind == "spike":
                    spikes.append(rec)
                elif kind in ("sigterm", "sigkill"):
                    kills.append(rec)
                elif kind == "relief_evict":
                    reliefs.append(rec)
                elif kind == "warn":
                    gb = rec.get("rss_gb", 0) or 0
                    if pid and gb > warn_peak.get(pid, 0):
                        warn_peak[pid] = gb
                elif kind == "discovered" and pid:
                    pid_churn.setdefault(pid, {})["first_ts"] = ts
                elif kind == "gone" and pid:
                    entry = pid_churn.setdefault(pid, {})
                    entry["gone_ts"] = ts
                    entry["peak_gb"] = rec.get("peak_gb", 0)
    except OSError as e:
        print(_red(f"cannot read {_GUARDIAN_LOG}: {e}"), file=sys.stderr)
        return 1

    is_running = _guardian_is_running()

    print(_bold(_yellow("mlx memory guardian")) + " " +
          (_green("running") if is_running else _dim("stopped")))
    print(_dim(f"  log: {_GUARDIAN_LOG}  window: {args.since}"))
    if last_ts:
        print(_dim(f"  last event: {_age_str(time.time() - last_ts)}"))
    if not kinds:
        print(_dim("  (no events in window)"))
        return 0

    print("  events: " + "  ".join(f"{k}={v}" for k, v in sorted(kinds.items())))

    # Thrash detection — processes that came and went quickly (<60s)
    thrash = []
    for pid, info in pid_churn.items():
        if "first_ts" in info and "gone_ts" in info:
            life = info["gone_ts"] - info["first_ts"]
            if life < 60 and (info.get("peak_gb") or 0) < 1.0:
                thrash.append((pid, life, info.get("peak_gb", 0)))
    if thrash:
        print()
        print(_red(f"  thrash ({len(thrash)} short-lived server(s)):"))
        for pid, life, peak in thrash[:10]:
            print(f"    pid={pid:<6}  lived {life:.0f}s, peaked at {peak:.2f} GB  "
                  + _dim("(died before loading — launch keeps failing)"))
        if len(thrash) > 10:
            print(_dim(f"    ... and {len(thrash) - 10} more"))

    if warn_peak:
        print()
        print(_dim("  peak RSS per pid (warn events):"))
        for pid, gb in sorted(warn_peak.items(), key=lambda kv: -kv[1])[:10]:
            print(f"    pid={pid:<6}  {_bold(f'{gb:5.1f} GB')}")
    if spikes:
        print()
        print(_yellow(f"  recent spikes ({len(spikes)}):"))
        for sp in spikes[-5:]:
            dg = sp.get('delta_gb', 0)
            rg = sp.get('rss_gb', 0)
            print(f"    {sp.get('iso','?')}  pid={str(sp.get('pid','?')):<6}  "
                  f"Δ={dg:+.2f} GB  → {rg:.1f} GB")
    if reliefs:
        print()
        print(_yellow(f"  cache-evict reliefs ({len(reliefs)}):"))
        for r in reliefs[-5:]:
            print(f"    {r.get('iso','?')}  pid={str(r.get('pid','?')):<6}  "
                  f"ok={r.get('ok')}  {_dim(str(r.get('info',''))[:80])}")
    if kills:
        print()
        print(_red(f"  forced stops ({len(kills)}):"))
        for k in kills[-5:]:
            print(f"    {k.get('iso','?')}  pid={str(k.get('pid','?')):<6}  "
                  f"{k.get('kind')}  ok={k.get('ok')}")
    return 0


def _guardian_start() -> int:
    if _guardian_is_running():
        print(_dim("guardian already running"))
        return 0
    log_path = Path.home() / ".mlx" / "logs" / "guardian-stdout.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "mlxs.scripts.mem_guardian",
             "--enforce", "--interval", "2",
             "--log-file", str(_GUARDIAN_LOG)],
            stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
    except (OSError, ValueError) as e:
        print(_red(f"guardian start failed: {e}"), file=sys.stderr)
        return 1
    print(_green(f"guardian started (pid {proc.pid})"))
    print(_dim(f"  events: {_GUARDIAN_LOG}"))
    print(_dim(f"  stdout: {log_path}"))
    return 0


def _guardian_stop() -> int:
    try:
        out = subprocess.check_output(["pgrep", "-f", "mem_guardian"], text=True).strip()
    except subprocess.CalledProcessError:
        print(_dim("guardian not running"))
        return 0
    stopped = 0
    for pid_s in out.splitlines():
        try:
            pid = int(pid_s.strip())
            os.kill(pid, 15)
            stopped += 1
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    print(_yellow(f"stopped {stopped} guardian process(es)"))
    return 0


def _guardian_tail(lines: int) -> int:
    if not _GUARDIAN_LOG.exists():
        print(_dim("no guardian log"))
        return 1
    try:
        out = subprocess.check_output(["tail", "-n", str(lines), str(_GUARDIAN_LOG)], text=True)
        print(out, end="")
    except (OSError, subprocess.CalledProcessError) as e:
        print(_red(f"tail failed: {e}"), file=sys.stderr)
        return 1
    return 0


# ─────────────────────────── memory forecast ───────────────────────────

def cmd_forecast(argv: list[str]) -> int:
    """Predict memory impact before you activate a pool or start a serve.

    Pool forecast:
      - reads the pool's drive_path size as "KV to load"
      - adds the model's estimated footprint if no server is already running
        that model
      - subtracts both from current free memory and applies a three-tier
        verdict (fits / tight / will trip OOM guard)

    Serve forecast (when the target doesn't match a registered pool):
      - looks up the alias in the model registry; uses the repo name with
        the same size heuristic `mlx serve` uses for its OOM pre-check.

    Exit code is non-zero when the projection would leave <2 GB free.
    Good for `mlx memory forecast foo && mlx pool activate foo` in scripts.
    """
    c = _cli()
    p = _pools()
    ap = argparse.ArgumentParser(prog="mlx memory forecast",
        description="Would this pool or model fit given current free memory?")
    ap.add_argument("target", help="pool NAME, pool:NAME, or serve ALIAS")
    args = ap.parse_args(argv)

    free = c._available_memory_gb()
    total = c._total_memory_gb()

    def _verdict(after: float) -> str:
        if after > 10:
            return _green("fits comfortably")
        if after > 2:
            return _yellow("tight — expect pressure")
        return _red("will trip OOM guard")

    # Pool-first: either explicit pool: prefix or a registered pool by that name
    target = args.target
    pool_name = target.removeprefix("pool:") if target.startswith("pool:") else target
    if p.exists(pool_name):
        cfg = p.read(pool_name) or {}
        drive = cfg.get("drive_path", "")
        kv_gb = 0.0
        if drive and Path(drive).exists():
            kv_gb = Path(drive).stat().st_size / 1e9
        print(_bold(_yellow("forecast: pool activate")) + f" {pool_name}")
        print(f"  free now        {_bold(f'{free:.1f}')} GB  " +
              _dim(f"(of {total:.0f})"))
        print(f"  KV to load      {_bold(f'{kv_gb:.1f}')} GB" +
              (_dim(f"  ({drive})") if drive else _dim("  (no drive file yet — cold pool)")))

        servers = c._find_servers()
        model_running = any((cfg.get("model", "") or "") == s.get("model", "") for s in servers)
        model_gb = 0.0
        if not model_running and cfg.get("model"):
            model_gb = c._parse_model_memory_gb(cfg["model"]) or 0.0
            print(f"  model to load   {_bold(f'{model_gb:.1f}')} GB  " +
                  _dim(f"(no server for {cfg['model']} — activation will spawn one)"))
        after = free - kv_gb - model_gb
        print(f"  free after      {_bold(f'{after:.1f}')} GB   {_verdict(after)}")
        return 0 if after > 2 else 1

    # Serve forecast via model registry
    from mlxs.models_registry import by_alias as _by_alias
    preset = _by_alias(target)
    repo = preset.repo if preset else target
    model_gb = c._parse_model_memory_gb(repo) or 0.0
    print(_bold(_yellow("forecast: mlx serve")) + f" {target}")
    print(f"  free now        {_bold(f'{free:.1f}')} GB  " + _dim(f"(of {total:.0f})"))
    print(f"  model est       {_bold(f'{model_gb:.1f}')} GB" +
          (_dim(f"  ({repo})") if repo else ""))
    after = free - model_gb
    print(f"  free after      {_bold(f'{after:.1f}')} GB   {_verdict(after)}")
    if model_gb == 0:
        print(_dim("  (no size estimate — repo name didn't match a known pattern)"))
    return 0 if after > 2 else 1


# ─────────────────────────── memory drive ───────────────────────────

def cmd_drive(argv: list[str]) -> int:
    """Drive mount + writability check; list pools that break if unmounted.

    Pool storage is drive-preferred (/Volumes/X10 Pro/mlx/pools) with a home
    fallback (~/.mlx/pool-kv). This command answers: is the drive mounted,
    does it have free space, is it actually writable, and which pool
    registry entries are going to fail their next save/activate if the drive
    is gone right now?

    Fill warnings:
      ≥75%  yellow
      ≥90%  red + explicit "next park may fail mid-write" note

    Exit codes:
      0 = mounted and writable
      1 = not mounted
      2 = mounted but not writable (permission / read-only)
    """
    p = _pools()
    ap = argparse.ArgumentParser(prog="mlx memory drive",
        description="Check the pool storage drive: mount, free space, writability")
    ap.parse_args(argv)

    drive_dir = p.default_drive_dir()
    drive_mount = Path("/Volumes/X10 Pro")
    home_fallback = Path.home() / ".mlx" / "pool-kv"

    print(_bold(_yellow("mlx memory drive")))
    print(f"  preferred    {drive_mount}")
    print(f"  active       {drive_dir}")
    print(f"  fallback     {home_fallback}")

    mounted = drive_mount.exists()
    pct_full = 0
    print()
    if mounted:
        try:
            out = subprocess.check_output(["df", "-h", str(drive_mount)], text=True)
            for line in out.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 5:
                    pct = parts[4].rstrip("%")
                    try:
                        pct_full = int(pct)
                    except ValueError:
                        pct_full = 0
                    fill = (_red(f"{parts[4]} full") if pct_full >= 90
                            else _yellow(f"{parts[4]} full") if pct_full >= 75
                            else _dim(f"{parts[4]} full"))
                    print(f"  {_green('mounted')}  size={parts[1]}  used={parts[2]}  "
                          f"free={_bold(parts[3])}  ({fill})")
        except (OSError, subprocess.CalledProcessError):
            print(_green("  mounted"))

        probe = drive_dir / ".mlx-write-probe"
        writable = False
        try:
            drive_dir.mkdir(parents=True, exist_ok=True)
            probe.write_text("ok")
            probe.unlink()
            writable = True
            print(_green("  writable"))
        except OSError as e:
            print(_red(f"  NOT writable: {e}"))

        if pct_full >= 90:
            print()
            print(_red(f"  ! drive is {pct_full}% full — next `pool park`/`save` "
                       f"may fail mid-write"))
            print(_dim("    consider: mlx memory heal --prune-orphans"))
        if not writable:
            return 2
    else:
        print(_red("  not mounted"))
        affected = []
        for n in p.list_pools():
            cfg = p.read(n) or {}
            dp = cfg.get("drive_path", "") or ""
            if dp and str(drive_mount) in dp:
                affected.append(n)
        if affected:
            print()
            print(_yellow(f"  pools affected ({len(affected)}): ") + ", ".join(affected))
            print(_dim("  fix: mlx memory heal --rebind-drive"))
    return 0 if mounted else 1


# ─────────────────────────── memory leak ───────────────────────────

def cmd_leak(argv: list[str]) -> int:
    """Sample RSS over a window and flag monotone growth.

    Classifier:
      LEAK    rate > 0.5 GB/h AND >60%% monotone increases AND growth > 0.2 GB
      drift   rate > 0.2 GB/h OR growth > 0.5 GB
      stable  otherwise

    All classifiers require a window of ≥30 s to avoid false positives from
    short-term noise. Use --for to override the default 60 s window. A single
    run returns non-zero iff any server was classified LEAK, so this is
    scriptable in a cron or CI context.
    """
    c = _cli()
    ap = argparse.ArgumentParser(prog="mlx memory leak",
        description="Sample server RSS over a window; classify as stable/drift/LEAK")
    ap.add_argument("--for", dest="duration", type=int, default=60,
                    help="total sampling window in seconds (default 60)")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="sample interval (default 2s)")
    ap.add_argument("--pid", type=int, default=None,
                    help="watch a specific pid (default: all MLX servers)")
    args = ap.parse_args(argv)

    servers = c._find_servers()
    if args.pid:
        servers = [s for s in servers if s["pid"] == args.pid]
    if not servers:
        print(_dim("no servers to watch"))
        return 0

    samples: dict[int, list[tuple[float, float]]] = {s["pid"]: [] for s in servers}
    start = time.time()
    print(_dim(f"sampling {len(servers)} server(s) for {args.duration}s "
               f"(interval {args.interval}s) ..."))
    try:
        while time.time() - start < args.duration:
            ts = time.time() - start
            for s in servers:
                rss = c._rss_gb(s["pid"])
                if rss > 0:
                    samples[s["pid"]].append((ts, rss))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass

    print()
    print(_bold(_yellow("mlx memory leak")) + _dim(f"  (window: {args.duration}s)"))
    any_leak = False
    for s in servers:
        pid = s["pid"]
        pts = samples[pid]
        alias = c._shortname_for(s["model"])
        if len(pts) < 3:
            print(f"  {_dim('?')} {_cyan(alias)} pid={pid}  insufficient samples")
            continue

        # Least-squares slope over (t, rss_gb)
        n = len(pts)
        sx = sum(p[0] for p in pts)
        sy = sum(p[1] for p in pts)
        sxx = sum(p[0] * p[0] for p in pts)
        sxy = sum(p[0] * p[1] for p in pts)
        denom = n * sxx - sx * sx
        slope = (n * sxy - sx * sy) / denom if denom else 0.0
        rate_gb_per_hour = slope * 3600
        initial = pts[0][1]
        final = pts[-1][1]
        growth = final - initial
        increases = sum(1 for i in range(1, len(pts)) if pts[i][1] > pts[i - 1][1] + 0.01)
        mono_pct = (increases / (len(pts) - 1)) * 100 if len(pts) > 1 else 0

        # Window duration matters: a 10 MB wiggle over 6 s extrapolates to
        # +6 GB/h, which is meaningless. Require ≥30 s of data for rate calls,
        # and require real growth (≥0.2 GB) before flagging drift.
        window_s = pts[-1][0] - pts[0][0]
        verdict = _dim("stable")
        is_leak = False
        if window_s >= 30 and rate_gb_per_hour > 0.5 and mono_pct > 60 and growth > 0.2:
            verdict = _red(f"LEAK  {rate_gb_per_hour:+.2f} GB/h, {mono_pct:.0f}% monotone")
            is_leak = True
            any_leak = True
        elif window_s >= 30 and (rate_gb_per_hour > 0.2 or abs(growth) > 0.5):
            verdict = _yellow(f"drift {rate_gb_per_hour:+.2f} GB/h")
        elif window_s < 30:
            verdict = _dim(f"stable  (window only {window_s:.0f}s — run longer to detect slow leaks)")

        mark = _red('!') if is_leak else _green('✓')
        print(f"  {mark} {_cyan(alias)} pid={pid}  "
              f"{initial:.2f} → {final:.2f} GB ({growth:+.2f})  {verdict}")

    if any_leak:
        print()
        print(_yellow("  leak detected — options:"))
        print(_dim("    mlx memory guardian start       (auto-kill at threshold)"))
        print(_dim("    mlx cache save <name>            (preserve KV before stopping)"))
        print(_dim("    mlx stop <alias>                 (stop the server)"))
        return 1
    return 0


# ─────────────────────────── memory wired ───────────────────────────

_WIRED_BASELINE = Path.home() / ".mlx" / "wired.baseline"


def cmd_wired(argv: list[str]) -> int:
    """Track wired-memory growth.

    On Apple Silicon, Metal GPU allocations live in wired memory — and they
    are *not* attributable to any single process's RSS, because the Metal
    buffers are owned by the kernel, not the Python interpreter that
    requested them. This means a leaking MLX server can bloat unified memory
    without its `ps` RSS ever reflecting the growth.

    `wired show` compares current wired against an optional user-set
    baseline (stored at ~/.mlx/wired.baseline). For each running MLX server
    it estimates "likely-wired" as (model_size_est − rss) — a rough but
    useful attribution.

    Actions:
      show       current wired + uptime + diff against baseline + per-server
                 likely-wired estimate (default)
      baseline   record current wired as the new baseline
      clear      delete the baseline
    """
    c = _cli()
    ap = argparse.ArgumentParser(prog="mlx memory wired",
        description="Wired memory (Metal GPU buffers on Apple Silicon) — track growth")
    ap.add_argument("action", nargs="?", default="show",
                    choices=("show", "baseline", "clear"),
                    help="show | baseline (snapshot for growth delta) | clear")
    args = ap.parse_args(argv)

    wired_now = _wired_gb()
    total = c._total_memory_gb()

    if args.action == "baseline":
        _WIRED_BASELINE.parent.mkdir(parents=True, exist_ok=True)
        _WIRED_BASELINE.write_text(json.dumps({"ts": time.time(), "wired_gb": wired_now}))
        print(_green(f"baseline set: {wired_now:.1f} GB wired"))
        print(_dim("  next `mlx memory wired` will show growth from this point"))
        return 0

    if args.action == "clear":
        if _WIRED_BASELINE.exists():
            _WIRED_BASELINE.unlink()
            print(_dim("baseline cleared"))
        else:
            print(_dim("no baseline to clear"))
        return 0

    print(_bold(_yellow("mlx memory wired")))
    pct = 100 * wired_now / total if total else 0
    print(f"  wired now    {_bold(f'{wired_now:.1f}')} GB  " +
          _dim(f"({pct:.0f}% of {total:.0f} GB)"))

    try:
        boot = subprocess.check_output(["sysctl", "-n", "kern.boottime"], text=True)
        m = re.search(r"sec\s*=\s*(\d+)", boot)
        if m:
            uptime_s = time.time() - int(m.group(1))
            print(_dim(f"  uptime       {uptime_s/3600:.1f} h"))
    except (OSError, subprocess.CalledProcessError):
        pass

    if _WIRED_BASELINE.exists():
        try:
            base = json.loads(_WIRED_BASELINE.read_text())
            delta = wired_now - base["wired_gb"]
            dt = time.time() - base["ts"]
            if delta > 0.5:
                delta_s = _red(f'+{delta:.1f} GB')
            elif delta < -0.1:
                delta_s = _green(f'{delta:+.1f} GB')
            else:
                delta_s = _dim(f'{delta:+.1f} GB')
            print(f"  baseline     {base['wired_gb']:.1f} GB  " +
                  _dim(f"({_age_str(dt)})"))
            print(f"  since        {delta_s}")
            if delta > 5:
                print()
                print(_yellow("  large wired growth — a server may be leaking Metal buffers"))
                print(_dim("    check: mlx memory leak --duration 60"))
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    else:
        print(_dim("  (no baseline — set one with:  mlx memory wired baseline)"))

    servers = c._find_servers()
    if servers:
        print()
        print(_dim("  MLX servers running (rss reported per-process; wired is shared):"))
        for s in servers:
            rss = c._rss_gb(s["pid"])
            est = c._parse_model_memory_gb(s["model"]) or 0
            likely_wired = max(0.0, est - rss)
            print(f"    {_cyan(c._shortname_for(s['model']).ljust(16))}"
                  f"  rss={rss:5.1f} GB  likely-wired≈{likely_wired:5.1f} GB")
    return 0


# ─────────────────────────── heal extensions ───────────────────────────
# Called from cli._cmd_memory_heal when --prune-orphans or --rebind-drive
# is passed. Lives here so the pool-audit logic stays co-located with
# cmd_pools (single source of truth for what counts as an orphan).

def heal_prune_orphans(dry: bool = False) -> int:
    """Delete orphan safetensors in pool dirs — files with no registry entry.

    Called by `mlx memory heal --prune-orphans`. Co-located here so the
    definition of "orphan" is shared with `cmd_pools` (no macOS dot-underscore
    metadata files, no files whose path appears in any pool's drive_path).

    Returns 0 on success (including "nothing to prune"). --dry prints the
    plan but does not delete.
    """
    p = _pools()
    registry_drive_paths: set[str] = set()
    for n in p.list_pools():
        cfg = p.read(n) or {}
        dp = cfg.get("drive_path", "")
        if dp:
            registry_drive_paths.add(dp)

    targets: list[Path] = []
    for d in (p.default_drive_dir(), Path.home() / ".mlx" / "pool-kv"):
        if not d.exists():
            continue
        for sf in d.glob("*.safetensors"):
            if sf.name.startswith("._"):
                continue
            if str(sf) not in registry_drive_paths:
                targets.append(sf)

    if not targets:
        print(_green("no orphan drive files — nothing to prune"))
        return 0

    total_gb = sum(t.stat().st_size for t in targets) / 1e9
    print(_bold(_yellow("prune plan:")) +
          _dim(f"  {len(targets)} file(s), {total_gb:.1f} GB"))
    for t in targets:
        sz = t.stat().st_size / 1e9
        print(f"  {_red('rm')}  {_cyan(t.name):32}  {_bold(f'{sz:.1f} GB')}  {_dim(str(t.parent))}")
    if dry:
        print(_dim("  (--dry: no action taken)"))
        return 0

    freed = 0.0
    deleted = 0
    for t in targets:
        try:
            sz = t.stat().st_size / 1e9
            t.unlink()
            freed += sz
            deleted += 1
        except OSError as e:
            print(_red(f"  cannot remove {t.name}: {e}"), file=sys.stderr)
    print()
    print(_green(f"pruned {deleted} file(s), freed {freed:.1f} GB"))
    return 0


def heal_rebind_drive(dry: bool = False) -> int:
    """Rewrite drive_path entries to the home fallback when the drive is gone.

    Called by `mlx memory heal --rebind-drive`. If /Volumes/X10 Pro is
    currently unmounted, registry entries pointing at it get their
    drive_path rewritten to ~/.mlx/pool-kv/<name>.safetensors so `pool save`
    and `pool activate` keep working.

    No-op when the drive is mounted. --dry prints the plan but doesn't
    rewrite. Does *not* move existing files — if you mount the drive back,
    you'll need to re-register or re-save the pools there.
    """
    p = _pools()
    drive_mount = Path("/Volumes/X10 Pro")
    home_fallback = Path.home() / ".mlx" / "pool-kv"

    if drive_mount.exists():
        print(_dim(f"drive {drive_mount} is mounted — no rebind needed"))
        return 0

    candidates: list[tuple[str, str, str]] = []
    for n in p.list_pools():
        cfg = p.read(n) or {}
        dp = cfg.get("drive_path", "") or ""
        if dp and str(drive_mount) in dp:
            new_path = str(home_fallback / Path(dp).name)
            candidates.append((n, dp, new_path))

    if not candidates:
        print(_dim("no pools pointing at the drive — nothing to rebind"))
        return 0

    print(_bold(_yellow("rebind plan:")) +
          _dim(f"  {len(candidates)} pool(s) → {home_fallback}"))
    for n, old, new in candidates:
        print(f"  {_cyan(n.ljust(20))}  {_dim(old)}")
        print(f"  {' '*22}    → {new}")
    if dry:
        print(_dim("  (--dry: no action taken)"))
        return 0

    home_fallback.mkdir(parents=True, exist_ok=True)
    changed = 0
    for n, _old, new in candidates:
        cfg = p.read(n) or {}
        cfg["drive_path"] = new
        p.write(n, cfg)
        changed += 1
    print(_green(f"rebound {changed} pool(s) to the home fallback"))
    print(_dim("  to restore drive paths: mount the drive and re-register pools"))
    return 0
