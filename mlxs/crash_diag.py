"""Deeper crash evidence for silent server deaths.

Python's excepthook + signal handler catch ~everything that Python sees.
What they miss is the class of death that bypasses the interpreter:
  * SIGKILL from macOS memorystatus / jetsam
  * Metal abort() paths that never flush stderr
  * launchd sending `Killed: 9` through runningboardd / XPC

This module asks macOS's unified log what *it* thinks happened to a pid,
then attaches the evidence to the `disappeared` row so `mlx health -v`
shows an actual reason instead of "process gone".
"""
from __future__ import annotations

import re
import subprocess
from typing import Any


# Kernel / launchd signatures worth pattern-matching. Keep to the most
# reliable markers — anything noisier than this drowns out the signal.
_KILL_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("killed_9",       re.compile(r"Killed:\s*9\b", re.IGNORECASE)),
    ("sigterm",        re.compile(r"Terminated:\s*15\b", re.IGNORECASE)),
    ("sigabrt",        re.compile(r"(Abort trap|SIGABRT|signal 6)", re.IGNORECASE)),
    ("sigsegv",        re.compile(r"(Segmentation fault|SIGSEGV|signal 11)", re.IGNORECASE)),
    ("jetsam",         re.compile(r"\bjetsam\b", re.IGNORECASE)),
    ("memorystatus",   re.compile(r"\bmemorystatus\b", re.IGNORECASE)),
    ("oom_killer",     re.compile(r"(oom[-_]?killer|out of memory|low_swap)", re.IGNORECASE)),
    ("xpc_kill",       re.compile(r"scheduling cleanup.*Killed|signaled service:\s*Killed", re.IGNORECASE)),
]


def _run_log_show(pid: int, window_s: float) -> str:
    """Capture `log show --last <window>s` filtered to lines mentioning this pid.

    Uses the eventMessage predicate because that's where launchd / kernel
    write their "Killed" notifications; the process predicate would miss
    them (the pid is dead by the time launchd logs about it). We cap the
    call at 8 seconds so a slow log store doesn't block disappearance
    detection.
    """
    # Round up to whole seconds; the log tool accepts `Ns`, `Nm`, `Nh`.
    dur = max(5, int(window_s))
    pred = f'eventMessage CONTAINS[c] "{pid}"'
    try:
        proc = subprocess.run(
            ["log", "show", "--last", f"{dur}s",
             "--style", "compact", "--predicate", pred],
            capture_output=True, text=True, timeout=8,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def correlate_kernel_log(pid: int, around_ts: float,
                          window_s: float = 120.0) -> dict[str, Any]:
    """Return {summary, signatures, raw_lines} with macOS-side evidence.

    `summary` is a one-liner suitable for the disappeared row's display;
    `signatures` lists every matching pattern name so callers can
    prioritize (killed_9 > sigterm > jetsam > xpc_kill). `raw_lines` is
    the handful of log rows we matched on, truncated.

    A dict with empty/none fields comes back when the log tool was
    unavailable or the window was quiet (i.e. the process died without
    anyone reporting it — increasingly rare with this in place).
    """
    out: dict[str, Any] = {"summary": None, "signatures": [], "raw_lines": []}
    if pid <= 0:
        return out
    log_text = _run_log_show(pid, window_s)
    if not log_text:
        return out

    lines = log_text.splitlines()
    matches: list[tuple[str, str]] = []
    seen_sigs: set[str] = set()
    for line in lines:
        # `log show --style compact` lines are preceded by timestamp + type
        # + process. Only look at lines that also mention the pid, since
        # our predicate is text-containment and can match unrelated rows.
        if str(pid) not in line:
            continue
        for name, pat in _KILL_PATTERNS:
            if pat.search(line):
                matches.append((name, line.strip()))
                seen_sigs.add(name)
                break

    if not matches:
        return out

    # Build a prioritized summary. killed_9 with a jetsam/memorystatus
    # cofinding is the OS-OOM signature; SIGKILL without either is a
    # launchd / runningboardd decision.
    priority = ["killed_9", "sigabrt", "sigsegv", "sigterm",
                "jetsam", "memorystatus", "oom_killer", "xpc_kill"]
    primary = next((s for s in priority if s in seen_sigs), None)
    friendly = {
        "killed_9":      "SIGKILL from OS",
        "sigterm":       "SIGTERM",
        "sigabrt":       "SIGABRT (abort)",
        "sigsegv":       "SIGSEGV (segfault)",
        "jetsam":        "jetsam kill (memory pressure)",
        "memorystatus":  "memorystatus-triggered kill",
        "oom_killer":    "OS OOM kill",
        "xpc_kill":      "launchd/XPC killed the service",
    }.get(primary or "", "uncorrelated kernel signal")
    # When SIGKILL co-occurs with jetsam / memorystatus, that's the story.
    if primary == "killed_9" and ("jetsam" in seen_sigs or "memorystatus" in seen_sigs):
        friendly = "OS killed the process under memory pressure"

    out["summary"] = friendly
    out["signatures"] = sorted(seen_sigs)
    out["raw_lines"] = [line for _, line in matches[:8]]
    return out


# ─── system-wide fallback predicate ──────────────────────────────────────
#
# The pid-targeted predicate above misses the class of death where macOS
# itself decides to tear down the Metal context without a kill signal the
# dead process ever had the chance to log. Those show up in the system
# log under the GPU / IOMetal subsystems, attributed to WindowServer or
# kernel_task — not the pid we're asking about.
#
# This fallback scans ALL log rows in the window for Metal/GPU/wired-cap
# complaints, regardless of which pid wrote them. A hit here paired with
# a process disappearance is the smoking gun for the "silent Metal OOM"
# pattern.

_GPU_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("metal_oom",      re.compile(r"(metal.*out of memory|IOGPUMap.*(failed|cannot))", re.IGNORECASE)),
    ("wired_cap",      re.compile(r"(iogpu\.wired_limit|wired.*limit.*exceeded|wired.*throttle)", re.IGNORECASE)),
    ("gpu_restart",    re.compile(r"(gpu[- ]restart|device[- ]restart|AGXG\w+ restart)", re.IGNORECASE)),
    ("gpu_hang",       re.compile(r"(gpu.*hang|command buffer.*timed.?out|device.*lost)", re.IGNORECASE)),
    ("iometal_fault",  re.compile(r"(IOAcceler|IOGPU|AGXG\w+).*fault", re.IGNORECASE)),
    ("pressure_kill",  re.compile(r"(jetsam|memorystatus|low_swap)", re.IGNORECASE)),
]


def correlate_system_log(window_s: float = 120.0) -> dict[str, Any]:
    """Fallback: look for GPU/Metal/pressure complaints anywhere in the
    system log within `window_s` of now, without filtering by pid.

    Returns the same shape as `correlate_kernel_log` (summary, signatures,
    raw_lines). Callers use this when the pid-filtered pass came back
    empty — exactly the case the 14 llama disappearances today produced.
    """
    out: dict[str, Any] = {"summary": None, "signatures": [], "raw_lines": []}
    dur = max(5, int(window_s))
    pred = ('subsystem == "com.apple.iokit" OR '
            'subsystem == "com.apple.AGXG13G" OR '
            'subsystem BEGINSWITH "com.apple.IOAccel" OR '
            'category == "metal" OR '
            'eventMessage CONTAINS[c] "metal" OR '
            'eventMessage CONTAINS[c] "iogpu" OR '
            'eventMessage CONTAINS[c] "jetsam" OR '
            'eventMessage CONTAINS[c] "memorystatus"')
    try:
        proc = subprocess.run(
            ["log", "show", "--last", f"{dur}s",
             "--style", "compact", "--predicate", pred],
            capture_output=True, text=True, timeout=10,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return out
    if proc.returncode != 0 or not proc.stdout:
        return out

    matches: list[tuple[str, str]] = []
    seen_sigs: set[str] = set()
    for line in proc.stdout.splitlines():
        for name, pat in _GPU_PATTERNS:
            if pat.search(line):
                matches.append((name, line.strip()))
                seen_sigs.add(name)
                break

    if not matches:
        return out

    priority = ["metal_oom", "wired_cap", "gpu_restart", "gpu_hang",
                "iometal_fault", "pressure_kill"]
    primary = next((s for s in priority if s in seen_sigs), None)
    friendly = {
        "metal_oom":     "Metal heap exhausted",
        "wired_cap":     "wired-memory cap hit (iogpu.wired_limit_mb)",
        "gpu_restart":   "GPU context was restarted",
        "gpu_hang":      "GPU command buffer hung",
        "iometal_fault": "IOAccelerator/IOGPU fault",
        "pressure_kill": "jetsam-level memory pressure",
    }.get(primary or "", "GPU/Metal subsystem complaint")
    out["summary"] = friendly
    out["signatures"] = sorted(seen_sigs)
    out["raw_lines"] = [line for _, line in matches[:8]]
    return out
