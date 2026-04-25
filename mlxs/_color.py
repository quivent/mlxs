"""Shared ANSI color helpers. Auto-disables when stdout is not a tty or NO_COLOR is set."""

from __future__ import annotations

import os
import sys

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if USE_COLOR else s


def bold(s):    return _c("1",  s)
def dim(s):     return _c("2",  s)
def cyan(s):    return _c("36", s)
def green(s):   return _c("32", s)
def yellow(s):  return _c("33", s)
def magenta(s): return _c("35", s)
def red(s):     return _c("31", s)
def blue(s):    return _c("34", s)


class Spinner:
    """Simple braille spinner. No-op when stdout isn't a tty."""

    FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, label: str = "thinking", stream=None):
        import sys as _sys
        self.label = label
        self.stream = stream or _sys.stdout
        self._enabled = USE_COLOR  # only when tty
        self._running = False
        self._thread = None
        self._t0 = 0.0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def set_label(self, label: str) -> None:
        """Update the label live."""
        self.label = label

    def start(self) -> None:
        if not self._enabled:
            return
        import threading as _t
        import time as _time
        self._t0 = _time.perf_counter()
        self._running = True
        self._thread = _t.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        import time as _time
        i = 0
        while self._running:
            elapsed = _time.perf_counter() - self._t0
            frame = self.FRAMES[i % len(self.FRAMES)]
            self.stream.write(f"\r\033[K{cyan(frame)} {self.label} {dim(f'{elapsed:4.1f}s')} ")
            self.stream.flush()
            i += 1
            _time.sleep(0.08)

    def stop(self) -> None:
        if not self._enabled:
            return
        self._running = False
        if self._thread:
            self._thread.join(timeout=0.3)
        self.stream.write("\r\033[K")
        self.stream.flush()


class ProgressBar:
    """Estimated-time progress bar that animates in its own thread.

    The bar fills based on elapsed / total_s, capping at 97% until stop()
    is called.  On stop(success=True) it snaps to 100% and prints elapsed.

    Usage:
        with ProgressBar("warming 4,800 tok", total_s=8.0):
            do_blocking_work()
    """

    WIDTH = 35

    def __init__(self, label: str, total_s: float, stream=None):
        import sys as _sys
        self.label = label
        self.total_s = max(total_s, 0.2)
        self.stream = stream or _sys.stdout
        self._enabled = USE_COLOR
        self._running = False
        self._thread = None
        self._t0 = 0.0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def start(self) -> None:
        if not self._enabled:
            return
        import threading as _t, time as _time
        self._t0 = _time.perf_counter()
        self._running = True
        self._thread = _t.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import time as _time
        while self._running:
            self._draw(_time.perf_counter() - self._t0)
            _time.sleep(0.1)

    def _draw(self, elapsed: float, done: bool = False) -> None:
        pct = 1.0 if done else min(elapsed / self.total_s, 0.97)
        filled = int(self.WIDTH * pct)
        bar = "█" * filled + "░" * (self.WIDTH - filled)
        remain = max(self.total_s - elapsed, 0)
        if done:
            eta = dim(f"{elapsed:.1f}s")
        elif remain > 1:
            eta = dim(f"~{remain:.0f}s")
        else:
            eta = dim(f"{elapsed:.1f}s")
        self.stream.write(
            f"\r\033[K  {cyan(bar)} {dim(f'{pct*100:.0f}%')}  {self.label}  {eta}"
        )
        self.stream.flush()

    def stop(self, success: bool = True) -> None:
        if not self._enabled:
            return
        self._running = False
        if self._thread:
            self._thread.join(timeout=0.3)
        if success:
            import time as _time
            elapsed = _time.perf_counter() - self._t0
            self._draw(elapsed, done=True)
            self.stream.write("\n")
        else:
            self.stream.write("\r\033[K")
        self.stream.flush()
