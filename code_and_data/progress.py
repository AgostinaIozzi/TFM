"""Dependency-free terminal progress reporting with elapsed time and ETA.

Progress goes to stderr so the normal messages on stdout stay readable when redirected. On a terminal a
single bar is redrawn in place; otherwise (log files, concurrent worker processes) one line is printed
each time another ``step_percent`` of the work is finished.
"""
from __future__ import annotations

import sys
import time
from typing import Optional

_START = time.perf_counter()


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def log(message: str) -> None:
    """Print a message prefixed with the time since the program started."""
    print(f"[{format_duration(time.perf_counter() - _START)}] {message}", flush=True)


class Progress:
    def __init__(self, label: str, total: int, interactive: Optional[bool] = None,
                 step_percent: int = 25, width: int = 20) -> None:
        self.label, self.total, self.width = label, max(int(total), 1), width
        self.step_percent = max(int(step_percent), 1)
        self.interactive = sys.stderr.isatty() if interactive is None else interactive
        self.done = 0
        self._started = time.perf_counter()
        self._last_draw = 0.0
        self._next_step = 0
        self._drawn = False

    def update(self, advance: int = 1, detail: str = "") -> None:
        self.done = min(self.done + advance, self.total)
        now = time.perf_counter()
        finished = self.done >= self.total
        if self.interactive:
            if finished or now - self._last_draw >= 0.2:
                self._last_draw = now
                self._draw(detail)
        else:
            percent = 100 * self.done // self.total
            if self.done == advance or finished or percent >= self._next_step:
                self._next_step = (percent // self.step_percent + 1) * self.step_percent
                # Log files get compact lines without the per-item detail.
                print(self._text(detail, with_detail=False), file=sys.stderr, flush=True)

    def close(self) -> None:
        """End an in-place bar with a newline (safe to call more than once)."""
        if self.interactive and self._drawn:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self._drawn = False

    def _text(self, detail: str, with_detail: bool = True) -> str:
        elapsed = time.perf_counter() - self._started
        fraction = self.done / self.total
        remaining = elapsed / self.done * (self.total - self.done) if self.done else 0.0
        filled = int(self.width * fraction)
        bar = "#" * filled + "-" * (self.width - filled)
        tail = f"done in {format_duration(elapsed)}" if self.done >= self.total else f"ETA {format_duration(remaining)}"
        line = f"{self.label:<18} {100 * fraction:3.0f}% |{bar}| {self.done}/{self.total} {tail}"
        return f"{line}  {detail}" if detail and with_detail else line

    def _draw(self, detail: str) -> None:
        text = self._text(detail)
        sys.stderr.write("\r" + text[:119].ljust(119))
        sys.stderr.flush()
        self._drawn = True
