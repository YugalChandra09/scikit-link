"""Peak memory of a block of code.

With psutil installed, the resident set size of the process is sampled in a
background thread, so native allocations (LightGBM, XGBoost, CatBoost, NumPy)
count. The peak is reported above the size at the start of the block, so memory
that an earlier block freed and this one reuses is not counted: the value is a
lower bound. Without psutil, memory is not measured. :mod:`tracemalloc` is not
a fallback: it misses native allocations and slows Python-heavy pipelines (such
as pandas aggregations) far more than the others, which would bias both the
memory and the times measured in the same block.
"""

from __future__ import annotations

import gc
import importlib.util
import threading
from types import TracebackType
from typing import Any, Self

__all__ = ["MemoryMeter", "memory_tool"]

_INTERVAL_SECONDS = 0.005


def memory_tool() -> str | None:
    """``"psutil-rss"``, or ``None`` when psutil is not installed."""
    return "psutil-rss" if importlib.util.find_spec("psutil") else None


class MemoryMeter:
    """Context manager measuring peak resident memory of its block, in MiB.

    ``peak_rss_mb`` is the absolute peak and ``peak_mb`` the rise since entry.
    Both stay ``None`` when psutil is not installed.
    """

    def __init__(self) -> None:
        self.peak_mb: float | None = None
        self.peak_rss_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: Any = None
        self._base = 0
        self._peak = 0

    def _poll(self) -> None:
        while not self._stop.wait(_INTERVAL_SECONDS):
            self._peak = max(self._peak, self._process.memory_info().rss)

    def __enter__(self) -> Self:
        if memory_tool() is None:
            return self
        import psutil

        gc.collect()
        self._process = psutil.Process()
        self._base = self._peak = self._process.memory_info().rss
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._process.memory_info().rss)
        self.peak_rss_mb = self._peak / 2**20
        self.peak_mb = (self._peak - self._base) / 2**20
