"""Per-stage timing."""

import time
from contextlib import contextmanager


class Timer:
    """Collects wall-clock durations (ms) per stage name.

    >>> timer = Timer()
    >>> with timer.measure("detect"):
    ...     pass
    >>> timer.mean_ms()["detect"] >= 0
    True
    """

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}

    @contextmanager
    def measure(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.samples.setdefault(name, []).append((time.perf_counter() - start) * 1000.0)

    def mean_ms(self) -> dict[str, float]:
        """Mean duration per call of each stage, in milliseconds."""
        return {k: sum(v) / len(v) for k, v in self.samples.items()}

    def reset(self) -> None:
        self.samples.clear()
