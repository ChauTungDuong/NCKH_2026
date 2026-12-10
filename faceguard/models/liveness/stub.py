"""Stub liveness model: constant or seeded-random score."""

import numpy as np


class StubLiveness:
    version = "stub-0"

    def __init__(
        self,
        mode: str = "constant",
        value: float = 0.9,
        low: float = 0.0,
        high: float = 1.0,
        seed: int = 0,
    ) -> None:
        if mode not in ("constant", "random"):
            raise ValueError(f"mode must be 'constant' or 'random', got {mode!r}")
        self.mode, self.value, self.low, self.high = mode, value, low, high
        self.rng = np.random.default_rng(seed)

    def score(self, crops: list[np.ndarray]) -> float:
        if self.mode == "constant":
            return float(self.value)
        return float(self.rng.uniform(self.low, self.high))
