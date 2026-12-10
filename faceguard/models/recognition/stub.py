"""Stub recognizer: seeded random vectors, L2-normalised."""

import numpy as np

from faceguard.core.interfaces import EMBED_DIM


class StubRecognizer:
    """Every face maps to the SAME base vector (from ``seed``) plus a little noise.

    So an enrolled stub user matches later stub faces with high cosine (~0.95 for noise=0.3),
    which lets the whole pipeline reach GRANTED without any real model.
    """

    version = "stub-0"

    def __init__(self, seed: int = 0, noise: float = 0.3) -> None:
        self.rng = np.random.default_rng(seed)
        self.base = self._unit(self.rng.standard_normal(EMBED_DIM))
        self.noise = noise

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return (v / np.linalg.norm(v)).astype(np.float32)

    def embed(self, aligned: np.ndarray) -> np.ndarray:
        jitter = self.noise * self.rng.standard_normal(EMBED_DIM) / np.sqrt(EMBED_DIM)
        return self._unit(self.base + jitter)
