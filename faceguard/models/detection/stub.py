"""Stub detector: always "finds" one face in the middle of the frame."""

import numpy as np

from faceguard.core.interfaces import Face

# Landmark layout inside the box, as fractions of (width, height), InsightFace order.
_KPS_REL = np.array(
    [[0.30, 0.38], [0.70, 0.38], [0.50, 0.55], [0.35, 0.75], [0.65, 0.75]], dtype=np.float32
)


class StubDetector:
    version = "stub-0"

    def __init__(self, p_no_face: float = 0.0, seed: int = 0) -> None:
        self.p_no_face = p_no_face
        self.rng = np.random.default_rng(seed)

    def detect(self, frame: np.ndarray) -> list[Face]:
        if self.rng.random() < self.p_no_face:
            return []
        h, w = frame.shape[:2]
        side = 0.45 * min(h, w)
        x1, y1 = (w - side) / 2, (h - side) / 2
        bbox = np.array([x1, y1, x1 + side, y1 + side], dtype=np.float32)
        kps = (_KPS_REL * side + np.array([x1, y1], dtype=np.float32)).astype(np.float32)
        return [Face(bbox=bbox, kps=kps, score=0.99)]
