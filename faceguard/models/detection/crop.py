"""Cropping: aligned crop for recognition, wider crop for anti-spoofing."""

import cv2
import numpy as np

from faceguard.core.interfaces import REC_SIZE, Face

# Standard ArcFace 112x112 landmark template (InsightFace order).
_ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class Cropper:
    def __init__(self, fas_scale: float = 2.0, fas_size: int = 224) -> None:
        self.fas_scale = fas_scale  # side of the FAS crop = fas_scale * face box side
        self.fas_size = fas_size

    def crop_rec(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Similarity-align the 5 landmarks to the ArcFace template -> 112x112 BGR."""
        m, _ = cv2.estimateAffinePartial2D(face.kps, _ARCFACE_TEMPLATE, method=cv2.LMEDS)
        if m is None:  # degenerate landmarks
            m = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
        return cv2.warpAffine(frame, m, (REC_SIZE, REC_SIZE))

    def crop_fas(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Square crop centred on the face, ``fas_scale`` x bigger, black padding outside."""
        x1, y1, x2, y2 = face.bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * self.fas_scale
        s = self.fas_size / side
        m = np.array([[s, 0, -(cx - side / 2) * s], [0, s, -(cy - side / 2) * s]], dtype=np.float64)
        return cv2.warpAffine(frame, m, (self.fas_size, self.fas_size))
