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


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Fit an orientation-preserving 2-D similarity using Umeyama's method."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        return None
    origin, target = src.mean(axis=0), dst.mean(axis=0)
    centered = src - origin
    variance = np.sum(centered**2) / len(src)
    if variance < 1e-12:
        return None
    covariance = (dst - target).T @ centered / len(src)
    u, singular, vt = np.linalg.svd(covariance)
    if singular[0] == 0:
        return None
    signs = np.array([1.0, np.sign(np.linalg.det(u @ vt))])
    scale = (singular @ signs) / variance
    linear = scale * (u * signs) @ vt
    return np.column_stack((linear, target - linear @ origin))


class Cropper:
    def __init__(self, fas_scale: float = 2.0, fas_size: int = 224) -> None:
        self.fas_scale = fas_scale  # side of the FAS crop = fas_scale * face box side
        self.fas_size = fas_size

    def crop_rec(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Similarity-align the 5 landmarks to the ArcFace template -> 112x112 BGR."""
        m = estimate_similarity_transform(face.kps, _ARCFACE_TEMPLATE)
        if m is None:  # degenerate landmarks
            m = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
        return cv2.warpAffine(frame, m, (REC_SIZE, REC_SIZE))

    def crop_fas(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Square crop centred on the face, ``fas_scale`` x bigger, black padding outside."""
        x1, y1, x2, y2 = face.bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(float(x2 - x1), float(y2 - y1)) * self.fas_scale
        if side <= 1e-6:
            return np.zeros((self.fas_size, self.fas_size, 3), dtype=np.uint8)
        s = self.fas_size / side
        m = np.array([[s, 0, -(cx - side / 2) * s], [0, s, -(cy - side / 2) * s]], dtype=np.float64)
        return cv2.warpAffine(frame, m, (self.fas_size, self.fas_size))
