"""Configurable ONNX embedding model for aligned BGR crops."""

from typing import Any

import cv2
import numpy as np

from faceguard.core.interfaces import EMBED_DIM, REC_SIZE
from faceguard.models.detection._runtime import load_session


def preprocess_aligned(
    aligned: np.ndarray, input_size: int, channel_order: str, mean: float, std: float
) -> np.ndarray:
    if aligned.shape[:2] != (input_size, input_size):
        aligned = cv2.resize(aligned, (input_size, input_size))
    if channel_order == "rgb":
        aligned = aligned[:, :, ::-1]
    elif channel_order != "bgr":
        raise ValueError("channel_order must be rgb or bgr")
    img = (aligned.astype(np.float32) - mean) / std
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)


class ArcFaceOnnx:
    def __init__(
        self,
        weights: str = "",
        input_size: int = REC_SIZE,
        channel_order: str = "rgb",
        mean: float = 127.5,
        std: float = 127.5,
        providers: list[str] | None = None,
        session: Any = None,
    ) -> None:
        if channel_order not in ("rgb", "bgr"):
            raise ValueError("channel_order must be rgb or bgr")
        if std <= 0 or input_size <= 0:
            raise ValueError("input_size and std must be positive")
        if session is None:
            session, self.version = load_session(weights, providers)
        else:
            self.version = "arcface-mock"
        self.session = session
        model_input = session.get_inputs()[0]
        self.input_name = model_input.name
        batch = (getattr(model_input, "shape", None) or [1])[0]
        self.single_only = batch == 1
        self.input_size = input_size
        self.channel_order = channel_order
        self.mean = mean
        self.std = std

    def embed(self, aligned: np.ndarray) -> np.ndarray:
        return self.embed_batch([aligned])[0]

    def embed_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return one unit vector per crop, also for fixed single-image exports."""
        if not crops:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        if len(crops) > 1 and self.single_only:
            return np.stack([self.embed(crop) for crop in crops])
        blob = np.concatenate(
            [
                preprocess_aligned(crop, self.input_size, self.channel_order, self.mean, self.std)
                for crop in crops
            ]
        )
        output = self.session.run(None, {self.input_name: blob})[0]
        vectors = np.asarray(output, dtype=np.float32)
        if vectors.size != len(crops) * EMBED_DIM or (
            len(crops) > 1 and vectors.shape[0] != len(crops)
        ):
            raise ValueError(f"Expected {EMBED_DIM} features per image, got {vectors.shape}")
        vectors = vectors.reshape(len(crops), EMBED_DIM)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid embedding norm")
        return vectors / norms
