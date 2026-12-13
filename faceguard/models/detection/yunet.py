"""OpenCV YuNet adapter. Landmark left/right refer to the image viewer."""

import cv2
import numpy as np

from faceguard.core.interfaces import Face
from faceguard.models.detection._runtime import model_version


def parse_yunet_row(
    row: np.ndarray, frame_shape: tuple[int, ...], scale: tuple[float, float] = (1.0, 1.0)
) -> Face | None:
    h, w = frame_shape[:2]
    row = np.asarray(row, dtype=np.float32)
    if row.shape != (15,) or not np.isfinite(row).all() or not 0 <= row[-1] <= 1:
        return None
    x, y, bw, bh = row[:4]
    box = np.array([[x, y], [x + bw, y + bh]], dtype=np.float32)
    box *= scale
    np.clip(box, 0, (w, h), out=box)
    if np.any(box[1] <= box[0]):
        return None
    points = row[4:14].reshape(5, 2).copy()
    points *= scale
    return Face(box.ravel(), points, float(row[-1]))


class YuNetDetector:
    def __init__(
        self,
        weights: str,
        score_thresh: float = 0.6,
        nms_thresh: float = 0.3,
        top_k: int = 5000,
        input_size: tuple[int, int] | list[int] | None = None,
    ) -> None:
        self.version = model_version(weights)
        self.input_size = tuple(input_size) if input_size else None
        if self.input_size and (len(self.input_size) != 2 or min(self.input_size) <= 0):
            raise ValueError("YuNet expects a positive width and height")
        self._detector = cv2.FaceDetectorYN.create(
            weights, "", self.input_size or (320, 320), score_thresh, nms_thresh, top_k
        )

    def detect(self, frame: np.ndarray) -> list[Face]:
        h, w = frame.shape[:2]
        iw, ih = w, h
        if self.input_size:
            ratio = min(self.input_size[0] / w, self.input_size[1] / h, 1.0)
            iw, ih = max(1, round(w * ratio)), max(1, round(h * ratio))
            if (iw, ih) != (w, h):
                frame = cv2.resize(frame, (iw, ih))
            # Keep the configured tensor size for fixed-shape YuNet exports.
            pad_w, pad_h = self.input_size[0] - iw, self.input_size[1] - ih
            frame = cv2.copyMakeBorder(frame, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT)
        self._detector.setInputSize(self.input_size or (iw, ih))
        _, rows = self._detector.detect(frame)
        if rows is None:
            return []
        faces = []
        for row in rows:
            face = parse_yunet_row(row, (h, w), (w / iw, h / ih))
            if face is not None:
                faces.append(face)
        return faces
