"""Simple quality filter: size, blur, brightness, face inside the frame."""

import cv2
import numpy as np

from faceguard.core.interfaces import Face, QualityResult


class BasicQuality:
    version = "basic-0"

    def __init__(
        self,
        min_face: int = 40,
        min_blur: float = 20.0,
        min_brightness: float = 40.0,
        max_brightness: float = 220.0,
    ) -> None:
        self.min_face = min_face
        self.min_blur = min_blur
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness

    def check(self, frame: np.ndarray, face: Face) -> QualityResult:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face.bbox
        reasons = []
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            reasons.append("out_of_frame")
        x1, y1 = max(int(x1), 0), max(int(y1), 0)
        x2, y2 = min(int(x2), w), min(int(y2), h)
        size = float(min(x2 - x1, y2 - y1))
        metrics = {"face_size": size, "blur": 0.0, "brightness": 0.0}
        if size > 0:
            gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            metrics["blur"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            metrics["brightness"] = float(gray.mean())
        if size < self.min_face:
            reasons.append("face_too_small")
        if size > 0 and metrics["blur"] < self.min_blur:
            reasons.append("blurry")
        if size > 0 and metrics["brightness"] < self.min_brightness:
            reasons.append("too_dark")
        if metrics["brightness"] > self.max_brightness:
            reasons.append("too_bright")
        return QualityResult(ok=not reasons, reasons=reasons, metrics=metrics)
