"""Simple quality filter: size, blur, brightness, face inside the frame."""

import cv2
import numpy as np

from faceguard.core.interfaces import Face, QualityResult


class BasicQuality:
    version = "basic-1"

    def __init__(
        self,
        min_face: int = 40,
        min_blur: float = 20.0,
        min_brightness: float = 40.0,
        max_brightness: float = 220.0,
        min_score: float = 0.5,
        max_roll_deg: float = 25.0,
        max_yaw_ratio: float = 0.40,
        min_pitch_ratio: float = 0.15,
        max_pitch_ratio: float = 0.85,
        blur_norm_size: int | None = 112,
    ) -> None:
        self.min_face = min_face
        self.min_blur = min_blur
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_score = min_score
        self.max_roll_deg = max_roll_deg
        self.max_yaw_ratio = max_yaw_ratio
        self.min_pitch_ratio = min_pitch_ratio
        self.max_pitch_ratio = max_pitch_ratio
        self.blur_norm_size = blur_norm_size

    def _check_pose(self, kps: np.ndarray, metrics: dict[str, float]) -> list[str]:
        if kps.shape != (5, 2) or not np.isfinite(kps).all():
            return ["bad_landmarks"]
        left, right, nose, lm, rm = kps
        eyes = right - left
        distance = float(np.linalg.norm(eyes))
        if distance < 1e-3:
            return ["bad_landmarks"]
        axis = eyes / distance
        down = np.array([-axis[1], axis[0]])
        midpoint = (left + right) / 2
        height = float(((lm + rm) / 2 - midpoint) @ down)
        if height <= 1e-6 or (rm - lm) @ axis <= 0:
            return ["bad_landmarks"]
        roll = float(np.degrees(np.arctan2(eyes[1], eyes[0])))
        yaw = abs(float((nose - midpoint) @ axis)) / distance
        pitch = float((nose - midpoint) @ down) / height
        metrics.update(roll_deg=roll, yaw_ratio=yaw, pitch_ratio=pitch)
        reasons = []
        if abs(roll) > self.max_roll_deg:
            reasons.append("head_roll")
        if yaw > self.max_yaw_ratio:
            reasons.append("head_yaw")
        if not self.min_pitch_ratio <= pitch <= self.max_pitch_ratio:
            reasons.append("head_pitch")
        return reasons

    def check(self, frame: np.ndarray, face: Face) -> QualityResult:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face.bbox
        reasons = []
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            reasons.append("out_of_frame")
        x1, y1 = max(int(x1), 0), max(int(y1), 0)
        x2, y2 = min(int(x2), w), min(int(y2), h)
        size = float(min(x2 - x1, y2 - y1))
        metrics = {
            "face_size": size,
            "blur": 0.0,
            "brightness": 0.0,
            "det_score": float(face.score),
        }
        if face.score < self.min_score:
            reasons.append("low_det_score")
        reasons.extend(self._check_pose(face.kps, metrics))
        if size > 0:
            gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            metrics["brightness"] = float(gray.mean())
            if self.blur_norm_size is not None:
                gray = cv2.resize(gray, (self.blur_norm_size, self.blur_norm_size))
            metrics["blur"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if size < self.min_face:
            reasons.append("face_too_small")
        if size > 0 and metrics["blur"] < self.min_blur:
            reasons.append("blurry")
        if size > 0 and metrics["brightness"] < self.min_brightness:
            reasons.append("too_dark")
        if metrics["brightness"] > self.max_brightness:
            reasons.append("too_bright")
        return QualityResult(ok=not reasons, reasons=reasons, metrics=metrics)
