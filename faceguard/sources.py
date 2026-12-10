"""Frame sources. Every source yields ``(frame_bgr, t_seconds)``.

``t`` is the time of the frame: wall-clock for a webcam, ``index / fps`` for files and the
synthetic source (so replays and tests are deterministic).
"""

import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def synthetic(fps: float = 30.0, seed: int = 0, size: tuple[int, int] = (480, 640)):
    """Endless artificial frames: noisy background + a cartoon oval "face" (NOT a real face).

    Every 10th frame is blurred so the quality filter has something to reject.
    """
    rng = np.random.default_rng(seed)
    h, w = size
    gradient = np.tile(np.linspace(90, 150, w, dtype=np.float32), (h, 1))[:, :, None]
    # A small bank of noisy backgrounds (noise makes the Laplacian "sharpness" high).
    bank = [
        np.clip(gradient + rng.integers(-25, 25, (h, w, 1)), 0, 255).repeat(3, axis=2).astype("u1")
        for _ in range(8)
    ]
    i = 0
    while True:
        frame = bank[i % len(bank)].copy()
        c = (w // 2, h // 2)
        cv2.ellipse(frame, c, (int(0.17 * h), int(0.22 * h)), 0, 0, 360, (150, 170, 220), -1)
        for dx in (-0.07, 0.07):  # eyes
            cv2.circle(frame, (c[0] + int(dx * h * 2), c[1] - int(0.06 * h)), 6, (30, 30, 30), -1)
        cv2.line(
            frame,
            (c[0] - 25, c[1] + int(0.1 * h)),
            (c[0] + 25, c[1] + int(0.1 * h)),
            (60, 60, 160),
            3,
        )
        if i % 10 == 9:
            frame = cv2.GaussianBlur(frame, (31, 31), 0)
        yield frame, i / fps
        i += 1


def image_dir(path: str | Path, fps: float = 30.0) -> Iterator[tuple[np.ndarray, float]]:
    files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for i, p in enumerate(files):
        frame = cv2.imread(str(p))
        if frame is not None:
            yield frame, i / fps


def capture(device: int | str) -> Iterator[tuple[np.ndarray, float]]:
    """Webcam (int index) or video file (path)."""
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source {device!r}")
    is_file = isinstance(device, str)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame, (i / video_fps if is_file else time.monotonic())
            i += 1
    finally:
        cap.release()


def open_source(spec: str, fps: float = 30.0, seed: int = 0):
    """spec: webcam index ("0"), video path, image directory, or "synthetic"."""
    if spec == "synthetic":
        return synthetic(fps, seed)
    if spec.isdigit():
        return capture(int(spec))
    if Path(spec).is_dir():
        return image_dir(spec, fps)
    if Path(spec).is_file():
        return capture(spec)
    raise FileNotFoundError(f"source not found: {spec!r}")
