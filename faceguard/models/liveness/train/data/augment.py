"""Augmentations on BGR uint8 crops (numpy + cv2 only, so they are testable without torch).

* ``augment``: realistic photometric / geometric jitter, applied to every training image.
* ``synthetic_attack``: turns a LIVE crop into a fake one by imitating the physical traces of a
  screen replay or a print (RESEARCH.md 3.4). Always evaluate on REAL attacks: a model can
  memorise the traces of its own simulator.
"""

import cv2
import numpy as np


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    out = img
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.7:  # scale / shift jitter: tolerate a slightly different crop at runtime
        s = rng.uniform(0.9, 1.1)
        tx, ty = rng.uniform(-0.05, 0.05, 2) * (w, h)
        m = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]])
        out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    f = out.astype(np.float32)
    f = f * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)  # contrast, brightness
    f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** rng.uniform(0.8, 1.25)  # gamma
    out = _to_u8(f)
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.3:
        out = _to_u8(out + rng.normal(0, rng.uniform(1, 6), out.shape))
    if rng.random() < 0.4:  # lower resolution then back: a farther / cheaper camera
        s = rng.uniform(0.5, 0.9)
        small = cv2.resize(out, (max(8, int(w * s)), max(8, int(h * s))))
        out = cv2.resize(small, (w, h))
    if rng.random() < 0.5:
        out = jpeg(out, rng.integers(40, 96))
    return np.ascontiguousarray(out)


def moire(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Overlay one or two crossing sinusoidal gratings (screen-pixel / sensor interference)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    layer = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.integers(1, 3))):
        theta, period = rng.uniform(0, np.pi), rng.uniform(3, 12)
        layer += np.sin(2 * np.pi * (xx * np.cos(theta) + yy * np.sin(theta)) / period)
    strength = rng.uniform(4, 18)
    out = img.astype(np.float32) + strength * layer[:, :, None] / max(1.0, layer.std() * 2)
    return _to_u8(out)


def halftone(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Print-like dot pattern: darken pixels where a rotated dot screen exceeds the brightness."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta, period = rng.uniform(0.2, 1.3), rng.uniform(3, 6)
    u = xx * np.cos(theta) + yy * np.sin(theta)
    v = -xx * np.sin(theta) + yy * np.cos(theta)
    screen = 0.5 + 0.25 * (np.cos(2 * np.pi * u / period) + np.cos(2 * np.pi * v / period))
    gray = img.astype(np.float32).mean(axis=2, keepdims=True) / 255.0
    dots = 0.82 + 0.18 * (gray > screen[:, :, None]).astype(np.float32)
    return _to_u8(img.astype(np.float32) * dots)


def glare(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Soft specular highlight, as on a glossy print or a screen."""
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    sigma = rng.uniform(0.1, 0.3) * max(h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    return _to_u8(img.astype(np.float32) + rng.uniform(30, 90) * blob[:, :, None])


def colour_shift(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Narrower gamut / different white point of a printer or a display."""
    f = img.astype(np.float32) * rng.uniform(0.85, 1.15, 3)
    gray = f.mean(axis=2, keepdims=True)
    f = gray + (f - gray) * rng.uniform(0.6, 1.1)  # desaturate
    return _to_u8(f)


ATTACK_OPS = {"moire": moire, "halftone": halftone, "glare": glare, "colour": colour_shift}
RECIPES = {
    "replay": ("moire", "colour", "glare"),
    "print": ("halftone", "colour", "glare"),
}


def synthetic_attack(img: np.ndarray, rng: np.random.Generator, kind: str | None = None):
    """Return ``(fake_image, kind)``; ``kind`` is "replay" or "print" (random if None)."""
    kind = kind or str(rng.choice(sorted(RECIPES)))
    out = img
    for name in RECIPES[kind]:
        if name == "glare" and rng.random() < 0.5:
            continue
        out = ATTACK_OPS[name](out, rng)
    out = cv2.GaussianBlur(out, (3, 3), 0) if rng.random() < 0.5 else out  # re-capture softness
    return jpeg(out, int(rng.integers(55, 92))), kind
