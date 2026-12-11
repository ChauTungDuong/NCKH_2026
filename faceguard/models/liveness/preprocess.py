"""Preprocessing shared by training and inference (numpy + cv2 only).

One function on purpose: the training dataset and the ONNX runtime both call ``preprocess`` so
the model sees identical tensors in both places (train/serve skew is the classic FAS bug).
"""

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess(
    crops: list[np.ndarray],
    size: int,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    channel_order: str = "rgb",
    pixel_scale: float = 255.0,
) -> np.ndarray:
    """BGR uint8 crops -> float32 ``(N, 3, size, size)``.

    Per pixel: ``(value / pixel_scale - mean) / std`` with ``mean``/``std`` given in the model's
    own channel order (``channel_order``: "rgb" swaps BGR -> RGB first, "bgr" keeps it).
    """
    if channel_order not in ("rgb", "bgr"):
        raise ValueError(f"channel_order must be 'rgb' or 'bgr', got {channel_order!r}")
    if not crops:
        raise ValueError("preprocess needs at least one crop")
    out = np.empty((len(crops), 3, size, size), dtype=np.float32)
    mean_a = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_a = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    for i, crop in enumerate(crops):
        if crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError(f"crop must have shape (H, W, 3), got {crop.shape}")
        img = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
        if channel_order == "rgb":
            img = img[:, :, ::-1]
        chw = np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32) / pixel_scale
        out[i] = (chw - mean_a) / std_a
    return out
