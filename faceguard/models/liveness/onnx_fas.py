"""ONNX Runtime liveness model: one class for every self-trained or exported FAS network.

Convention: the network maps a batch ``(N, 3, S, S)`` to a "live" score per frame. ``output``
says how to read it:

* ``logit``        ``(N,)`` or ``(N, 1)``: logit of "live"
* ``prob``         ``(N,)`` or ``(N, 1)``: probability of "live"
* ``class_logits`` ``(N, K)``: raw class logits; "live" is class ``live_index``
"""

import hashlib
from pathlib import Path

import numpy as np

from faceguard.models.liveness.aggregate import METHODS, aggregate, prob_to_logit
from faceguard.models.liveness.preprocess import IMAGENET_MEAN, IMAGENET_STD, preprocess

OUTPUTS = ("logit", "prob", "class_logits")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def live_logits(raw: np.ndarray, output: str, live_index: int = 1) -> np.ndarray:
    """Raw network output -> ``(N,)`` logits of "live" (higher = more likely a real face)."""
    raw = np.asarray(raw, dtype=np.float64)
    n = raw.shape[0]
    if output == "class_logits":
        if raw.ndim != 2 or raw.shape[1] < 2:
            raise ValueError(f"class_logits needs shape (N, K>=2), got {raw.shape}")
        # p = softmax(raw)[live]  =>  log(p / (1 - p)) = raw[live] - logsumexp(other classes)
        others = np.delete(raw, live_index, axis=1)
        m = others.max(axis=1, keepdims=True)
        log_others = m[:, 0] + np.log(np.exp(others - m).sum(axis=1))
        return raw[:, live_index] - log_others
    flat = raw.reshape(n, -1)
    if flat.shape[1] != 1:
        raise ValueError(f"{output} output must have one value per frame, got {raw.shape}")
    return flat[:, 0] if output == "logit" else prob_to_logit(flat[:, 0])


class OnnxFas:
    def __init__(
        self,
        weights: str = "weights/fas.onnx",
        input_size: int = 224,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        channel_order: str = "rgb",
        pixel_scale: float = 255.0,
        agg: str = "mean_logit",
        output: str = "logit",
        live_index: int = 1,
        providers: list[str] | None = None,
    ) -> None:
        if agg not in METHODS:
            raise ValueError(f"agg must be one of {list(METHODS)}, got {agg!r}")
        if output not in OUTPUTS:
            raise ValueError(f"output must be one of {list(OUTPUTS)}, got {output!r}")
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"liveness weights not found: {path}")
        import onnxruntime as ort  # imported here: the CI image has no onnxruntime

        self.session = ort.InferenceSession(
            str(path), providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size, self.mean, self.std = input_size, tuple(mean), tuple(std)
        self.channel_order, self.pixel_scale = channel_order, pixel_scale
        self.agg, self.output, self.live_index = agg, output, live_index
        self.version = f"{path.stem}-{file_sha256(path)[:8]}"

    def frame_logits(self, crops: list[np.ndarray]) -> np.ndarray:
        """Per-frame "live" logits ``(N,)`` (used by evaluation to fuse frames itself)."""
        x = preprocess(
            crops, self.input_size, self.mean, self.std, self.channel_order, self.pixel_scale
        )
        raw = self.session.run(None, {self.input_name: x})[0]
        return live_logits(raw, self.output, self.live_index)

    def score(self, crops: list[np.ndarray]) -> float:
        return aggregate(self.frame_logits(crops), self.agg)
