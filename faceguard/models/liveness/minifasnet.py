"""MiniFASNet (Silent-Face-Anti-Spoofing, minivision-ai) exported to ONNX.

Defaults follow the original project: 80x80 BGR input, raw 0..255 pixel values (no mean/std),
3 class logits where class 1 is "real". They come from memory, so check them against the
original code with the 20-image comparison described in PLAN.md (PR3) before trusting scores.

The original model crops the face at scale 2.7 (V2) or 4.0 (V1SE): set ``cropper.fas_scale`` in
the config to the scale of the model you export.
"""

from faceguard.models.liveness.onnx_fas import OnnxFas


class MiniFasNet(OnnxFas):
    def __init__(
        self,
        weights: str = "weights/minifasnet_v2.onnx",
        input_size: int = 80,
        agg: str = "mean_logit",
        live_index: int = 1,
        providers: list[str] | None = None,
    ) -> None:
        super().__init__(
            weights=weights,
            input_size=input_size,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            channel_order="bgr",
            pixel_scale=1.0,
            agg=agg,
            output="class_logits",
            live_index=live_index,
            providers=providers,
        )
