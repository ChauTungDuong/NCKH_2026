"""Face anti-spoofing (liveness). Owner: Huy.

To add a real model: write a class with ``score(crops: list[ndarray]) -> float in [0, 1]``
(1 = live) and add one line to ``REGISTRY``. Training code goes in ``train/``.

``onnx_fas`` runs any exported network that outputs a "live" logit, so a new self-trained model
needs only a new ``.onnx`` file and a config line, not new code. See README.md in this folder.
"""

from faceguard.models.liveness.minifasnet import MiniFasNet
from faceguard.models.liveness.onnx_fas import OnnxFas
from faceguard.models.liveness.stub import StubLiveness

REGISTRY = {
    "stub": StubLiveness,
    "onnx_fas": OnnxFas,
    "minifasnet": MiniFasNet,
}
