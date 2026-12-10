"""Face anti-spoofing (liveness). Owner: Huy.

To add a real model: write a class with ``score(crops: list[ndarray]) -> float in [0, 1]``
(1 = live) and add one line to ``REGISTRY``. Training code goes in ``train/``.
"""

from faceguard.models.liveness.stub import StubLiveness

REGISTRY = {
    "stub": StubLiveness,
    # TODO(Huy): "mobilenet_fas": MobileNetFas, ...
}
