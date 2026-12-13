"""Face detection, quality filter and cropping. Owner: Chien.

To add a real detector: write a class with ``detect(frame) -> list[Face]`` and add one line to
``REGISTRY``. Then set ``detector: {name: <key>}`` in the config. No change in ``core/``.
"""

from faceguard.models.detection.crop import Cropper
from faceguard.models.detection.quality import BasicQuality
from faceguard.models.detection.scrfd import ScrfdDetector
from faceguard.models.detection.stub import StubDetector
from faceguard.models.detection.yunet import YuNetDetector

REGISTRY = {
    "stub": StubDetector,
    "scrfd": ScrfdDetector,
    "yunet": YuNetDetector,
}
QUALITY_REGISTRY = {"basic": BasicQuality}
CROPPER_REGISTRY = {"default": Cropper}
