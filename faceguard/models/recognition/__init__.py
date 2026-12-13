"""Face recognition (embedding) and gallery. Owner: Chien.

To add a real recognizer: write a class with ``embed(aligned_112x112_bgr) -> float32 (512,)``
(L2-normalised) and add one line to ``REGISTRY``.
"""

from faceguard.models.recognition.arcface import ArcFaceOnnx
from faceguard.models.recognition.gallery import InMemoryGallery
from faceguard.models.recognition.stub import StubRecognizer

REGISTRY = {
    "stub": StubRecognizer,
    "arcface_onnx": ArcFaceOnnx,
}
GALLERY_REGISTRY = {"memory": InMemoryGallery}
