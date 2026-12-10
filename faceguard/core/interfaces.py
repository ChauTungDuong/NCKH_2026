"""Data contracts between components. Owner: Duong (leader approves any change).

Every component (detector, quality checker, cropper, liveness model, recognizer, gallery)
talks to the others ONLY through the types in this file.

Conventions
-----------
* Image: ``np.ndarray`` dtype ``uint8``, BGR channel order, shape ``(H, W, 3)``.
* ``Face.bbox``: ``np.float32 (4,)`` = ``[x1, y1, x2, y2]`` in pixels of the ORIGINAL frame.
* ``Face.kps``: ``np.float32 (5, 2)`` in InsightFace order:
  left eye, right eye, nose, left mouth corner, right mouth corner (pixels, original frame).
* ``Cropper.crop_rec``: aligned face, 112x112 BGR (input of the recognizer).
* ``Cropper.crop_fas``: wider crop around the face (scale comes from config), BGR.
* ``LivenessModel.score``: float in [0, 1], higher = more likely a real (live) face.
  It already fuses several frames.
* ``Recognizer.embed``: ``np.float32 (512,)``, L2-normalised.
* ``Gallery.search``: cosine similarity; ``Match.user_id`` is the best user (``None`` only when
  the gallery is empty); thresholding is NOT done here, see ``core/decision.py``.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

EMBED_DIM = 512
REC_SIZE = 112


class Decision(str, Enum):
    GRANTED = "GRANTED"
    DENIED_SPOOF = "DENIED_SPOOF"
    DENIED_UNKNOWN = "DENIED_UNKNOWN"
    REVIEW = "REVIEW"


@dataclass
class Face:
    bbox: np.ndarray  # float32 (4,)
    kps: np.ndarray  # float32 (5, 2)
    score: float
    track_id: int | None = None


@dataclass
class QualityResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class Match:
    user_id: str | None
    score: float  # cosine similarity of the best template
    top_k: list[tuple[str, float]] = field(default_factory=list)  # (user_id, score), best first


@runtime_checkable
class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Face]: ...


@runtime_checkable
class QualityChecker(Protocol):
    def check(self, frame: np.ndarray, face: Face) -> QualityResult: ...


@runtime_checkable
class Cropper(Protocol):
    def crop_rec(self, frame: np.ndarray, face: Face) -> np.ndarray: ...

    def crop_fas(self, frame: np.ndarray, face: Face) -> np.ndarray: ...


@runtime_checkable
class LivenessModel(Protocol):
    def score(self, crops: list[np.ndarray]) -> float: ...


@runtime_checkable
class Recognizer(Protocol):
    def embed(self, aligned: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Gallery(Protocol):
    def add(self, user_id: str, embeddings: np.ndarray) -> None: ...

    def search(self, embedding: np.ndarray, top_k: int = 5) -> Match: ...

    def save(self, path: str | Path) -> None: ...

    def load(self, path: str | Path) -> None: ...

    def __len__(self) -> int:
        """Number of enrolled users."""
        ...
