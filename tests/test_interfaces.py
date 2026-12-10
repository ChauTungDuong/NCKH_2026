import numpy as np

from faceguard.core.events import DecisionName
from faceguard.core.interfaces import (
    Cropper,
    Decision,
    Detector,
    Face,
    Gallery,
    LivenessModel,
    Match,
    QualityChecker,
    QualityResult,
    Recognizer,
)
from faceguard.models.detection import BasicQuality, StubDetector
from faceguard.models.detection import Cropper as DefaultCropper
from faceguard.models.liveness import StubLiveness
from faceguard.models.recognition import InMemoryGallery, StubRecognizer


def test_detector(frame):
    det = StubDetector()
    assert isinstance(det, Detector)
    faces = det.detect(frame)
    assert len(faces) == 1 and isinstance(faces[0], Face)
    face = faces[0]
    assert face.bbox.dtype == np.float32 and face.bbox.shape == (4,)
    assert face.kps.dtype == np.float32 and face.kps.shape == (5, 2)
    assert isinstance(face.score, float)
    assert face.track_id is None
    h, w = frame.shape[:2]
    assert 0 <= face.bbox[0] < face.bbox[2] <= w and 0 <= face.bbox[1] < face.bbox[3] <= h
    # InsightFace order: left eye is left of right eye; nose above mouth.
    assert face.kps[0, 0] < face.kps[1, 0] and face.kps[2, 1] < face.kps[3, 1]


def test_detector_no_face_probability(frame):
    assert StubDetector(p_no_face=1.0).detect(frame) == []


def test_quality(frame):
    face = StubDetector().detect(frame)[0]
    checker = BasicQuality()
    assert isinstance(checker, QualityChecker)
    result = checker.check(frame, face)
    assert isinstance(result, QualityResult) and isinstance(result.ok, bool)
    assert isinstance(result.reasons, list)
    assert all(isinstance(v, float) for v in result.metrics.values())
    dark = np.zeros_like(frame)
    assert not checker.check(dark, face).ok


def test_cropper(frame):
    face = StubDetector().detect(frame)[0]
    cropper = DefaultCropper(fas_scale=2.0, fas_size=224)
    assert isinstance(cropper, Cropper)
    rec, fas = cropper.crop_rec(frame, face), cropper.crop_fas(frame, face)
    assert rec.shape == (112, 112, 3) and rec.dtype == np.uint8
    assert fas.shape == (224, 224, 3) and fas.dtype == np.uint8


def test_liveness(frame):
    for model in (StubLiveness(mode="constant", value=0.7), StubLiveness(mode="random", seed=1)):
        assert isinstance(model, LivenessModel)
        s = model.score([frame, frame])
        assert isinstance(s, float) and 0.0 <= s <= 1.0
    assert StubLiveness(mode="constant", value=0.7).score([frame]) == 0.7


def test_liveness_random_is_seeded(frame):
    a = [StubLiveness(mode="random", seed=3).score([frame]) for _ in range(2)]
    assert a[0] == a[1]


def test_recognizer(frame):
    rec = StubRecognizer(seed=0)
    assert isinstance(rec, Recognizer)
    v = rec.embed(frame[:112, :112])
    assert v.shape == (512,) and v.dtype == np.float32
    assert abs(np.linalg.norm(v) - 1.0) < 1e-4


def test_gallery():
    gallery = InMemoryGallery()
    assert isinstance(gallery, Gallery)
    match = gallery.search(StubRecognizer().embed(None))
    assert isinstance(match, Match) and match.user_id is None


def test_decision_enum_matches_event_literal():
    assert {d.value for d in Decision} == set(DecisionName.__args__)
