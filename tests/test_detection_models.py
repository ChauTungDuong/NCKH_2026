"""Offline tests with synthetic images, anchors and landmarks."""

from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from faceguard.core.interfaces import Detector
from faceguard.models.detection import (
    BasicQuality,
    Cropper,
    ScrfdDetector,
    StubDetector,
    YuNetDetector,
)
from faceguard.models.detection.crop import _ARCFACE_TEMPLATE, estimate_similarity_transform
from faceguard.models.detection.scrfd import nms, preprocess_scrfd
from faceguard.models.detection.yunet import parse_yunet_row


class FakeSession:
    def __init__(self, levels=3):
        anchors = 2 if levels == 3 else 1
        self.outputs = [
            np.zeros((1, (128 // (8 << level)) ** 2 * anchors, dim), np.float32)
            for dim in (1, 4, 10)
            for level in range(levels)
        ]
        self.levels = levels
        self.anchors = anchors

    def add(self, x, y, score, level=0):
        index = (y * (128 // (8 << level)) + x) * self.anchors
        self.outputs[level][0, index] = score
        self.outputs[level + self.levels][0, index] = [2, 2, 2, 2]
        self.outputs[level + 2 * self.levels][0, index] = [-1, -1, 1, -1, 0, 0, -1, 1, 1, 1]

    def get_outputs(self):
        return self.outputs

    def get_inputs(self):
        return [SimpleNamespace(name="image")]

    def run(self, names, feed):
        assert feed["image"].shape == (1, 3, 128, 128)
        return self.outputs


@pytest.mark.parametrize("shape", [(20, 40), (40, 20)])
def test_letterbox(shape):
    frame = np.full((*shape, 3), [0, 128, 255], dtype=np.uint8)
    blob, scale = preprocess_scrfd(frame, (80, 80))
    assert scale == 2 and blob.shape == (1, 3, 80, 80)
    assert blob.dtype == np.float32 and blob.flags.c_contiguous
    np.testing.assert_allclose(blob[0, :, 0, 0], (np.array([255, 128, 0]) - 127.5) / 128)
    assert (blob[0, :, -1, -1] == -127.5 / 128).all()
    assert -1 <= blob.min() < blob.max() <= 1


@pytest.mark.parametrize("levels", [3, 5])
def test_scrfd_faces(levels):
    session = FakeSession(levels)
    session.add(1, 1, 0.95)
    session.add(10, 5, 0.9)
    session.add(11, 5, 0.8)
    session.add(2, 7, 0.99, level=1)  # outside the unpadded region
    session.add(7, 2, 0.1)
    detector = ScrfdDetector(input_size=[128, 128], session=session)
    assert isinstance(detector, Detector) and detector.version == "scrfd-mock"
    frame = np.zeros((128, 256, 3), np.uint8)
    first, second = detector.detect(frame)
    np.testing.assert_allclose(first.bbox, [0, 0, 48, 48])
    np.testing.assert_allclose(second.bbox, [128, 48, 192, 112])
    assert first.score > second.score
    for face in [first, second]:
        assert face.bbox.shape == (4,) and face.bbox.dtype == np.float32
        assert face.kps.shape == (5, 2) and face.kps.dtype == np.float32
        assert face.kps[0, 0] < face.kps[1, 0] and face.kps[2, 1] < face.kps[3, 1]
        assert type(face.score) is float and face.track_id is None
    detector.max_faces = 1
    assert len(detector.detect(frame)) == 1


def test_scrfd_empty_and_invalid(frame):
    session = FakeSession()
    detector = ScrfdDetector(input_size=(128, 128), session=session)
    assert detector.detect(frame) == []
    session.outputs[-1] = np.zeros((1, 1, 4))
    with pytest.raises(ValueError, match="stride"):
        detector.detect(frame)
    session.outputs = session.outputs[:6]
    with pytest.raises(ValueError, match="landmarks"):
        ScrfdDetector(session=session)
    assert nms(np.array([[0, 0, 2, 2], [0, 0, 2, 2]]), np.array([0.8, 0.9]), 0.4) == [1]


@pytest.mark.parametrize("cls", [ScrfdDetector, YuNetDetector])
def test_missing_detector_weights(cls, tmp_path):
    with pytest.raises(FileNotFoundError):
        cls(weights=str(tmp_path / "absent.onnx"))


def test_yunet():
    row = np.array([-1, 5, 46, 50, 10, 10, 30, 10, 20, 20, 12, 30, 28, 30, 0.93])
    face = parse_yunet_row(row, (100, 100), (2, 2))
    np.testing.assert_allclose(face.bbox, [0, 10, 90, 100])
    assert face.kps[0, 0] < face.kps[1, 0] and face.kps[3, 0] < face.kps[4, 0]
    assert face.kps.dtype == face.bbox.dtype == np.float32
    assert face.score == pytest.approx(0.93)
    row[2] = 0
    assert parse_yunet_row(row, (100, 100)) is None


def test_yunet_fixed_shape(monkeypatch, tmp_path, frame):
    backend = Mock()
    monkeypatch.setattr(cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *args: backend))
    path = tmp_path / "synthetic.bin"
    path.write_bytes(b"test")
    detector = YuNetDetector(str(path), input_size=[320, 320])
    backend.detect.return_value = (
        1,
        np.array([[10, 20, 30, 40, 12, 24, 26, 24, 20, 35, 14, 46, 24, 46, 0.9]]),
    )
    (face,) = detector.detect(frame)
    backend.setInputSize.assert_called_once_with((320, 320))
    resized = backend.detect.call_args.args[0]
    assert resized.shape == (320, 320, 3) and not resized[240:].any()
    np.testing.assert_allclose(face.bbox, [20, 40, 80, 120])
    np.testing.assert_allclose(face.kps[2], [40, 70])
    backend.detect.return_value = (1, None)
    assert detector.detect(frame) == []


def test_similarity():
    src = _ARCFACE_TEMPLATE @ np.array([[1.2, -0.3], [0.3, 1.2]]) + [7, 42]
    matrix = estimate_similarity_transform(src, _ARCFACE_TEMPLATE)
    assert matrix.dtype == np.float64
    aligned = src @ matrix[:, :2].T + matrix[:, 2]
    np.testing.assert_allclose(aligned, _ARCFACE_TEMPLATE, atol=1e-4, rtol=0)


def test_degenerate_crops(frame):
    face = StubDetector().detect(frame)[0]
    cropper = Cropper(fas_size=96)
    for points in [np.zeros((5, 2)), np.arange(10).reshape(5, 2)]:
        face.kps = points
        rec = cropper.crop_rec(frame, face)
        assert rec.shape == (112, 112, 3) and rec.dtype == np.uint8
    face.bbox[:] = 0
    fas = cropper.crop_fas(frame, face)
    assert fas.shape == (96, 96, 3) and fas.dtype == np.uint8 and not fas.any()


def test_quality_and_pose(frame):
    face = StubDetector().detect(frame)[0]
    quality = BasicQuality()
    result = quality.check(frame, face)
    assert result.ok and all(type(x) is float for x in result.metrics.values())
    assert result.metrics["pitch_ratio"] == pytest.approx(0.17 / 0.37)
    face.score = 0.1
    assert "low_det_score" in quality.check(frame, face).reasons
    face.score = 1.0
    original = face.kps.copy()
    angle = np.deg2rad(35)
    c, s = np.cos(angle), np.sin(angle)
    face.kps = original @ np.array([[c, s], [-s, c]])
    assert "head_roll" in quality.check(frame, face).reasons
    face.kps = original.copy()
    face.kps[2, 0] = original[1, 0]
    assert "head_yaw" in quality.check(frame, face).reasons
    for index in [0, 3]:
        face.kps[2, 1] = original[index, 1]
        assert "head_pitch" in quality.check(frame, face).reasons
    face.kps[0] = face.kps[1]
    assert "bad_landmarks" in quality.check(frame, face).reasons
