"""Offline model, retrieval, evaluation and enrollment checks."""

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from eval.common import RESULT_COLUMNS
from faceguard.core.interfaces import Recognizer
from faceguard.core.registry import build_pipeline, load_config
from faceguard.models.recognition import ArcFaceOnnx, InMemoryGallery, download_weights, eval_id
from faceguard.models.recognition.arcface import preprocess_aligned
from scripts import enroll


class FakeRecSession:
    def __init__(self, batch=None):
        self.batch = batch
        self.calls = []

    def get_inputs(self):
        return [SimpleNamespace(name="image", shape=[self.batch, 3, 112, 112])]

    def run(self, names, feed):
        n = len(feed["image"])
        self.calls.append(n)
        assert self.batch is None or self.batch == n
        return [np.tile(np.arange(512), (n, 1))]


@pytest.mark.parametrize("order", ["rgb", "bgr"])
def test_preprocess(order):
    pixels = np.array([0, 64, 255])
    crop = np.full((120, 90, 3), pixels, dtype=np.uint8)
    blob = preprocess_aligned(crop, 112, order, 127.5, 127.5)
    assert blob.shape == (1, 3, 112, 112) and blob.dtype == np.float32
    assert blob.flags.c_contiguous
    expected = pixels if order == "bgr" else pixels[::-1]
    np.testing.assert_allclose(blob[0, :, 0, 0], (expected - 127.5) / 127.5)


@pytest.mark.parametrize("batch", [1, None])
def test_embeddings(frame, batch):
    session = FakeRecSession(batch)
    model = ArcFaceOnnx(session=session)
    assert isinstance(model, Recognizer) and model.version == "arcface-mock"
    vector = model.embed(frame)
    assert vector.shape == (512,) and vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1, abs=1e-5)
    vectors = model.embed_batch([frame] * 5)
    assert vectors.shape == (5, 512) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert session.calls == ([1] * 6 if batch else [1, 5])


def test_invalid_embeddings(frame, tmp_path):
    with pytest.raises(FileNotFoundError):
        ArcFaceOnnx(weights=str(tmp_path / "missing.onnx"))
    with pytest.raises(ValueError, match="channel_order"):
        ArcFaceOnnx(channel_order="invalid")
    session = FakeRecSession()
    model = ArcFaceOnnx(session=session)
    for output in [np.zeros(512), np.ones(511), np.full(512, np.nan)]:
        session.run = lambda names, feed, value=output: [value]
        with pytest.raises(ValueError):
            model.embed(frame)


@pytest.mark.parametrize("agg", ["max", "mean"])
def test_vectorized_search(agg, tmp_path):
    rng = np.random.default_rng(42)
    gallery = InMemoryGallery(agg)
    for i in range(200):
        gallery.add(str(i), rng.normal(size=(5, 512)))
    query = rng.normal(size=512).astype(np.float32)
    query /= np.linalg.norm(query)
    scores = {}
    for uid, templates in gallery.templates.items():
        centroid = templates.mean(axis=0)
        scores[uid] = (
            max(templates @ query)
            if agg == "max"
            else (centroid @ query) / np.linalg.norm(centroid)
        )
    expected = sorted(scores, key=scores.get, reverse=True)
    result = gallery.search(query, top_k=200)
    assert [uid for uid, _ in result.top_k] == expected
    np.testing.assert_allclose(
        [score for _, score in result.top_k], [scores[uid] for uid in expected], atol=1e-6
    )
    path = tmp_path / "old.npz"
    gallery.save(path)
    gallery.add("new", query)
    assert gallery.search(query).user_id == "new"
    gallery.load(path)
    assert gallery.search(query).user_id == expected[0]


def test_gallery_ties_and_zero():
    gallery = InMemoryGallery()
    for uid in ["z", "a"]:
        gallery.add(uid, np.ones(512))
    match = gallery.search(np.ones(512), top_k=0)
    assert match.user_id == "z" and match.top_k == []
    with pytest.raises(ValueError):
        gallery.add("invalid", np.zeros(512))
    with pytest.raises(ValueError):
        InMemoryGallery("unknown")


def test_presets(monkeypatch, tmp_path):
    configs = sorted(Path("faceguard/models/recognition/configs").glob("b*.yaml"))
    assert len(configs) == 4
    weights = tmp_path / "synthetic.bin"
    weights.write_bytes(b"test")

    def session(path, providers):
        assert providers == ["CPUExecutionProvider"]
        fake = FakeRecSession()
        fake.get_outputs = lambda: [None] * 9
        return fake

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=session))
    monkeypatch.setattr(cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *args: None))
    for config in configs:
        cfg = load_config(config)
        for key in ("detector", "recognizer"):
            cfg[key]["weights"] = str(weights)
        cfg["gallery"]["path"] = str(tmp_path / "empty.npz")
        pipe = build_pipeline(cfg, sinks=[])
        assert pipe.detector.version == pipe.recognizer.version == "synthetic-9f86d081"


def test_identification():
    a, b, c = np.eye(3, 512, dtype=np.float32)
    gallery = InMemoryGallery()
    gallery.add("a", a)
    gallery.add("b", b)

    def evaluate(ids):
        return eval_id.evaluate_identification(gallery, {"a", "b"}, np.stack([a, b, c]), ids)

    metrics = evaluate(["a", "b", "c"])
    assert metrics["rank1"] == metrics["auc"] == 1.0
    assert metrics["eer"] == 0.0 and 0 < metrics["tau_id"] <= 1
    assert metrics["dir_at_far"] == {"0.01": 1.0, "0.001": 1.0}
    wrong = evaluate(["b", "b", "c"])
    assert wrong["rank1"] == 0.5 and wrong["rank5"] == 1
    assert wrong["dir_at_far"]["0.001"] == 0.5
    assert evaluate(["a", "b", "a"])["tau_id"] is None
    assert evaluate(["c", "c", "c"])["rank1"] is None


def test_eval_cli(tmp_path, frame, monkeypatch):
    assert cv2.imwrite(str(tmp_path / "face.png"), frame)
    monkeypatch.setattr(eval_id, "capture", lambda _: ((frame, i) for i in range(10)))
    enroll_csv, query_csv, results = (tmp_path / x for x in ("enroll.csv", "query.csv", "out.csv"))
    enroll_csv.write_text("path,identity\nface.png,a\n")
    query_csv.write_text("path,label,identity\na.mp4,1,a\nb.mp4,1,b\nx.mp4,0,x\nmissing.png,1,c\n")
    eval_id.main(
        [
            "--config",
            "configs/default.yaml",
            "--enroll-csv",
            str(enroll_csv),
            "--query-csv",
            str(query_csv),
            "--root",
            str(tmp_path),
            "--bench-frames",
            "2",
            "--results",
            str(results),
        ]
    )
    with results.open(encoding="utf-8", newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert list(row) == RESULT_COLUMNS and row["component"] == "recognition"
    metrics = json.loads(row["metrics_json"])
    assert metrics["n_known"] == metrics["n_unknown"] == 1
    assert metrics["query"] == {"excluded": 1, "skipped": 1}
    assert metrics["latency"]["detect"]["n"] == 2
    assert metrics["latency"]["estimated_decision_ms"] > 0


def test_enroll_optional_checks(tmp_path, capsys, frame):
    cfg = load_config()
    cfg["gallery"]["path"] = str(tmp_path / "gallery.npz")
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg))
    args = ["--images", str(tmp_path), "--config", str(config), "--user-id"]
    assert cv2.imwrite(str(tmp_path / "one.png"), np.zeros_like(frame))
    assert enroll.main([*args, "a", "--check-quality"]) == 1
    assert not Path(cfg["gallery"]["path"]).exists()
    assert enroll.main([*args, "a"]) == 0
    assert cv2.imwrite(str(tmp_path / "one.png"), frame)
    assert enroll.main([*args, "b", "--check-quality", "--duplicate-thresh", "0.55"]) == 0
    assert "duplicate of a" in capsys.readouterr().out


def test_download_offline(tmp_path, monkeypatch):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("nested/model.onnx", b"model")
        archive.writestr("../unexpected", b"extra")
    content = data.getvalue()
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(download_weights.urllib.request, "urlopen", fetch)
    monkeypatch.setitem(download_weights._FILES, "model.onnx", "test.zip")
    monkeypatch.setitem(download_weights._PRESETS, "test", ["model.onnx"])
    sources = download_weights._SOURCES
    monkeypatch.setitem(sources, "test.zip", ("test", hashlib.sha256(content).hexdigest()))
    args = ["--preset", "test", "--out", str(tmp_path)]
    download_weights.main(args)
    download_weights.main(args)
    assert calls == ["test"] and not (tmp_path / "unexpected").exists()
    monkeypatch.setitem(sources, "test.zip", ("test", "bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        download_weights.main([*args, "--force"])
    assert (tmp_path / "model.onnx").read_bytes() == b"model"
