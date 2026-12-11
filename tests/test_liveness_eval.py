"""Evaluation of the liveness model on cached crops."""

import csv
import json

import cv2
import numpy as np
import pytest

from faceguard.models.liveness.train import evaluate, prepare
from faceguard.models.liveness.train.data.manifest import make_row


def rows_for(n_ids=6, frames=4):
    rows = []
    for i in range(n_ids):
        for kind in ("live", "print", "replay"):
            for f in range(frames):
                rows.append(
                    make_row(
                        f"{kind}/{i}/{f}.png",
                        1 if kind == "live" else 0,
                        kind,
                        f"id{i}",
                        "t",
                        split="test",
                    )
                )
    return rows


def test_fuse_per_frame_and_windows():
    rows = rows_for(frames=4)
    logits = np.arange(len(rows), dtype=float) / 10 - 3
    s1, y1, t1, i1 = evaluate.fuse(rows, logits, 1, "mean_logit")
    assert len(s1) == len(rows) and set(t1) == {"live", "print", "replay"}
    s2, y2, t2, i2 = evaluate.fuse(rows, logits, 2, "mean_logit")
    assert len(s2) == len(rows) // 2 and len(i2) == len(s2)
    assert all(0.0 <= v <= 1.0 for v in s2)
    assert all((y == 1) == (t == "live") for y, t in zip(y2, t2, strict=True))
    s5, *_ = evaluate.fuse(rows, logits, 5, "mean_logit")
    assert len(s5) == 0  # groups of 4 frames cannot fill a window of 5: dropped, not padded


def test_fuse_keeps_groups_apart():
    rows = rows_for(n_ids=2, frames=2)
    logits = np.array([5.0 if r["label"] == 1 else -5.0 for r in rows])
    scores, labels, *_ = evaluate.fuse(rows, logits, 2, "mean_logit")
    assert (scores[labels == 1] > 0.99).all() and (scores[labels == 0] < 0.01).all()


def test_bootstrap_ci_perfect_and_noisy():
    rng = np.random.default_rng(0)
    ids = np.repeat([f"id{i}" for i in range(20)], 6).astype(object)
    labels = np.tile([1, 1, 1, 0, 0, 0], 20)
    types = np.where(labels == 1, "live", "print").astype(object)
    perfect = np.where(labels == 1, 0.9, 0.1)
    ci = evaluate.bootstrap_ci(perfect, labels, types, ids, 0.5, n_boot=50)
    assert ci["acer"] == [0.0, 0.0] and ci["auc"] == [1.0, 1.0]
    noisy = np.clip(perfect + rng.normal(0, 0.5, len(perfect)), 0, 1)
    ci = evaluate.bootstrap_ci(noisy, labels, types, ids, 0.5, n_boot=100)
    lo, hi = ci["acer"]
    assert 0.0 < lo < hi < 1.0  # genuinely uncertain, interval has positive width


def test_bootstrap_is_seeded():
    ids = np.repeat([f"id{i}" for i in range(10)], 4).astype(object)
    labels = np.tile([1, 1, 0, 0], 10)
    types = np.where(labels == 1, "live", "print").astype(object)
    s = np.random.default_rng(1).random(len(labels))
    a = evaluate.bootstrap_ci(s, labels, types, ids, 0.5, n_boot=30, seed=7)
    b = evaluate.bootstrap_ci(s, labels, types, ids, 0.5, n_boot=30, seed=7)
    assert a == b


def test_evaluate_main_writes_results(tmp_path):
    pytest.importorskip("onnxruntime")
    from test_liveness_runtime import make_onnx

    weights = make_onnx(
        tmp_path / "bright.onnx", weight=[[1.0], [0.0], [0.0]]
    )  # logit ~ brightness
    cache = tmp_path / "cache"
    cache.mkdir()
    rows = []
    for split, ids in (("val", range(0, 4)), ("test", range(4, 10))):
        for i in ids:
            for kind in ("live", "print", "replay"):
                for f in range(3):
                    value = 200 if kind == "live" else 60
                    img = np.full((32, 32, 3), value, dtype=np.uint8)  # no noise: deterministic
                    rel = f"{split}_{kind}_{i}_{f}.png"
                    cv2.imwrite(str(cache / rel), img)
                    rows.append(make_row(rel, kind == "live", kind, f"id{i}", "t", split=split))
    prepare.write_crops_manifest(rows, cache / "manifest_crops.csv")
    results, scores = tmp_path / "results.csv", tmp_path / "scores.csv"
    evaluate.main(
        [
            "--data", str(cache), "--weights", str(weights), "--input-size", "32",
            "--results", str(results), "--scores-out", str(scores), "--n-boot", "30",
            "--author", "test", "--protocol", "P1", "--fuse", "3",
        ]
    )  # fmt: skip
    (row,) = list(csv.DictReader(results.open()))
    m = json.loads(row["metrics_json"])
    assert row["component"] == "liveness" and row["protocol"] == "P1"
    assert m["auc"] == 1.0 and m["acer"] == 0.0 and set(m["apcer"]) == {"print", "replay"}
    assert m["n_identities"] == 6 and m["fuse"] == 3 and "ci95" in m
    assert len(scores.read_text().splitlines()) == m["n_samples"] + 1
