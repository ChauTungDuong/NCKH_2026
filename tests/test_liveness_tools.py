"""make_manifest CLI, INT8 quantisation and latency benchmark."""

import json

import cv2
import numpy as np
import pytest

from faceguard.models.liveness.train import make_manifest, prepare
from faceguard.models.liveness.train.data.manifest import make_row, read_manifest


def test_make_manifest_self(tmp_path):
    for kind in ("live", "print", "replay"):
        for i in range(8):
            d = tmp_path / "raw" / kind / f"p{i}"
            d.mkdir(parents=True)
            cv2.imwrite(str(d / "a.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))
    out = tmp_path / "m.csv"
    make_manifest.main(["self", "--root", str(tmp_path / "raw"), "--out", str(out)])
    rows = read_manifest(out)
    assert len(rows) == 24 and {r["split"] for r in rows} == {"train", "val", "test"}


def test_make_manifest_rejects_bad_ratios(tmp_path):
    with pytest.raises(SystemExit):
        make_manifest.main(["self", "--root", str(tmp_path), "--out", "x", "--ratios", "0.5,0.5"])


def make_val_cache(root, n=6, size=32):
    rows = []
    for i in range(n):
        rel = f"val_{i}.png"
        cv2.imwrite(
            str(root / rel), np.random.default_rng(i).integers(0, 255, (size, size, 3), np.uint8)
        )
        rows.append(make_row(rel, 1, "live", f"id{i}", "t", split="val"))
    prepare.write_crops_manifest(rows, root / "manifest_crops.csv")


def test_quantize_int8_roundtrip(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from test_liveness_runtime import make_onnx

    from faceguard.models.liveness import OnnxFas
    from faceguard.models.liveness.train.tools import quantize

    src = make_onnx(tmp_path / "m.onnx", weight=[[1.0], [0.5], [0.0]])
    cache = tmp_path / "cache"
    cache.mkdir()
    make_val_cache(cache)
    out = tmp_path / "m.int8.onnx"
    quantize.main(
        ["--model", str(src), "--calib-data", str(cache), "--out", str(out), "--input-size", "32"]
    )
    fp32, int8 = OnnxFas(str(src), input_size=32), OnnxFas(str(out), input_size=32)
    crops = [cv2.imread(str(cache / f"val_{i}.png")) for i in range(3)]
    assert np.allclose(int8.frame_logits(crops), fp32.frame_logits(crops), atol=0.3)


def test_quantize_needs_real_crops(tmp_path):
    pytest.importorskip("onnxruntime")
    from faceguard.models.liveness.train.tools import quantize

    (tmp_path / "manifest_crops.csv").write_text("path,label,attack_type,identity,dataset,"
        "capture_device,pai_device,split\n")  # fmt: skip
    with pytest.raises(SystemExit):
        quantize.load_calibration(tmp_path, 32, 10, (0, 0, 0), (1, 1, 1), "rgb")


def test_bench_reports_latency(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    from test_liveness_runtime import make_onnx

    from faceguard.models.liveness.train.tools import bench

    src = make_onnx(tmp_path / "m.onnx")
    bench.main(["--weights", str(src), "--input-size", "32", "--runs", "5", "--warmup", "1",
                "--frames", "3", "--threads", "1"])  # fmt: skip
    res = json.loads(capsys.readouterr().out)
    assert res["frames"] == 3 and res["median_ms_attempt"] > 0
    assert res["p95_ms_attempt"] >= res["median_ms_attempt"]
