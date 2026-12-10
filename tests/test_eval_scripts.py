"""The eval scripts run end to end on tiny numpy-generated images and write results.csv."""

import csv
import json

import cv2
import numpy as np

from eval import run_fas_eval, run_recog_eval
from eval.common import RESULT_COLUMNS


def make_csv(tmp_path):
    rng = np.random.default_rng(0)
    rows = [("path", "label", "attack_type", "identity")]
    for i in range(8):
        path = tmp_path / f"img{i}.png"
        cv2.imwrite(str(path), rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
        rows.append((str(path), i % 2, "" if i % 2 else "print", f"id{i % 3}"))
    csv_path = tmp_path / "data.csv"
    with csv_path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    return csv_path


def read_results(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_fas_eval(tmp_path):
    results = tmp_path / "results.csv"
    run_fas_eval.main(
        ["--csv", str(make_csv(tmp_path)), "--results", str(results), "--author", "test"]
    )
    (row,) = read_results(results)
    assert list(row) == RESULT_COLUMNS and row["component"] == "liveness"
    assert "acer" in json.loads(row["metrics_json"])


def test_recog_eval(tmp_path):
    results = tmp_path / "results.csv"
    run_recog_eval.main(["--csv", str(make_csv(tmp_path)), "--results", str(results)])
    (row,) = read_results(results)
    assert row["component"] == "recognition"
    assert "eer" in json.loads(row["metrics_json"])
