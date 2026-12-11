"""Manifest -> cache of ``crop_fas`` crops + ``manifest_crops.csv`` (PLAN.md PR4).

The crops are made with the SAME ``Cropper`` the pipeline uses at run time (config ``cropper``
section), so training sees what ``run.py`` will feed the model.

    python -m faceguard.models.liveness.train.prepare --manifest manifest.csv \
        --data-root /data/celeba_spoof --out cache/celeba --bbox-source dataset

``--bbox-source``:
  dataset   read ``<image>_BB.txt`` (CelebA-Spoof); coordinates are relative to 224 x 224
            (assumption from the dataset README: verify on a few images)
  detector  the ``detector`` of the config (use the real SCRFD once Chien delivers it)
  opencv    OpenCV Haar cascade: a TEMPORARY stand-in for self-collected images, less accurate
            than SCRFD, so rebuild the cache with ``detector`` before reporting final numbers
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from faceguard.core.interfaces import Face
from faceguard.core.registry import create, load_config
from faceguard.models import detection
from faceguard.models.liveness.train.data.manifest import COLUMNS, read_manifest

REF = 224.0  # CelebA-Spoof bounding boxes are stored for a 224 x 224 version of the image


def face_from_bbox(x1: float, y1: float, x2: float, y2: float) -> Face:
    return Face(
        bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
        kps=np.zeros((5, 2), dtype=np.float32),  # crop_fas only needs the box
        score=1.0,
    )


def dataset_face(img_path: Path, frame: np.ndarray) -> Face | None:
    bb = img_path.with_name(img_path.stem + "_BB.txt")
    if not bb.is_file():
        return None
    x, y, w, h = (float(v) for v in bb.read_text().split()[:4])
    sx, sy = frame.shape[1] / REF, frame.shape[0] / REF
    return face_from_bbox(x * sx, y * sy, (x + w) * sx, (y + h) * sy)


class OpenCVFaces:
    """Haar-cascade detector with the ``detect(frame) -> list[Face]`` contract."""

    def __init__(self) -> None:
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect(self, frame: np.ndarray) -> list[Face]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        return [face_from_bbox(x, y, x + w, y + h) for (x, y, w, h) in boxes]


def largest(faces: list[Face]) -> Face:
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def process_one(i, row, data_root, out_dir, cropper, bbox_source, detector):
    """Crop one image; return the new manifest row, or None if unreadable / no face."""
    src = Path(data_root) / row["path"]
    frame = cv2.imread(str(src))
    if frame is None:
        return None
    if bbox_source == "dataset":
        face = dataset_face(src, frame)
    else:
        faces = detector.detect(frame)
        face = largest(faces) if faces else None
    if face is None:
        return None
    crop = cropper.crop_fas(frame, face)
    rel = Path(row["dataset"]) / (row["split"] or "all") / f"{i:08d}.png"
    (Path(out_dir) / rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(out_dir) / rel), crop)  # PNG: lossless, adds no new JPEG artefacts
    return {**row, "path": rel.as_posix()}


def prepare(rows, data_root, out_dir, cropper, bbox_source, detector=None, limit=None):
    """Return (new_rows, n_skipped). New rows point to PNGs relative to ``out_dir``."""
    results = [
        process_one(i, row, data_root, out_dir, cropper, bbox_source, detector)
        for i, row in enumerate(rows[:limit])
    ]
    new_rows = [r for r in results if r is not None]
    return new_rows, len(results) - len(new_rows)


_WORKER: dict = {}


def _worker_init(config_path, bbox_source):
    cv2.setNumThreads(1)  # one OpenCV thread per process: avoid oversubscription
    cfg = load_config(config_path)
    seed = cfg.get("seed", 0)
    _WORKER["cropper"] = create(detection.CROPPER_REGISTRY, cfg["cropper"], seed)
    _WORKER["detector"] = build_detector(cfg, bbox_source)
    _WORKER["bbox_source"] = bbox_source


def _worker_job(job):
    i, row, data_root, out_dir = job
    return process_one(
        i, row, data_root, out_dir, _WORKER["cropper"], _WORKER["bbox_source"], _WORKER["detector"]
    )


def prepare_parallel(rows, data_root, out_dir, config_path, bbox_source, workers, limit=None):
    """Same result as ``prepare`` (same order) using ``workers`` processes."""
    import multiprocessing as mp

    # "spawn", not "fork": forking a process that already used OpenCV threads can deadlock
    ctx = mp.get_context("spawn")
    jobs = [(i, row, str(data_root), str(out_dir)) for i, row in enumerate(rows[:limit])]
    with ctx.Pool(workers, _worker_init, (config_path, bbox_source)) as pool:
        results = list(pool.imap(_worker_job, jobs, chunksize=64))
    new_rows = [r for r in results if r is not None]
    return new_rows, len(results) - len(new_rows)


def build_detector(cfg: dict, bbox_source: str):
    if bbox_source == "detector":
        return create(detection.REGISTRY, cfg["detector"], cfg.get("seed", 0))
    return OpenCVFaces() if bbox_source == "opencv" else None


def write_crops_manifest(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in COLUMNS} for r in rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", required=True, help="prefix of the manifest paths")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--bbox-source", choices=["dataset", "detector", "opencv"], default="detector")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="processes (Kaggle has 4 CPUs)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.bbox_source == "detector" and cfg["detector"]["name"] == "stub":
        print("WARNING: detector is 'stub' (fixed box); use --bbox-source dataset/opencv")
    rows = read_manifest(args.manifest)
    if args.workers > 1:
        new_rows, skipped = prepare_parallel(
            rows, args.data_root, args.out, args.config, args.bbox_source, args.workers, args.limit
        )
    else:
        cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], cfg.get("seed", 0))
        detector = build_detector(cfg, args.bbox_source)
        new_rows, skipped = prepare(
            rows, args.data_root, args.out, cropper, args.bbox_source, detector, args.limit
        )
    out_csv = Path(args.out) / "manifest_crops.csv"
    write_crops_manifest(new_rows, out_csv)
    print(f"wrote {len(new_rows)} crops to {args.out}; skipped (no image / no face): {skipped}")
    print(f"manifest: {out_csv}  (crop settings: {cfg['cropper']})")


if __name__ == "__main__":
    main()
