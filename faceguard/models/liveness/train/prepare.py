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


def prepare(rows, data_root, out_dir, cropper, bbox_source, detector=None, limit=None):
    """Return (new_rows, n_skipped). New rows point to PNGs relative to ``out_dir``."""
    data_root, out_dir = Path(data_root), Path(out_dir)
    new_rows, skipped = [], 0
    for i, row in enumerate(rows[:limit]):
        src = data_root / row["path"]
        frame = cv2.imread(str(src))
        if frame is None:
            skipped += 1
            continue
        if bbox_source == "dataset":
            face = dataset_face(src, frame)
        else:
            faces = detector.detect(frame)
            face = largest(faces) if faces else None
        if face is None:
            skipped += 1
            continue
        crop = cropper.crop_fas(frame, face)
        rel = Path(row["dataset"]) / (row["split"] or "all") / f"{i:08d}.png"
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / rel), crop)  # PNG: lossless, adds no new JPEG artefacts
        new_rows.append({**row, "path": rel.as_posix()})
    return new_rows, skipped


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
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed = cfg.get("seed", 0)
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], seed)
    detector = None
    if args.bbox_source == "detector":
        detector = create(detection.REGISTRY, cfg["detector"], seed)
        if cfg["detector"]["name"] == "stub":
            print("WARNING: detector is 'stub' (fixed box); use --bbox-source dataset/opencv")
    elif args.bbox_source == "opencv":
        detector = OpenCVFaces()
    rows = read_manifest(args.manifest)
    new_rows, skipped = prepare(
        rows, args.data_root, args.out, cropper, args.bbox_source, detector, args.limit
    )
    out_csv = Path(args.out) / "manifest_crops.csv"
    write_crops_manifest(new_rows, out_csv)
    print(f"wrote {len(new_rows)} crops to {args.out}; skipped (no image / no face): {skipped}")
    print(f"manifest: {out_csv}  (crop settings: {cfg['cropper']})")


if __name__ == "__main__":
    main()
