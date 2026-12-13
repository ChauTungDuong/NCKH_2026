"""Enroll a user: detect + crop + embed every image in a folder, add to the gallery file.

python scripts/enroll.py --user-id u001 --images path/to/folder
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from faceguard.core.registry import build_gallery, create, load_config
from faceguard.models import detection, recognition
from faceguard.sources import IMAGE_EXTS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user-id", required=True)
    ap.add_argument("--images", required=True, help="folder with face images of this user")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--check-quality", action="store_true", help="skip low-quality faces")
    ap.add_argument(
        "--duplicate-thresh", type=float, help="warn for another ID at this cosine score"
    )
    args = ap.parse_args(argv)
    if args.duplicate_thresh is not None and not -1 <= args.duplicate_thresh <= 1:
        ap.error("--duplicate-thresh must be in [-1, 1]")

    cfg = load_config(args.config)
    seed = cfg.get("seed", 0)
    detector = create(detection.REGISTRY, cfg["detector"], seed)
    quality = (
        create(detection.QUALITY_REGISTRY, cfg["quality"], seed) if args.check_quality else None
    )
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], seed)
    recognizer = create(recognition.REGISTRY, cfg["recognizer"], seed)
    gallery = build_gallery(cfg)  # loads the existing gallery file, if any
    path = Path(cfg["gallery"]["path"])

    embeddings = []
    for p in sorted(Path(args.images).iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        frame = cv2.imread(str(p))
        faces = detector.detect(frame) if frame is not None else []
        if not faces:
            print(f"skip (no face): {p.name}")
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        if quality is not None:
            result = quality.check(frame, face)
            if not result.ok:
                print(f"skip ({', '.join(result.reasons)}): {p.name}")
                continue
        vector = recognizer.embed(cropper.crop_rec(frame, face))
        if args.duplicate_thresh is not None:
            for uid, score in gallery.search(vector, top_k=2).top_k:
                if uid != args.user_id and score >= args.duplicate_thresh:
                    print(f"warning: possible duplicate of {uid} (cosine={score:.4f}): {p.name}")
                    break
        embeddings.append(vector)

    if not embeddings:
        print("no usable image, gallery unchanged")
        return 1
    gallery.add(args.user_id, np.stack(embeddings))
    gallery.save(path)
    print(f"enrolled {args.user_id}: {len(embeddings)} templates -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
