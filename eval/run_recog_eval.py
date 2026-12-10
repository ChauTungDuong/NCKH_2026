"""Evaluate a face recognizer (1:1 verification) on a CSV and append the result to results.csv.

CSV columns: path,label,identity   (label is ignored here; pairs are built from `identity`)
Genuine pair = same identity, impostor pair = different identities.

    python -m eval.run_recog_eval --csv test.csv --model stub --test-data lfw_test --author Chien
"""

import argparse

import cv2
import numpy as np

from eval.common import append_result, read_rows
from eval.metrics import verification_metrics
from faceguard.core.registry import create, load_config
from faceguard.models import detection, recognition


def embed_csv(csv_path, detector, cropper, recognizer, root=""):
    embs, ids, skipped = [], [], 0
    for row in read_rows(csv_path):
        frame = cv2.imread(root + row["path"])
        faces = detector.detect(frame) if frame is not None else []
        if not faces:
            skipped += 1
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embs.append(recognizer.embed(cropper.crop_rec(frame, face)))
        ids.append(row["identity"])
    return np.array(embs), np.array(ids), skipped


def make_pairs(ids: np.ndarray, max_pairs: int, seed: int):
    """Random pairs (i, j), i < j, up to ``max_pairs``."""
    n = len(ids)
    rng = np.random.default_rng(seed)
    if n * (n - 1) // 2 <= max_pairs:
        i, j = np.triu_indices(n, k=1)
    else:
        i, j = rng.integers(0, n, max_pairs), rng.integers(0, n, max_pairs)
        keep = i != j
        i, j = i[keep], j[keep]
    return i, j


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", help="recognizer REGISTRY name (default: from the config)")
    ap.add_argument("--root", default="")
    ap.add_argument("--max-pairs", type=int, default=20000)
    ap.add_argument("--results", default="eval/results/results.csv")
    ap.add_argument("--author", default="unknown")
    ap.add_argument("--train-data", default="")
    ap.add_argument("--test-data", default="")
    ap.add_argument("--protocol", default="1:1 verification, all/random pairs")
    ap.add_argument("--notes", default="")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed = cfg.get("seed", 0)
    section = dict(cfg["recognizer"])
    if args.model:
        section["name"] = args.model
    recognizer = create(recognition.REGISTRY, section, seed)
    detector = create(detection.REGISTRY, cfg["detector"], seed)
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], seed)

    embs, ids, skipped = embed_csv(args.csv, detector, cropper, recognizer, args.root)
    i, j = make_pairs(ids, args.max_pairs, seed)
    scores = np.sum(embs[i] * embs[j], axis=1)  # cosine (embeddings are L2-normalised)
    labels = (ids[i] == ids[j]).astype(int)
    metrics = verification_metrics(scores, labels)
    for key in ("fpr", "tpr", "thresholds"):  # keep results.csv compact
        metrics.pop(key)
    metrics.update(n_images=len(ids), n_pairs=len(scores), n_skipped_no_face=skipped)

    append_result(
        args.results,
        author=args.author,
        component="recognition",
        model=section["name"],
        train_data=args.train_data,
        test_data=args.test_data,
        protocol=args.protocol,
        metrics_json=metrics,
        seed=seed,
        notes=args.notes,
    )
    print(metrics)


if __name__ == "__main__":
    main()
