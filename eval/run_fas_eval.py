"""Evaluate a liveness (anti-spoofing) model on a CSV and append the result to results.csv.

CSV columns: path,label[,attack_type]   (label 1 = real / bona fide, 0 = attack)

    python -m eval.run_fas_eval --csv test.csv --model stub --test-data celeba_spoof_test \
        --val-csv val.csv --target-bpcer 0.05 --author Huy
"""

import argparse

import cv2

from eval.common import append_result, read_rows
from eval.metrics import choose_threshold, pad_metrics
from faceguard.core.registry import create, load_config
from faceguard.models import detection, liveness


def score_csv(csv_path, detector, cropper, model, root=""):
    """Return (scores, labels, attack_types, n_skipped) for every readable image with a face."""
    scores, labels, types, skipped = [], [], [], 0
    for row in read_rows(csv_path):
        frame = cv2.imread(root + row["path"])
        faces = detector.detect(frame) if frame is not None else []
        if not faces:
            skipped += 1
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        scores.append(model.score([cropper.crop_fas(frame, face)]))
        labels.append(int(row["label"]))
        types.append(row.get("attack_type") or "")
    return scores, labels, types, skipped


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", required=True, help="test set")
    ap.add_argument("--val-csv", help="validation set used to choose the threshold")
    ap.add_argument("--target-bpcer", type=float, default=0.05)
    ap.add_argument("--threshold", type=float, default=0.5, help="used when --val-csv is absent")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", help="liveness REGISTRY name (default: from the config)")
    ap.add_argument("--root", default="", help="prefix added to every path in the CSV")
    ap.add_argument("--results", default="eval/results/results.csv")
    ap.add_argument("--author", default="unknown")
    ap.add_argument("--train-data", default="")
    ap.add_argument("--test-data", default="")
    ap.add_argument("--protocol", default="")
    ap.add_argument("--notes", default="")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed = cfg.get("seed", 0)
    section = dict(cfg["liveness"])
    if args.model:
        section["name"] = args.model
    model = create(liveness.REGISTRY, section, seed)
    detector = create(detection.REGISTRY, cfg["detector"], seed)
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], seed)

    threshold = args.threshold
    if args.val_csv:
        v_scores, v_labels, _, _ = score_csv(args.val_csv, detector, cropper, model, args.root)
        threshold = choose_threshold(v_scores, v_labels, args.target_bpcer, kind="bpcer")
    scores, labels, types, skipped = score_csv(args.csv, detector, cropper, model, args.root)
    metrics = pad_metrics(scores, labels, types, threshold)
    metrics["n_samples"], metrics["n_skipped_no_face"] = len(scores), skipped

    append_result(
        args.results,
        author=args.author,
        component="liveness",
        model=section["name"],
        train_data=args.train_data,
        test_data=args.test_data,
        protocol=args.protocol,
        metrics_json=metrics,
        seed=seed,
        notes=args.notes,
    )
    print({k: v for k, v in metrics.items() if k != "apcer"}, "apcer:", metrics["apcer"])


if __name__ == "__main__":
    main()
