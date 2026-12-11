"""Evaluate a liveness model on cached crops and append a row to ``eval/results/results.csv``.

Differences from ``eval/run_fas_eval.py`` (which stays the quick check on raw images):
  * works on the crop cache, so the detector is not part of the result;
  * threshold chosen on a VALIDATION split of the source domain (never on the test set);
  * optional fusion of N frames per (dataset, attack type, identity) group, like a door attempt;
  * 95% confidence intervals by bootstrap over IDENTITIES (frames of one person are correlated).

    python -m faceguard.models.liveness.train.evaluate --data cache/celeba --test-data cache/self \
        --model onnx_fas --weights weights/fas.onnx --protocol P2 --author Huy
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from eval.common import append_result
from eval.metrics import choose_threshold, pad_metrics
from faceguard.models.liveness import REGISTRY
from faceguard.models.liveness.aggregate import aggregate, sigmoid
from faceguard.models.liveness.train.data.manifest import read_manifest

CI_KEYS = ("acer", "apcer_max", "bpcer", "hter", "auc")


def frame_logits(model, rows: list[dict], root: Path, batch: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(rows), batch):
        crops = []
        for r in rows[i : i + batch]:
            img = cv2.imread(str(root / r["path"]))
            if img is None:
                raise FileNotFoundError(root / r["path"])
            crops.append(img)
        out.append(model.frame_logits(crops))
    return np.concatenate(out) if out else np.zeros(0)


def fuse(rows: list[dict], logits: np.ndarray, n: int, method: str):
    """Fuse ``n`` consecutive frames of one (dataset, attack_type, identity) group.

    Returns (scores, labels, attack_types, identities). ``n=1`` keeps every frame.
    """
    if n <= 1:
        return (
            sigmoid(logits),
            np.array([int(r["label"]) for r in rows]),
            np.array([r["attack_type"] for r in rows], dtype=object),
            np.array([r["identity"] for r in rows], dtype=object),
        )
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["dataset"], r["attack_type"], r["identity"]), []).append(i)
    scores, labels, types, ids = [], [], [], []
    for (_, kind, ident), idx in sorted(groups.items()):
        idx = sorted(idx, key=lambda i: rows[i]["path"])
        for k in range(0, len(idx) - n + 1, n):  # a trailing partial window is dropped
            window = idx[k : k + n]
            scores.append(aggregate(logits[window], method))
            labels.append(int(rows[window[0]]["label"]))
            types.append(kind)
            ids.append(ident)
    return (
        np.array(scores),
        np.array(labels),
        np.array(types, dtype=object),
        np.array(ids, dtype=object),
    )


def bootstrap_ci(scores, labels, types, ids, threshold, n_boot=500, seed=0) -> dict:
    """95% percentile intervals; the resampling unit is the identity."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(ids)
    by_id = {u: np.where(ids == u)[0] for u in uniq}
    draws = {k: [] for k in CI_KEYS}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_id[u] for u in pick])
        if labels[idx].min() == labels[idx].max():
            continue  # a resample with a single class has no ACER
        m = pad_metrics(scores[idx], labels[idx], types[idx], threshold)
        for k in CI_KEYS:
            draws[k].append(m[k])
    return {
        k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for k, v in draws.items()
        if v
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, help="source-domain cache (has the val split)")
    ap.add_argument(
        "--test-data", default=None, help="cache of the target domain (P2); default: --data"
    )
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--model", default="onnx_fas", choices=["onnx_fas", "minifasnet"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument("--fuse", type=int, default=1, help="frames fused per attempt (1 = per frame)")
    ap.add_argument("--agg", default="mean_logit")
    ap.add_argument("--target-bpcer", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--results", default="eval/results/results.csv")
    ap.add_argument("--scores-out", default=None, help="save per-sample scores (CSV)")
    ap.add_argument("--author", default="unknown")
    ap.add_argument("--train-data", default="")
    ap.add_argument("--test-name", default="")
    ap.add_argument("--protocol", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    kwargs = {"weights": args.weights, "agg": args.agg}
    if args.input_size:
        kwargs["input_size"] = args.input_size
    model = REGISTRY[args.model](**kwargs)

    src, tgt = Path(args.data), Path(args.test_data or args.data)
    val_rows = [r for r in read_manifest(src / "manifest_crops.csv") if r["split"] == "val"]
    test_rows = [
        r for r in read_manifest(tgt / "manifest_crops.csv") if r["split"] == args.test_split
    ]
    if not val_rows or not test_rows:
        raise SystemExit(
            f"need rows in val ({len(val_rows)}) and {args.test_split} ({len(test_rows)})"
        )

    v_scores, v_labels, *_ = fuse(val_rows, frame_logits(model, val_rows, src), args.fuse, args.agg)
    threshold = choose_threshold(v_scores, v_labels, args.target_bpcer, kind="bpcer")
    logits = frame_logits(model, test_rows, tgt)
    scores, labels, types, ids = fuse(test_rows, logits, args.fuse, args.agg)
    metrics = pad_metrics(scores, labels, types, threshold)
    metrics["ci95"] = bootstrap_ci(scores, labels, types, ids, threshold, args.n_boot, args.seed)
    metrics.update(n_samples=int(len(scores)), n_identities=int(len(set(ids))), fuse=args.fuse)

    if args.scores_out:
        Path(args.scores_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.scores_out, "w", encoding="utf-8") as f:
            f.write("score,label,attack_type,identity\n")
            for row in zip(scores, labels, types, ids, strict=True):
                f.write(",".join(map(str, row)) + "\n")

    append_result(
        args.results,
        author=args.author,
        component="liveness",
        model=f"{args.model}:{getattr(model, 'version', args.model)}",
        train_data=args.train_data,
        test_data=args.test_name or str(tgt),
        protocol=args.protocol,
        metrics_json=metrics,
        seed=args.seed,
        notes=args.notes,
    )
    ci = metrics["ci95"]
    print(f"threshold (val, BPCER<={args.target_bpcer:.0%}): {threshold:.4f}")
    for k in CI_KEYS:
        lo_hi = ci.get(k)
        extra = f"  [{lo_hi[0]:.4f}, {lo_hi[1]:.4f}]" if lo_hi else ""
        print(f"{k:10s} {metrics[k]:.4f}{extra}")
    print("APCER per type:", {k: round(v, 4) for k, v in metrics["apcer"].items()})


if __name__ == "__main__":
    main()
