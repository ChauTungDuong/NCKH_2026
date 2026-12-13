"""Evaluate 1:N identification on disjoint enrollment and query CSV files."""

import argparse
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from eval.common import append_result, read_rows
from eval.metrics import choose_threshold, verification_metrics
from faceguard.core.interfaces import Cropper, Detector, Gallery, QualityChecker, Recognizer
from faceguard.core.registry import create, load_config
from faceguard.core.timing import Timer
from faceguard.models import detection, recognition
from faceguard.sources import IMAGE_EXTS, capture


def evaluate_identification(
    gallery: Gallery,
    enrolled_ids: set[str],
    embeddings: np.ndarray,
    identities: list[str],
    target_far: float = 1e-3,
) -> dict:
    """Score correct matches against unknowns. Wrong IDs always count as DIR misses."""
    if not 0 <= target_far < 1:
        raise ValueError("target_far must be in [0, 1)")
    known = hits5 = 0
    genuine, unknown = [], []
    for vector, uid in zip(embeddings, identities, strict=True):
        match = gallery.search(vector, top_k=5)
        if uid not in enrolled_ids:
            unknown.append(match.score)
            continue
        known += 1
        hits5 += int(any(candidate == uid for candidate, _ in match.top_k))
        if match.user_id == uid:
            genuine.append(match.score)

    metrics = {
        "n_known": known,
        "n_unknown": len(unknown),
        "n_wrong_id": known - len(genuine),
        "rank1": len(genuine) / known if known else None,
        "rank5": hits5 / known if known else None,
        "target_far": target_far,
        "tau_id": None,
        "delta_id": None,
        "eer": None,
        "auc": None,
        "dir_at_far": {},
        "tar_at_far": {},
    }
    if not unknown or not known:
        return metrics
    scores = np.array(genuine + unknown, dtype=float)
    labels = np.array([1] * len(genuine) + [0] * len(unknown))
    metrics["tau_id"] = choose_threshold(scores, labels, target_far, kind="far")
    for far in (1e-2, 1e-3):
        tau = choose_threshold(scores, labels, far, kind="far")
        metrics["dir_at_far"][f"{far:g}"] = float(np.sum(np.asarray(genuine) >= tau) / known)
    if genuine:
        roc = verification_metrics(scores, labels)
        metrics.update(
            eer=roc["eer"],
            auc=roc["auc"],
            tar_at_far={key: value["tar"] for key, value in roc["tar_at_far"].items()},
        )
        gap = np.percentile(genuine, 5) - np.percentile(unknown, 99)
        metrics["delta_id"] = float(abs(gap) / 2)
    return metrics


def _frames(path: Path) -> Iterator[np.ndarray]:
    if path.suffix.lower() in IMAGE_EXTS:
        image = cv2.imread(str(path))
        if image is not None:
            yield image
    else:
        for frame, _ in capture(str(path)):
            yield frame


def _embed_batch(recognizer: Recognizer, crops: list[np.ndarray]) -> np.ndarray:
    if hasattr(recognizer, "embed_batch"):
        return recognizer.embed_batch(crops)
    return np.stack([recognizer.embed(crop) for crop in crops])


@dataclass
class _Models:
    detector: Detector
    quality: QualityChecker
    cropper: Cropper
    recognizer: Recognizer


@dataclass
class _Benchmark:
    limit: int
    timer: Timer = field(default_factory=Timer)
    crops: list[np.ndarray] = field(default_factory=list)


def _crop(frame, models, timer):
    measure = timer.measure if timer is not None else nullcontext
    with measure("detect"):
        faces = models.detector.detect(frame)
    if not faces:
        return None
    face = max(faces, key=_area)
    with measure("quality"):
        result = models.quality.check(frame, face)
    if not result.ok:
        return None
    with measure("crop_rec"):
        return models.cropper.crop_rec(frame, face)


def _benchmark(crop, recognizer, gallery, timer):
    with timer.measure("embed_1"):
        vector = recognizer.embed(crop)
    with timer.measure("embed_5"):
        _embed_batch(recognizer, [crop] * 5)
    with timer.measure("gallery_search"):
        gallery.search(vector)


def _latency(timer: Timer) -> dict:
    means = timer.mean_ms()
    latency = {
        key: {
            "mean_ms": means[key],
            "p95_ms": float(np.percentile(values, 95)),
            "n": len(values),
        }
        for key, values in timer.samples.items()
    }
    if means.get("detect", 0) > 0:
        latency["estimated_idle_fps"] = 1000 / means["detect"]
    if "gallery_search" in means:
        latency["estimated_decision_ms"] = (
            5 * (means["detect"] + means["quality"] + means["crop_rec"])
            + means["embed_5"]
            + means["gallery_search"]
        )
    return latency


def _area(face):
    x1, y1, x2, y2 = face.bbox
    return (x2 - x1) * (y2 - y1)


def _samples(csv_path, root, models, pipeline, stats, bench=None):
    for row in read_rows(csv_path):
        if not row.get("path") or not row.get("identity"):
            raise ValueError(f"{csv_path} requires nonempty path and identity columns")
        if row.get("label", "1") != "1":
            stats["excluded"] += 1
            continue
        path = root / row["path"]
        image = path.suffix.lower() in IMAGE_EXTS
        crops = []
        try:
            for frame in _frames(path):
                timed = (
                    bench is not None and len(bench.timer.samples.get("detect", [])) < bench.limit
                )
                crop = _crop(frame, models, bench.timer if timed else None)
                if crop is not None:
                    if timed:
                        bench.crops.append(crop)
                    crops.append(crop)
                    if len(crops) >= pipeline["n_frames"]:
                        break
        except FileNotFoundError:
            crops = []
        if len(crops) < (1 if image else pipeline["min_frames"]):
            stats["skipped"] += 1
            continue
        vector = _embed_batch(models.recognizer, crops).mean(axis=0)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"Invalid mean embedding for {path}")
        yield row["identity"], vector / norm


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--enroll-csv", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--target-far", type=float, default=1e-3)
    parser.add_argument("--bench-frames", type=int, default=0)
    parser.add_argument("--author", default="Chien")
    parser.add_argument("--results", default="eval/results/results.csv")
    args = parser.parse_args(argv)
    if args.bench_frames < 0 or not 0 <= args.target_far < 1:
        parser.error("Expected nonnegative --bench-frames and --target-far in [0, 1)")
    cfg = load_config(args.config)
    seed = cfg["seed"]
    detector = create(detection.REGISTRY, cfg["detector"], seed)
    quality = create(detection.QUALITY_REGISTRY, cfg["quality"], seed)
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], seed)
    recognizer = create(recognition.REGISTRY, cfg["recognizer"], seed)
    # Start empty even if a deployment gallery exists on this machine.
    section = dict(cfg["gallery"])
    section.pop("path", None)
    gallery = create(recognition.GALLERY_REGISTRY, section, seed)
    inputs = (args.root, _Models(detector, quality, cropper, recognizer), cfg["pipeline"])
    enrolled = set()
    enroll_stats = {"excluded": 0, "skipped": 0}
    for uid, vector in _samples(args.enroll_csv, *inputs, enroll_stats):
        gallery.add(uid, vector)
        enrolled.add(uid)
    if not enrolled:
        parser.error("No usable enrollment samples")

    bench = _Benchmark(args.bench_frames)
    query_stats = {"excluded": 0, "skipped": 0}
    queries = list(_samples(args.query_csv, *inputs, query_stats, bench))
    if not queries:
        parser.error("No usable query samples")
    identities, vectors = zip(*queries, strict=True)
    metrics = evaluate_identification(
        gallery, enrolled, np.stack(vectors), list(identities), args.target_far
    )
    # Extra inference calls must not change the evaluation of seeded models.
    for crop in bench.crops:
        _benchmark(crop, recognizer, gallery, bench.timer)
    metrics.update(
        n_enrolled=len(enrolled),
        enrollment=enroll_stats,
        query=query_stats,
        latency=_latency(bench.timer),
    )
    append_result(
        args.results,
        author=args.author,
        component="recognition",
        model=f"{detector.version}+{recognizer.version}",
        train_data=args.enroll_csv,
        test_data=args.query_csv,
        protocol="1:N identification",
        metrics_json=metrics,
        seed=seed,
        notes=f"config={args.config}",
    )
    print(metrics)


if __name__ == "__main__":
    main()
