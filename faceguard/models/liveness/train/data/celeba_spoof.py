"""CelebA-Spoof -> manifest.

ASSUMED layout, written from memory of the dataset README; VERIFY on the real download:

    <root>/Data/{train,test}/<identity>/{live,spoof}/<n>.jpg  (+ <n>_BB.txt next to each image)
    <root>/metas/intra_test/{train,test}_label.json
        maps "Data/train/<id>/live/<n>.jpg" -> [44 ints]

Per-image label vector (44 entries): [0:40] face attributes, [40] spoof type, [41] illumination,
[42] environment, [43] live(0) / spoof(1). The converter cross-checks [40] against [43] and
raises on any mismatch, which catches a wrong index assumption on the first run.
"""

import json
from pathlib import Path

from faceguard.models.liveness.train.data.manifest import make_row

LABEL_SPOOF_TYPE = 40
LABEL_BINARY = 43

# spoof-type id -> name, then name -> group used as ``attack_type``
SPOOF_TYPES = {
    0: "live",
    1: "photo",
    2: "poster",
    3: "a4",
    4: "website",
    5: "upper_body_mask",
    6: "region_mask",
    7: "pc",
    8: "pad",
    9: "phone",
    10: "mask_3d",
}
GROUPS = {
    "photo": "print",
    "poster": "print",
    "a4": "print",
    "website": "print",
    "pc": "replay",
    "pad": "replay",
    "phone": "replay",
    "upper_body_mask": "mask",
    "region_mask": "mask",
    "mask_3d": "mask",
}
IN_SCOPE = ("print", "replay")  # masks are out of scope for the project (Plan NCKH.md)


def rows_from_labels(
    labels: dict[str, list[int]],
    split: str,
    keep_groups: tuple[str, ...] = IN_SCOPE,
    spoof_types: dict[int, str] | None = None,
) -> list[dict]:
    names = spoof_types or SPOOF_TYPES
    rows = []
    for rel, vec in sorted(labels.items()):
        spoof_type, binary = int(vec[LABEL_SPOOF_TYPE]), int(vec[LABEL_BINARY])
        if (spoof_type == 0) != (binary == 0):
            raise ValueError(
                f"{rel}: spoof type {spoof_type} contradicts live/spoof flag {binary}; "
                "the label indices of this download differ from the assumed ones"
            )
        parts = Path(rel).parts  # Data/<split>/<identity>/<live|spoof>/<file>
        identity = parts[2]
        if binary == 0:
            rows.append(make_row(rel, 1, "live", identity, "celeba_spoof", split=split))
            continue
        name = names.get(spoof_type, f"type{spoof_type}")
        group = GROUPS.get(name, name)
        if group in keep_groups:
            rows.append(
                make_row(rel, 0, group, identity, "celeba_spoof", pai_device=name, split=split)
            )
    return rows


def build_rows(root: str | Path, keep_groups: tuple[str, ...] = IN_SCOPE) -> list[dict]:
    root = Path(root)
    rows = []
    for split in ("train", "test"):
        meta = root / "metas" / "intra_test" / f"{split}_label.json"
        with meta.open(encoding="utf-8") as f:
            rows += rows_from_labels(json.load(f), split, keep_groups)
    return rows


def subsample(rows: list[dict], per_class: int, seed: int = 0) -> list[dict]:
    """Keep at most ``per_class`` rows per (split, attack_type), spread over many identities."""
    import random

    rng = random.Random(seed)
    buckets: dict[tuple, list[dict]] = {}
    for r in rows:
        buckets.setdefault((r["split"], r["attack_type"]), []).append(r)
    out = []
    for key in sorted(buckets):
        bucket = sorted(buckets[key], key=lambda r: r["path"])
        rng.shuffle(bucket)
        out += bucket[:per_class]
    return sorted(out, key=lambda r: r["path"])
