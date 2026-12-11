"""Unified manifest: one row per image, same columns for every dataset (RESEARCH.md 4.1).

``path,label,attack_type,identity`` are the columns ``eval.common.read_rows`` already reads
(label 1 = real, 0 = attack); the rest is extra context for analysis and for splitting.
"""

import csv
from collections import defaultdict
from pathlib import Path

COLUMNS = [
    "path",
    "label",
    "attack_type",
    "identity",
    "dataset",
    "capture_device",
    "pai_device",
    "split",
]
SPLITS = ("train", "val", "test")


def make_row(path, label, attack_type, identity, dataset, **extra) -> dict:
    row = dict.fromkeys(COLUMNS, "")
    row.update(
        path=str(path),
        label=int(label),
        attack_type="live" if int(label) == 1 else attack_type,
        identity=str(identity),
        dataset=dataset,
        **extra,
    )
    return validate_row(row)


def validate_row(row: dict) -> dict:
    if int(row["label"]) not in (0, 1):
        raise ValueError(f"label must be 0 or 1: {row}")
    if int(row["label"]) == 0 and row["attack_type"] in ("", "live"):
        raise ValueError(f"an attack row needs an attack_type: {row}")
    if row["split"] not in ("", *SPLITS):
        raise ValueError(f"split must be one of {SPLITS}: {row}")
    if not row["identity"]:
        raise ValueError(f"identity is required (splits are made by person): {row}")
    return row


def write_manifest(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: row.get(k, "") for k in COLUMNS} for row in rows)


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [validate_row(dict(r)) for r in csv.DictReader(f)]


def summarize(rows: list[dict]) -> dict:
    """Counts per split / label / attack type, for a quick sanity check in the logs."""
    out: dict = defaultdict(lambda: defaultdict(int))
    for r in rows:
        out[r["split"] or "-"][r["attack_type"]] += 1
    return {k: dict(v) for k, v in out.items()}
