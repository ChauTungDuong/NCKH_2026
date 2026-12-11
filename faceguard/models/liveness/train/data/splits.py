"""Split BY IDENTITY: no person may appear in two splits (RESEARCH.md 3.6 / PLAN.md PR4).

The shuffle is the same algorithm as ``data/make_splits.py`` (sorted ids, ``random.Random(seed)``)
so the same seed gives the same partition there and here.
"""

import random
from collections import defaultdict


def split_identities(
    ids: list[str], ratios: tuple[float, float, float], seed: int
) -> dict[str, list[str]]:
    ids = sorted(set(ids))
    random.Random(seed).shuffle(ids)
    n_train = round(len(ids) * ratios[0])
    n_val = round(len(ids) * ratios[1])
    return {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


def assign_splits(
    rows: list[dict], ratios: tuple[float, float, float] = (0.7, 0.1, 0.2), seed: int = 0
) -> list[dict]:
    """Fill ``split`` for every row by identity, over ALL attack types at once.

    Using one identity list for live / print / replay keeps a person's real and fake images in
    the same split (otherwise the same face could be in train as live and in test as print).
    """
    parts = split_identities([r["identity"] for r in rows], ratios, seed)
    where = {i: s for s, ids in parts.items() for i in ids}
    return [{**r, "split": where[r["identity"]]} for r in rows]


def carve_val(rows: list[dict], val_frac: float = 0.1, seed: int = 0) -> list[dict]:
    """Move a fraction of the identities of the ``train`` split into ``val`` (keeps ``test``)."""
    train_ids = sorted({r["identity"] for r in rows if r["split"] == "train"})
    random.Random(seed).shuffle(train_ids)
    val_ids = set(train_ids[: round(len(train_ids) * val_frac)])
    return [
        {**r, "split": "val"} if r["split"] == "train" and r["identity"] in val_ids else r
        for r in rows
    ]


def check_no_leakage(rows: list[dict]) -> None:
    """Raise if one (dataset, identity) sits in more than one split."""
    seen: dict[tuple, set] = defaultdict(set)
    for r in rows:
        seen[(r["dataset"], r["identity"])].add(r["split"])
    bad = {k: sorted(v) for k, v in seen.items() if len(v) > 1}
    if bad:
        sample = dict(list(bad.items())[:5])
        raise ValueError(f"{len(bad)} identities appear in several splits, e.g. {sample}")


def resolve_leakage(rows: list[dict]) -> tuple[list[dict], list[tuple[str, str]]]:
    """Drop the rows of identities found in several splits from every split but the earliest.

    "Earliest" is train < val < test, so the larger training set is kept intact. Returns the
    cleaned rows and the affected ``(dataset, identity)`` pairs. The official CelebA-Spoof
    train/test split is not perfectly disjoint (see PLAN.md), so this is needed before use.
    """
    order = {"train": 0, "val": 1, "test": 2}
    first: dict[tuple, int] = {}
    for r in rows:
        key = (r["dataset"], r["identity"])
        first[key] = min(first.get(key, 9), order[r["split"]])
    kept = [r for r in rows if order[r["split"]] == first[(r["dataset"], r["identity"])]]
    seen: dict[tuple, set] = defaultdict(set)
    for r in rows:
        seen[(r["dataset"], r["identity"])].add(r["split"])
    return kept, sorted(k for k, v in seen.items() if len(v) > 1)
