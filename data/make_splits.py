"""Split a dataset into train/val/test BY IDENTITY (no person appears in two splits).

Expected layout: <root>/<identity>/<image files>. Writes splits/train.txt, val.txt, test.txt
with one image path per line (relative to <root>).

    python data/make_splits.py --root data/raw/self_collected/live --out data/splits --seed 0
"""

import argparse
import random
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def split_identities(ids: list[str], ratios: tuple[float, float, float], seed: int):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_train = round(len(ids) * ratios[0])
    n_val = round(len(ids) * ratios[1])
    return {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST")
    )
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    ids = [p.name for p in root.iterdir() if p.is_dir()]
    if not ids:
        raise SystemExit(f"no identity folders under {root}")
    out.mkdir(parents=True, exist_ok=True)
    for name, members in split_identities(ids, tuple(args.ratios), args.seed).items():
        files = sorted(
            f.relative_to(root).as_posix()
            for ident in members
            for f in (root / ident).rglob("*")
            if f.suffix.lower() in IMAGE_EXTS
        )
        (out / f"{name}.txt").write_text("\n".join(files) + ("\n" if files else ""), "utf-8")
        print(f"{name}: {len(members)} identities, {len(files)} images")


if __name__ == "__main__":
    main()
