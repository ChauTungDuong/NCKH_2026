"""Build a manifest.csv from a dataset folder (PLAN.md PR4).

    # CelebA-Spoof: print + replay only, <= 20000 images per (split, type), val carved from train
    python -m faceguard.models.liveness.train.make_manifest celeba --root /data/CelebA_Spoof \
        --per-class 20000 --out manifest_celeba.csv

    # self-collected set: one identity list shared by live/print/replay
    python -m faceguard.models.liveness.train.make_manifest self --root data/raw/self_collected \
        --capture-device logitech-c920 --out manifest_self.csv

Then: ``train.prepare --manifest ... --data-root ... --out cache/...``.
"""

import argparse

from faceguard.models.liveness.train.data import celeba_spoof, self_collected, splits
from faceguard.models.liveness.train.data.manifest import summarize, write_manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    c = sub.add_parser("celeba")
    c.add_argument("--root", required=True)
    c.add_argument("--per-class", type=int, default=None, help="cap per (split, attack type)")
    c.add_argument("--val-frac", type=float, default=0.1, help="share of train identities for val")
    c.add_argument("--keep", default="print,replay", help="attack groups to keep (add 'mask')")
    s = sub.add_parser("self")
    s.add_argument("--root", required=True)
    s.add_argument("--capture-device", default="")
    s.add_argument("--ratios", default="0.6,0.2,0.2", help="train,val,test identity shares")
    for p in (c, s):
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.kind == "celeba":
        rows = celeba_spoof.build_rows(args.root, tuple(args.keep.split(",")))
        rows, leaked = splits.resolve_leakage(rows)
        if leaked:
            print(f"WARNING: {len(leaked)} identities were in several splits, kept in train:")
            print(f"  {leaked}")
        if args.per_class:
            rows = celeba_spoof.subsample(rows, args.per_class, args.seed)
        rows = splits.carve_val(rows, args.val_frac, args.seed)
    else:
        rows = self_collected.build_rows(args.root, args.capture_device)
        ratios = tuple(float(v) for v in args.ratios.split(","))
        if len(ratios) != 3 or abs(sum(ratios) - 1) > 1e-6:
            raise SystemExit("--ratios needs three numbers that sum to 1")
        rows = splits.assign_splits(rows, ratios, args.seed)
    splits.check_no_leakage(rows)
    write_manifest(rows, args.out)
    print(f"wrote {len(rows)} rows to {args.out}")
    for split, counts in sorted(summarize(rows).items()):
        print(f"  {split:6s} {counts}")


if __name__ == "__main__":
    main()
