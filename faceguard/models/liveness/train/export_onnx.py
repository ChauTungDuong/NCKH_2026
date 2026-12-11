"""Checkpoint -> ONNX, checked against torch, plus the ``liveness:`` config snippet.

    python -m faceguard.models.liveness.train.export_onnx --config train/configs/b_rgb.yaml \
        --ckpt runs/b_rgb_s0/best.pt --out weights/fas_effb0_rgb.onnx
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from faceguard.models.liveness.onnx_fas import file_sha256
from faceguard.models.liveness.train.models.build import build_model
from faceguard.models.liveness.train.tools.check_export import export_onnx, run


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    size = cfg.get("input_size", 224)
    model = build_model(cfg["model"], pretrained=False, **cfg.get("model_args", {}))
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, out, size)

    x = np.random.default_rng(0).standard_normal((4, 3, size, size)).astype("f4")
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).reshape(len(x), -1)[:, 0].numpy()
    diff = float(np.abs(run(out, x) - ref).max())
    if diff > 1e-3:
        raise SystemExit(f"ONNX output differs from torch by {diff:.2e}: do not use this file")
    print(f"exported {out}  max |onnx - torch| = {diff:.1e}  sha256 {file_sha256(out)[:12]}")
    print("config snippet:")
    print(f"liveness: {{name: onnx_fas, weights: {out.as_posix()}, input_size: {size}}}")


if __name__ == "__main__":
    main()
