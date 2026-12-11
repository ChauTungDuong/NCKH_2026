"""INT8 post-training quantisation with REAL calibration crops (PLAN.md PR9, RQ4).

    python -m faceguard.models.liveness.train.tools.quantize --model weights/fas.onnx \
        --calib-data cache/self --out weights/fas.int8.onnx --n 300

Calibration uses bona fide crops of the ``val`` split, preprocessed with the SAME function as the
runtime. Calibrate with crops from the camera of the deployed system, not with random noise.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from faceguard.models.liveness.preprocess import IMAGENET_MEAN, IMAGENET_STD, preprocess
from faceguard.models.liveness.train.data.manifest import read_manifest


class CropReader:
    """Calibration reader: one preprocessed real crop per batch."""

    def __init__(self, tensors: list[np.ndarray], input_name: str) -> None:
        self.it = iter(tensors)
        self.name = input_name

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {self.name: x}


def load_calibration(root: Path, size: int, n: int, mean, std, channel_order: str, seed=0):
    rows = [r for r in read_manifest(root / "manifest_crops.csv") if r["split"] == "val"]
    rows = [r for r in rows if int(r["label"]) == 1]
    if not rows:
        raise SystemExit("no bona fide crops in the val split to calibrate with")
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(rows))[:n]
    out = []
    for i in pick:
        img = cv2.imread(str(root / rows[int(i)]["path"]))
        if img is not None:
            out.append(preprocess([img], size, mean, std, channel_order))
    return out


def main(argv=None) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib-data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument(
        "--format", choices=["qdq", "qoperator"], default="qdq", help="qdq for TensorRT"
    )
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[], help="node names to keep in FP32")
    ap.add_argument("--channel-order", default="rgb")
    args = ap.parse_args(argv)

    tensors = load_calibration(
        Path(args.calib_data),
        args.input_size,
        args.n,
        IMAGENET_MEAN,
        IMAGENET_STD,
        args.channel_order,
    )
    name = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    reader = CropReader(tensors, name)

    class Reader(CalibrationDataReader):
        get_next = staticmethod(reader.get_next)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        args.model,
        args.out,
        Reader(),
        quant_format=QuantFormat.QDQ if args.format == "qdq" else QuantFormat.QOperator,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8 if args.format == "qoperator" else QuantType.QInt8,
        per_channel=args.per_channel,
        nodes_to_exclude=args.exclude,
    )
    mb = (Path(args.model).stat().st_size / 1e6, Path(args.out).stat().st_size / 1e6)
    print(f"calibrated with {len(tensors)} crops; {mb[0]:.1f} MB -> {mb[1]:.1f} MB: {args.out}")
    print("next: evaluate FP32 and INT8 on the same test set with train.evaluate (P4)")


if __name__ == "__main__":
    main()
