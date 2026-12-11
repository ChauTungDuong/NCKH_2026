"""PR2: can the frequency model be exported to ONNX and quantised to INT8?

Builds a model, exports it, compares ONNX Runtime with torch, runs static INT8 quantisation
and reports how far the outputs move. Run it BEFORE spending GPU hours on training.

    python -m faceguard.models.liveness.train.tools.check_export --model effb0_freq_late
"""

import argparse
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def export_onnx(model, path: Path, size: int, opset: int = 17) -> None:
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["logit"],
        dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )


def onnx_ops(path: Path) -> Counter:
    import onnx

    return Counter(node.op_type for node in onnx.load(str(path)).graph.node)


def run(path: Path, x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"input": x})[0].reshape(len(x), -1)[:, 0]


class RandomReader:
    """Calibration data. Replace with real camera crops for any serious INT8 measurement."""

    def __init__(self, n: int, size: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.batches = [
            rng.standard_normal((1, 3, size, size)).astype(np.float32) for _ in range(n)
        ]
        self.i = 0

    def get_next(self):
        if self.i >= len(self.batches):
            return None
        self.i += 1
        return {"input": self.batches[self.i - 1]}


def quantize_int8(src: Path, dst: Path, reader) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        get_next = staticmethod(reader.get_next)

    quantize_static(
        str(src),
        str(dst),
        Reader(),
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )


def main(argv=None) -> None:
    from faceguard.models.liveness.train.models.build import MODEL_NAMES, build_model

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="effb0_freq_late", choices=MODEL_NAMES)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--freq", default=None, help="srm | haar | both (frequency models only)")
    ap.add_argument(
        "--ckpt", default=None, help="trained state_dict; without it INT8 is not meaningful"
    )
    ap.add_argument("--calib", type=int, default=16, help="calibration batches (random here)")
    ap.add_argument("--out", default=None, help="keep the .onnx files in this folder")
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    kwargs = {"freq": args.freq} if args.freq else {}
    model = build_model(args.model, pretrained=False, **kwargs)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(args.out or tmp)
        out.mkdir(parents=True, exist_ok=True)
        fp32, int8 = out / f"{args.model}.onnx", out / f"{args.model}.int8.onnx"
        export_onnx(model, fp32, args.size)

        x = np.random.default_rng(1).standard_normal((4, 3, args.size, args.size)).astype("f4")
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).reshape(len(x), -1)[:, 0].numpy()
        d_fp32 = float(np.abs(run(fp32, x) - ref).max())
        n_params = sum(p.numel() for p in model.parameters())
        print(f"model            : {args.model} ({n_params:,} params)")
        print(f"onnx operators   : {dict(sorted(onnx_ops(fp32).items()))}")
        print(f"max |onnx - torch|: {d_fp32:.2e}  ({'OK' if d_fp32 < 1e-3 else 'TOO LARGE'})")

        quantize_int8(fp32, int8, RandomReader(args.calib, args.size))
        q = run(int8, x)
        print(
            f"max |int8 - torch|: {float(np.abs(q - ref).max()):.3f}  (logit scale {ref.std():.3f})"
        )
        mb = (fp32.stat().st_size / 1e6, int8.stat().st_size / 1e6)
        print(f"size fp32 -> int8 : {mb[0]:.1f} MB -> {mb[1]:.1f} MB")
        if not args.ckpt or ref.std() < 0.05:
            print("WARNING: untrained model (logits ~ constant) -> the INT8 line says nothing yet.")
        print("note: random calibration data; use real camera crops for the numbers you report")


if __name__ == "__main__":
    main()
