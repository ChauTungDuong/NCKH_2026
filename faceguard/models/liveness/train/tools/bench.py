"""Latency of ``OnnxFas.score`` for one door attempt (N frames) (PLAN.md PR9).

    python -m faceguard.models.liveness.train.tools.bench --weights weights/fas.onnx --frames 5

Prints median and p95 in ms per attempt and per frame. Run it on the target device, with the
same ONNX Runtime provider and thread count you will deploy; numbers from a laptop say little.
"""

import argparse
import json
import platform
import time

import numpy as np

from faceguard.models.liveness import OnnxFas


def bench(model: OnnxFas, frames: int, size: int, runs: int, warmup: int) -> dict:
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (size, size, 3), dtype=np.uint8) for _ in range(frames)]
    for _ in range(warmup):
        model.score(crops)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.score(crops)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {
        "frames": frames,
        "runs": runs,
        "median_ms_attempt": float(np.median(times)),
        "p95_ms_attempt": float(np.percentile(times, 95)),
        "median_ms_frame": float(np.median(times) / frames),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=None, help="intra-op threads (default: ORT's)")
    args = ap.parse_args(argv)

    model = OnnxFas(args.weights, input_size=args.input_size)
    if args.threads:  # rebuild the session with a fixed thread count
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        model.session = ort.InferenceSession(args.weights, opts, providers=["CPUExecutionProvider"])
    result = bench(model, args.frames, args.input_size, args.runs, args.warmup)
    result.update(
        machine=platform.machine(),
        provider=model.session.get_providers()[0],
        threads=args.threads or "default",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
