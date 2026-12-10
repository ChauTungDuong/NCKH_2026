"""Run the edge pipeline on a frame source. Owner: Duong.

Examples:
    python run.py --source synthetic --max-frames 300 --no-server
    python run.py --source 0 --display          # webcam
    python run.py --source clip.mp4 --config configs/default.yaml
"""

import argparse
import time
from collections import Counter, defaultdict

import cv2

from faceguard.core.events import HttpSink
from faceguard.core.pipeline import Pipeline
from faceguard.core.registry import build_pipeline, build_sinks, load_config
from faceguard.sources import open_source


def draw(frame, pipe: Pipeline) -> None:
    """Draw box, scores and decision on the frame (in place)."""
    if pipe.face is not None:
        x1, y1, x2, y2 = (int(v) for v in pipe.face.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    lines = [f"state: {pipe.state.value}"]
    ev = pipe.last_event
    if ev is not None:
        s_id = "-" if ev.s_identity is None else f"{ev.s_identity:.2f}"
        lines += [f"s_L={ev.s_liveness:.2f}  s_ID={s_id}", f"{ev.decision} user={ev.user_id}"]
    for k, text in enumerate(lines):
        cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def print_summary(counts: Counter, latency: dict, n_frames: int, seconds: float) -> None:
    print("\n=== Summary ===")
    print(f"{'decision':<16}{'events':>8}")
    for name in ("GRANTED", "DENIED_SPOOF", "DENIED_UNKNOWN", "REVIEW"):
        print(f"{name:<16}{counts.get(name, 0):>8}")
    print(f"{'total':<16}{sum(counts.values()):>8}")
    print(f"\n{'stage':<16}{'mean ms':>8}")
    for stage in ("detect", "quality", "liveness", "embed", "match"):
        vals = latency.get(stage, [])
        print(f"{stage:<16}{(sum(vals) / len(vals) if vals else 0.0):>8.3f}")
    print(f"\nframes: {n_frames}  time: {seconds:.2f}s  FPS: {n_frames / max(seconds, 1e-9):.1f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--source", default="synthetic", help="webcam index | video | image dir | synthetic"
    )
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--display", action="store_true", help="show an OpenCV window")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-server", action="store_true", help="do not send events to the server")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    pipe = build_pipeline(cfg, sinks=build_sinks(cfg, no_server=args.no_server))
    max_frames = args.max_frames
    if max_frames is None and args.source == "synthetic":
        max_frames = 300  # synthetic is endless
    if len(pipe.gallery) == 0:
        print("note: gallery is empty -> everyone is DENIED_UNKNOWN (use scripts/enroll.py)")
    for sink in pipe.sinks:  # send events kept from an earlier run while the server was down
        if isinstance(sink, HttpSink):
            sent, pending = sink.flush_outbox()
            if sent or pending:
                print(f"outbox: re-sent {sent}, still pending {pending}")

    counts: Counter = Counter()
    latency: dict[str, list[float]] = defaultdict(list)
    n_frames = 0
    start = time.perf_counter()
    for frame, t in open_source(args.source, cfg["source"]["fps"], cfg["seed"]):
        event = pipe.process(frame, t)
        n_frames += 1
        if event is not None:
            counts[event.decision] += 1
            for stage, ms in event.latency_ms.items():
                latency[stage].append(ms)
        if args.display:
            try:
                draw(frame, pipe)
                cv2.imshow("faceguard", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                raise SystemExit(
                    "OpenCV has no GUI support (opencv-python-headless). "
                    "For --display: pip install opencv-python"
                ) from None
        if max_frames is not None and n_frames >= max_frames:
            break
    seconds = time.perf_counter() - start
    if args.display:
        cv2.destroyAllWindows()
    print_summary(counts, latency, n_frames, seconds)


if __name__ == "__main__":
    main()
