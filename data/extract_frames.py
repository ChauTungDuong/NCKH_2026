"""Extract frames from a video at a given rate.

python data/extract_frames.py --video clip.mp4 --out frames/clip --fps 5
"""

import argparse
from pathlib import Path

import cv2


def extract(video: str, out_dir: str, fps: float) -> int:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(int(round(src_fps / fps)), 1)  # keep every `step`-th frame
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem, saved, i = Path(video).stem, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(out / f"{stem}_{i:06d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=5.0, help="frames per second to keep")
    args = ap.parse_args()
    print(f"saved {extract(args.video, args.out, args.fps)} frames to {args.out}")


if __name__ == "__main__":
    main()
