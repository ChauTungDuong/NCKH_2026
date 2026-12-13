"""Download verified research weights from InsightFace and OpenCV Zoo."""

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from faceguard.models.detection._runtime import sha256

# SHA-256 digests from the official model-zoo release and OpenCV Zoo Git LFS pointer.
_RELEASE = "https://github.com/deepinsight/insightface/releases/download/model-zoo/"
_YUNET = "face_detection_yunet_2023mar.onnx"
_ZOO = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
)
_SOURCES = {
    "buffalo_s.zip": (
        _RELEASE + "buffalo_s.zip",
        "d85a87f503f691807cd8bb97128bdf7a0660326cd9cd02657127fa978bab8b5e",
    ),
    "buffalo_m.zip": (
        _RELEASE + "buffalo_m.zip",
        "d98264bd8f2dc75cbc2ddce2a14e636e02bb857b3051c234b737bf3b614edca9",
    ),
    "buffalo_l.zip": (
        _RELEASE + "buffalo_l.zip",
        "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
    ),
    _YUNET: (_ZOO + _YUNET, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}
_FILES = {
    "w600k_mbf.onnx": "buffalo_s.zip",
    "det_500m.onnx": "buffalo_s.zip",
    "det_2.5g.onnx": "buffalo_m.zip",
    "w600k_r50.onnx": "buffalo_l.zip",
    _YUNET: _YUNET,
}
_PRESETS = {
    "b1": [_YUNET, "w600k_mbf.onnx"],
    "b2": ["det_2.5g.onnx", "w600k_mbf.onnx"],
    "b3": ["det_2.5g.onnx", "w600k_r50.onnx"],
    "all": list(_FILES),
}


def _fetch(source: str, names: list[str], out: Path) -> None:
    url, expected = _SOURCES[source]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        package = Path(tmp) / source
        with urllib.request.urlopen(url, timeout=60) as response, package.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256(package) != expected:
            raise ValueError(f"SHA-256 mismatch for {source}")
        if source.endswith(".zip"):
            with zipfile.ZipFile(package) as archive:
                for name in names:
                    matches = [p for p in archive.namelist() if Path(p).name == name]
                    if len(matches) != 1:
                        raise ValueError(f"Expected exactly one {name} in {source}")
                    with archive.open(matches[0]) as src, (Path(tmp) / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        for name in names:
            (Path(tmp) / name).replace(out / name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=_PRESETS, required=True)
    parser.add_argument("--out", type=Path, default=Path("weights"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    pending: dict[str, list[str]] = {}
    for name in _PRESETS[args.preset]:
        if args.force or not (args.out / name).is_file():
            pending.setdefault(_FILES[name], []).append(name)
    for source, names in pending.items():
        _fetch(source, names, args.out)
    for name in _PRESETS[args.preset]:
        path = args.out / name
        print(f"{path} {path.stat().st_size} bytes SHA-256 {sha256(path)}")


if __name__ == "__main__":
    main()
