"""Weight fingerprints and optional ONNX Runtime sessions for both model stages."""

import hashlib
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_version(weights: str) -> str:
    path = Path(weights)
    if not path.is_file():
        raise FileNotFoundError(f"Missing model weights: {path}")
    return f"{path.stem}-{sha256(path)[:8]}"


def load_session(weights: str, providers: list[str] | None) -> tuple[Any, str]:
    version = model_version(weights)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError('Install ONNX Runtime with pip install -e ".[models]"') from exc
    return ort.InferenceSession(weights, providers=providers or ["CPUExecutionProvider"]), version
