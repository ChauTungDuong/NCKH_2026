"""Self-collected set -> manifest.

Layout (data/README.md): ``<root>/{live,print,replay}/<identity>/*.jpg``. Every first-level folder
below ``live/``, ``print/``, ``replay/`` is one person. Optional sub-folders named like
``<identity>/<capture_device>/...`` are not assumed; put device names in ``--capture-device``.
"""

from pathlib import Path

from faceguard.models.liveness.train.data.manifest import make_row

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
KINDS = {"live": 1, "print": 0, "replay": 0}


def build_rows(root: str | Path, capture_device: str = "") -> list[dict]:
    root = Path(root)
    rows = []
    for kind, label in KINDS.items():
        base = root / kind
        if not base.is_dir():
            continue
        for person in sorted(p for p in base.iterdir() if p.is_dir()):
            for img in sorted(p for p in person.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
                rows.append(
                    make_row(
                        img.relative_to(root),
                        label,
                        kind,
                        person.name,
                        "self",
                        capture_device=capture_device,
                    )
                )
    return rows
