"""Build components by name from the config. Owner: Duong.

Adding a real model = add an entry to the REGISTRY of its package. Nothing to change here.
"""

import inspect
from pathlib import Path

import yaml

from faceguard.core.decision import Thresholds
from faceguard.core.events import SINKS, Sink
from faceguard.core.pipeline import Pipeline
from faceguard.models import detection, liveness, recognition

REQUIRED_KEYS = (
    "seed", "device_id", "api_url", "source", "detector", "quality", "cropper", "liveness",
    "recognizer", "gallery", "decision", "pipeline", "sinks",
)  # fmt: skip


def validate_config(cfg: dict) -> None:
    """Fail early with ONE readable message listing every problem in the config."""
    errors = [f"missing key: {k}" for k in REQUIRED_KEYS if k not in cfg]
    if not errors:
        for key in ("detector", "quality", "cropper", "liveness", "recognizer", "gallery"):
            if "name" not in cfg[key]:
                errors.append(f"{key}: missing 'name'")
        d, p = cfg["decision"], cfg["pipeline"]
        if min(d["delta_l"], d["delta_id"]) < 0:
            errors.append("decision: delta_l and delta_id must be >= 0")
        if not (0 <= d["tau_l"] - d["delta_l"] and d["tau_l"] + d["delta_l"] <= 1):
            errors.append("decision: tau_l -/+ delta_l must stay inside [0, 1]")
        if not 1 <= p["min_frames"] <= p["n_frames"]:
            errors.append("pipeline: need 1 <= min_frames <= n_frames")
        if p["timeout_s"] <= 0 or p["cooldown_s"] < 0:
            errors.append("pipeline: timeout_s must be > 0 and cooldown_s >= 0")
        for sink in cfg["sinks"]:
            if sink.get("name") not in SINKS:
                errors.append(
                    f"sinks: unknown sink {sink.get('name')!r}, available: {sorted(SINKS)}"
                )
    if errors:
        raise ValueError("invalid config:\n  " + "\n  ".join(errors))


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


def create(registry: dict, section: dict, seed: int = 0):
    """``section`` = ``{name: stub, **constructor_kwargs}``. ``seed`` is passed if accepted."""
    params = dict(section)
    name = params.pop("name")
    if name not in registry:
        raise KeyError(f"unknown component {name!r}, available: {sorted(registry)}")
    cls = registry[name]
    if "seed" in inspect.signature(cls).parameters:
        params.setdefault("seed", seed)
    return cls(**params)


def build_gallery(cfg: dict):
    """Create the gallery and load ``gallery.path`` if that file exists."""
    section = dict(cfg["gallery"])
    path = Path(section.pop("path", "weights/gallery.npz"))
    gallery = create(recognition.GALLERY_REGISTRY, section, cfg.get("seed", 0))
    if path.is_file():
        gallery.load(path)
    return gallery


def build_sinks(cfg: dict, no_server: bool = False) -> list[Sink]:
    sinks = []
    for section in cfg.get("sinks", []):
        params = dict(section)
        name = params.pop("name")
        if name == "http":
            if no_server:
                continue
            params["url"] = cfg["api_url"].rstrip("/") + "/events"
        sinks.append(SINKS[name](**params))
    return sinks


def build_pipeline(cfg: dict, sinks: list[Sink] | None = None) -> Pipeline:
    """Create every component from ``cfg``. ``sinks=None`` means build them from the config."""
    seed = cfg.get("seed", 0)
    p = cfg["pipeline"]
    return Pipeline(
        detector=create(detection.REGISTRY, cfg["detector"], seed),
        quality=create(detection.QUALITY_REGISTRY, cfg["quality"], seed),
        cropper=create(detection.CROPPER_REGISTRY, cfg["cropper"], seed),
        liveness=create(liveness.REGISTRY, cfg["liveness"], seed),
        recognizer=create(recognition.REGISTRY, cfg["recognizer"], seed),
        gallery=build_gallery(cfg),
        thresholds=Thresholds(**cfg["decision"]),
        device_id=cfg["device_id"],
        n_frames=p["n_frames"],
        min_frames=p["min_frames"],
        timeout_s=p["timeout_s"],
        cooldown_s=p["cooldown_s"],
        sinks=build_sinks(cfg) if sinks is None else sinks,
    )
