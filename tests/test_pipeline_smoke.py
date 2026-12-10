import uuid

import numpy as np

from faceguard.core.events import Event
from faceguard.core.pipeline import State
from faceguard.core.registry import build_pipeline, load_config
from faceguard.sources import synthetic

N_FRAMES = 200


def run(cfg):
    pipe = build_pipeline(cfg, sinks=[])
    pipe.gallery.add("u001", pipe.recognizer.embed(None)[None])  # enrolled "stub person"
    source = synthetic(fps=cfg["source"]["fps"], seed=cfg["seed"])
    events = []  # (time, event)
    for _ in range(N_FRAMES):
        frame, t = next(source)
        event = pipe.process(frame, t)
        if event is not None:
            events.append((t, event))
    return pipe, events


def test_synthetic_run_produces_valid_events():
    cfg = load_config("configs/default.yaml")
    _, events = run(cfg)
    assert len(events) >= 2
    ids = [e.event_id for _, e in events]
    assert len(set(ids)) == len(ids) and all(isinstance(i, uuid.UUID) for i in ids)
    for _, e in events:
        Event.model_validate_json(e.model_dump_json())  # round-trips
        assert e.device_id == cfg["device_id"]
        assert e.decision == "GRANTED" and e.user_id == "u001"
        assert 0.0 <= e.s_liveness <= 1.0 and e.s_identity is not None
        assert set(e.latency_ms) >= {"detect", "quality", "liveness", "embed", "match"}
        assert all(v >= 0 for v in e.latency_ms.values())
        assert set(e.model_versions) == {"detector", "liveness", "recognizer"}


def test_cooldown_prevents_back_to_back_events():
    cfg = load_config("configs/default.yaml")
    _, events = run(cfg)
    times = [t for t, _ in events]
    gaps = np.diff(times)
    assert (gaps >= cfg["pipeline"]["cooldown_s"]).all()


def test_spoof_is_denied_without_identity():
    cfg = load_config("configs/default.yaml")
    cfg["liveness"] = {"name": "stub", "mode": "constant", "value": 0.1}
    _, events = run(cfg)
    assert events and all(e.decision == "DENIED_SPOOF" for _, e in events)
    assert all(e.s_identity is None and e.user_id is None for _, e in events)


def test_state_machine_visits_every_state():
    cfg = load_config("configs/default.yaml")
    pipe = build_pipeline(cfg, sinks=[])
    inner, calls = pipe.detector, []

    class NobodyFirst:  # nobody in front of the door for the first 3 frames
        def detect(self, frame):
            calls.append(1)
            return [] if len(calls) <= 3 else inner.detect(frame)

    pipe.detector = NobodyFirst()
    source = synthetic(fps=cfg["source"]["fps"], seed=0)
    seen = set()
    for _ in range(N_FRAMES):
        frame, t = next(source)
        pipe.process(frame, t)
        seen.add(pipe.state)
    assert seen == set(State)
