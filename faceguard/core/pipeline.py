"""Per-frame processing loop and the state machine of one door-entry attempt. Owner: Duong.

    IDLE --face found--> COLLECTING --N good frames or timeout--> DECIDED --> COOLDOWN --> IDLE

* IDLE: no face. COLLECTING: follow the biggest face, keep up to N frames that pass quality.
* DECIDED: the frame on which the decision was made and the Event emitted.
* COOLDOWN: ignore all frames for ``cooldown_s`` seconds, then go back to IDLE.

Time is passed in by the caller (``t`` in seconds), never read from the clock here, so the
pipeline is deterministic and fast to test.
"""

from enum import Enum

import numpy as np

from faceguard.core.decision import Thresholds, decide, is_spoof
from faceguard.core.events import Event, Sink
from faceguard.core.interfaces import (
    Cropper,
    Decision,
    Detector,
    Face,
    Gallery,
    LivenessModel,
    QualityChecker,
    QualityResult,
    Recognizer,
)
from faceguard.core.timing import Timer


class State(str, Enum):
    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    DECIDED = "DECIDED"
    COOLDOWN = "COOLDOWN"


class Pipeline:
    def __init__(
        self,
        detector: Detector,
        quality: QualityChecker,
        cropper: Cropper,
        liveness: LivenessModel,
        recognizer: Recognizer,
        gallery: Gallery,
        thresholds: Thresholds,
        device_id: str,
        n_frames: int,
        min_frames: int,
        timeout_s: float,
        cooldown_s: float,
        sinks: list[Sink] | None = None,
    ) -> None:
        self.detector, self.quality, self.cropper = detector, quality, cropper
        self.liveness, self.recognizer, self.gallery = liveness, recognizer, gallery
        self.thresholds, self.device_id = thresholds, device_id
        self.n_frames, self.min_frames = n_frames, min_frames
        self.timeout_s, self.cooldown_s = timeout_s, cooldown_s
        self.sinks = sinks or []
        self.timer = Timer()
        # Read-only info for the display / logging.
        self.state = State.IDLE
        self.face: Face | None = None
        self.last_quality: QualityResult | None = None
        self.last_event: Event | None = None
        self._rec_crops: list[np.ndarray] = []
        self._fas_crops: list[np.ndarray] = []
        self._track_id: int | None = None
        self._t_start = 0.0
        self._t_decided = 0.0

    def process(self, frame: np.ndarray, t: float) -> Event | None:
        """Handle one frame at time ``t`` (seconds). Returns the Event if one was made."""
        if self.state is State.DECIDED:
            self.state = State.COOLDOWN
        if self.state is State.COOLDOWN:
            if t - self._t_decided < self.cooldown_s:
                self.face = None
                return None
            self._to_idle()

        with self.timer.measure("detect"):
            faces = self.detector.detect(frame)
        self.face = self._pick(faces)

        if self.state is State.IDLE:
            if self.face is None:
                self.timer.reset()
                return None
            self.state, self._t_start = State.COLLECTING, t
            self._track_id = self.face.track_id

        # COLLECTING
        if self.face is not None:
            with self.timer.measure("quality"):
                self.last_quality = self.quality.check(frame, self.face)
            if self.last_quality.ok:
                self._rec_crops.append(self.cropper.crop_rec(frame, self.face))
                self._fas_crops.append(self.cropper.crop_fas(frame, self.face))

        got = len(self._rec_crops)
        timed_out = t - self._t_start >= self.timeout_s
        if got >= self.n_frames or (timed_out and got >= self.min_frames):
            return self._decide(t)
        if timed_out:  # not enough good frames: give up quietly, no event
            self._to_idle()
        return None

    def _pick(self, faces: list[Face]) -> Face | None:
        """Follow the tracked face if there is one, otherwise the biggest face."""
        if not faces:
            return None
        if self._track_id is not None:
            same = [f for f in faces if f.track_id == self._track_id]
            if same:
                return same[0]

        def area(f: Face) -> float:
            return float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

        return max(faces, key=area)

    def _to_idle(self) -> None:
        self.state, self._track_id = State.IDLE, None
        self._rec_crops, self._fas_crops = [], []
        self.timer.reset()

    def _decide(self, t: float) -> Event:
        with self.timer.measure("liveness"):
            s_l = float(self.liveness.score(self._fas_crops))

        s_id, user_id = None, None
        if not is_spoof(s_l, self.thresholds):  # skip identity for clear spoofs
            with self.timer.measure("embed"):
                embs = np.stack([self.recognizer.embed(c) for c in self._rec_crops])
                vec = embs.mean(axis=0)
                vec = (vec / np.linalg.norm(vec)).astype(np.float32)
            with self.timer.measure("match"):
                match = self.gallery.search(vec)
            s_id, user_id = match.score, match.user_id

        outcome = decide(s_l, s_id, self.thresholds)
        if outcome.decision is Decision.DENIED_UNKNOWN:
            user_id = None  # best candidate is not a trusted identity

        event = Event(
            device_id=self.device_id,
            decision=outcome.decision.value,
            user_id=user_id,
            s_liveness=s_l,
            s_identity=s_id,
            needs_review=outcome.needs_review,
            latency_ms=self.timer.mean_ms(),
            model_versions={
                "detector": getattr(self.detector, "version", "unknown"),
                "liveness": getattr(self.liveness, "version", "unknown"),
                "recognizer": getattr(self.recognizer, "version", "unknown"),
            },
        )
        for sink in self.sinks:
            sink.emit(event)

        self.state, self._t_decided, self.last_event = State.DECIDED, t, event
        self._rec_crops, self._fas_crops = [], []
        self.timer.reset()
        return event
