"""Event schema and sinks. Owner: Duong.

Depends only on pydantic (+ stdlib) so that ``server/`` can import ``Event`` directly.
"""

import json
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field

# Must match the values of ``faceguard.core.interfaces.Decision`` (checked in tests).
DecisionName = Literal["GRANTED", "DENIED_SPOOF", "DENIED_UNKNOWN", "REVIEW"]


class Event(BaseModel):
    event_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    device_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))  # UTC
    decision: DecisionName
    user_id: str | None = None
    s_liveness: float
    s_identity: float | None = None  # None when identity was skipped (clear spoof)
    needs_review: bool = False
    latency_ms: dict[str, float] = Field(default_factory=dict)
    model_versions: dict[str, str] = Field(default_factory=dict)


class Sink(Protocol):
    def emit(self, event: Event) -> None: ...


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


class ConsoleSink:
    def emit(self, event: Event) -> None:
        s_id = "-" if event.s_identity is None else f"{event.s_identity:.2f}"
        print(
            f"[event] {event.timestamp:%H:%M:%S} {event.decision:<14} user={event.user_id} "
            f"s_L={event.s_liveness:.2f} s_ID={s_id} review={event.needs_review}"
        )


class JsonlSink:
    def __init__(self, path: str = "runs/events.jsonl") -> None:
        self.path = Path(path)

    def emit(self, event: Event) -> None:
        _append_line(self.path, event.model_dump_json())


class HttpSink:
    """POST the event to the server. On any failure, append it to the outbox file."""

    def __init__(self, url: str, timeout: float = 0.5, outbox: str = "runs/outbox.jsonl") -> None:
        self.url = url
        self.timeout = timeout
        self.outbox = Path(outbox)

    def emit(self, event: Event) -> None:
        body = event.model_dump_json()
        req = urllib.request.Request(
            self.url,
            data=body.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout):
                pass
        except OSError:  # connection refused, timeout, HTTP error (all subclass OSError)
            _append_line(self.outbox, body)
            # TODO(Duong): add a retry job that replays runs/outbox.jsonl when the server is back.


SINKS = {"console": ConsoleSink, "jsonl": JsonlSink, "http": HttpSink}


def read_jsonl(path: str | Path) -> list[Event]:
    """Helper for tools/tests: load events back from a .jsonl file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Event.model_validate(json.loads(x)) for x in lines if x.strip()]
