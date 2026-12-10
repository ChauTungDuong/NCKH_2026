"""Event schema and sinks. Owner: Duong.

Depends only on pydantic (+ stdlib) so that ``server/`` can import ``Event`` directly.
"""

import json
import urllib.error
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
    """POST the event to the server.

    * network error / timeout / HTTP 5xx -> append to the outbox (retried by ``flush_outbox``)
    * HTTP 4xx (the server refuses the payload; retrying cannot help) -> ``<outbox>.rejected``
    """

    def __init__(self, url: str, timeout: float = 0.5, outbox: str = "runs/outbox.jsonl") -> None:
        self.url = url
        self.timeout = timeout
        self.outbox = Path(outbox)
        self.rejected = Path(str(outbox) + ".rejected")

    def _post(self, body: str) -> str:
        """Returns "ok", "retry" or "rejected"."""
        req = urllib.request.Request(
            self.url,
            data=body.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout):
                return "ok"
        except urllib.error.HTTPError as e:
            return "rejected" if 400 <= e.code < 500 else "retry"
        except OSError:  # connection refused, timeout, ...
            return "retry"

    def emit(self, event: Event) -> None:
        body = event.model_dump_json()
        status = self._post(body)
        if status == "retry":
            _append_line(self.outbox, body)
        elif status == "rejected":
            _append_line(self.rejected, body)

    def flush_outbox(self) -> tuple[int, int]:
        """Re-send the outbox. Returns (sent, still_pending).

        Safe to call repeatedly: the server ignores a repeated ``event_id``.
        """
        if not self.outbox.is_file():
            return 0, 0
        lines = [x for x in self.outbox.read_text(encoding="utf-8").splitlines() if x.strip()]
        pending, sent = [], 0
        for i, body in enumerate(lines):
            status = self._post(body)
            if status == "ok":
                sent += 1
            elif status == "rejected":
                _append_line(self.rejected, body)
            else:
                pending = lines[i:]  # server still down: keep the rest, stop early
                break
        if pending:
            self.outbox.write_text("\n".join(pending) + "\n", encoding="utf-8")
        else:
            self.outbox.unlink()
        return sent, len(pending)


SINKS = {"console": ConsoleSink, "jsonl": JsonlSink, "http": HttpSink}


def read_jsonl(path: str | Path) -> list[Event]:
    """Helper for tools/tests: load events back from a .jsonl file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Event.model_validate(json.loads(x)) for x in lines if x.strip()]
