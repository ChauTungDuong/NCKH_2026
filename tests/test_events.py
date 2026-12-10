import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from faceguard.core.events import ConsoleSink, Event, HttpSink, JsonlSink, read_jsonl


def make_event(**kw):
    return Event(device_id="door-01", decision="GRANTED", s_liveness=0.9, s_identity=0.8, **kw)


@pytest.fixture
def fake_server():
    """Tiny local HTTP server. Set ``server.status`` to the code it should answer with."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(server.status)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.status = 201
    server.received = received
    server.url = f"http://127.0.0.1:{server.server_port}/events"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_event_json_roundtrip_and_utc_timestamp():
    e = make_event()
    again = Event.model_validate_json(e.model_dump_json())
    assert again == e
    assert e.timestamp.utcoffset().total_seconds() == 0
    assert '"timestamp":"' in e.model_dump_json() and e.model_dump_json().count('Z"') >= 1


def test_event_rejects_unknown_decision():
    with pytest.raises(ValueError):
        Event(device_id="d", decision="MAYBE", s_liveness=0.5)


def test_console_and_jsonl_sinks(tmp_path, capsys):
    path = tmp_path / "sub" / "events.jsonl"
    events = [make_event(), make_event(user_id="u1")]
    for sink in (ConsoleSink(), JsonlSink(str(path))):
        for e in events:
            sink.emit(e)
    assert capsys.readouterr().out.count("[event]") == 2
    assert read_jsonl(path) == events


def test_http_sink_success_leaves_no_outbox(tmp_path, fake_server):
    sink = HttpSink(fake_server.url, outbox=str(tmp_path / "outbox.jsonl"))
    e = make_event()
    sink.emit(e)
    assert fake_server.received[0]["event_id"] == str(e.event_id)
    assert not sink.outbox.exists()


def test_http_sink_server_down_goes_to_outbox_then_flushes(tmp_path, fake_server):
    outbox = str(tmp_path / "outbox.jsonl")
    down = HttpSink("http://127.0.0.1:9/events", timeout=0.2, outbox=outbox)  # nothing listens
    events = [make_event(), make_event()]
    for e in events:
        down.emit(e)
    assert read_jsonl(outbox) == events
    assert down.flush_outbox() == (0, 2)  # still down: nothing lost
    assert read_jsonl(outbox) == events

    up = HttpSink(fake_server.url, outbox=outbox)  # server is back
    assert up.flush_outbox() == (2, 0)
    assert [r["event_id"] for r in fake_server.received] == [str(e.event_id) for e in events]
    assert not up.outbox.exists()


def test_http_sink_5xx_is_retried_4xx_is_rejected(tmp_path, fake_server):
    sink = HttpSink(fake_server.url, outbox=str(tmp_path / "outbox.jsonl"))
    fake_server.status = 503
    sink.emit(make_event())
    assert sink.outbox.exists() and not sink.rejected.exists()
    fake_server.status = 422
    sink.emit(make_event())
    assert sink.rejected.exists()
    assert len(read_jsonl(sink.outbox)) == 1  # the 422 one is not retried forever
