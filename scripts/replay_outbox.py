"""Re-send events kept in runs/outbox.jsonl while the server was down.

python scripts/replay_outbox.py
"""

import argparse

from faceguard.core.events import HttpSink
from faceguard.core.registry import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    url = cfg["api_url"].rstrip("/") + "/events"
    http = next((s for s in cfg["sinks"] if s["name"] == "http"), {})
    sink = HttpSink(url=url, **{k: v for k, v in http.items() if k != "name"})
    sent, pending = sink.flush_outbox()
    print(f"re-sent {sent}, still pending {pending}")
    return 1 if pending else 0


if __name__ == "__main__":
    raise SystemExit(main())
