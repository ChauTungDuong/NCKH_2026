"""Shared helpers for the eval scripts."""

import csv
import datetime
import json
import subprocess
from pathlib import Path

RESULT_COLUMNS = [
    "date",
    "author",
    "component",
    "model",
    "train_data",
    "test_data",
    "protocol",
    "metrics_json",
    "git_commit",
    "seed",
    "notes",
]


def read_rows(csv_path: str) -> list[dict]:
    """Rows of a CSV with columns path,label[,attack_type][,identity]."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def append_result(results_csv: str, **fields) -> None:
    """Append one row to results.csv (creates the file with a header if missing)."""
    path = Path(results_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"date": datetime.date.today().isoformat(), "git_commit": git_commit(), **fields}
    if isinstance(row.get("metrics_json"), dict):
        row["metrics_json"] = json.dumps(row["metrics_json"], separators=(",", ":"))
    new_file = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RESULT_COLUMNS})
