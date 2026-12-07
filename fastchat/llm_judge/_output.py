"""File output for benchmark results."""

import json
from pathlib import Path


def append_jsonl(filename: str, record: dict) -> None:
    """Append a benchmark result, creating any parent directories."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record) + "\n")
