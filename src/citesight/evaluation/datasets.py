from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GoldenExample:
    question: str
    relevant_record_ids: list[str]
    doc_id: str | None = None
    expected_answer: str | None = None


def load_golden(path: str | Path) -> list[GoldenExample]:
    """Load a JSONL golden set. Blank lines and ``#`` comment lines are ignored."""
    rows: list[GoldenExample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(GoldenExample(**json.loads(line)))
    return rows
