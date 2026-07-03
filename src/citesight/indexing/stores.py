"""Page records and the baseline BM25 index.

The baseline is a real, offline, model-free BM25 index over page text. The
upgrade path adds a dense/visual index (see embeddings.py) and fuses results with
RRF in retrieval/hybrid.py — without changing the agent graph or eval harness.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi


@dataclass
class PageRecord:
    record_id: str          # "<doc_id>:p<page_no>"
    doc_id: str
    page_no: int
    form: str
    source_url: str
    text: str
    image_path: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> "PageRecord":
        return cls(**json.loads(line))


@dataclass
class RetrievalHit:
    record: PageRecord
    score: float


_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class InMemoryBM25Index:
    def __init__(self) -> None:
        self._records: list[PageRecord] = []
        self._bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return len(self._records)

    def add(self, records: list[PageRecord]) -> None:
        self._records.extend(records)
        self._reindex()

    def _reindex(self) -> None:
        corpus = [tokenize(r.text) for r in self._records]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int = 8) -> list[RetrievalHit]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [RetrievalHit(record=self._records[i], score=float(scores[i])) for i in top]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for record in self._records:
                fh.write(record.to_json() + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "InMemoryBM25Index":
        index = cls()
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        index.add([PageRecord.from_json(line) for line in lines if line.strip()])
        return index
