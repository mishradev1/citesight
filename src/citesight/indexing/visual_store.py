"""Multi-vector (late-interaction / MaxSim) stores for visual retrieval.

- ``max_sim`` + ``InMemoryVisualIndex``: pure-numpy, no server. Good for tests and
  small demos; unit-tested.
- ``QdrantVisualStore``: production store using Qdrant multi-vector collections with
  the MAX_SIM comparator. Requires the ``stores`` extra and a running Qdrant.
"""

from __future__ import annotations

import uuid

import numpy as np

from citesight.config import get_settings
from citesight.indexing.stores import PageRecord, RetrievalHit


def max_sim(query: np.ndarray, doc: np.ndarray) -> float:
    """Late-interaction score: for each query token take its best-matching doc token,
    then sum. Assumes (roughly) unit-norm vectors so the dot product is a cosine."""
    if query.size == 0 or doc.size == 0:
        return 0.0
    return float((query @ doc.T).max(axis=1).sum())


class InMemoryVisualIndex:
    def __init__(self) -> None:
        self._items: list[tuple[PageRecord, np.ndarray]] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, records: list[PageRecord], embeddings: list[np.ndarray]) -> None:
        for record, emb in zip(records, embeddings):
            self._items.append((record, np.asarray(emb, dtype=np.float32)))

    def search(self, query_mv: np.ndarray, k: int = 8) -> list[RetrievalHit]:
        scored = [(max_sim(query_mv, emb), record) for record, emb in self._items]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [RetrievalHit(record=record, score=score) for score, record in scored[:k]]


def _point_id(record_id: str) -> str:
    # Qdrant ids must be int or UUID; derive a stable UUID from the string record id.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, record_id))


class QdrantVisualStore:
    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        dim: int | None = None,
    ) -> None:
        from qdrant_client import QdrantClient, models  # lazy

        settings = get_settings()
        self._m = models
        self._client = QdrantClient(url=url or settings.qdrant_url)
        self._collection = collection or settings.qdrant_collection
        self._dim = dim or settings.visual_dim

    def ensure_collection(self) -> None:
        m = self._m
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection,
                vectors_config=m.VectorParams(
                    size=self._dim,
                    distance=m.Distance.COSINE,
                    multivector_config=m.MultiVectorConfig(comparator=m.MultiVectorComparator.MAX_SIM),
                ),
            )

    def add(self, records: list[PageRecord], embeddings: list[np.ndarray]) -> None:
        self.ensure_collection()
        points = [
            self._m.PointStruct(
                id=_point_id(record.record_id),
                vector=np.asarray(emb, dtype=np.float32).tolist(),
                payload={
                    "record_id": record.record_id,
                    "doc_id": record.doc_id,
                    "page_no": record.page_no,
                    "form": record.form,
                    "source_url": record.source_url,
                    "text": record.text,
                    "image_path": record.image_path,
                },
            )
            for record, emb in zip(records, embeddings)
        ]
        self._client.upsert(self._collection, points=points)

    def search(self, query_mv: np.ndarray, k: int = 8) -> list[RetrievalHit]:
        response = self._client.query_points(
            self._collection,
            query=np.asarray(query_mv, dtype=np.float32).tolist(),
            limit=k,
            with_payload=True,
        )
        hits: list[RetrievalHit] = []
        for point in response.points:
            payload = point.payload or {}
            record = PageRecord(
                record_id=payload["record_id"],
                doc_id=payload["doc_id"],
                page_no=payload["page_no"],
                form=payload["form"],
                source_url=payload["source_url"],
                text=payload.get("text", ""),
                image_path=payload.get("image_path"),
            )
            hits.append(RetrievalHit(record=record, score=float(point.score)))
        return hits
