"""Visual retriever: embed the query with ColPali, score against the visual store."""

from __future__ import annotations

from citesight.config import Settings, get_settings
from citesight.indexing.stores import RetrievalHit


class VisualRetriever:
    def __init__(self, embedder, store) -> None:
        self._embedder = embedder  # VisualEmbedder (ColPaliEmbedder)
        self._store = store        # QdrantVisualStore | InMemoryVisualIndex

    def retrieve(self, query: str, k: int = 8) -> list[RetrievalHit]:
        query_mv = self._embedder.embed_query(query)
        return self._store.search(query_mv, k=k)


def build_visual_retriever(settings: Settings | None = None) -> VisualRetriever:
    """Wire ColPali + Qdrant. Imports the heavy deps only when actually called."""
    settings = settings or get_settings()
    from citesight.indexing.embeddings import ColPaliEmbedder
    from citesight.indexing.visual_store import QdrantVisualStore

    return VisualRetriever(ColPaliEmbedder(model_name=settings.visual_model), QdrantVisualStore())
