"""Embedding interfaces + the visual-retrieval upgrade path.

Baseline retrieval is BM25 (stores.py) and needs none of this. These classes are
where CiteSight becomes distinctive: dense text embeddings and — the headline —
late-interaction VISUAL retrieval over rendered page images (ColPali/ColQwen2).

Install with:  pip install -e ".[ml]"
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class TextEmbedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class VisualEmbedder(Protocol):
    # One multi-vector array per page image (late interaction / MaxSim scoring).
    def embed_images(self, image_paths: list[str]) -> list[np.ndarray]: ...


class SentenceTransformerEmbedder:
    """Dense text embeddings (hybrid signal). Requires the ``ml`` extra."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True))


class ColPaliEmbedder:
    """Late-interaction visual retrieval over page images — the differentiator.

    Kept as a stub so the baseline runs on any machine. To implement:
      1. load a ColPali/ColQwen2 checkpoint via ``colpali-engine``;
      2. embed rendered page PNGs (see ingestion/documents.py ``render_images``);
      3. store the multi-vectors in a Qdrant multi-vector collection;
      4. add it as a second retriever and fuse with BM25 via RRF (retrieval/hybrid.py).

    See README section "Upgrade path: visual retrieval".
    """

    def __init__(self, model_name: str = "vidore/colqwen2-v1.0") -> None:
        raise NotImplementedError(
            "ColPali retrieval is the intended upgrade. Wire it here with colpali-engine "
            "on a GPU (Modal / HF Inference Endpoints). Left as a stub so the baseline "
            "runs without a GPU."
        )

    def embed_images(self, image_paths: list[str]) -> list[np.ndarray]:
        raise NotImplementedError
