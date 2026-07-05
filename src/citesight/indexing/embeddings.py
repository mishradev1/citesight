"""Embedding models.

Baseline retrieval is BM25 (stores.py) and needs none of this. These classes are
where CiteSight becomes distinctive: dense text embeddings and — the headline —
late-interaction VISUAL retrieval over rendered page images (ColPali / ColQwen2).

Heavy deps (torch, transformers, colpali-engine, pillow) are imported lazily so the
base install keeps importing this module. Install them with:  pip install -e ".[ml]"
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from citesight.config import get_settings


class TextEmbedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class VisualEmbedder(Protocol):
    def embed_images(self, image_paths: list[str]) -> list[np.ndarray]: ...  # multi-vector per page
    def embed_query(self, query: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Dense text embeddings (a hybrid signal). Requires the ``ml`` extra."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # lazy

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True))


class ColPaliEmbedder:
    """Late-interaction visual retrieval over page images — the differentiator.

    Produces one multi-vector array per page (``(num_patches, dim)``) and per query
    (``(num_tokens, dim)``); scoring is MaxSim (see indexing/visual_store.py and
    Qdrant's MAX_SIM comparator).

    Requires the ``ml`` extra and, realistically, a GPU — run it on Modal or HF
    Inference Endpoints in production. Untested on CPU-only machines.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        import torch  # lazy
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        model_name = model_name or get_settings().visual_model
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._model = ColQwen2.from_pretrained(
            model_name, torch_dtype=dtype, device_map=self.device
        ).eval()
        self._processor = ColQwen2Processor.from_pretrained(model_name)

    def _forward(self, batch) -> list[np.ndarray]:
        batch = batch.to(self._model.device)
        with self._torch.no_grad():
            emb = self._model(**batch)
        return [e.to(self._torch.float32).cpu().numpy() for e in emb]

    def embed_images(self, image_paths: list[str]) -> list[np.ndarray]:
        from PIL import Image  # lazy

        images = [Image.open(p).convert("RGB") for p in image_paths]
        return self._forward(self._processor.process_images(images))

    def embed_query(self, query: str) -> np.ndarray:
        return self._forward(self._processor.process_queries([query]))[0]
