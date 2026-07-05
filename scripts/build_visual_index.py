"""Embed rendered page images with ColPali and upsert them into Qdrant.

Requires:  pip install -e ".[ml,stores]"  + a running Qdrant + a GPU (or Modal).

    docker compose up -d
    python scripts/ingest_filings.py --ticker AAPL --render   # produces page images
    python scripts/build_visual_index.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from citesight.config import get_settings
from citesight.indexing.stores import PageRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ColPali visual index in Qdrant.")
    parser.add_argument("--pages", default=None, help="Path to pages.jsonl (default: data/pages.jsonl).")
    parser.add_argument("--batch", type=int, default=8, help="Pages per embedding batch.")
    args = parser.parse_args()

    settings = get_settings()
    pages_path = Path(args.pages) if args.pages else settings.data_dir / "pages.jsonl"
    if not pages_path.exists():
        raise SystemExit(f"No index at {pages_path}. Run scripts/ingest_filings.py --render first.")

    records = [
        PageRecord.from_json(line)
        for line in pages_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with_images = [r for r in records if r.image_path]
    if not with_images:
        raise SystemExit(
            "No page images found. Re-ingest with --render (works for PDF sources). "
            "Most EDGAR 10-Ks are HTML — feeding those into the visual index needs an "
            "HTML->PNG render step (Playwright); see README 'visual retrieval'."
        )

    # Heavy deps imported only here.
    from citesight.indexing.embeddings import ColPaliEmbedder
    from citesight.indexing.visual_store import QdrantVisualStore

    embedder = ColPaliEmbedder(model_name=settings.visual_model)
    store = QdrantVisualStore()
    store.ensure_collection()

    for start in range(0, len(with_images), args.batch):
        batch = with_images[start : start + args.batch]
        embeddings = embedder.embed_images([r.image_path for r in batch])
        store.add(batch, embeddings)
        print(f"indexed {start + len(batch)}/{len(with_images)} pages")
    print("done.")


if __name__ == "__main__":
    main()
