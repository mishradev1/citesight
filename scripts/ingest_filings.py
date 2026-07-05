"""CLI: ingest SEC EDGAR filings into the CiteSight index.

    python scripts/ingest_filings.py --ticker AAPL --ticker MSFT --form 10-K --limit 1
"""

from __future__ import annotations

import argparse

from citesight.config import get_settings
from citesight.indexing.stores import InMemoryBM25Index
from citesight.ingestion.pipeline import ingest_ticker


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest SEC EDGAR filings.")
    parser.add_argument("--ticker", required=True, action="append", help="Ticker (repeatable).")
    parser.add_argument("--form", default="10-K", help="Filing form type (default: 10-K).")
    parser.add_argument("--limit", type=int, default=1, help="Filings per ticker.")
    parser.add_argument("--render", action="store_true", help="Render page images (PDF sources) for visual retrieval.")
    args = parser.parse_args()

    settings = get_settings()
    out = settings.data_dir / "pages.jsonl"
    index = InMemoryBM25Index.load(out) if out.exists() else InMemoryBM25Index()

    for ticker in args.ticker:
        ingest_ticker(ticker, form=args.form, limit=args.limit, index=index, render_images=args.render)

    index.save(out)
    print(f"Indexed {len(index)} total pages -> {out}")


if __name__ == "__main__":
    main()
