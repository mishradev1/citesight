"""Ingest orchestration: EDGAR fetch -> parse -> index.

With ``render_images=True`` (PDF sources), each page is also rendered to PNG so it can
be embedded for visual retrieval; see scripts/build_visual_index.py.
"""

from __future__ import annotations

from citesight.config import get_settings
from citesight.indexing.stores import InMemoryBM25Index, PageRecord
from citesight.ingestion.documents import parse_filing
from citesight.ingestion.edgar import EdgarClient, Filing
from citesight.logging import get_logger

log = get_logger(__name__)


def _records_from_filing(
    client: EdgarClient, filing: Filing, render_images: bool, image_dir
) -> list[PageRecord]:
    raw = client.download(filing.document_url)
    doc_id = f"{filing.ticker}-{filing.form}-{filing.filing_date}"
    parsed = parse_filing(
        doc_id, filing.document_url, filing.form, raw,
        render_images=render_images, image_dir=image_dir,
    )
    return [
        PageRecord(
            record_id=f"{doc_id}:p{page.page_no}",
            doc_id=doc_id,
            page_no=page.page_no,
            form=filing.form,
            source_url=filing.document_url,
            text=page.text,
            image_path=page.image_path,
        )
        for page in parsed.pages
        if page.text.strip()
    ]


def ingest_ticker(
    ticker: str,
    form: str = "10-K",
    limit: int = 1,
    index: InMemoryBM25Index | None = None,
    render_images: bool = False,
) -> int:
    """Fetch the most recent ``limit`` filings of ``form`` for ``ticker`` and index them.
    Returns the number of pages added."""
    index = index if index is not None else InMemoryBM25Index()
    image_dir = get_settings().data_dir / "images"
    added = 0
    with EdgarClient() as client:
        for filing in client.recent_filings(ticker, form=form, limit=limit):
            records = _records_from_filing(client, filing, render_images, image_dir)
            index.add(records)
            added += len(records)
            log.info("Indexed %d pages from %s", len(records), filing.document_url)
    return added
