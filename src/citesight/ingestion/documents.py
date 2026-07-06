"""Turn a downloaded filing (HTML or PDF) into a list of ``Page`` records.

The baseline extracts text. ``image_path`` is the hook for the visual pipeline:
render each page to PNG and embed it with ColPali (see indexing/embeddings.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class Page:
    page_no: int
    text: str
    image_path: str | None = None


@dataclass
class ParsedDocument:
    doc_id: str
    source_url: str
    form: str
    pages: list[Page] = field(default_factory=list)


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "head", "title", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self._chunks.append(text)

    def text(self) -> str:
        return re.sub(r"[ \t]+", " ", " ".join(self._chunks)).strip()


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


def paginate_text(text: str, chars_per_page: int = 3000) -> list[Page]:
    """Split flat text into synthetic pages so the page-citation model is uniform
    across HTML and PDF sources."""
    words = text.split()
    pages: list[Page] = []
    buf: list[str] = []
    size = 0
    page_no = 1
    for word in words:
        buf.append(word)
        size += len(word) + 1
        if size >= chars_per_page:
            pages.append(Page(page_no=page_no, text=" ".join(buf)))
            page_no += 1
            buf, size = [], 0
    if buf:
        pages.append(Page(page_no=page_no, text=" ".join(buf)))
    return pages


def _parse_html(doc_id: str, source_url: str, form: str, raw: bytes) -> ParsedDocument:
    text = html_to_text(raw.decode("utf-8", errors="ignore"))
    return ParsedDocument(doc_id, source_url, form, paginate_text(text))


def _parse_pdf(
    doc_id: str,
    source_url: str,
    form: str,
    raw: bytes,
    render_images: bool = False,
    image_dir: str | Path | None = None,
) -> ParsedDocument:
    import fitz  # PyMuPDF (base install)

    pages: list[Page] = []
    with fitz.open(stream=raw, filetype="pdf") as pdf:
        for i, page in enumerate(pdf, start=1):
            image_path: str | None = None
            if render_images and image_dir is not None:
                out_dir = Path(image_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                # This rendered PNG is exactly the ColPali input for visual retrieval.
                pix = page.get_pixmap(dpi=150)
                image_path = str(out_dir / f"{doc_id}_p{i}.png")
                pix.save(image_path)
            pages.append(Page(page_no=i, text=page.get_text("text"), image_path=image_path))
    return ParsedDocument(doc_id, source_url, form, pages)


def render_url_to_pdf(url: str) -> bytes:
    """Render a live HTML filing to PDF with headless Chromium (resolves relative
    assets, so tables/figures look right). Requires the ``render`` extra:

        pip install -e ".[render]" && playwright install chromium
    """
    from playwright.sync_api import sync_playwright  # lazy

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(url, wait_until="networkidle", timeout=60_000)
            return page.pdf(format="Letter", print_background=True)
        finally:
            browser.close()


def parse_filing(
    doc_id: str,
    source_url: str,
    form: str,
    raw: bytes,
    render_images: bool = False,
    image_dir: str | Path | None = None,
) -> ParsedDocument:
    is_pdf = source_url.lower().endswith(".pdf") or raw[:5] == b"%PDF-"
    if is_pdf:
        return _parse_pdf(doc_id, source_url, form, raw, render_images=render_images, image_dir=image_dir)
    if render_images:
        # HTML + visual retrieval: render the live page to PDF, then treat it as a PDF
        # so page images and text come from the same rendered layout.
        pdf_bytes = render_url_to_pdf(source_url)
        return _parse_pdf(doc_id, source_url, form, pdf_bytes, render_images=True, image_dir=image_dir)
    return _parse_html(doc_id, source_url, form, raw)
