from citesight.ingestion.documents import html_to_text, paginate_text


def test_html_to_text_drops_scripts_and_styles():
    html = (
        "<html><head><style>p{color:red}</style></head>"
        "<body><p>Hello</p><script>steal()</script><p>World</p></body></html>"
    )
    text = html_to_text(html)
    assert "Hello" in text and "World" in text
    assert "steal" not in text and "color" not in text


def test_paginate_text_splits_into_numbered_pages():
    pages = paginate_text(" ".join(["word"] * 2000), chars_per_page=3000)
    assert len(pages) >= 2
    assert [p.page_no for p in pages] == list(range(1, len(pages) + 1))


def test_html_with_render_routes_through_pdf(monkeypatch):
    from citesight.ingestion import documents as D

    calls = {}

    def fake_render(url):
        calls["render_url"] = url
        return b"%PDF-1.4 fake"

    def fake_parse_pdf(doc_id, url, form, raw, render_images=False, image_dir=None):
        calls["render_images"] = render_images
        return D.ParsedDocument(doc_id, url, form, [D.Page(1, "page text", "img_p1.png")])

    monkeypatch.setattr(D, "render_url_to_pdf", fake_render)
    monkeypatch.setattr(D, "_parse_pdf", fake_parse_pdf)

    doc = D.parse_filing("d", "http://sec/x.htm", "10-K", b"<html>hi</html>",
                         render_images=True, image_dir="imgs")
    assert calls["render_url"] == "http://sec/x.htm"
    assert calls["render_images"] is True
    assert doc.pages[0].image_path == "img_p1.png"


def test_html_without_render_uses_text(monkeypatch):
    from citesight.ingestion import documents as D

    def boom(url):
        raise AssertionError("must not render when render_images=False")

    monkeypatch.setattr(D, "render_url_to_pdf", boom)
    doc = D.parse_filing("d", "http://sec/x.htm", "10-K",
                         b"<html><body><p>Hello world</p></body></html>", render_images=False)
    assert doc.pages and "Hello" in doc.pages[0].text
