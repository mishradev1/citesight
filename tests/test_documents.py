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
