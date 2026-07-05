from citesight.ingestion.edgar import Filing


def test_document_url_strips_dashes_from_accession():
    filing = Filing(
        cik=320193,
        ticker="AAPL",
        form="10-K",
        filing_date="2023-11-03",
        accession="0000320193-23-000106",
        primary_document="aapl-20230930.htm",
        company="Apple Inc.",
    )
    assert filing.document_url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm"
    )
