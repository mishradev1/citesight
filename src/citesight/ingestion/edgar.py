"""Minimal, real SEC EDGAR client.

Uses SEC's public JSON endpoints. SEC requires a descriptive User-Agent and asks
callers to stay under 10 requests/second, both handled here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from citesight.config import get_settings
from citesight.logging import get_logger

log = get_logger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


@dataclass(frozen=True)
class Filing:
    cik: int
    ticker: str | None
    form: str
    filing_date: str
    accession: str          # dashed form, e.g. "0000320193-23-000106"
    primary_document: str   # e.g. "aapl-20230930.htm"
    company: str

    @property
    def document_url(self) -> str:
        acc_nodash = self.accession.replace("-", "")
        return ARCHIVE_URL.format(cik=self.cik, acc=acc_nodash, doc=self.primary_document)


def _headers() -> dict[str, str]:
    return {"User-Agent": get_settings().sec_user_agent, "Accept-Encoding": "gzip, deflate"}


class EdgarClient:
    def __init__(self, client: httpx.Client | None = None) -> None:
        self._settings = get_settings()
        self._client = client or httpx.Client(headers=_headers(), timeout=30.0)
        self._ticker_map: dict[str, int] | None = None

    def __enter__(self) -> "EdgarClient":
        return self

    def __exit__(self, *_exc) -> None:
        self._client.close()

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=1, max=10))
    def _get(self, url: str) -> httpx.Response:
        time.sleep(self._settings.sec_request_delay_s)
        resp = self._client.get(url)
        resp.raise_for_status()
        return resp

    def _ticker_lookup(self) -> dict[str, int]:
        if self._ticker_map is None:
            data = self._get(TICKERS_URL).json()
            self._ticker_map = {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}
        return self._ticker_map

    def cik_for_ticker(self, ticker: str) -> int:
        try:
            return self._ticker_lookup()[ticker.upper()]
        except KeyError as exc:
            raise ValueError(f"Unknown ticker: {ticker!r}") from exc

    def recent_filings(self, ticker: str, form: str = "10-K", limit: int = 3) -> list[Filing]:
        cik = self.cik_for_ticker(ticker)
        subs = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        recent = subs["filings"]["recent"]
        out: list[Filing] = []
        for i in range(len(recent["accessionNumber"])):
            if recent["form"][i].upper() != form.upper():
                continue
            out.append(
                Filing(
                    cik=cik,
                    ticker=ticker.upper(),
                    form=recent["form"][i],
                    filing_date=recent["filingDate"][i],
                    accession=recent["accessionNumber"][i],
                    primary_document=recent["primaryDocument"][i],
                    company=subs.get("name", ticker.upper()),
                )
            )
            if len(out) >= limit:
                break
        log.info("Found %d %s filing(s) for %s (CIK %d)", len(out), form, ticker.upper(), cik)
        return out

    def download(self, url: str) -> bytes:
        return self._get(url).content
