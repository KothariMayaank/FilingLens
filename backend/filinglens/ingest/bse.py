"""Fetch corporate announcements (results, board outcomes, investor presentations, ...) from BSE.

BSE has no official public API. This uses the JSON endpoint behind bseindia.com's own
announcements page, the same one community libraries use, so:
  * it can change without notice. Parsing is defensive, and failures are reported, not fatal;
  * be polite: a real User-Agent, a delay between requests, small daily batches;
  * check BSE's terms of use before running this at any scale or commercially.

If the endpoint breaks, the folder ingester (download PDFs yourself) keeps working.
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

from ..embeddings import Embedder
from ..store import Store
from .pipeline import ChunkingConfig, DocMeta, IngestResult, ingest_pdf

log = logging.getLogger(__name__)

ANNOUNCEMENTS_URL = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
ATTACHMENT_URLS = (
    "https://www.bseindia.com/xml-data/corpfiling/AttachLive/{name}",
    "https://www.bseindia.com/xml-data/corpfiling/AttachHis/{name}",
)
# BSE's CDN rejects requests that lack the headers a browser sends on a cross-site fetch from
# bseindia.com (tested: a minimal User-Agent + Referer gets 403, this full set gets 200).
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.bseindia.com/",
    "Origin": "https://www.bseindia.com",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
}

# Announcement categories worth indexing for financial Q&A. Matched case-insensitively
# against the category name and the headline.
DEFAULT_KEYWORDS = (
    "result",
    "financial",
    "investor presentation",
    "earnings call",
    "transcript",
    "annual report",
    "outcome of board meeting",
    "dividend",
    "acquisition",
    "credit rating",
)

# Notices that match the keywords above but carry no financial content.
EXCLUDE_KEYWORDS = (
    "intimation",
    "newspaper",
    "trading window",
    "closure of trading",
    "board meeting to consider",
    "record date",
    "loss of share certificate",
    "duplicate share",
    "audio recording",
    "link of",
    "schedule of",
    "voting results",
    "scrutinizer",
    "postal ballot",
)

# Most useful documents first, so the per-company cap keeps them.
TYPE_PRIORITY = {"results": 0, "annual_report": 1, "investor_presentation": 2, "call_transcript": 3, "announcement": 4}


@dataclass(frozen=True)
class Announcement:
    news_id: str
    scrip_code: str
    company_name: str
    headline: str
    category: str
    filed_on: str | None
    attachment: str
    subject: str = ""  # NEWSSUB: often more descriptive than HEADLINE, which can be just "Enclosed"

    @property
    def text(self) -> str:
        return f"{self.category} {self.headline} {self.subject}"

    @property
    def title(self) -> str:
        headline = self.headline if len(self.headline) >= 20 else ""
        subject = re.sub(r"^.*?-\s*\d{6}\s*-\s*", "", self.subject)  # drop "Infosys Ltd - 500209 - "
        return headline or subject or self.headline or self.category or self.attachment


def _first(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return ""


def _parse_date(value: str) -> str | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value[:26], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_announcements(payload: dict[str, Any]) -> list[Announcement]:
    rows = payload.get("Table") or []
    out = []
    for row in rows:
        attachment = _first(row, "ATTACHMENTNAME")
        if not attachment or not attachment.lower().endswith(".pdf"):
            continue
        out.append(
            Announcement(
                news_id=_first(row, "NEWSID"),
                scrip_code=_first(row, "SCRIP_CD"),
                company_name=_first(row, "SLONGNAME"),
                headline=_first(row, "HEADLINE", "NEWSSUB"),
                category=_first(row, "CATEGORYNAME", "SUBCATNAME"),
                filed_on=_parse_date(_first(row, "NEWS_DT", "DT_TM", "DissemDT")),
                attachment=attachment,
                subject=_first(row, "NEWSSUB"),
            )
        )
    return out


def is_relevant(announcement: Announcement, keywords: Iterable[str] = DEFAULT_KEYWORDS) -> bool:
    haystack = announcement.text.lower()
    if any(word in haystack for word in EXCLUDE_KEYWORDS):
        return False
    return any(keyword in haystack for keyword in keywords)


def classify(announcement: Announcement) -> str:
    text = announcement.text.lower()
    if "annual report" in text:
        return "annual_report"
    if "transcript" in text or "earnings call" in text:
        return "call_transcript"
    if "presentation" in text:
        return "investor_presentation"
    if "result" in text or "financial" in text:
        return "results"
    return "announcement"


def _retrying(fn: Callable[[], Any], attempts: int = 4, first_wait: float = 5.0, sleep: Callable[[float], None] = time.sleep) -> Any:
    """Call fn, retrying network errors and 5xx/429 responses with exponential backoff.

    Laptop Wi-Fi drops and sleep/wake cycles show up as ConnectionError; without retries one
    blip fails every remaining company in the run."""
    wait = first_wait
    for attempt in range(1, attempts + 1):
        try:
            response = fn()
            status = getattr(response, "status_code", 200)
            if status != 429 and status < 500:
                return response
            error: Exception = RuntimeError(f"HTTP {status}")
        except (OSError, ConnectionError) as exc:
            error = exc
        except Exception as exc:  # requests' exceptions subclass IOError/OSError, but be safe
            if exc.__class__.__name__ not in {"ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout", "ChunkedEncodingError"}:
                raise
            error = exc
        if attempt == attempts:
            raise error
        log.info("retrying after %s (attempt %d of %d)", error, attempt, attempts)
        sleep(wait)
        wait *= 3
    raise RuntimeError("unreachable")  # pragma: no cover


class BSEClient:
    def __init__(self, session: Any = None, delay_s: float = 1.5, timeout: int = 30, download_timeout: int = 180,
                 retry_wait_s: float = 5.0):
        if session is None:
            import requests

            session = requests.Session()
        self.session = session
        self.session.headers.update(HEADERS)
        self.delay_s = delay_s
        self.timeout = timeout
        self.download_timeout = download_timeout  # annual reports can be 30+ MB
        self.retry_wait_s = retry_wait_s

    def _sleep(self) -> None:
        if self.delay_s:
            time.sleep(self.delay_s)

    def announcements(self, scrip_code: str, start: date, end: date, max_pages: int = 5) -> list[Announcement]:
        found: list[Announcement] = []
        for page in range(1, max_pages + 1):
            params = {
                "pageno": page,
                "strCat": "-1",
                "strPrevDate": start.strftime("%Y%m%d"),
                "strScrip": scrip_code,
                "strSearch": "P",
                "strToDate": end.strftime("%Y%m%d"),
                "strType": "C",
                "subcategory": "-1",
            }
            response = _retrying(lambda: self.session.get(ANNOUNCEMENTS_URL, params=params, timeout=self.timeout),
                                 first_wait=self.retry_wait_s, sleep=time.sleep if self.retry_wait_s else (lambda _s: None))
            response.raise_for_status()
            batch = parse_announcements(response.json())
            found.extend(batch)
            self._sleep()
            if not batch:
                break
        return found

    def download(self, announcement: Announcement, dest: Path) -> Path:
        last_error: Exception | None = None
        for template in ATTACHMENT_URLS:
            url = template.format(name=announcement.attachment)
            try:
                response = _retrying(
                    lambda: self.session.get(url, timeout=self.download_timeout,
                                             headers={"Accept": "application/pdf,*/*", "Sec-Fetch-Dest": "document"}),
                    first_wait=self.retry_wait_s, sleep=time.sleep if self.retry_wait_s else (lambda _s: None))
                if response.status_code == 200 and response.content[:5] == b"%PDF-":
                    dest.write_bytes(response.content)
                    self._sleep()
                    return dest
                last_error = RuntimeError(f"{url} returned {response.status_code}")
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"could not download {announcement.attachment}: {last_error}")


def ingest_bse(
    store: Store,
    embedder: Embedder,
    companies: list[dict[str, str]],
    days: int = 90,
    max_per_company: int = 15,
    config: ChunkingConfig = ChunkingConfig(),
    client: BSEClient | None = None,
    keywords: Iterable[str] = DEFAULT_KEYWORDS,
    progress: Callable[[str], None] = lambda message: None,
    on_company_done: Callable[[str], None] = lambda symbol: None,
    save_dir: str | Path | None = None,
) -> list[IngestResult]:
    """companies: [{"symbol": "INFY", "name": "Infosys Ltd", "bse_code": "500209"}, ...]

    `progress` receives one line per step; `on_company_done` runs after each company (the CLI saves
    the index there, so an interrupted run keeps what it finished).

    With `save_dir`, PDFs are kept as <save_dir>/<SYMBOL>/<file>.pdf with a metadata sidecar, the
    layout `ingest-folder` reads, so the index can be rebuilt (or re-chunked for evaluation) without
    downloading again. Files already in save_dir are not downloaded twice."""
    client = client or BSEClient()
    end = date.today()
    start = end - timedelta(days=days)
    results: list[IngestResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        for company in companies:
            symbol = company["symbol"]
            try:
                listed = client.announcements(company["bse_code"], start, end)
            except Exception as exc:
                log.warning("listing announcements for %s failed: %s", symbol, exc)
                progress(f"{symbol}: listing announcements failed: {exc}")
                results.append(IngestResult("failed", symbol, reason=f"listing failed: {exc}"))
                continue
            items = sorted((a for a in listed if is_relevant(a, keywords)),
                           key=lambda a: (TYPE_PRIORITY.get(classify(a), 9), -(int((a.filed_on or "0").replace("-", "")))))
            progress(f"{symbol}: {len(listed)} announcements with PDFs, {len(items)} relevant, indexing up to {max_per_company}")
            if listed and not items:
                sample = sorted({f"{a.category} / {a.title[:60]}" for a in listed})[:5]
                progress(f"  none matched the filters; examples: {sample}")
            folder = Path(save_dir) / symbol if save_dir else Path(tmp)
            folder.mkdir(parents=True, exist_ok=True)
            if save_dir:
                (folder / "company.json").write_text(json.dumps({"name": company["name"]}, indent=2) + "\n")
            for announcement in items[:max_per_company]:
                pdf_path = folder / announcement.attachment
                if not (save_dir and pdf_path.exists() and pdf_path.stat().st_size > 0):
                    try:
                        client.download(announcement, pdf_path)
                    except Exception as exc:
                        results.append(IngestResult("failed", announcement.attachment, reason=str(exc)))
                        progress(f"  failed to download {announcement.title[:80]}: {exc}")
                        continue
                meta = DocMeta(
                    company=company["symbol"],
                    company_name=company["name"],
                    title=announcement.title[:200],
                    doc_type=classify(announcement),
                    filed_on=announcement.filed_on,
                    source_url=ATTACHMENT_URLS[0].format(name=announcement.attachment),
                )
                if save_dir:
                    sidecar = {"title": meta.title, "doc_type": meta.doc_type, "filed_on": meta.filed_on,
                               "source_url": meta.source_url}
                    pdf_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
                result = ingest_pdf(store, embedder, pdf_path, meta, config)
                results.append(result)
                progress(f"  {result.status}: {meta.title[:80]} ({announcement.filed_on}, {result.pages} pages, "
                         f"{result.chunks} chunks){' ' + result.reason if result.reason else ''}")
                if not save_dir:
                    pdf_path.unlink(missing_ok=True)
            on_company_done(symbol)
    return results
