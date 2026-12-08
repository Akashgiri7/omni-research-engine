"""NCBI PubMed E-utilities search provider adapter for OMNI Research Engine.

Queries the official NCBI E-utilities ``esearch.fcgi`` and ``esummary.fcgi``
JSON endpoints via OMNI's controlled ``fetch_public_page()`` and default
connection-time IP-pinned transport (``PinnedAsyncHTTPTransport``).

Security & Trust Boundaries:
- Uses ``fetch_public_page()`` with
  ``same_origin_as="https://eutils.ncbi.nlm.nih.gov"`` and never instantiates
  an independent ``httpx.AsyncClient`` or bypasses TLS verification or IP
  pinning.
- Treats all NCBI JSON payloads, titles, authors, dates, and DOIs strictly as
  untrusted external data.
- Never fetches individual PubMed HTML pages or full-text PDFs.
- Enforces conservative sequential rate limiting (default 1.0 s between
  E-utilities HTTP requests, covering both ESearch and ESummary) and fails
  clearly on HTTP 429 without aggressive retries.
"""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from urllib.parse import urlencode

import httpx
from pydantic import ValidationError

from omni_research import __version__
from omni_research.core.config import Settings, get_settings
from omni_research.crawling.http_fetcher import FetchError, fetch_public_page
from omni_research.crawling.url_policy import Resolver, UnsafeURLError
from omni_research.search.models import (
    MAX_AGGREGATE_RESULTS,
    MAX_SNIPPET_LENGTH,
    MAX_TITLE_LENGTH,
    SearchQuery,
    SearchResult,
    normalize_search_url,
)

PUBMED_ESEARCH_URL: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY_URL: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
NCBI_ORIGIN: str = "https://eutils.ncbi.nlm.nih.gov"
PUBMED_ARTICLE_BASE_URL: str = "https://pubmed.ncbi.nlm.nih.gov"
NCBI_TOOL_NAME: str = "OMNIResearchEngine"
MAX_PUBMED_RESULTS: int = MAX_AGGREGATE_RESULTS
DEFAULT_MIN_INTERVAL_SECONDS: float = 1.0
DEFAULT_PUBMED_USER_AGENT: str = f"OMNIResearchEngine/{__version__}"

_MAX_DISPLAY_AUTHORS: int = 5
_DOI_PATTERN = re.compile(r"^10\.[^/\s\\]+/[^\s\\]+$")

SleepFn = Callable[[float], Awaitable[None]]
TimeFn = Callable[[], float]


class PubMedProviderError(Exception):
    """Raised when querying or parsing the NCBI PubMed E-utilities API fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_email(email: str | None) -> str | None:
    """Validate optional developer contact email without allowing injection."""
    if email is None:
        return None
    cleaned = email.strip()
    if not cleaned:
        raise ValueError("email must not be blank when provided.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("email must not contain whitespace or control characters.")
    if "@" not in cleaned or cleaned.startswith("@") or cleaned.endswith("@"):
        raise ValueError("email must be a valid email address.")
    return cleaned


def _clean_text(value: object) -> str | None:
    """Collapse whitespace on a non-empty string field, returning None otherwise."""
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned if cleaned else None


def _truncate_text(value: str, max_length: int) -> str:
    """Truncate text cleanly to fit model field bounds."""
    if len(value) <= max_length:
        return value
    if max_length <= 3:
        return value[:max_length]
    return f"{value[: max_length - 3].rstrip()}..."


def _is_valid_pmid(value: object) -> str | None:
    """Validate that a PubMed identifier is a non-empty ASCII digit string."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return None
    return cleaned


def _parse_esearch_pmids(payload: dict[str, object], *, max_results: int) -> list[str]:
    """Extract ordered, validated, deduplicated PMIDs from an ESearch JSON object."""
    esearchresult = payload.get("esearchresult")
    if not isinstance(esearchresult, dict):
        raise PubMedProviderError("NCBI ESearch response is missing an 'esearchresult' object.")

    raw_idlist = esearchresult.get("idlist")
    if not isinstance(raw_idlist, list):
        raise PubMedProviderError("NCBI ESearch response is missing an 'idlist' list.")

    valid_pmids: list[str] = []
    seen: set[str] = set()
    for raw_id in raw_idlist:
        if len(valid_pmids) >= max_results:
            break
        pmid = _is_valid_pmid(raw_id)
        if pmid is None or pmid in seen:
            continue
        seen.add(pmid)
        valid_pmids.append(pmid)

    return valid_pmids


def _extract_authors(record: dict[str, object]) -> list[str]:
    """Extract cleaned author names from an ESummary record."""
    raw_authors = record.get("authors")
    if not isinstance(raw_authors, list):
        return []
    authors: list[str] = []
    for entry in raw_authors:
        if not isinstance(entry, dict):
            continue
        name = _clean_text(entry.get("name"))
        if name is not None:
            authors.append(name)
    return authors


def _extract_journal(record: dict[str, object]) -> str | None:
    """Extract journal or source metadata from an ESummary record."""
    return _clean_text(record.get("source")) or _clean_text(record.get("fulljournalname"))


def _extract_pubdate(record: dict[str, object]) -> str | None:
    """Extract publication date string without inventing missing dates."""
    return _clean_text(record.get("pubdate")) or _clean_text(record.get("epubdate"))


def _extract_doi(record: dict[str, object]) -> str | None:
    """Extract a validated DOI from ESummary articleids or elocationid when present."""
    raw_article_ids = record.get("articleids")
    if isinstance(raw_article_ids, list):
        for entry in raw_article_ids:
            if not isinstance(entry, dict):
                continue
            idtype = _clean_text(entry.get("idtype"))
            if idtype is not None and idtype.lower() == "doi":
                candidate = _clean_text(entry.get("value"))
                if candidate is not None and _DOI_PATTERN.match(candidate):
                    return candidate

    raw_elocation = _clean_text(record.get("elocationid"))
    if raw_elocation is not None and raw_elocation.lower().startswith("doi:"):
        candidate = raw_elocation[4:].strip()
        if _DOI_PATTERN.match(candidate):
            return candidate

    return None


def _build_snippet(
    *,
    authors: list[str],
    journal: str | None,
    pubdate: str | None,
    doi: str | None,
) -> str:
    """Build a concise PubMed summary from metadata fields actually present."""
    parts: list[str] = []
    if authors:
        displayed = ", ".join(authors[:_MAX_DISPLAY_AUTHORS])
        if len(authors) > _MAX_DISPLAY_AUTHORS:
            displayed = f"{displayed}, et al."
        parts.append(f"Authors: {displayed}")
    if journal is not None:
        parts.append(f"Journal: {journal}")
    if pubdate is not None:
        parts.append(f"Published: {pubdate}")
    if doi is not None:
        parts.append(f"DOI: {doi}")
    if not parts:
        return ""
    return _truncate_text(" | ".join(parts), MAX_SNIPPET_LENGTH)


def _parse_esummary_results(
    payload: dict[str, object],
    *,
    ordered_pmids: Sequence[str],
    max_results: int,
    retrieved_at: datetime,
) -> list[SearchResult]:
    """Parse ESummary JSON payload into SearchResult objects preserving ESearch order."""
    result_obj = payload.get("result")
    if not isinstance(result_obj, dict):
        raise PubMedProviderError("NCBI ESummary response is missing a 'result' object.")

    raw_uids = result_obj.get("uids")
    if not isinstance(raw_uids, list):
        raise PubMedProviderError("NCBI ESummary response is missing a 'uids' list.")

    valid_uids: set[str] = set()
    for raw_uid in raw_uids:
        uid = _is_valid_pmid(raw_uid)
        if uid is not None:
            valid_uids.add(uid)

    if not valid_uids:
        return []

    results: list[SearchResult] = []
    for pmid in ordered_pmids:
        if len(results) >= max_results:
            break
        if pmid not in valid_uids:
            continue

        record = result_obj.get(pmid)
        if not isinstance(record, dict):
            continue

        raw_record_uid = record.get("uid")
        if raw_record_uid is not None and _is_valid_pmid(raw_record_uid) != pmid:
            continue

        title = _clean_text(record.get("title"))
        if title is None:
            continue
        bounded_title = _truncate_text(title, MAX_TITLE_LENGTH)

        article_url = f"{PUBMED_ARTICLE_BASE_URL}/{pmid}/"
        authors = _extract_authors(record)
        journal = _extract_journal(record)
        pubdate = _extract_pubdate(record)
        doi = _extract_doi(record)
        snippet = _build_snippet(
            authors=authors,
            journal=journal,
            pubdate=pubdate,
            doi=doi,
        )

        try:
            normalized_url = normalize_search_url(article_url)
            search_result = SearchResult(
                title=bounded_title,
                url=article_url,
                normalized_url=normalized_url,
                snippet=snippet,
                provider="pubmed",
                rank=len(results) + 1,
                retrieved_at=retrieved_at,
            )
        except (ValidationError, ValueError):
            continue

        results.append(search_result)

    return results


class PubMedSearchProvider:
    """SearchProvider implementation backed by the NCBI PubMed E-utilities API."""

    name: str = "pubmed"

    def __init__(
        self,
        *,
        email: str | None = None,
        min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
        settings: Settings | None = None,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: SleepFn | None = None,
        time_fn: TimeFn | None = None,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative.")

        self._email: str | None = _validate_email(email)
        self.min_interval_seconds: float = float(min_interval_seconds)
        self._settings: Settings | None = settings
        self._resolver: Resolver | None = resolver
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._sleep: SleepFn = sleep_fn if sleep_fn is not None else asyncio.sleep
        self._time: TimeFn = time_fn if time_fn is not None else time.monotonic
        self._user_agent: str = DEFAULT_PUBMED_USER_AGENT
        self._lock: asyncio.Lock = asyncio.Lock()
        self._last_request_at: float | None = None

    def build_esearch_url(self, query: SearchQuery) -> str:
        """Build the NCBI ESearch URL using ``urllib.parse.urlencode``."""
        retmax = min(query.max_results, MAX_PUBMED_RESULTS)
        params: dict[str, str | int] = {
            "db": "pubmed",
            "term": query.query,
            "retmax": retmax,
            "retmode": "json",
            "tool": NCBI_TOOL_NAME,
        }
        if self._email is not None:
            params["email"] = self._email
        return f"{PUBMED_ESEARCH_URL}?{urlencode(params)}"

    def build_esummary_url(self, pmids: Sequence[str]) -> str:
        """Build the NCBI ESummary URL for validated PMIDs using ``urllib.parse.urlencode``."""
        params: dict[str, str] = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "json",
            "tool": NCBI_TOOL_NAME,
        }
        if self._email is not None:
            params["email"] = self._email
        return f"{PUBMED_ESUMMARY_URL}?{urlencode(params)}"

    async def _enforce_rate_limit(self) -> None:
        """Sleep only for the remaining interval since the previous NCBI request."""
        if self._last_request_at is None or self.min_interval_seconds <= 0.0:
            return
        elapsed = self._time() - self._last_request_at
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0.0:
            await self._sleep(remaining)

    async def _rate_limited_fetch_json(
        self,
        url: str,
        *,
        settings: Settings,
        endpoint_label: str,
    ) -> dict[str, object]:
        """Execute one rate-limited, pinned HTTP GET and decode JSON safely."""
        await self._enforce_rate_limit()
        self._last_request_at = self._time()
        try:
            fetched = await fetch_public_page(
                url,
                settings=settings,
                resolver=self._resolver,
                transport=self._transport,
                same_origin_as=NCBI_ORIGIN,
                user_agent=self._user_agent,
            )
        except asyncio.CancelledError:
            raise
        except UnsafeURLError as exc:
            raise PubMedProviderError(
                f"NCBI {endpoint_label} request blocked by URL safety policy."
            ) from exc
        except FetchError as exc:
            if exc.status_code == 429:
                raise PubMedProviderError(
                    f"NCBI {endpoint_label} rate limit exceeded (HTTP 429).",
                    status_code=429,
                ) from exc
            if exc.status_code is not None:
                raise PubMedProviderError(
                    f"NCBI {endpoint_label} returned HTTP status {exc.status_code}.",
                    status_code=exc.status_code,
                ) from exc
            if "timed out" in str(exc).lower():
                raise PubMedProviderError(f"NCBI {endpoint_label} request timed out.") from exc
            raise PubMedProviderError(f"NCBI {endpoint_label} network request failed.") from exc
        finally:
            self._last_request_at = self._time()

        if fetched.content_type != "application/json":
            raise PubMedProviderError(
                f"NCBI {endpoint_label} returned unexpected content type "
                f"'{fetched.content_type}'."
            )

        try:
            payload = json.loads(fetched.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PubMedProviderError(f"NCBI {endpoint_label} returned invalid JSON.") from exc

        if not isinstance(payload, dict):
            raise PubMedProviderError(
                f"NCBI {endpoint_label} response must be a JSON object."
            )

        return payload

    async def search(self, query: SearchQuery) -> Sequence[SearchResult]:
        """Query PubMed via ESearch and ESummary sequentially and return SearchResults."""
        validated_query = SearchQuery.model_validate(query)
        max_results = min(validated_query.max_results, MAX_PUBMED_RESULTS)
        active_settings = self._settings if self._settings is not None else get_settings()

        async with self._lock:
            esearch_url = self.build_esearch_url(validated_query)
            esearch_payload = await self._rate_limited_fetch_json(
                esearch_url,
                settings=active_settings,
                endpoint_label="ESearch",
            )
            pmids = _parse_esearch_pmids(esearch_payload, max_results=max_results)
            if not pmids:
                return []

            esummary_url = self.build_esummary_url(pmids)
            esummary_payload = await self._rate_limited_fetch_json(
                esummary_url,
                settings=active_settings,
                endpoint_label="ESummary",
            )

        retrieved_at = datetime.now(UTC)
        return _parse_esummary_results(
            esummary_payload,
            ordered_pmids=pmids,
            max_results=max_results,
            retrieved_at=retrieved_at,
        )
