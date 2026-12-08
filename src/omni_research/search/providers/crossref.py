"""Crossref REST API search provider adapter for OMNI Research Engine.

Retrieves scholarly publication metadata from the official Crossref ``/works``
endpoint using OMNI's controlled ``fetch_public_page()`` and default
connection-time IP-pinned transport (``PinnedAsyncHTTPTransport``).

Security & Trust Boundaries:
- Uses ``fetch_public_page()`` with ``same_origin_as="https://api.crossref.org"``
  and never instantiates an independent ``httpx.AsyncClient`` or bypasses TLS
  verification or IP pinning.
- Treats all Crossref JSON payloads, titles, DOIs, publishers, and container
  titles strictly as untrusted external data.
- Never fetches DOI target pages, article websites, or PDFs.
- Enforces conservative sequential rate limiting (default 1.0 s between
  requests) and fails clearly on HTTP 429 without aggressive retries.
"""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from urllib.parse import quote, urlencode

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

CROSSREF_WORKS_URL: str = "https://api.crossref.org/works"
CROSSREF_ORIGIN: str = "https://api.crossref.org"
CROSSREF_DOI_BASE_URL: str = "https://doi.org"
MAX_CROSSREF_ROWS: int = MAX_AGGREGATE_RESULTS
DEFAULT_MIN_INTERVAL_SECONDS: float = 1.0
DEFAULT_CROSSREF_USER_AGENT: str = f"OMNIResearchEngine/{__version__}"

_DATE_FIELD_PREFERENCE: tuple[str, ...] = (
    "published-print",
    "published-online",
    "published",
    "issued",
    "created",
)
_DOI_PATTERN = re.compile(r"^10\.[^/\s\\]+/[^\s\\]+$")

SleepFn = Callable[[float], Awaitable[None]]
TimeFn = Callable[[], float]


class CrossrefProviderError(Exception):
    """Raised when querying or parsing the Crossref REST API fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_contact_email(contact_email: str | None) -> str | None:
    """Validate optional polite-pool contact email without allowing header injection."""
    if contact_email is None:
        return None
    cleaned = contact_email.strip()
    if not cleaned:
        raise ValueError("contact_email must not be blank when provided.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("contact_email must not contain whitespace or control characters.")
    if "@" not in cleaned or cleaned.startswith("@") or cleaned.endswith("@"):
        raise ValueError("contact_email must be a valid email address.")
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


def _extract_title(item: dict[str, object]) -> str | None:
    """Extract the first non-empty string from Crossref's ``title`` array."""
    raw_titles = item.get("title")
    if not isinstance(raw_titles, list):
        return None
    for candidate in raw_titles:
        cleaned = _clean_text(candidate)
        if cleaned is not None:
            return _truncate_text(cleaned, MAX_TITLE_LENGTH)
    return None


def _extract_doi_url(item: dict[str, object]) -> str | None:
    """Validate Crossref DOI string and construct a safe ``https://doi.org/{doi}`` URL."""
    raw_doi = item.get("DOI")
    if not isinstance(raw_doi, str):
        return None
    doi = raw_doi.strip()
    if not doi or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in doi):
        return None
    if not _DOI_PATTERN.match(doi):
        return None
    if ".." in doi.split("/"):
        return None

    encoded_doi = quote(doi, safe="/-._~")
    return f"{CROSSREF_DOI_BASE_URL}/{encoded_doi}"


def _extract_container_title(item: dict[str, object]) -> str | None:
    """Extract the first non-empty journal/container name from ``container-title``."""
    raw_containers = item.get("container-title")
    if not isinstance(raw_containers, list):
        return None
    for candidate in raw_containers:
        cleaned = _clean_text(candidate)
        if cleaned is not None:
            return cleaned
    return None


def _extract_publication_year(item: dict[str, object]) -> int | None:
    """Extract publication year, preferring published-print then published-online."""
    for field_name in _DATE_FIELD_PREFERENCE:
        date_obj = item.get(field_name)
        if not isinstance(date_obj, dict):
            continue
        date_parts = date_obj.get("date-parts")
        if not isinstance(date_parts, list) or not date_parts:
            continue
        first_part = date_parts[0]
        if not isinstance(first_part, list) or not first_part:
            continue
        raw_year = first_part[0]
        if (
            isinstance(raw_year, int)
            and not isinstance(raw_year, bool)
            and 1000 <= raw_year <= 9999
        ):
            return raw_year
    return None


def _build_snippet(
    *,
    journal: str | None,
    publisher: str | None,
    year: int | None,
) -> str:
    """Build a concise metadata-only snippet using fields actually present."""
    parts: list[str] = []
    if journal is not None:
        parts.append(f"Journal: {journal}")
    if publisher is not None:
        parts.append(f"Publisher: {publisher}")
    if year is not None:
        parts.append(f"Year: {year}")
    if not parts:
        return ""
    return _truncate_text(" | ".join(parts), MAX_SNIPPET_LENGTH)


def _parse_crossref_items(
    body: bytes,
    *,
    max_results: int,
    retrieved_at: datetime,
) -> list[SearchResult]:
    """Parse Crossref JSON response bytes into validated SearchResult objects."""
    try:
        decoded = body.decode("utf-8")
        payload = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CrossrefProviderError("Crossref API returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise CrossrefProviderError("Crossref API response must be a JSON object.")

    message = payload.get("message")
    if not isinstance(message, dict):
        raise CrossrefProviderError("Crossref API response is missing a 'message' object.")

    items = message.get("items")
    if not isinstance(items, list):
        raise CrossrefProviderError("Crossref API response is missing an 'items' list.")

    results: list[SearchResult] = []
    for raw_item in items:
        if len(results) >= max_results:
            break
        if not isinstance(raw_item, dict):
            continue

        title = _extract_title(raw_item)
        doi_url = _extract_doi_url(raw_item)
        if title is None or doi_url is None:
            continue

        publisher = _clean_text(raw_item.get("publisher"))
        journal = _extract_container_title(raw_item)
        year = _extract_publication_year(raw_item)
        snippet = _build_snippet(journal=journal, publisher=publisher, year=year)

        try:
            normalized_url = normalize_search_url(doi_url)
            result = SearchResult(
                title=title,
                url=doi_url,
                normalized_url=normalized_url,
                snippet=snippet,
                provider="crossref",
                rank=len(results) + 1,
                retrieved_at=retrieved_at,
            )
        except (ValidationError, ValueError):
            continue

        results.append(result)

    return results


class CrossrefSearchProvider:
    """SearchProvider implementation backed by the official Crossref REST API."""

    name: str = "crossref"

    def __init__(
        self,
        *,
        contact_email: str | None = None,
        min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
        settings: Settings | None = None,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: SleepFn | None = None,
        time_fn: TimeFn | None = None,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative.")

        self._contact_email: str | None = _validate_contact_email(contact_email)
        self.min_interval_seconds: float = float(min_interval_seconds)
        self._settings: Settings | None = settings
        self._resolver: Resolver | None = resolver
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._sleep: SleepFn = sleep_fn if sleep_fn is not None else asyncio.sleep
        self._time: TimeFn = time_fn if time_fn is not None else time.monotonic
        self._user_agent: str = DEFAULT_CROSSREF_USER_AGENT
        self._lock: asyncio.Lock = asyncio.Lock()
        self._last_request_at: float | None = None

    def build_request_url(self, query: SearchQuery) -> str:
        """Build the Crossref ``/works`` query URL using ``urllib.parse.urlencode``."""
        rows = min(query.max_results, MAX_CROSSREF_ROWS)
        params: dict[str, str | int] = {
            "query.bibliographic": query.query,
            "rows": rows,
        }
        if self._contact_email is not None:
            params["mailto"] = self._contact_email
        return f"{CROSSREF_WORKS_URL}?{urlencode(params)}"

    async def _enforce_rate_limit(self) -> None:
        """Sleep only when needed to maintain min_interval_seconds after prior requests."""
        if self._last_request_at is None or self.min_interval_seconds <= 0.0:
            return
        elapsed = self._time() - self._last_request_at
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0.0:
            await self._sleep(remaining)

    async def search(self, query: SearchQuery) -> Sequence[SearchResult]:
        """Query Crossref ``/works`` sequentially and return normalized SearchResults."""
        validated_query = SearchQuery.model_validate(query)
        request_url = self.build_request_url(validated_query)
        active_settings = self._settings if self._settings is not None else get_settings()

        async with self._lock:
            await self._enforce_rate_limit()
            self._last_request_at = self._time()
            try:
                fetched = await fetch_public_page(
                    request_url,
                    settings=active_settings,
                    resolver=self._resolver,
                    transport=self._transport,
                    same_origin_as=CROSSREF_ORIGIN,
                    user_agent=self._user_agent,
                )
            except asyncio.CancelledError:
                raise
            except UnsafeURLError as exc:
                raise CrossrefProviderError(
                    "Crossref API request blocked by URL safety policy."
                ) from exc
            except FetchError as exc:
                if exc.status_code == 429:
                    raise CrossrefProviderError(
                        "Crossref API rate limit exceeded (HTTP 429).",
                        status_code=429,
                    ) from exc
                if exc.status_code is not None:
                    raise CrossrefProviderError(
                        f"Crossref API returned HTTP status {exc.status_code}.",
                        status_code=exc.status_code,
                    ) from exc
                if "timed out" in str(exc).lower():
                    raise CrossrefProviderError("Crossref API request timed out.") from exc
                raise CrossrefProviderError("Crossref API network request failed.") from exc
            finally:
                self._last_request_at = self._time()

        if fetched.content_type != "application/json":
            raise CrossrefProviderError(
                f"Crossref API returned unexpected content type '{fetched.content_type}'."
            )

        retrieved_at = datetime.now(UTC)
        return _parse_crossref_items(
            fetched.body,
            max_results=min(validated_query.max_results, MAX_CROSSREF_ROWS),
            retrieved_at=retrieved_at,
        )
