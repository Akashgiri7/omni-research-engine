"""SearXNG general web search provider adapter for OMNI Research Engine.

Queries an owner-configured SearXNG instance ``/search`` JSON endpoint via
OMNI's controlled ``fetch_public_page()`` and default connection-time IP-pinned
transport (``PinnedAsyncHTTPTransport``).

Security & Trust Boundaries:
- Requires an explicit HTTPS ``base_url`` configured by the application owner;
  no public SearXNG instance is hardcoded.
- Enforces OMNI's public URL policy without bypassing private/loopback/internal
  IP restrictions. Local or private-network SearXNG instances are intentionally
  unsupported until a dedicated internal-service policy is designed.
- Uses ``fetch_public_page()`` with ``same_origin_as`` derived from the
  configured instance origin, preserving TLS verification, connection-time IP
  pinning, peer IP verification, ``trust_env=False``, and the 2 MiB limit.
- Treats all SearXNG JSON responses, titles, URLs, and snippets strictly as
  untrusted external data and never fetches returned search-result URLs.
"""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from urllib.parse import urlencode, urlsplit, urlunsplit

import httpx
from pydantic import ValidationError

from omni_research import __version__
from omni_research.core.config import Settings, get_settings
from omni_research.crawling.http_fetcher import (
    FetchError,
    UnsupportedContentTypeError,
    fetch_public_page,
)
from omni_research.crawling.url_policy import (
    SCHEME_DEFAULT_PORTS,
    Resolver,
    UnsafeURLError,
    ensure_public_ip,
    parse_ip_literal,
    validate_domain_hostname,
)
from omni_research.search.models import (
    MAX_AGGREGATE_RESULTS,
    MAX_SNIPPET_LENGTH,
    MAX_TITLE_LENGTH,
    SearchQuery,
    SearchResult,
    normalize_search_url,
)

MAX_SEARXNG_RESULTS: int = MAX_AGGREGATE_RESULTS
DEFAULT_MIN_INTERVAL_SECONDS: float = 1.0
DEFAULT_SEARXNG_USER_AGENT: str = f"OMNIResearchEngine/{__version__}"

SEARXNG_HTTP_403_GUIDANCE: str = (
    "The configured SearXNG instance may have JSON output disabled. "
    "Its administrator must enable json under search.formats in settings.yml."
)

SleepFn = Callable[[float], Awaitable[None]]
TimeFn = Callable[[], float]


class SearXNGProviderError(ValueError):
    """Raised when SearXNG configuration, HTTP request, or JSON parsing fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_user_agent(user_agent: str) -> str:
    """Validate non-empty User-Agent header value without control characters."""
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise ValueError("user_agent must be a non-empty string.")
    cleaned = user_agent.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("user_agent must not contain control characters.")
    return cleaned


def _validate_searxng_base_url(base_url: str) -> tuple[str, str, str]:
    """Validate configured SearXNG HTTPS base URL syntactically without DNS calls.

    Returns:
        Tuple of ``(normalized_base_url, origin_url, search_endpoint_url)``.
    """
    if not isinstance(base_url, str) or not base_url:
        raise SearXNGProviderError("SearXNG base_url must be a non-empty HTTPS URL.")

    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in base_url):
        raise SearXNGProviderError(
            "SearXNG base_url must not contain whitespace or control characters."
        )

    if "?" in base_url or "#" in base_url:
        raise SearXNGProviderError(
            "SearXNG base_url must not contain query parameters or fragments."
        )

    try:
        parsed = urlsplit(base_url)
        parsed_port = parsed.port
    except ValueError as exc:
        raise SearXNGProviderError("Malformed SearXNG base_url.") from exc

    scheme = parsed.scheme.lower()
    if scheme != "https":
        raise SearXNGProviderError("SearXNG base_url must use the 'https' scheme.")

    if not parsed.netloc or "\\" in parsed.netloc:
        raise SearXNGProviderError("SearXNG base_url must contain a valid network location.")

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise SearXNGProviderError("SearXNG base_url must not contain embedded credentials.")

    host_port_part = parsed.netloc.rsplit("]", maxsplit=1)[-1]
    if ":" in host_port_part:
        _, _, raw_port = host_port_part.partition(":")
        if not raw_port or not raw_port.isdigit():
            raise SearXNGProviderError("Malformed port in SearXNG base_url.")

    expected_port = SCHEME_DEFAULT_PORTS["https"]
    if parsed_port is not None and parsed_port != expected_port:
        raise SearXNGProviderError(
            f"Port {parsed_port} is not allowed for HTTPS SearXNG base_url "
            f"(only standard port {expected_port} is permitted)."
        )

    raw_hostname = parsed.hostname
    if not raw_hostname:
        raise SearXNGProviderError("SearXNG base_url must include a valid hostname.")

    normalized_host = raw_hostname.rstrip(".").lower()
    if not normalized_host or "%" in normalized_host:
        raise SearXNGProviderError("SearXNG base_url must include a valid hostname.")

    try:
        ip_literal = parse_ip_literal(normalized_host)
        if ip_literal is not None:
            ensure_public_ip(ip_literal, source="SearXNG base_url")
            canonical_host = (
                f"[{ip_literal.compressed}]" if ip_literal.version == 6 else ip_literal.compressed
            )
        else:
            canonical_host = validate_domain_hostname(normalized_host)
    except UnsafeURLError as exc:
        raise SearXNGProviderError(str(exc)) from exc

    raw_path = parsed.path
    if "//" in raw_path or ".." in raw_path.split("/"):
        raise SearXNGProviderError("SearXNG base_url contains an invalid path.")

    path_prefix = raw_path.rstrip("/")
    if path_prefix and not path_prefix.startswith("/"):
        raise SearXNGProviderError("SearXNG base_url path must be valid.")

    netloc = f"{canonical_host}:{parsed_port}" if parsed_port is not None else canonical_host
    origin_url = urlunsplit(("https", netloc, "", "", ""))
    normalized_base = urlunsplit(("https", netloc, path_prefix, "", ""))
    search_path = f"{path_prefix}/search" if path_prefix else "/search"
    search_endpoint = urlunsplit(("https", netloc, search_path, "", ""))
    return normalized_base, origin_url, search_endpoint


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


def _parse_searxng_results(
    body: bytes,
    *,
    max_results: int,
    retrieved_at: datetime,
) -> list[SearchResult]:
    """Parse SearXNG JSON response bytes into validated SearchResult objects."""
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SearXNGProviderError("SearXNG API returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise SearXNGProviderError("SearXNG API response must be a JSON object.")

    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise SearXNGProviderError("SearXNG API response is missing a 'results' list.")

    parsed_results: list[SearchResult] = []
    for raw_item in raw_results:
        if len(parsed_results) >= max_results:
            break
        if not isinstance(raw_item, dict):
            continue

        title = _clean_text(raw_item.get("title"))
        if title is None:
            continue
        bounded_title = _truncate_text(title, MAX_TITLE_LENGTH)

        raw_url = raw_item.get("url")
        if not isinstance(raw_url, str) or not raw_url.strip():
            continue
        candidate_url = raw_url.strip()

        raw_snippet = _clean_text(raw_item.get("content"))
        snippet = _truncate_text(raw_snippet, MAX_SNIPPET_LENGTH) if raw_snippet is not None else ""

        try:
            normalized_url = normalize_search_url(candidate_url)
            search_result = SearchResult(
                title=bounded_title,
                url=candidate_url,
                normalized_url=normalized_url,
                snippet=snippet,
                provider="searxng",
                rank=len(parsed_results) + 1,
                retrieved_at=retrieved_at,
            )
        except (ValidationError, ValueError):
            continue

        parsed_results.append(search_result)

    return parsed_results


class SearXNGSearchProvider:
    """SearchProvider implementation backed by an owner-configured SearXNG instance."""

    name: str = "searxng"

    def __init__(
        self,
        base_url: str,
        *,
        settings: Settings | None = None,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: SleepFn | None = None,
        time_fn: TimeFn | None = None,
        min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
        user_agent: str = DEFAULT_SEARXNG_USER_AGENT,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative.")

        normalized_base, origin_url, search_endpoint = _validate_searxng_base_url(base_url)
        self.base_url: str = normalized_base
        self.origin: str = origin_url
        self._search_endpoint: str = search_endpoint
        self._settings: Settings | None = settings
        self._resolver: Resolver | None = resolver
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._sleep: SleepFn = sleep_fn if sleep_fn is not None else asyncio.sleep
        self._time: TimeFn = time_fn if time_fn is not None else time.monotonic
        self.min_interval_seconds: float = float(min_interval_seconds)
        self._user_agent: str = _validate_user_agent(user_agent)
        self._lock: asyncio.Lock = asyncio.Lock()
        self._last_request_at: float | None = None

    def build_request_url(self, query: SearchQuery) -> str:
        """Build the SearXNG ``/search`` query URL using ``urllib.parse.urlencode``."""
        params: dict[str, str] = {
            "q": query.query,
            "format": "json",
        }
        if query.language is not None:
            params["language"] = query.language
        return f"{self._search_endpoint}?{urlencode(params)}"

    async def _enforce_rate_limit(self) -> None:
        """Sleep only for the remaining interval after prior requests."""
        if self._last_request_at is None or self.min_interval_seconds <= 0.0:
            return
        elapsed = self._time() - self._last_request_at
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0.0:
            await self._sleep(remaining)

    async def search(self, query: SearchQuery) -> Sequence[SearchResult]:
        """Query the configured SearXNG instance sequentially and return SearchResults."""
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
                    same_origin_as=self.origin,
                    user_agent=self._user_agent,
                )
            except asyncio.CancelledError:
                raise
            except UnsafeURLError as exc:
                raise SearXNGProviderError(
                    "SearXNG API request blocked by URL safety policy."
                ) from exc
            except UnsupportedContentTypeError as exc:
                raise SearXNGProviderError(
                    "SearXNG API returned an unsupported content type."
                ) from exc
            except FetchError as exc:
                if exc.status_code == 403:
                    raise SearXNGProviderError(
                        SEARXNG_HTTP_403_GUIDANCE,
                        status_code=403,
                    ) from exc
                if exc.status_code == 429:
                    raise SearXNGProviderError(
                        "SearXNG API rate limit exceeded (HTTP 429).",
                        status_code=429,
                    ) from exc
                if exc.status_code is not None:
                    raise SearXNGProviderError(
                        f"SearXNG API returned HTTP status {exc.status_code}.",
                        status_code=exc.status_code,
                    ) from exc
                if "timed out" in str(exc).lower():
                    raise SearXNGProviderError("SearXNG API request timed out.") from exc
                raise SearXNGProviderError("SearXNG API network request failed.") from exc
            finally:
                self._last_request_at = self._time()

        if fetched.content_type != "application/json":
            raise SearXNGProviderError(
                f"SearXNG API returned unexpected content type '{fetched.content_type}'."
            )

        retrieved_at = datetime.now(UTC)
        return _parse_searxng_results(
            fetched.body,
            max_results=min(validated_query.max_results, MAX_SEARXNG_RESULTS),
            retrieved_at=retrieved_at,
        )
