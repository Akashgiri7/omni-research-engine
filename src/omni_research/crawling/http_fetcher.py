"""Controlled asynchronous HTTP fetching engine for OMNI Research Engine.

This module retrieves publicly accessible web pages using ``httpx.AsyncClient``
while enforcing URL validation, manual redirect verification, strict payload
size limits, content-type filtering, and conservative connection/timeout limits
suitable for a 4 GB RAM environment.

Important Security Notes & Limitations:
- **Connection-Time IP Pinning:** By default, ``fetch_public_page()`` uses
  ``PinnedAsyncHTTPTransport``, which resolves and validates DNS results at the
  TCP connection boundary, connects strictly by validated numeric IP, and
  verifies the connected socket's peer address before TLS or HTTP bytes are
  transmitted, mitigating DNS rebinding (TOCTOU) in the outbound TCP path.
- **Not Safe for Direct Public Exposure:** User-space IP pinning does not
  replace network-level egress isolation. Do not expose this fetcher directly
  through a publicly accessible API endpoint until a future security milestone
  places outbound fetches behind a suitably isolated egress network or proxy.
"""

from collections.abc import Iterable
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from omni_research.core.config import Settings, get_settings
from omni_research.crawling.pinned_transport import PinnedAsyncHTTPTransport
from omni_research.crawling.url_policy import (
    SCHEME_DEFAULT_PORTS,
    Resolver,
    UnsafeURLError,
    validate_public_http_url,
)

MAX_RESPONSE_BYTES: int = 2 * 1024 * 1024  # 2 MiB decoded body cap
MAX_REDIRECTS: int = 5

REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})

SUPPORTED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "application/json",
        "application/xml",
        "text/xml",
    }
)

SAFE_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "content-type",
        "content-length",
        "content-language",
        "cache-control",
        "etag",
        "last-modified",
        "date",
        "x-robots-tag",
        "vary",
    }
)

DEFAULT_REQUEST_HEADERS: dict[str, str] = {
    "User-Agent": "OMNI-Research-Engine/0.1",
    "Accept": (
        "text/html, application/xhtml+xml, text/plain, "
        "application/json, application/xml, text/xml"
    ),
}


class FetchError(Exception):
    """Base exception raised when fetching a public web page fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class UnsupportedContentTypeError(FetchError):
    """Raised when the response Content-Type is missing or unsupported."""


class ResponseTooLargeError(FetchError):
    """Raised when the response exceeds the maximum permitted byte limit."""


class TooManyRedirectsError(FetchError):
    """Raised when redirects exceed the allowed maximum or form a loop."""


class FetchedPage(BaseModel):
    """Structured result for a successfully fetched public web page."""

    model_config = ConfigDict(frozen=True)

    requested_url: str = Field(description="Original URL requested by the caller.")
    final_url: str = Field(description="Final validated URL after any redirects.")
    status_code: int = Field(description="Final HTTP status code.")
    content_type: str = Field(description="Normalized media type of the response body.")
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="Filtered response headers restricted to safe metadata fields.",
    )
    body: bytes = Field(description="Raw decoded response body bytes.")
    redirect_history: list[str] = Field(
        default_factory=list,
        description="Ordered list of intermediate validated URLs that redirected.",
    )


def _build_timeout(settings: Settings) -> httpx.Timeout:
    """Build explicit connect and response timeouts from Settings."""
    total = float(settings.request_timeout_seconds)
    connect = min(5.0, total)
    return httpx.Timeout(timeout=total, connect=connect, read=total, write=connect, pool=connect)


def _build_async_client(
    settings: Settings,
    *,
    resolver: Resolver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create a hardened, resource-bounded httpx.AsyncClient instance."""
    limits = httpx.Limits(
        max_connections=4,
        max_keepalive_connections=2,
        keepalive_expiry=5.0,
    )
    active_transport = (
        transport
        if transport is not None
        else PinnedAsyncHTTPTransport(
            verify=True,
            trust_env=False,
            limits=limits,
            resolver=resolver,
        )
    )
    return httpx.AsyncClient(
        timeout=_build_timeout(settings),
        limits=limits,
        follow_redirects=False,
        trust_env=False,
        verify=True,
        transport=active_transport,
    )


def _parse_content_type(raw_value: str | None) -> str:
    """Extract and validate the lowercase MIME media type from Content-Type."""
    if not raw_value:
        raise UnsupportedContentTypeError("Response is missing a Content-Type header.")

    media_type = raw_value.split(";", maxsplit=1)[0].strip().lower()
    if media_type not in SUPPORTED_CONTENT_TYPES:
        raise UnsupportedContentTypeError(
            f"Unsupported Content-Type '{media_type}'. Allowed types: "
            f"{', '.join(sorted(SUPPORTED_CONTENT_TYPES))}."
        )
    return media_type


def _check_content_length(raw_value: str | None, *, max_bytes: int) -> None:
    """Reject responses declaring a Content-Length larger than max_bytes."""
    if raw_value is None:
        return
    try:
        declared_length = int(raw_value.strip())
    except ValueError:
        return
    if declared_length > max_bytes:
        raise ResponseTooLargeError(
            f"Declared Content-Length ({declared_length} bytes) exceeds "
            f"limit of {max_bytes} bytes."
        )


def _filter_safe_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Keep only allowlisted, non-sensitive response headers."""
    filtered: dict[str, str] = {}
    for name, value in headers:
        lowered = name.lower()
        if lowered in SAFE_RESPONSE_HEADERS:
            filtered[lowered] = value
    return filtered


async def _read_bounded_body(response: httpx.Response, *, max_bytes: int) -> bytes:
    """Stream response chunks while enforcing the maximum decoded body size."""
    buffer = bytearray()
    async for chunk in response.aiter_bytes():
        if len(buffer) + len(chunk) > max_bytes:
            raise ResponseTooLargeError(
                f"Streamed response body exceeded limit of {max_bytes} bytes."
            )
        buffer.extend(chunk)
    return bytes(buffer)


def _extract_origin(url: str) -> tuple[str, str, int]:
    """Return canonical (scheme, host, effective_port) tuple for an HTTP(S) URL."""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").rstrip(".").lower()
    port = parsed.port if parsed.port is not None else SCHEME_DEFAULT_PORTS[scheme]
    return (scheme, host, port)


async def fetch_public_page(
    url: str,
    *,
    settings: Settings | None = None,
    resolver: Resolver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    same_origin_as: str | None = None,
    user_agent: str | None = None,
) -> FetchedPage:
    """Fetch a public HTTP/HTTPS page with URL validation and resource limits.

    Validates the initial URL and every manual redirect target using
    ``validate_public_http_url()`` before issuing each GET request, enforces
    content-type and 2 MiB body-size limits, and strips sensitive headers.

    Note:
        DNS validation prior to ``httpx`` connection does not eliminate DNS
        rebinding (TOCTOU). See module docstring for limitations.

    Args:
        url: Initial public HTTP or HTTPS URL to retrieve.
        settings: Optional ``Settings`` instance; defaults to ``get_settings()``.
        resolver: Optional DNS resolver passed to ``validate_public_http_url()``.
        transport: Optional HTTPX async transport (e.g. ``httpx.MockTransport``
            in tests).
        same_origin_as: Optional origin URL; when provided, the initial URL and
            every redirect target must share the exact same origin
            ``(scheme, host, effective_port)``.
        user_agent: Optional custom ``User-Agent`` header value for the request.

    Returns:
        A ``FetchedPage`` containing metadata, safe headers, body bytes, and
        redirect history.

    Raises:
        UnsafeURLError: If the initial URL or any redirect target fails URL
            safety validation or violates ``same_origin_as``.
        TooManyRedirectsError: If redirects exceed ``MAX_REDIRECTS`` or loop.
        UnsupportedContentTypeError: If the response Content-Type is missing or
            unsupported.
        ResponseTooLargeError: If declared Content-Length or streamed body bytes
            exceed ``MAX_RESPONSE_BYTES`` (2 MiB).
        FetchError: On HTTP error status codes (>= 400), missing redirect
            locations, network failures, or timeouts.
    """
    active_settings = settings if settings is not None else get_settings()
    expected_origin = (
        _extract_origin(validate_public_http_url(same_origin_as, resolver=resolver))
        if same_origin_as is not None
        else None
    )
    request_headers = (
        {**DEFAULT_REQUEST_HEADERS, "User-Agent": user_agent}
        if user_agent is not None
        else DEFAULT_REQUEST_HEADERS
    )

    candidate_url = url
    redirect_history: list[str] = []
    visited_urls: set[str] = set()

    async with _build_async_client(
        active_settings,
        resolver=resolver,
        transport=transport,
    ) as client:
        while True:
            validated_url = validate_public_http_url(candidate_url, resolver=resolver)
            if expected_origin is not None and _extract_origin(validated_url) != expected_origin:
                raise UnsafeURLError(
                    f"Cross-origin URL rejected: '{validated_url}' does not match "
                    f"allowed origin '{same_origin_as}'."
                )
            if validated_url in visited_urls:
                raise TooManyRedirectsError(
                    f"Redirect loop detected while navigating to '{validated_url}'."
                )
            visited_urls.add(validated_url)

            try:
                async with client.stream(
                    "GET",
                    validated_url,
                    headers=request_headers,
                ) as response:
                    if response.status_code in REDIRECT_STATUS_CODES:
                        location = response.headers.get("location")
                        if not location or not location.strip():
                            raise FetchError(
                                f"Redirect status {response.status_code} at '{validated_url}' "
                                "is missing a Location header.",
                                status_code=response.status_code,
                            )
                        if len(redirect_history) >= MAX_REDIRECTS:
                            raise TooManyRedirectsError(
                                f"Exceeded maximum of {MAX_REDIRECTS} redirects."
                            )
                        redirect_history.append(validated_url)
                        candidate_url = urljoin(validated_url, location.strip())
                        continue

                    if response.status_code < 200 or response.status_code >= 400:
                        raise FetchError(
                            f"HTTP {response.status_code} error while fetching '{validated_url}'.",
                            status_code=response.status_code,
                        )

                    content_type = _parse_content_type(response.headers.get("content-type"))
                    _check_content_length(
                        response.headers.get("content-length"),
                        max_bytes=MAX_RESPONSE_BYTES,
                    )
                    body = await _read_bounded_body(response, max_bytes=MAX_RESPONSE_BYTES)
                    safe_headers = _filter_safe_headers(response.headers.items())

                    return FetchedPage(
                        requested_url=url,
                        final_url=validated_url,
                        status_code=response.status_code,
                        content_type=content_type,
                        headers=safe_headers,
                        body=body,
                        redirect_history=redirect_history,
                    )
            except httpx.TimeoutException as exc:
                raise FetchError(
                    f"Request timed out while fetching '{validated_url}'."
                ) from exc
            except (httpx.HTTPError, httpx.StreamError) as exc:
                raise FetchError(
                    f"Network or HTTP transport error while fetching '{validated_url}': {exc}"
                ) from exc
