"""Search discovery data models and syntactic URL normalization.

All search queries, provider snippets, titles, and URLs are treated strictly
as untrusted external data. URL normalization performs syntactic HTTP/HTTPS
cleanup only—no DNS lookups or HTTP requests are performed here. Any future
retrieval of discovered URLs must pass through ``validate_public_http_url()``
and ``PinnedAsyncHTTPTransport``.
"""

from datetime import datetime
from typing import Literal, Self
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_QUERY_LENGTH: int = 500
MAX_AGGREGATE_RESULTS: int = 50
MAX_TITLE_LENGTH: int = 500
MAX_SNIPPET_LENGTH: int = 2000
MAX_LANGUAGE_LENGTH: int = 32
MAX_REGION_LENGTH: int = 32
MAX_PROVIDERS: int = 10

_ALLOWED_SEARCH_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}


def _require_timezone_aware(value: datetime) -> datetime:
    """Validate that a datetime instance carries explicit timezone info."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware.")
    return value


def _strip_optional_text(value: str | None) -> str | None:
    """Trim optional string fields and convert blank strings to None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def normalize_search_url(raw_url: str) -> str:
    """Normalize an external search result HTTP/HTTPS URL syntactically.

    Removes URL fragments, lowercases scheme and hostname, strips redundant
    default ports (:80 for http, :443 for https), normalizes empty paths to
    '/', and preserves query parameters. Performs zero DNS or HTTP requests.

    Raises:
        ValueError: If the URL is empty, malformed, credentialed, or uses an
            unsupported scheme.
    """
    if not isinstance(raw_url, str) or not raw_url:
        raise ValueError("Search result URL must be a non-empty string.")

    stripped = raw_url.strip()
    if not stripped:
        raise ValueError("Search result URL must not be blank.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
        raise ValueError("Search result URL must not contain whitespace or control characters.")

    try:
        parsed = urlsplit(stripped)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Malformed search result URL: '{raw_url}'.") from exc

    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SEARCH_SCHEMES:
        raise ValueError(f"Unsupported search result URL scheme: '{parsed.scheme}'.")

    if not parsed.netloc or "\\" in parsed.netloc:
        raise ValueError("Search result URL must contain a valid network location.")

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Search result URLs with embedded credentials are not allowed.")

    host_port_part = parsed.netloc.rsplit("]", maxsplit=1)[-1]
    if ":" in host_port_part:
        _, _, raw_port = host_port_part.partition(":")
        if not raw_port or not raw_port.isdigit():
            raise ValueError("Malformed port in search result URL.")

    raw_hostname = parsed.hostname
    if not raw_hostname:
        raise ValueError("Search result URL must include a valid hostname.")

    normalized_host = raw_hostname.rstrip(".").lower()
    if not normalized_host or "%" in normalized_host:
        raise ValueError("Search result URL must include a valid hostname.")

    host_part = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{host_part}:{port}"
    else:
        netloc = host_part

    normalized_path = parsed.path if parsed.path else "/"
    return urlunsplit((scheme, netloc, normalized_path, parsed.query, ""))


class SearchQuery(BaseModel):
    """Normalized, validated input query for search discovery."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description="Trimmed non-empty search query string.",
    )
    max_results: int = Field(
        default=10,
        ge=1,
        le=MAX_AGGREGATE_RESULTS,
        description="Maximum number of aggregate search results to retain.",
    )
    language: str | None = Field(
        default=None,
        max_length=MAX_LANGUAGE_LENGTH,
        description="Optional BCP-47 language hint.",
    )
    region: str | None = Field(
        default=None,
        max_length=MAX_REGION_LENGTH,
        description="Optional region/country code hint.",
    )

    @field_validator("query", mode="before")
    @classmethod
    def _trim_and_validate_query(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("language", "region", mode="before")
    @classmethod
    def _trim_optional_hints(cls, value: object) -> object:
        if isinstance(value, str):
            return _strip_optional_text(value)
        return value


class SearchResult(BaseModel):
    """Normalized search result item returned by a search provider."""

    model_config = ConfigDict(frozen=True)

    title: str = Field(
        min_length=1,
        max_length=MAX_TITLE_LENGTH,
        description="Untrusted result title from the provider.",
    )
    url: str = Field(
        min_length=1,
        description="Original URL string supplied by the provider.",
    )
    normalized_url: str = Field(
        default="",
        description="Syntactically normalized HTTP/HTTPS URL with fragment removed.",
    )
    snippet: str = Field(
        default="",
        max_length=MAX_SNIPPET_LENGTH,
        description="Untrusted text snippet supplied by the provider.",
    )
    provider: str = Field(
        min_length=1,
        max_length=100,
        description="Name of the search provider that returned this result.",
    )
    rank: int = Field(ge=1, description="1-based rank reported by the provider.")
    retrieved_at: datetime = Field(
        description="Timezone-aware timestamp when the provider produced the result.",
    )

    @field_validator("title", "snippet", "provider", mode="before")
    @classmethod
    def _strip_text_fields(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("url")
    @classmethod
    def _validate_non_blank_url(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Search result url must not be blank.")
        return value

    @field_validator("retrieved_at")
    @classmethod
    def _validate_retrieved_at(cls, value: datetime) -> datetime:
        return _require_timezone_aware(value)

    @model_validator(mode="after")
    def _populate_or_verify_normalized_url(self) -> Self:
        computed = normalize_search_url(self.url)
        if not self.normalized_url:
            object.__setattr__(self, "normalized_url", computed)
            return self

        verified = normalize_search_url(self.normalized_url)
        if verified != computed:
            raise ValueError("normalized_url does not match normalized url.")
        object.__setattr__(self, "normalized_url", verified)
        return self


class ProviderSearchStatus(BaseModel):
    """Execution telemetry for a single SearchProvider invocation."""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(min_length=1, description="Name of the executed search provider.")
    status: Literal["success", "failed", "timeout"] = Field(
        description="Outcome of the provider search execution."
    )
    results_count: int = Field(
        default=0,
        ge=0,
        description="Number of valid non-rejected results produced by this provider.",
    )
    duration_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Elapsed execution time in milliseconds.",
    )
    error_type: str | None = Field(
        default=None,
        description="Exception class name when status is 'failed' or 'timeout'.",
    )


class SearchResponse(BaseModel):
    """Aggregated deterministic search output across configured providers."""

    model_config = ConfigDict(frozen=True)

    query: SearchQuery = Field(description="Validated search query executed.")
    results: list[SearchResult] = Field(
        default_factory=list,
        description="Deduplicated search results in deterministic provider/rank order.",
    )
    provider_statuses: list[ProviderSearchStatus] = Field(
        default_factory=list,
        description="Per-provider execution status records.",
    )
    total_results: int = Field(default=0, ge=0, description="Total retained results count.")
    duplicate_count: int = Field(
        default=0,
        ge=0,
        description="Count of duplicate results omitted based on normalized_url.",
    )
    rejected_count: int = Field(
        default=0,
        ge=0,
        description="Count of invalid or unsafe provider results rejected.",
    )
    limit_reached: bool = Field(
        default=False,
        description="Whether aggregate or query max_results limit was reached.",
    )
    started_at: datetime = Field(description="Timezone-aware search start timestamp.")
    finished_at: datetime = Field(description="Timezone-aware search completion timestamp.")

    @field_validator("started_at", "finished_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime) -> datetime:
        return _require_timezone_aware(value)

    @model_validator(mode="after")
    def _validate_timestamp_order(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must not precede started_at.")
        return self
