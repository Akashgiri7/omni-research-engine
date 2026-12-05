"""Deterministic link discovery and bounded crawl planning for OMNI Research Engine.

Decides which same-origin public HTTP/HTTPS URLs discovered from ``ExtractedPage``
objects are eligible for future fetching while enforcing depth, page-count,
deduplication, and URL safety rules.

Security & Architectural Notes:
- This module performs **planning only** and makes zero network or HTTP
  requests.
- Every starting URL, marked URL, and newly scheduled candidate URL is
  validated through ``validate_public_http_url()`` using an injectable DNS
  resolver for offline testing.
- **DNS Rebinding Limitation:** Pre-fetch DNS validation inside
  ``validate_public_http_url()`` and a later HTTP connection remain separate
  operations; DNS rebinding (TOCTOU) remains possible until connection-time IP
  pinning or an isolated outbound proxy is implemented.
- Any future HTTP fetch of a ``CrawlCandidate`` must pass through the validated
  fetching layer (``http_fetcher.fetch_public_page``) and must not be exposed
  directly through a public API.
- Extracted anchor text and page fields are untrusted data and are never
  interpreted as instructions or executable code.
"""

from collections import deque
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field

from omni_research.crawling.url_policy import (
    SCHEME_DEFAULT_PORTS,
    Resolver,
    UnsafeURLError,
    validate_public_http_url,
)
from omni_research.extraction.html_extractor import ExtractedPage, normalise_page_url

OriginKey = tuple[str, str, int]
DedupKey = tuple[str, str, int, str, str]


class CrawlPolicy(BaseModel):
    """Policy limits governing bounded same-origin crawl planning."""

    model_config = ConfigDict(frozen=True)

    max_pages: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum total number of pages that may be scheduled.",
    )
    max_depth: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum crawl depth relative to start_url (depth 0).",
    )
    same_origin_only: Literal[True] = Field(
        default=True,
        description="Restrict scheduled candidates strictly to the start URL's origin.",
    )


class CrawlCandidate(BaseModel):
    """A validated, deduplicated URL queued for potential future fetching."""

    model_config = ConfigDict(frozen=True)

    url: str = Field(description="Normalized, validated public HTTP(S) URL.")
    depth: int = Field(ge=0, description="Crawl depth from the starting URL.")
    parent_url: str | None = Field(
        default=None,
        description="Final URL of the parent page that discovered this candidate.",
    )
    anchor_text: str = Field(
        default="",
        description="Cleaned untrusted anchor text associated with the link.",
    )
    discovery_order: int = Field(
        ge=0,
        description="Deterministic monotonic index recording discovery order.",
    )


class CrawlPlan(BaseModel):
    """Snapshot of the current crawl queue, scheduled URLs, and statistics."""

    model_config = ConfigDict(frozen=True)

    start_url: str = Field(description="Normalized, validated starting URL.")
    pending_candidates: list[CrawlCandidate] = Field(
        default_factory=list,
        description="Queued candidates awaiting future fetching in FIFO order.",
    )
    scheduled_urls: list[str] = Field(
        default_factory=list,
        description="All URLs scheduled by the planner in discovery order.",
    )
    rejected_links_count: int = Field(
        default=0,
        ge=0,
        description="Count of links rejected due to URL safety or origin rules.",
    )
    duplicate_links_count: int = Field(
        default=0,
        ge=0,
        description="Count of links skipped because they were already scheduled or visited.",
    )
    limit_reached: bool = Field(
        default=False,
        description="Whether the configured max_pages scheduling budget has been reached.",
    )


def _extract_origin(url: str) -> OriginKey:
    """Return canonical (scheme, host, effective_port) tuple for an HTTP(S) URL."""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").rstrip(".").lower()
    port = parsed.port if parsed.port is not None else SCHEME_DEFAULT_PORTS[scheme]
    return (scheme, host, port)


def _strip_default_port(url: str) -> str:
    """Remove redundant default port (:80 for http, :443 for https) from URL."""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").rstrip(".").lower()
    port = parsed.port
    default_port = SCHEME_DEFAULT_PORTS.get(scheme)
    host_part = f"[{host}]" if ":" in host else host
    if port is not None and port != default_port:
        netloc = f"{host_part}:{port}"
    else:
        netloc = host_part
    return urlunsplit((scheme, netloc, parsed.path, parsed.query, ""))


def _dedup_key(url: str) -> DedupKey:
    """Build a canonical deduplication key treating empty path and '/' identically."""
    parsed = urlsplit(url)
    scheme, host, port = _extract_origin(url)
    return (scheme, host, port, parsed.path or "/", parsed.query)


class CrawlPlanner:
    """Deterministic FIFO planner for bounded same-origin URL discovery."""

    def __init__(
        self,
        start_url: str,
        policy: CrawlPolicy | None = None,
        *,
        resolver: Resolver | None = None,
    ) -> None:
        self.policy: CrawlPolicy = policy if policy is not None else CrawlPolicy()
        self._resolver: Resolver | None = resolver

        validated_start = validate_public_http_url(start_url, resolver=self._resolver)
        self.start_url: str = _strip_default_port(validated_start)
        self._origin: OriginKey = _extract_origin(self.start_url)

        self._queue: deque[CrawlCandidate] = deque()
        self._pending_keys: set[DedupKey] = set()
        self._visited_keys: set[DedupKey] = set()
        self._scheduled_urls: list[str] = []
        self._scheduled_keys: set[DedupKey] = set()
        self._rejected_links_count: int = 0
        self._duplicate_links_count: int = 0
        self._next_discovery_order: int = 0

        start_key = _dedup_key(self.start_url)
        initial_candidate = CrawlCandidate(
            url=self.start_url,
            depth=0,
            parent_url=None,
            anchor_text="",
            discovery_order=self._next_discovery_order,
        )
        self._next_discovery_order += 1
        self._queue.append(initial_candidate)
        self._pending_keys.add(start_key)
        self._scheduled_keys.add(start_key)
        self._scheduled_urls.append(self.start_url)

    def get_next_candidate(self) -> CrawlCandidate | None:
        """Pop and return the next queued CrawlCandidate in FIFO order, or None."""
        if not self._queue:
            return None
        candidate = self._queue.popleft()
        self._pending_keys.discard(_dedup_key(candidate.url))
        return candidate

    def mark_visited(self, url: str) -> None:
        """Record a validated URL as visited and remove it from pending if queued."""
        validated = validate_public_http_url(url, resolver=self._resolver)
        canonical = _strip_default_port(validated)
        key = _dedup_key(canonical)
        self._visited_keys.add(key)

        if key in self._pending_keys:
            self._pending_keys.discard(key)
            self._queue = deque(
                item for item in self._queue if _dedup_key(item.url) != key
            )

    def add_extracted_page(self, page: ExtractedPage, depth: int) -> list[CrawlCandidate]:
        """Process links from an ExtractedPage and enqueue eligible same-origin URLs."""
        if depth < 0:
            raise ValueError("Crawl depth must be non-negative.")

        parent_url = _strip_default_port(page.final_url)
        if _extract_origin(parent_url) == self._origin:
            self._visited_keys.add(_dedup_key(parent_url))

        next_depth = depth + 1
        if next_depth > self.policy.max_depth:
            return []

        newly_scheduled: list[CrawlCandidate] = []
        for link in page.links:
            if len(self._scheduled_urls) >= self.policy.max_pages:
                break

            raw_candidate = link.url or link.href
            normalized = normalise_page_url(parent_url, raw_candidate)
            if normalized is None:
                self._rejected_links_count += 1
                continue

            canonical = _strip_default_port(normalized)
            if self.policy.same_origin_only and _extract_origin(canonical) != self._origin:
                self._rejected_links_count += 1
                continue

            key = _dedup_key(canonical)
            if key in self._scheduled_keys or key in self._visited_keys:
                self._duplicate_links_count += 1
                continue

            try:
                validated = validate_public_http_url(canonical, resolver=self._resolver)
            except UnsafeURLError:
                self._rejected_links_count += 1
                continue

            final_canonical = _strip_default_port(validated)
            if self.policy.same_origin_only and _extract_origin(final_canonical) != self._origin:
                self._rejected_links_count += 1
                continue

            final_key = _dedup_key(final_canonical)
            if final_key in self._scheduled_keys or final_key in self._visited_keys:
                self._duplicate_links_count += 1
                continue

            candidate = CrawlCandidate(
                url=final_canonical,
                depth=next_depth,
                parent_url=parent_url,
                anchor_text=link.text,
                discovery_order=self._next_discovery_order,
            )
            self._next_discovery_order += 1
            self._queue.append(candidate)
            self._pending_keys.add(final_key)
            self._scheduled_keys.add(final_key)
            self._scheduled_urls.append(final_canonical)
            newly_scheduled.append(candidate)

        return newly_scheduled

    def get_plan(self) -> CrawlPlan:
        """Return an immutable CrawlPlan snapshot of current state and statistics."""
        return CrawlPlan(
            start_url=self.start_url,
            pending_candidates=list(self._queue),
            scheduled_urls=list(self._scheduled_urls),
            rejected_links_count=self._rejected_links_count,
            duplicate_links_count=self._duplicate_links_count,
            limit_reached=len(self._scheduled_urls) >= self.policy.max_pages,
        )
