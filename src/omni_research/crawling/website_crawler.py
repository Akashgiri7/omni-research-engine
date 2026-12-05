"""Bounded, robots-aware, sequential website crawler for OMNI Research Engine.

Connects URL validation (``url_policy``), controlled HTTP fetching
(``http_fetcher``), HTML extraction (``html_extractor``), and same-origin crawl
planning (``crawl_planner``) into a single sequential crawling workflow.

Security & Operational Limitations:
- **DNS Rebinding (TOCTOU):** URL validation performs DNS checks prior to
  ``httpx`` establishing a TCP connection. This crawler does **not** eliminate
  DNS rebinding or provide complete SSRF protection.
- **Controlled Local Use Only:** Do not expose this crawler through a public
  API endpoint until a future security milestone implements connection-time
  destination IP enforcement or routes outbound requests through a suitably
  isolated outbound proxy.
- **Untrusted Content:** All crawled titles, descriptions, headings, text, and
  links are untrusted data and must never be executed or treated as system
  instructions.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpx
from pydantic import BaseModel, ConfigDict, Field

from omni_research.core.config import Settings, get_settings
from omni_research.crawling.crawl_planner import CrawlCandidate, CrawlPlanner, CrawlPolicy
from omni_research.crawling.http_fetcher import FetchedPage, FetchError, fetch_public_page
from omni_research.crawling.url_policy import Resolver, UnsafeURLError
from omni_research.extraction.html_extractor import (
    ExtractedHeading,
    ExtractedLink,
    ExtractedPage,
    ExtractionError,
    extract_html_page,
)

DEFAULT_CRAWLER_USER_AGENT: str = "OMNIResearchBot/0.1"
DEFAULT_MIN_DELAY_SECONDS: float = 1.0

ROBOTS_ALLOW_WITHOUT_RULES_STATUSES: frozenset[int] = frozenset({404, 410})

SleepFn = Callable[[float], Awaitable[None]]
PageFetcher = Callable[..., Awaitable[FetchedPage]]


class RobotsPolicyError(Exception):
    """Raised when robots.txt retrieval fails or blocks crawling of the site."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CrawledPage(BaseModel):
    """Extracted structured representation of a successfully crawled HTML page."""

    model_config = ConfigDict(frozen=True)

    requested_url: str = Field(description="URL scheduled by the crawl planner.")
    final_url: str = Field(description="Final validated URL after any same-origin redirects.")
    page_title: str | None = Field(default=None, description="Extracted document title.")
    meta_description: str | None = Field(default=None, description="Extracted meta description.")
    headings: list[ExtractedHeading] = Field(
        default_factory=list,
        description="Extracted H1-H6 headings.",
    )
    extracted_text: str = Field(default="", description="Cleaned readable text content.")
    extracted_links: list[ExtractedLink] = Field(
        default_factory=list,
        description="Normalized links discovered on the page.",
    )
    word_count: int = Field(default=0, ge=0, description="Word count of extracted_text.")
    http_status: int = Field(description="Final HTTP status code returned for the page.")
    crawl_depth: int = Field(ge=0, description="Depth relative to start_url (depth 0).")
    parent_url: str | None = Field(
        default=None,
        description="Parent page URL that discovered this page.",
    )
    fetched_at: datetime = Field(description="UTC timestamp when the page fetch completed.")
    extraction_warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal warnings emitted during HTML extraction.",
    )


class CrawlFailure(BaseModel):
    """Record of an individual page failure encountered during a crawl."""

    model_config = ConfigDict(frozen=True)

    url: str = Field(description="URL of the candidate page that failed.")
    depth: int = Field(ge=0, description="Scheduled crawl depth of the failed page.")
    parent_url: str | None = Field(default=None, description="Parent URL if discovered via link.")
    stage: Literal["fetch", "extract", "url_policy"] = Field(
        description="Pipeline stage where the failure occurred."
    )
    error_type: str = Field(description="Exception class name.")
    error_message: str = Field(description="Human-readable failure summary.")
    status_code: int | None = Field(default=None, description="HTTP status code if applicable.")
    occurred_at: datetime = Field(description="UTC timestamp when the failure was recorded.")


class CrawlResult(BaseModel):
    """Aggregate output and statistics produced by a bounded website crawl."""

    model_config = ConfigDict(frozen=True)

    start_url: str = Field(description="Normalized starting URL of the crawl.")
    user_agent: str = Field(description="Crawler User-Agent identifier used for requests.")
    pages: list[CrawledPage] = Field(
        default_factory=list,
        description="Successfully crawled and extracted pages.",
    )
    failures: list[CrawlFailure] = Field(
        default_factory=list,
        description="Non-fatal page-level failures recorded during the crawl.",
    )
    pages_attempted: int = Field(default=0, ge=0, description="Total page fetch attempts made.")
    pages_crawled: int = Field(default=0, ge=0, description="Pages successfully crawled.")
    pages_failed: int = Field(default=0, ge=0, description="Pages that failed fetch/extraction.")
    pages_skipped_by_robots: int = Field(
        default=0,
        ge=0,
        description="Candidates skipped because robots.txt disallowed access.",
    )
    pages_skipped_by_url_policy: int = Field(
        default=0,
        ge=0,
        description="Candidates rejected by URL/same-origin policy during fetch.",
    )
    duplicate_links_count: int = Field(
        default=0,
        ge=0,
        description="Duplicate links deduplicated by CrawlPlanner.",
    )
    rejected_links_count: int = Field(
        default=0,
        ge=0,
        description="Links rejected by CrawlPlanner safety or same-origin rules.",
    )
    total_extracted_words: int = Field(
        default=0,
        ge=0,
        description="Total extracted word count across all crawled pages.",
    )
    applied_delay_seconds: float = Field(
        default=DEFAULT_MIN_DELAY_SECONDS,
        ge=0.0,
        description="Sequential politeness delay enforced between page requests.",
    )
    started_at: datetime = Field(description="UTC timestamp when the crawl started.")
    finished_at: datetime = Field(description="UTC timestamp when the crawl finished.")
    limit_reached: bool = Field(
        default=False,
        description="Whether max_pages or max_depth stopped further scheduling.",
    )


def _compute_effective_delay(
    *,
    min_delay_seconds: float,
    robots_parser: RobotFileParser | None,
    user_agent: str,
) -> float:
    """Return the greatest delay among configured floor, Crawl-delay, and Request-rate."""
    delay = max(0.0, float(min_delay_seconds))
    if robots_parser is None:
        return delay

    crawl_delay = robots_parser.crawl_delay(user_agent)
    if crawl_delay is not None:
        delay = max(delay, float(crawl_delay))

    request_rate = robots_parser.request_rate(user_agent)
    if request_rate is not None and request_rate.requests > 0:
        rate_delay = float(request_rate.seconds) / float(request_rate.requests)
        delay = max(delay, rate_delay)

    return delay


def _is_url_allowed(
    robots_parser: RobotFileParser | None,
    user_agent: str,
    url: str,
) -> bool:
    """Check whether robots.txt allows fetching url for user_agent."""
    if robots_parser is None:
        return True
    return robots_parser.can_fetch(user_agent, url)


class WebsiteCrawler:
    """Sequential, robots-aware, same-origin bounded website crawler."""

    def __init__(
        self,
        *,
        policy: CrawlPolicy | None = None,
        settings: Settings | None = None,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: SleepFn | None = None,
        fetcher: PageFetcher | None = None,
        min_delay_seconds: float = DEFAULT_MIN_DELAY_SECONDS,
        user_agent: str = DEFAULT_CRAWLER_USER_AGENT,
    ) -> None:
        if min_delay_seconds < 0:
            raise ValueError("min_delay_seconds must be non-negative.")
        if not user_agent or not user_agent.strip():
            raise ValueError("user_agent must be a non-empty string.")

        self.policy: CrawlPolicy = policy if policy is not None else CrawlPolicy()
        self.settings: Settings = settings if settings is not None else get_settings()
        self._resolver: Resolver | None = resolver
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._sleep: SleepFn = sleep_fn if sleep_fn is not None else asyncio.sleep
        self._fetcher: PageFetcher = fetcher if fetcher is not None else fetch_public_page
        self.min_delay_seconds: float = float(min_delay_seconds)
        self.user_agent: str = user_agent.strip()

    async def _load_robots_policy(self, origin_url: str) -> RobotFileParser | None:
        """Fetch and parse /robots.txt via the controlled HTTP fetcher."""
        robots_url = urljoin(origin_url, "/robots.txt")
        try:
            fetched = await self._fetcher(
                robots_url,
                settings=self.settings,
                resolver=self._resolver,
                transport=self._transport,
                same_origin_as=origin_url,
                user_agent=self.user_agent,
            )
        except UnsafeURLError as exc:
            raise RobotsPolicyError(
                f"Unsafe or cross-origin redirect encountered for robots.txt at '{robots_url}'."
            ) from exc
        except FetchError as exc:
            if exc.status_code in ROBOTS_ALLOW_WITHOUT_RULES_STATUSES:
                return None
            raise RobotsPolicyError(
                f"Crawling stopped because robots.txt could not be cleared: {exc}",
                status_code=exc.status_code,
            ) from exc

        parser = RobotFileParser()
        lines = fetched.body.decode("utf-8", errors="replace").splitlines()
        parser.parse(lines)
        return parser

    async def _fetch_and_extract_candidate(
        self,
        candidate: CrawlCandidate,
        *,
        origin_url: str,
    ) -> tuple[CrawledPage, ExtractedPage]:
        """Fetch a single validated candidate page and extract structured content."""
        fetched = await self._fetcher(
            candidate.url,
            settings=self.settings,
            resolver=self._resolver,
            transport=self._transport,
            same_origin_as=origin_url,
            user_agent=self.user_agent,
        )
        fetched_at = datetime.now(UTC)
        extracted = extract_html_page(fetched)
        crawled = CrawledPage(
            requested_url=extracted.requested_url,
            final_url=extracted.final_url,
            page_title=extracted.page_title,
            meta_description=extracted.meta_description,
            headings=extracted.headings,
            extracted_text=extracted.main_text,
            extracted_links=extracted.links,
            word_count=extracted.word_count,
            http_status=fetched.status_code,
            crawl_depth=candidate.depth,
            parent_url=candidate.parent_url,
            fetched_at=fetched_at,
            extraction_warnings=extracted.extraction_warnings,
        )
        return crawled, extracted

    async def crawl(self, start_url: str) -> CrawlResult:
        """Execute a bounded, sequential, robots-aware crawl starting at start_url."""
        started_at = datetime.now(UTC)
        planner = CrawlPlanner(start_url, policy=self.policy, resolver=self._resolver)
        robots_parser = await self._load_robots_policy(planner.start_url)
        effective_delay = _compute_effective_delay(
            min_delay_seconds=self.min_delay_seconds,
            robots_parser=robots_parser,
            user_agent=self.user_agent,
        )

        pages: list[CrawledPage] = []
        failures: list[CrawlFailure] = []
        pages_attempted = 0
        pages_skipped_by_robots = 0
        pages_skipped_by_url_policy = 0
        depth_limit_reached = False

        while (candidate := planner.get_next_candidate()) is not None:
            if not _is_url_allowed(robots_parser, self.user_agent, candidate.url):
                pages_skipped_by_robots += 1
                continue

            if pages_attempted > 0 and effective_delay > 0:
                await self._sleep(effective_delay)

            pages_attempted += 1
            planner.mark_visited(candidate.url)

            try:
                crawled_page, extracted = await self._fetch_and_extract_candidate(
                    candidate,
                    origin_url=planner.start_url,
                )
            except UnsafeURLError as exc:
                pages_skipped_by_url_policy += 1
                failures.append(
                    CrawlFailure(
                        url=candidate.url,
                        depth=candidate.depth,
                        parent_url=candidate.parent_url,
                        stage="url_policy",
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        occurred_at=datetime.now(UTC),
                    )
                )
                continue
            except FetchError as exc:
                failures.append(
                    CrawlFailure(
                        url=candidate.url,
                        depth=candidate.depth,
                        parent_url=candidate.parent_url,
                        stage="fetch",
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        status_code=exc.status_code,
                        occurred_at=datetime.now(UTC),
                    )
                )
                continue
            except ExtractionError as exc:
                failures.append(
                    CrawlFailure(
                        url=candidate.url,
                        depth=candidate.depth,
                        parent_url=candidate.parent_url,
                        stage="extract",
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        occurred_at=datetime.now(UTC),
                    )
                )
                continue

            pages.append(crawled_page)

            if candidate.depth >= self.policy.max_depth:
                if extracted.links:
                    depth_limit_reached = True
                continue

            planner.add_extracted_page(extracted, depth=candidate.depth)

        plan = planner.get_plan()
        finished_at = datetime.now(UTC)

        return CrawlResult(
            start_url=planner.start_url,
            user_agent=self.user_agent,
            pages=pages,
            failures=failures,
            pages_attempted=pages_attempted,
            pages_crawled=len(pages),
            pages_failed=len(failures),
            pages_skipped_by_robots=pages_skipped_by_robots,
            pages_skipped_by_url_policy=pages_skipped_by_url_policy,
            duplicate_links_count=plan.duplicate_links_count,
            rejected_links_count=plan.rejected_links_count,
            total_extracted_words=sum(page.word_count for page in pages),
            applied_delay_seconds=effective_delay,
            started_at=started_at,
            finished_at=finished_at,
            limit_reached=plan.limit_reached or depth_limit_reached,
        )


async def crawl_website(
    start_url: str,
    *,
    policy: CrawlPolicy | None = None,
    settings: Settings | None = None,
    resolver: Resolver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep_fn: SleepFn | None = None,
    fetcher: PageFetcher | None = None,
    min_delay_seconds: float = DEFAULT_MIN_DELAY_SECONDS,
    user_agent: str = DEFAULT_CRAWLER_USER_AGENT,
) -> CrawlResult:
    """Crawl a public website sequentially under robots.txt and bounded policy limits.

    Note:
        Pre-connection DNS validation does not eliminate DNS rebinding.
        Intended for controlled local research use only; do not expose directly
        through a public API endpoint.
    """
    crawler = WebsiteCrawler(
        policy=policy,
        settings=settings,
        resolver=resolver,
        transport=transport,
        sleep_fn=sleep_fn,
        fetcher=fetcher,
        min_delay_seconds=min_delay_seconds,
        user_agent=user_agent,
    )
    return await crawler.crawl(start_url)
