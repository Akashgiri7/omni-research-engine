"""Bounded search-to-crawl-to-evidence workflow for OMNI Research Engine.

Orchestrates multi-provider search via ``SearchProviderRegistry`` and
``SearchAggregator``, selects and deduplicates candidate URLs without bypassing
SSRF checks, executes sequential bounded website crawls via
``crawl_website()``, and persists extracted evidence atomically via
``EvidenceStore``.

Security & Trust Boundaries:
- Search results, snippets, titles, and crawled page contents are treated
  strictly as untrusted data; search snippets are never persisted as verified
  ``EvidenceRecord`` entries.
- Candidate selection performs syntactic URL validation only (zero DNS or HTTP
  calls). Every selected crawl target still passes full ``WebsiteCrawler`` and
  ``validate_public_http_url()`` checks plus ``PinnedAsyncHTTPTransport`` and
  ``robots.txt`` enforcement.
- ``max_total_pages`` bounds cumulative HTML page attempts across all crawl
  targets in a workflow run, while ``robots.txt`` checks remain governed by
  ``WebsiteCrawler``.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from omni_research.core.config import Settings, get_settings
from omni_research.crawling.crawl_planner import CrawlPolicy
from omni_research.crawling.url_policy import Resolver, UnsafeURLError
from omni_research.crawling.website_crawler import (
    CrawlResult,
    RobotsPolicyError,
    SleepFn,
    crawl_website,
)
from omni_research.search.aggregator import DEFAULT_PROVIDER_TIMEOUT_SECONDS
from omni_research.search.models import (
    MAX_AGGREGATE_RESULTS,
    SearchQuery,
    SearchResponse,
    SearchResult,
    normalize_search_url,
)
from omni_research.search.registry import SearchProviderRegistry
from omni_research.storage.evidence_store import EvidenceStore

CrawlerFn = Callable[..., Awaitable[CrawlResult]]

MAX_WORKFLOW_SEARCH_RESULTS: int = MAX_AGGREGATE_RESULTS
MAX_WORKFLOW_CRAWL_TARGETS: int = 10
MAX_WORKFLOW_TOTAL_PAGES: int = 50
MAX_WORKFLOW_PAGES_PER_SITE: int = 10
MAX_WORKFLOW_DEPTH: int = 5
_MAX_ERROR_MESSAGE_LENGTH: int = 500


def _require_timezone_aware(value: datetime) -> datetime:
    """Validate that a datetime instance carries an explicit timezone offset."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware.")
    return value


def _truncate_error_message(message: str) -> str:
    """Bound error messages cleanly without retaining excessive text."""
    cleaned = " ".join(message.split())
    if len(cleaned) <= _MAX_ERROR_MESSAGE_LENGTH:
        return cleaned
    return f"{cleaned[: _MAX_ERROR_MESSAGE_LENGTH - 3].rstrip()}..."


class SearchWorkflowPolicy(BaseModel):
    """Bounded resource and crawl limits governing a SearchWorkflow execution."""

    model_config = ConfigDict(frozen=True)

    max_search_results: int = Field(
        default=10,
        ge=1,
        le=MAX_WORKFLOW_SEARCH_RESULTS,
        description="Maximum search results requested and retained per workflow run.",
    )
    max_crawl_targets: int = Field(
        default=5,
        ge=1,
        le=MAX_WORKFLOW_CRAWL_TARGETS,
        description="Maximum distinct search-result URLs selected for crawling.",
    )
    max_total_pages: int = Field(
        default=10,
        ge=1,
        le=MAX_WORKFLOW_TOTAL_PAGES,
        description="Global budget of HTML page attempts across all crawled sites.",
    )
    max_pages_per_site: int = Field(
        default=3,
        ge=1,
        le=MAX_WORKFLOW_PAGES_PER_SITE,
        description="Maximum HTML pages attempted for any single crawl target.",
    )
    max_depth: int = Field(
        default=1,
        ge=0,
        le=MAX_WORKFLOW_DEPTH,
        description="Maximum same-origin crawl depth relative to each target URL.",
    )
    provider_timeout_seconds: float = Field(
        default=DEFAULT_PROVIDER_TIMEOUT_SECONDS,
        gt=0.0,
        le=120.0,
        description="Timeout applied independently to each SearchProvider.",
    )

    @model_validator(mode="after")
    def _validate_page_budgets(self) -> Self:
        if self.max_pages_per_site > self.max_total_pages:
            raise ValueError("max_pages_per_site cannot exceed max_total_pages.")
        return self


class SearchWorkflowFailure(BaseModel):
    """Structured non-fatal failure captured during a workflow stage."""

    model_config = ConfigDict(frozen=True)

    stage: Literal["search", "crawl", "storage"] = Field(
        description="Workflow stage where the failure occurred."
    )
    url: str | None = Field(
        default=None,
        description="Normalized candidate URL associated with the failure, if any.",
    )
    error_type: str = Field(min_length=1, description="Exception class name.")
    error_message: str = Field(description="Sanitized summary of the failure.")
    occurred_at: datetime = Field(description="Timezone-aware UTC failure timestamp.")

    @field_validator("occurred_at")
    @classmethod
    def _validate_occurred_at(cls, value: datetime) -> datetime:
        return _require_timezone_aware(value)


class SearchWorkflowResult(BaseModel):
    """Complete bounded output, provenance summary, and statistics of a workflow run."""

    model_config = ConfigDict(frozen=True)

    query: SearchQuery = Field(description="Original validated SearchQuery submitted.")
    policy: SearchWorkflowPolicy = Field(description="Policy applied to this workflow run.")
    search_response: SearchResponse = Field(
        description="Full aggregated SearchResponse including provider statuses."
    )
    selected_crawl_targets: list[SearchResult] = Field(
        default_factory=list,
        description="Deduplicated search results selected as crawl targets.",
    )
    crawl_results: list[CrawlResult] = Field(
        default_factory=list,
        description="Completed CrawlResult objects produced by WebsiteCrawler.",
    )
    workflow_failures: list[SearchWorkflowFailure] = Field(
        default_factory=list,
        description="Stage-level search, crawl, or storage failures captured.",
    )
    total_search_results: int = Field(default=0, ge=0)
    selected_crawl_targets_count: int = Field(default=0, ge=0)
    duplicate_candidates_skipped: int = Field(default=0, ge=0)
    unsafe_candidates_rejected: int = Field(default=0, ge=0)
    pages_attempted: int = Field(default=0, ge=0)
    pages_crawled: int = Field(default=0, ge=0)
    pages_failed: int = Field(default=0, ge=0)
    pages_skipped: int = Field(default=0, ge=0)
    pages_skipped_by_robots: int = Field(default=0, ge=0)
    pages_skipped_by_url_policy: int = Field(default=0, ge=0)
    evidence_records_saved: int = Field(default=0, ge=0)
    duplicate_evidence_count: int = Field(default=0, ge=0)
    total_extracted_words: int = Field(default=0, ge=0)
    search_provider_failures: int = Field(default=0, ge=0)
    crawl_failures: int = Field(default=0, ge=0)
    storage_failures: int = Field(default=0, ge=0)
    started_at: datetime = Field(description="Timezone-aware UTC workflow start timestamp.")
    finished_at: datetime = Field(description="Timezone-aware UTC workflow finish timestamp.")
    limit_reached: bool = Field(default=False)

    @field_validator("started_at", "finished_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime) -> datetime:
        return _require_timezone_aware(value)

    @model_validator(mode="after")
    def _validate_timestamp_order(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must not precede started_at.")
        return self


def _select_crawl_targets(
    results: Sequence[SearchResult],
    *,
    max_crawl_targets: int,
) -> tuple[list[SearchResult], int, int, list[SearchWorkflowFailure], bool]:
    """Select deduplicated, syntactically valid crawl candidates in search order.

    Performs zero DNS lookups or HTTP requests.
    """
    selected: list[SearchResult] = []
    seen_urls: set[str] = set()
    duplicates_skipped = 0
    unsafe_rejected = 0
    failures: list[SearchWorkflowFailure] = []
    target_limit_reached = False

    for result in results:
        if len(selected) >= max_crawl_targets:
            target_limit_reached = True
            break

        try:
            normalized = normalize_search_url(result.normalized_url)
            if normalize_search_url(result.url) != normalized:
                raise ValueError("Search result url and normalized_url mismatch.")
        except ValueError as exc:
            unsafe_rejected += 1
            failures.append(
                SearchWorkflowFailure(
                    stage="crawl",
                    url=None,
                    error_type=type(exc).__name__,
                    error_message=_truncate_error_message(
                        "Candidate search result rejected by syntactic URL validation."
                    ),
                    occurred_at=datetime.now(UTC),
                )
            )
            continue

        if normalized in seen_urls:
            duplicates_skipped += 1
            continue

        seen_urls.add(normalized)
        selected.append(result)

    return selected, duplicates_skipped, unsafe_rejected, failures, target_limit_reached


class SearchWorkflow:
    """Sequential, resource-bounded search-to-crawl-to-evidence pipeline."""

    def __init__(
        self,
        registry: SearchProviderRegistry,
        evidence_store: EvidenceStore,
        *,
        settings: Settings | None = None,
        resolver: Resolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: SleepFn | None = None,
        crawler: CrawlerFn | None = None,
    ) -> None:
        if not isinstance(registry, SearchProviderRegistry):
            raise TypeError("registry must be a SearchProviderRegistry instance.")
        if not isinstance(evidence_store, EvidenceStore):
            raise TypeError("evidence_store must be an EvidenceStore instance.")

        self._registry: SearchProviderRegistry = registry
        self._evidence_store: EvidenceStore = evidence_store
        self._settings: Settings | None = settings
        self._resolver: Resolver | None = resolver
        self._transport: httpx.AsyncBaseTransport | None = transport
        self._sleep_fn: SleepFn | None = sleep_fn
        self._crawler: CrawlerFn | None = crawler

    async def run(
        self,
        query: SearchQuery,
        *,
        policy: SearchWorkflowPolicy | None = None,
    ) -> SearchWorkflowResult:
        """Execute search, sequential bounded crawling, and SQLite evidence storage."""
        started_at = datetime.now(UTC)
        validated_query = SearchQuery.model_validate(query)
        active_policy = policy if policy is not None else SearchWorkflowPolicy()
        active_settings = self._settings if self._settings is not None else get_settings()
        active_crawler: CrawlerFn = self._crawler if self._crawler is not None else crawl_website

        effective_max_search = min(validated_query.max_results, active_policy.max_search_results)
        effective_query = SearchQuery(
            query=validated_query.query,
            max_results=effective_max_search,
            language=validated_query.language,
            region=validated_query.region,
        )

        aggregator = self._registry.create_aggregator(
            provider_timeout_seconds=active_policy.provider_timeout_seconds,
            max_results=effective_max_search,
        )

        workflow_failures: list[SearchWorkflowFailure] = []
        search_started_at = datetime.now(UTC)
        try:
            search_response = await aggregator.search(effective_query)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            workflow_failures.append(
                SearchWorkflowFailure(
                    stage="search",
                    url=None,
                    error_type=type(exc).__name__,
                    error_message=_truncate_error_message("Search aggregation failed."),
                    occurred_at=datetime.now(UTC),
                )
            )
            search_response = SearchResponse(
                query=effective_query,
                results=[],
                provider_statuses=[],
                total_results=0,
                duplicate_count=0,
                rejected_count=0,
                limit_reached=False,
                started_at=search_started_at,
                finished_at=datetime.now(UTC),
            )

        (
            selected_targets,
            duplicate_candidates_skipped,
            unsafe_candidates_rejected,
            selection_failures,
            target_limit_reached,
        ) = _select_crawl_targets(
            search_response.results,
            max_crawl_targets=active_policy.max_crawl_targets,
        )
        workflow_failures.extend(selection_failures)

        crawl_results: list[CrawlResult] = []
        pages_attempted = 0
        pages_crawled = 0
        pages_failed = 0
        pages_skipped_by_robots = 0
        pages_skipped_by_url_policy = 0
        evidence_records_saved = 0
        duplicate_evidence_count = 0
        total_extracted_words = 0
        budget_limit_reached = False
        crawl_limit_reached = False

        for target in selected_targets:
            remaining_total_pages = active_policy.max_total_pages - pages_attempted
            if remaining_total_pages <= 0:
                budget_limit_reached = True
                break

            site_policy = CrawlPolicy(
                max_pages=min(active_policy.max_pages_per_site, remaining_total_pages),
                max_depth=active_policy.max_depth,
            )

            try:
                crawl_result = await active_crawler(
                    target.normalized_url,
                    policy=site_policy,
                    settings=active_settings,
                    resolver=self._resolver,
                    transport=self._transport,
                    sleep_fn=self._sleep_fn,
                )
            except asyncio.CancelledError:
                raise
            except UnsafeURLError as exc:
                unsafe_candidates_rejected += 1
                workflow_failures.append(
                    SearchWorkflowFailure(
                        stage="crawl",
                        url=target.normalized_url,
                        error_type=type(exc).__name__,
                        error_message=_truncate_error_message(str(exc)),
                        occurred_at=datetime.now(UTC),
                    )
                )
                continue
            except RobotsPolicyError as exc:
                workflow_failures.append(
                    SearchWorkflowFailure(
                        stage="crawl",
                        url=target.normalized_url,
                        error_type=type(exc).__name__,
                        error_message=_truncate_error_message(str(exc)),
                        occurred_at=datetime.now(UTC),
                    )
                )
                continue
            except Exception as exc:
                workflow_failures.append(
                    SearchWorkflowFailure(
                        stage="crawl",
                        url=target.normalized_url,
                        error_type=type(exc).__name__,
                        error_message=_truncate_error_message(
                            "Website crawl failed for candidate target."
                        ),
                        occurred_at=datetime.now(UTC),
                    )
                )
                continue

            crawl_results.append(crawl_result)
            pages_attempted += crawl_result.pages_attempted
            pages_crawled += crawl_result.pages_crawled
            pages_failed += crawl_result.pages_failed
            pages_skipped_by_robots += crawl_result.pages_skipped_by_robots
            pages_skipped_by_url_policy += crawl_result.pages_skipped_by_url_policy
            unsafe_candidates_rejected += crawl_result.pages_skipped_by_url_policy
            total_extracted_words += crawl_result.total_extracted_words
            if crawl_result.limit_reached:
                crawl_limit_reached = True

            try:
                stored_run = self._evidence_store.save_crawl_result(crawl_result)
                if crawl_result.pages:
                    persisted = self._evidence_store.list_evidence_for_crawl(stored_run.crawl_id)
                    saved_count = len(persisted)
                    dup_count = max(0, len(crawl_result.pages) - saved_count)
                    evidence_records_saved += saved_count
                    duplicate_evidence_count += dup_count
            except Exception as exc:
                workflow_failures.append(
                    SearchWorkflowFailure(
                        stage="storage",
                        url=target.normalized_url,
                        error_type=type(exc).__name__,
                        error_message=_truncate_error_message(
                            f"Evidence persistence failed: {exc}"
                        ),
                        occurred_at=datetime.now(UTC),
                    )
                )

        if pages_attempted >= active_policy.max_total_pages and selected_targets:
            budget_limit_reached = True

        search_provider_failures = sum(
            1 for status in search_response.provider_statuses if status.status != "success"
        ) + sum(1 for failure in workflow_failures if failure.stage == "search")
        crawl_failures = sum(1 for failure in workflow_failures if failure.stage == "crawl")
        storage_failures = sum(1 for failure in workflow_failures if failure.stage == "storage")
        pages_skipped = pages_skipped_by_robots + pages_skipped_by_url_policy

        finished_at = datetime.now(UTC)
        return SearchWorkflowResult(
            query=validated_query,
            policy=active_policy,
            search_response=search_response,
            selected_crawl_targets=selected_targets,
            crawl_results=crawl_results,
            workflow_failures=workflow_failures,
            total_search_results=search_response.total_results,
            selected_crawl_targets_count=len(selected_targets),
            duplicate_candidates_skipped=duplicate_candidates_skipped,
            unsafe_candidates_rejected=unsafe_candidates_rejected,
            pages_attempted=pages_attempted,
            pages_crawled=pages_crawled,
            pages_failed=pages_failed,
            pages_skipped=pages_skipped,
            pages_skipped_by_robots=pages_skipped_by_robots,
            pages_skipped_by_url_policy=pages_skipped_by_url_policy,
            evidence_records_saved=evidence_records_saved,
            duplicate_evidence_count=duplicate_evidence_count,
            total_extracted_words=total_extracted_words,
            search_provider_failures=search_provider_failures,
            crawl_failures=crawl_failures,
            storage_failures=storage_failures,
            started_at=started_at,
            finished_at=finished_at,
            limit_reached=(
                search_response.limit_reached
                or target_limit_reached
                or budget_limit_reached
                or crawl_limit_reached
            ),
        )
