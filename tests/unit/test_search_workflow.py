"""Offline unit tests for SearchWorkflow and end-to-end search-crawl-storage flow."""

import asyncio
import json
import socket
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import anyio
import httpx
import pytest
from pydantic import ValidationError

from omni_research.core.config import Settings
from omni_research.crawling.crawl_planner import CrawlPolicy
from omni_research.crawling.url_policy import UnsafeURLError
from omni_research.crawling.website_crawler import (
    CrawledPage,
    CrawlFailure,
    CrawlResult,
    RobotsPolicyError,
)
from omni_research.extraction.html_extractor import ExtractedHeading, ExtractedLink
from omni_research.research import (
    SearchWorkflow,
    SearchWorkflowFailure,
    SearchWorkflowPolicy,
    SearchWorkflowResult,
)
from omni_research.search import (
    SearchProviderRegistry,
    SearchQuery,
    SearchResult,
    create_default_search_registry,
)
from omni_research.storage.database import Database
from omni_research.storage.evidence_store import EvidenceStore


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure SearchWorkflow tests never make real DNS lookups or TCP connections."""

    def _fail_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected real DNS lookup attempted for {host}:{port}")

    async def _fail_tcp(*args: object, **kwargs: object) -> object:
        raise AssertionError("Unexpected real TCP connection attempted")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_dns)
    monkeypatch.setattr(anyio, "connect_tcp", _fail_tcp)


def _public_resolver(host: str, port: int) -> list[tuple[object, ...]]:
    """Deterministic offline DNS resolver returning a public IPv4 address."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _test_settings(tmp_path: Path) -> Settings:
    """Create isolated lightweight Settings without touching local .env."""
    return Settings(
        _env_file=None,
        environment="testing",
        request_timeout_seconds=5.0,
        data_dir=tmp_path / "data",
    )


def _init_store(tmp_path: Path) -> tuple[Database, EvidenceStore]:
    """Create and initialize a temporary SQLite Database and EvidenceStore."""
    db = Database(db_path=tmp_path / "workflow_test.db")
    db.initialize()
    return db, EvidenceStore(db)


async def _noop_sleep(seconds: float) -> None:
    """No-op sleep function for fast offline unit tests."""
    return None


def _now_utc() -> datetime:
    return datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)


def _make_search_result(
    *,
    title: str = "Result",
    url: str = "https://example.com/page",
    provider: str = "alpha",
    rank: int = 1,
    snippet: str = "Search snippet only.",
) -> SearchResult:
    return SearchResult(
        title=title,
        url=url,
        snippet=snippet,
        provider=provider,
        rank=rank,
        retrieved_at=_now_utc(),
    )


def _make_crawled_page(
    *,
    requested_url: str,
    final_url: str | None = None,
    text: str = "Extracted webpage evidence text.",
    depth: int = 0,
    parent_url: str | None = None,
) -> CrawledPage:
    resolved_final = final_url or requested_url
    return CrawledPage(
        requested_url=requested_url,
        final_url=resolved_final,
        page_title="Page Title",
        meta_description="Meta description",
        headings=[ExtractedHeading(level=1, text="Heading One")],
        extracted_text=text,
        extracted_links=[
            ExtractedLink(
                href="/next",
                url=f"{resolved_final.rstrip('/')}/next",
                text="Next",
                link_type="internal",
            )
        ],
        word_count=len(text.split()),
        http_status=200,
        crawl_depth=depth,
        parent_url=parent_url,
        fetched_at=_now_utc(),
        extraction_warnings=[],
    )


def _make_crawl_result(
    start_url: str,
    *,
    pages: list[CrawledPage] | None = None,
    failures: list[CrawlFailure] | None = None,
    pages_attempted: int | None = None,
    pages_skipped_by_robots: int = 0,
    pages_skipped_by_url_policy: int = 0,
    limit_reached: bool = False,
) -> CrawlResult:
    resolved_pages = pages if pages is not None else []
    resolved_failures = failures if failures is not None else []
    attempted = (
        pages_attempted
        if pages_attempted is not None
        else len(resolved_pages) + len(resolved_failures)
    )
    return CrawlResult(
        start_url=start_url,
        user_agent="OMNIResearchBot/0.1",
        pages=resolved_pages,
        failures=resolved_failures,
        pages_attempted=attempted,
        pages_crawled=len(resolved_pages),
        pages_failed=len(resolved_failures),
        pages_skipped_by_robots=pages_skipped_by_robots,
        pages_skipped_by_url_policy=pages_skipped_by_url_policy,
        total_extracted_words=sum(p.word_count for p in resolved_pages),
        applied_delay_seconds=0.0,
        started_at=_now_utc(),
        finished_at=_now_utc(),
        limit_reached=limit_reached,
    )


class _StubProvider:
    """Synthetic offline SearchProvider implementation."""

    def __init__(
        self,
        name: str,
        results: Sequence[SearchResult] = (),
        *,
        exc: BaseException | None = None,
    ) -> None:
        self.name = name
        self._results = list(results)
        self._exc = exc

    async def search(self, query: SearchQuery) -> Sequence[SearchResult]:
        if self._exc is not None:
            raise self._exc
        return self._results[: query.max_results]


def test_workflow_construction_and_policy_validation(tmp_path: Path) -> None:
    """Verify SearchWorkflow validates dependencies and SearchWorkflowPolicy bounds."""
    _, store = _init_store(tmp_path)
    registry = SearchProviderRegistry()
    workflow = SearchWorkflow(registry, store, settings=_test_settings(tmp_path))
    assert isinstance(workflow, SearchWorkflow)

    with pytest.raises(TypeError):
        SearchWorkflow("not-a-registry", store)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        SearchWorkflow(registry, "not-a-store")  # type: ignore[arg-type]

    default_policy = SearchWorkflowPolicy()
    assert default_policy.max_search_results == 10
    assert default_policy.max_crawl_targets == 5
    assert default_policy.max_total_pages == 10
    assert default_policy.max_pages_per_site == 3
    assert default_policy.max_depth == 1

    with pytest.raises(ValidationError, match="max_pages_per_site"):
        SearchWorkflowPolicy(max_total_pages=2, max_pages_per_site=3)

    for bad_kwargs in (
        {"max_search_results": 0},
        {"max_search_results": 51},
        {"max_crawl_targets": 0},
        {"max_crawl_targets": 11},
        {"max_total_pages": 0},
        {"max_total_pages": 51},
        {"max_pages_per_site": 0},
        {"max_pages_per_site": 11},
        {"max_depth": -1},
        {"max_depth": 6},
    ):
        with pytest.raises(ValidationError):
            SearchWorkflowPolicy(**bad_kwargs)


@pytest.mark.anyio
async def test_workflow_search_crawl_budget_sequential_and_evidence_storage(
    tmp_path: Path,
) -> None:
    """Verify registry search, candidate capping, global page budget, and SQLite storage."""
    _, store = _init_store(tmp_path)
    p1 = _StubProvider(
        "alpha",
        [
            _make_search_result(
                title="Target 1",
                url="https://site1.example/a#frag",
                provider="alpha",
                rank=1,
            ),
            _make_search_result(
                title="Target 2",
                url="https://site2.example/b",
                provider="alpha",
                rank=2,
            ),
            _make_search_result(
                title="Target 3",
                url="https://site3.example/c",
                provider="alpha",
                rank=3,
            ),
        ],
    )
    registry = SearchProviderRegistry([p1])

    crawl_calls: list[tuple[str, CrawlPolicy]] = []
    in_flight = 0
    max_in_flight = 0

    async def mock_crawler(
        start_url: str,
        *,
        policy: CrawlPolicy,
        settings: Settings,
        resolver: object = None,
        transport: object = None,
        sleep_fn: object = None,
    ) -> CrawlResult:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0)
            crawl_calls.append((start_url, policy))
            if start_url == "https://site1.example/a":
                pages = [
                    _make_crawled_page(
                        requested_url="https://site1.example/a",
                        text="First site page one words",
                    ),
                    _make_crawled_page(
                        requested_url="https://site1.example/a2",
                        text="First site page two",
                        depth=1,
                        parent_url="https://site1.example/a",
                    ),
                    _make_crawled_page(
                        requested_url="https://site1.example/a3",
                        text="First site page three",
                        depth=1,
                        parent_url="https://site1.example/a",
                    ),
                ]
                return _make_crawl_result(start_url, pages=pages, pages_attempted=3)
            return _make_crawl_result(
                start_url,
                pages=[_make_crawled_page(requested_url=start_url, text="Second site one")],
                pages_attempted=1,
                limit_reached=True,
            )
        finally:
            in_flight -= 1

    workflow = SearchWorkflow(
        registry,
        store,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        sleep_fn=_noop_sleep,
        crawler=mock_crawler,
    )
    query = SearchQuery(query="research topic", max_results=20)
    policy = SearchWorkflowPolicy(
        max_search_results=10,
        max_crawl_targets=3,
        max_total_pages=4,
        max_pages_per_site=3,
        max_depth=2,
    )

    result = await workflow.run(query, policy=policy)

    assert isinstance(result, SearchWorkflowResult)
    assert result.query == query
    assert result.started_at.tzinfo is not None
    assert result.finished_at >= result.started_at
    assert max_in_flight == 1

    # Target 1 gets max_pages=min(3,4)=3; Target 2 gets max_pages=min(3,1)=1; Target 3 never starts.
    assert [
        (url, pol.max_pages, pol.max_depth, pol.same_origin_only)
        for url, pol in crawl_calls
    ] == [
        ("https://site1.example/a", 3, 2, True),
        ("https://site2.example/b", 1, 2, True),
    ]
    assert result.selected_crawl_targets_count == 3
    assert [t.provider for t in result.selected_crawl_targets] == ["alpha", "alpha", "alpha"]
    assert result.total_search_results == 3
    assert result.pages_attempted == 4
    assert result.pages_crawled == 4
    assert result.pages_failed == 0
    assert result.evidence_records_saved == 4
    assert result.duplicate_evidence_count == 0
    assert result.total_extracted_words == 16
    assert result.limit_reached is True

    saved_records = store.list_evidence(limit=20)
    assert len(saved_records) == 4
    assert all("Search snippet only." not in rec.extracted_text for rec in saved_records)


@pytest.mark.anyio
async def test_workflow_enforces_max_search_results_max_targets_and_deduplication(
    tmp_path: Path,
) -> None:
    """Verify max_search_results, max_crawl_targets, and duplicate URL skipping."""
    _, store = _init_store(tmp_path)
    p1 = _StubProvider(
        "alpha",
        [
            _make_search_result(url="https://a.example/1#one", rank=1),
            _make_search_result(url="https://a.example/1#two", rank=2),
            _make_search_result(url="https://b.example/2", rank=3),
            _make_search_result(url="https://c.example/3", rank=4),
            _make_search_result(url="https://d.example/4", rank=5),
        ],
    )
    registry = SearchProviderRegistry([p1])
    crawled_urls: list[str] = []

    async def mock_crawler(start_url: str, **kwargs: object) -> CrawlResult:
        crawled_urls.append(start_url)
        return _make_crawl_result(start_url, pages=[_make_crawled_page(requested_url=start_url)])

    workflow = SearchWorkflow(
        registry,
        store,
        settings=_test_settings(tmp_path),
        crawler=mock_crawler,
    )
    result = await workflow.run(
        SearchQuery(query="caps", max_results=20),
        policy=SearchWorkflowPolicy(max_search_results=4, max_crawl_targets=2),
    )

    # SearchQuery max_results bounded by policy.max_search_results=4;
    # 1 duplicate removed by aggregator; max_crawl_targets=2 caps crawl targets to 2.
    assert result.total_search_results == 3
    assert result.search_response.duplicate_count == 1
    assert result.selected_crawl_targets_count == 2
    assert crawled_urls == ["https://a.example/1", "https://b.example/2"]
    assert result.limit_reached is True


@pytest.mark.anyio
async def test_workflow_isolates_unsafe_malformed_robots_and_search_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unsafe candidates, malformed URLs, robots errors, and search errors are isolated."""
    _, store = _init_store(tmp_path)
    failing_provider = _StubProvider("broken", exc=RuntimeError("upstream failure"))
    malformed_result = SearchResult.model_construct(
        title="Bad",
        url="ftp://bad.example/file",
        normalized_url="ftp://bad.example/file",
        snippet="",
        provider="healthy",
        rank=1,
        retrieved_at=_now_utc(),
    )
    healthy_provider = _StubProvider(
        "healthy",
        [
            _make_search_result(url="https://127.0.0.1/private", provider="healthy", rank=1),
            _make_search_result(url="https://blocked-robots.example/", provider="healthy", rank=2),
            _make_search_result(url="https://safe.example/good", provider="healthy", rank=3),
        ],
    )
    registry = SearchProviderRegistry([failing_provider, healthy_provider])

    # Also test syntactic rejection in candidate selection directly via _select_crawl_targets
    from omni_research.research.search_workflow import _select_crawl_targets

    sel, dup_skip, unsafe_rej, sel_failures, _ = _select_crawl_targets(
        [malformed_result, _make_search_result(url="https://safe.example/good", rank=2)],
        max_crawl_targets=5,
    )
    assert len(sel) == 1
    assert dup_skip == 0
    assert unsafe_rej == 1
    assert sel_failures[0].stage == "crawl"

    async def mock_crawler(start_url: str, **kwargs: object) -> CrawlResult:
        if "127.0.0.1" in start_url:
            raise UnsafeURLError("Non-global IP address is not allowed")
        if "blocked-robots" in start_url:
            raise RobotsPolicyError("HTTP 403 blocked robots.txt", status_code=403)
        return _make_crawl_result(
            start_url,
            pages=[_make_crawled_page(requested_url=start_url, text="Safe verified text")],
            pages_skipped_by_robots=2,
        )

    workflow = SearchWorkflow(
        registry,
        store,
        settings=_test_settings(tmp_path),
        crawler=mock_crawler,
    )
    result = await workflow.run(SearchQuery(query="resilience"))

    assert result.search_provider_failures == 1
    assert result.crawl_failures == 2
    assert result.unsafe_candidates_rejected == 1
    assert result.pages_skipped_by_robots == 2
    assert result.pages_skipped == 2
    assert result.pages_crawled == 1
    assert result.evidence_records_saved == 1
    assert [f.stage for f in result.workflow_failures] == ["crawl", "crawl"]
    assert all(isinstance(f, SearchWorkflowFailure) for f in result.workflow_failures)
    assert all(f.occurred_at.tzinfo is not None for f in result.workflow_failures)


@pytest.mark.anyio
async def test_workflow_handles_duplicate_evidence_and_storage_failures(
    tmp_path: Path,
) -> None:
    """Verify intra-crawl duplicate evidence counting and storage failure isolation."""
    # 1. Duplicate evidence within a CrawlResult
    _, store = _init_store(tmp_path)
    p1 = _StubProvider("alpha", [_make_search_result(url="https://dup.example/page")])
    registry = SearchProviderRegistry([p1])

    async def dup_crawler(start_url: str, **kwargs: object) -> CrawlResult:
        page_a = _make_crawled_page(
            requested_url="https://dup.example/page",
            final_url="https://dup.example/canonical",
            text="Identical body text",
        )
        page_b = _make_crawled_page(
            requested_url="https://dup.example/alias",
            final_url="https://dup.example/canonical",
            text="Identical body text",
        )
        return _make_crawl_result(start_url, pages=[page_a, page_b])

    workflow = SearchWorkflow(
        registry,
        store,
        settings=_test_settings(tmp_path),
        crawler=dup_crawler,
    )
    dup_res = await workflow.run(SearchQuery(query="dups"))
    assert dup_res.evidence_records_saved == 1
    assert dup_res.duplicate_evidence_count == 1
    assert dup_res.storage_failures == 0

    # 2. Storage failure when DB is uninitialized
    uninit_db = Database(db_path=tmp_path / "uninitialized.db")
    uninit_store = EvidenceStore(uninit_db)
    failing_workflow = SearchWorkflow(
        registry,
        uninit_store,
        settings=_test_settings(tmp_path),
        crawler=dup_crawler,
    )
    storage_fail_res = await failing_workflow.run(SearchQuery(query="storage failure"))
    assert storage_fail_res.evidence_records_saved == 0
    assert storage_fail_res.duplicate_evidence_count == 0
    assert storage_fail_res.storage_failures == 1
    assert storage_fail_res.workflow_failures[0].stage == "storage"


@pytest.mark.anyio
async def test_workflow_empty_search_results_and_cancellation(tmp_path: Path) -> None:
    """Verify empty search skips crawling and CancelledError propagates cleanly."""
    _, store = _init_store(tmp_path)
    empty_registry = SearchProviderRegistry([_StubProvider("empty", [])])
    crawler_called = False

    async def spy_crawler(start_url: str, **kwargs: object) -> CrawlResult:
        nonlocal crawler_called
        crawler_called = True
        return _make_crawl_result(start_url)

    workflow = SearchWorkflow(
        empty_registry,
        store,
        settings=_test_settings(tmp_path),
        crawler=spy_crawler,
    )
    empty_res = await workflow.run(SearchQuery(query="nothing"))
    assert crawler_called is False
    assert empty_res.total_search_results == 0
    assert empty_res.selected_crawl_targets_count == 0
    assert empty_res.crawl_results == []
    assert empty_res.pages_attempted == 0
    assert empty_res.evidence_records_saved == 0

    cancel_registry = SearchProviderRegistry(
        [_StubProvider("one", [_make_search_result(url="https://cancel.example/")])]
    )

    async def cancelling_crawler(start_url: str, **kwargs: object) -> CrawlResult:
        raise asyncio.CancelledError()

    cancel_workflow = SearchWorkflow(
        cancel_registry,
        store,
        settings=_test_settings(tmp_path),
        crawler=cancelling_crawler,
    )
    with pytest.raises(asyncio.CancelledError):
        await cancel_workflow.run(SearchQuery(query="cancel"))


@pytest.mark.anyio
async def test_workflow_end_to_end_with_real_providers_real_crawler_and_sqlite(
    tmp_path: Path,
) -> None:
    """Verify full offline integration across Crossref, PubMed, SearXNG, crawl_website, and DB."""
    db, store = _init_store(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        parsed = urlsplit(str(request.url))
        if parsed.netloc == "api.crossref.org":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                content=json.dumps(
                    {
                        "status": "ok",
                        "message": {
                            "items": [
                                {
                                    "DOI": "10.1000/e2e-paper",
                                    "title": ["Crossref E2E Paper"],
                                    "publisher": "OMNI Press",
                                }
                            ]
                        },
                    }
                ).encode("utf-8"),
            )
        if parsed.netloc == "search.example.org":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                content=json.dumps(
                    {
                        "results": [
                            {
                                "title": "Search Snippet Title",
                                "url": "https://portal.example.org/article",
                                "content": "Untrusted search snippet should not be stored.",
                            }
                        ]
                    }
                ).encode("utf-8"),
            )
        if parsed.netloc == "doi.org":
            if parsed.path == "/robots.txt":
                return httpx.Response(404, headers={"Content-Type": "text/plain"})
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=(
                    b"<html><head><title>DOI Landing</title></head>"
                    b"<body><h1>Verified DOI Content</h1><p>Peer reviewed body.</p></body></html>"
                ),
            )
        if parsed.netloc == "portal.example.org":
            if parsed.path == "/robots.txt":
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/plain"},
                    content=b"User-agent: *\nAllow: /\n",
                )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=(
                    b"<html><head><title>Portal Article</title></head>"
                    b"<body><h1>Portal Heading</h1><p>Extracted portal evidence.</p></body></html>"
                ),
            )
        raise AssertionError(f"Unexpected request URL: {request.url}")

    registry = create_default_search_registry(
        enabled_providers=("crossref", "searxng"),
        searxng_base_url="https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )
    for provider in registry.providers:
        provider.min_interval_seconds = 0.0  # type: ignore[attr-defined]

    workflow = SearchWorkflow(
        registry,
        store,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    result = await workflow.run(
        SearchQuery(query="omni integration"),
        policy=SearchWorkflowPolicy(max_crawl_targets=2, max_total_pages=4, max_pages_per_site=2),
    )

    assert result.total_search_results == 2
    assert result.selected_crawl_targets_count == 2
    assert [t.provider for t in result.selected_crawl_targets] == ["crossref", "searxng"]
    assert result.pages_crawled == 2
    assert result.evidence_records_saved == 2
    assert result.storage_failures == 0

    stored_records = store.list_evidence(limit=10)
    assert len(stored_records) == 2
    stored_texts = {rec.final_url: rec.extracted_text for rec in stored_records}
    assert "Verified DOI Content" in stored_texts["https://doi.org/10.1000/e2e-paper"]
    assert "Extracted portal evidence." in stored_texts["https://portal.example.org/article"]
    assert all("<html>" not in text and "<body>" not in text for text in stored_texts.values())

    # Confirm SQLite table schema has no raw HTML column
    conn = sqlite3.connect(db.db_path)
    try:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(evidence_records)").fetchall()]
    finally:
        conn.close()
    assert not any("html" in col.lower() for col in cols)
