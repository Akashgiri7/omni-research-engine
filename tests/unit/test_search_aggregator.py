"""Offline unit tests for universal search models and SearchAggregator."""

import asyncio
import socket
from collections.abc import Sequence
from datetime import UTC, datetime

import httpx
import pytest
from pydantic import ValidationError

from omni_research.search import (
    SearchAggregator,
    SearchProvider,
    SearchQuery,
    SearchResponse,
    SearchResult,
    normalize_search_url,
)
from omni_research.search.models import (
    MAX_AGGREGATE_RESULTS,
    MAX_PROVIDERS,
    MAX_QUERY_LENGTH,
    MAX_SNIPPET_LENGTH,
    MAX_TITLE_LENGTH,
)


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_dns_and_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure search unit tests perform zero DNS lookups or HTTP calls."""

    def _fail_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected DNS lookup attempted for {host}:{port}")

    def _fail_http(*args: object, **kwargs: object) -> object:
        raise AssertionError("Search layer must never make HTTP requests")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_dns)
    monkeypatch.setattr(httpx.Client, "send", _fail_http)
    monkeypatch.setattr(httpx.AsyncClient, "send", _fail_http)


def _now_utc() -> datetime:
    return datetime(2026, 12, 5, 13, 0, 0, tzinfo=UTC)


def _make_result(
    *,
    title: str = "Result",
    url: str = "https://example.com/page",
    snippet: str = "Short snippet.",
    provider: str = "provider-a",
    rank: int = 1,
) -> SearchResult:
    return SearchResult(
        title=title,
        url=url,
        snippet=snippet,
        provider=provider,
        rank=rank,
        retrieved_at=_now_utc(),
    )


class _StubProvider:
    """Synthetic offline SearchProvider implementation for testing."""

    def __init__(
        self,
        name: str,
        results: Sequence[SearchResult] = (),
        *,
        exc: BaseException | None = None,
        delay_seconds: float = 0.0,
        tracker: dict[str, int] | None = None,
    ) -> None:
        self.name = name
        self._results = list(results)
        self._exc = exc
        self._delay_seconds = delay_seconds
        self._tracker = tracker

    async def search(self, query: SearchQuery) -> Sequence[SearchResult]:
        if self._tracker is not None:
            self._tracker["in_flight"] += 1
            self._tracker["max_in_flight"] = max(
                self._tracker["max_in_flight"],
                self._tracker["in_flight"],
            )
        try:
            if self._delay_seconds > 0:
                await asyncio.sleep(self._delay_seconds)
            else:
                await asyncio.sleep(0)
            if self._exc is not None:
                raise self._exc
            return self._results
        finally:
            if self._tracker is not None:
                self._tracker["in_flight"] -= 1


def test_search_query_validation() -> None:
    """Verify SearchQuery accepts valid queries and rejects empty/oversized inputs."""
    q = SearchQuery(
        query="  quantum error correction  ",
        max_results=15,
        language=" en-US ",
        region=" US ",
    )
    assert q.query == "quantum error correction"
    assert q.max_results == 15
    assert q.language == "en-US"
    assert q.region == "US"

    exact_max = SearchQuery(query="a" * MAX_QUERY_LENGTH)
    assert len(exact_max.query) == MAX_QUERY_LENGTH

    for bad_query in ("", "   ", "\t\n", "a" * (MAX_QUERY_LENGTH + 1)):
        with pytest.raises(ValidationError):
            SearchQuery(query=bad_query)

    for bad_max in (0, -1, MAX_AGGREGATE_RESULTS + 1):
        with pytest.raises(ValidationError):
            SearchQuery(query="valid", max_results=bad_max)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://Example.COM:80/docs?q=1#top", "http://example.com/docs?q=1"),
        ("https://Example.COM:443/path?a=1&b=2#sec", "https://example.com/path?a=1&b=2"),
        ("https://example.com", "https://example.com/"),
        ("https://example.com:8443/api#frag", "https://example.com:8443/api"),
    ],
)
def test_search_url_normalization_accepts_http_and_https(raw_url: str, expected: str) -> None:
    """Verify HTTP/HTTPS URLs normalize scheme/host/default port and drop fragments."""
    assert normalize_search_url(raw_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.com/archive.zip",
        "javascript:alert(1)",
        "data:text/plain,hello",
        "file:///etc/passwd",
        "https://user:secret@example.com/private",
        "http://admin@example.com/",
        "/relative/path",
        "https://example.com:99999/badport",
        "",
        "   ",
    ],
)
def test_search_result_rejects_unsafe_and_malformed_urls(bad_url: str) -> None:
    """Verify SearchResult rejects FTP, JavaScript, credentialed, and malformed URLs."""
    with pytest.raises(ValidationError):
        _make_result(url=bad_url)


def test_search_result_model_validation_and_limits() -> None:
    """Verify SearchResult validates timestamps, lengths, and normalized_url consistency."""
    res = _make_result(
        title="  OMNI Paper  ",
        url="https://Example.COM/paper?id=9#abstract",
        snippet="  Summary text.  ",
    )
    assert res.title == "OMNI Paper"
    assert res.url == "https://Example.COM/paper?id=9#abstract"
    assert res.normalized_url == "https://example.com/paper?id=9"
    assert res.snippet == "Summary text."
    assert res.retrieved_at.tzinfo is not None

    with pytest.raises(ValidationError):
        _make_result(title="t" * (MAX_TITLE_LENGTH + 1))

    with pytest.raises(ValidationError):
        _make_result(snippet="s" * (MAX_SNIPPET_LENGTH + 1))

    with pytest.raises(ValidationError):
        SearchResult(
            title="Naive",
            url="https://example.com/",
            provider="p",
            rank=1,
            retrieved_at=datetime(2026, 12, 5, 12, 0, 0),
        )


@pytest.mark.anyio
async def test_aggregator_deduplication_ordering_and_provider_attribution() -> None:
    """Verify deterministic provider order, internal rank order, and URL deduplication."""
    tracker = {"in_flight": 0, "max_in_flight": 0}
    p1 = _StubProvider(
        "alpha",
        [
            # Out-of-order rank to verify deterministic rank sorting within provider
            _make_result(
                title="Alpha Second",
                url="https://example.com/two?a=1#frag1",
                provider="alpha",
                rank=2,
            ),
            _make_result(
                title="Alpha First",
                url="https://example.com/one",
                provider="alpha",
                rank=1,
            ),
            _make_result(
                title="Alpha Intra Dup",
                url="https://example.com/one#dup",
                provider="alpha",
                rank=3,
            ),
        ],
        tracker=tracker,
    )
    p2 = _StubProvider(
        "beta",
        [
            _make_result(
                title="Beta Cross Dup",
                url="https://Example.COM:443/two?a=1#other",
                provider="beta",
                rank=1,
            ),
            _make_result(
                title="Beta Unique",
                url="https://other.org/article",
                provider="beta",
                rank=2,
            ),
        ],
        tracker=tracker,
    )

    assert isinstance(p1, SearchProvider)
    aggregator = SearchAggregator([p1, p2])
    response = await aggregator.search(SearchQuery(query="omni research", max_results=10))

    assert isinstance(response, SearchResponse)
    assert tracker["max_in_flight"] == 1
    assert [(r.provider, r.rank, r.normalized_url) for r in response.results] == [
        ("alpha", 1, "https://example.com/one"),
        ("alpha", 2, "https://example.com/two?a=1"),
        ("beta", 2, "https://other.org/article"),
    ]
    assert response.results[1].title == "Alpha Second"
    assert response.results[1].url == "https://example.com/two?a=1#frag1"
    assert response.total_results == 3
    assert response.duplicate_count == 2
    assert response.rejected_count == 0
    assert response.limit_reached is False
    assert response.started_at.tzinfo is not None
    assert response.finished_at >= response.started_at
    assert [(s.provider, s.status, s.results_count) for s in response.provider_statuses] == [
        ("alpha", "success", 2),
        ("beta", "success", 1),
    ]


@pytest.mark.anyio
async def test_aggregator_enforces_result_limit() -> None:
    """Verify SearchQuery.max_results and SearchAggregator.max_results cap results."""
    results = [
        _make_result(title=f"Item {i}", url=f"https://example.com/{i}", rank=i)
        for i in range(1, 6)
    ]
    p1 = _StubProvider("alpha", results[:3])
    p2 = _StubProvider("beta", results[3:])

    aggregator = SearchAggregator([p1, p2], max_results=4)
    response = await aggregator.search(SearchQuery(query="limits", max_results=3))

    assert response.total_results == 3
    assert response.limit_reached is True
    assert [r.normalized_url for r in response.results] == [
        "https://example.com/1",
        "https://example.com/2",
        "https://example.com/3",
    ]


@pytest.mark.anyio
async def test_aggregator_rejects_invalid_provider_items_and_counts_them() -> None:
    """Verify malformed or unsafe provider items are rejected and counted."""
    invalid_ftp = SearchResult.model_construct(
        title="Bad FTP",
        url="ftp://example.com/file",
        normalized_url="",
        snippet="bad",
        provider="alpha",
        rank=1,
        retrieved_at=_now_utc(),
    )
    invalid_js = SearchResult.model_construct(
        title="Bad JS",
        url="javascript:alert(1)",
        normalized_url="",
        snippet="bad",
        provider="alpha",
        rank=2,
        retrieved_at=_now_utc(),
    )
    invalid_creds = SearchResult.model_construct(
        title="Bad Creds",
        url="https://user:pass@example.com/",
        normalized_url="",
        snippet="bad",
        provider="alpha",
        rank=3,
        retrieved_at=_now_utc(),
    )
    valid_item = _make_result(title="Good", url="https://example.com/good", rank=4)

    provider = _StubProvider("alpha", [invalid_ftp, invalid_js, invalid_creds, valid_item])
    response = await SearchAggregator([provider]).search(SearchQuery(query="safety"))

    assert response.total_results == 1
    assert response.rejected_count == 3
    assert response.results[0].normalized_url == "https://example.com/good"


@pytest.mark.anyio
async def test_aggregator_isolates_provider_failures_and_timeouts() -> None:
    """Verify provider exceptions and timeouts do not stop subsequent providers."""
    failing = _StubProvider("failing", exc=RuntimeError("Upstream error"))
    slow = _StubProvider("slow", [_make_result(url="https://example.com/slow")], delay_seconds=0.2)
    healthy = _StubProvider(
        "healthy",
        [_make_result(url="https://example.com/ok", provider="healthy")],
    )

    aggregator = SearchAggregator([failing, slow, healthy], provider_timeout_seconds=0.02)
    response = await aggregator.search(SearchQuery(query="resilience"))

    assert response.total_results == 1
    assert response.results[0].provider == "healthy"
    assert [(s.provider, s.status, s.error_type) for s in response.provider_statuses] == [
        ("failing", "failed", "RuntimeError"),
        ("slow", "timeout", "TimeoutError"),
        ("healthy", "success", None),
    ]
    assert all(s.duration_ms >= 0.0 for s in response.provider_statuses)


@pytest.mark.anyio
async def test_aggregator_propagates_cancellation_and_handles_empty_providers() -> None:
    """Verify CancelledError propagates and empty provider list returns clean response."""
    empty_response = await SearchAggregator([]).search(SearchQuery(query="nothing"))
    assert empty_response.results == []
    assert empty_response.provider_statuses == []
    assert empty_response.total_results == 0
    assert empty_response.limit_reached is False

    cancelling = _StubProvider("cancel", exc=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await SearchAggregator([cancelling]).search(SearchQuery(query="cancel"))


def test_aggregator_enforces_provider_count_and_config_limits() -> None:
    """Verify SearchAggregator rejects > 10 providers and invalid timeout/max_results."""
    too_many = [_StubProvider(f"p{i}") for i in range(MAX_PROVIDERS + 1)]
    with pytest.raises(ValueError, match="cannot exceed"):
        SearchAggregator(too_many)

    with pytest.raises(ValueError):
        SearchAggregator([], provider_timeout_seconds=0.0)

    with pytest.raises(ValueError):
        SearchAggregator([], max_results=MAX_AGGREGATE_RESULTS + 1)
