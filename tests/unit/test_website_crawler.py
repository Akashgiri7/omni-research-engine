"""Offline unit tests for the bounded, robots-aware website crawler."""

import asyncio
import socket
from pathlib import Path

import httpx
import pytest

from omni_research.core.config import Settings
from omni_research.crawling.crawl_planner import CrawlPolicy
from omni_research.crawling.http_fetcher import FetchedPage
from omni_research.crawling.website_crawler import (
    DEFAULT_CRAWLER_USER_AGENT,
    RobotsPolicyError,
    crawl_website,
)


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests never perform real external DNS lookups."""

    def _fail_real_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected real DNS lookup attempted for {host}:{port}")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_real_dns)


def _public_resolver(host: str, port: int) -> list[tuple[object, ...]]:
    """Deterministic offline DNS resolver returning a public IPv4 address."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _test_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings for offline crawler tests."""
    return Settings(
        _env_file=None,
        environment="testing",
        request_timeout_seconds=5.0,
        data_dir=tmp_path / "data",
    )


async def _noop_sleep(_delay: float) -> None:
    """Zero-wait async sleep for fast offline unit tests."""
    return None


@pytest.mark.anyio
async def test_successful_homepage_crawling_and_extraction(tmp_path: Path) -> None:
    """Verify homepage crawling, content extraction, User-Agent, and statistics."""
    seen_agents: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_agents.append(request.headers["user-agent"])
        if str(request.url) == "https://example.com/robots.txt":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/plain"},
                content=b"User-agent: *\nAllow: /\n",
            )
        if str(request.url) == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=(
                    b"<html><head><title>OMNI Home</title>"
                    b"<meta name='description' content='Home summary.'></head>"
                    b"<body><h1>Welcome</h1><p>Research knowledge base.</p></body></html>"
                ),
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    result = await crawl_website(
        "https://example.com/",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert result.start_url == "https://example.com/"
    assert result.user_agent == DEFAULT_CRAWLER_USER_AGENT
    assert seen_agents == [DEFAULT_CRAWLER_USER_AGENT, DEFAULT_CRAWLER_USER_AGENT]
    assert result.pages_attempted == 1
    assert result.pages_crawled == 1
    assert result.pages_failed == 0
    assert result.pages_skipped_by_robots == 0
    assert result.pages_skipped_by_url_policy == 0
    assert result.total_extracted_words == 4
    assert result.limit_reached is False
    assert result.finished_at >= result.started_at

    home = result.pages[0]
    assert home.requested_url == "https://example.com/"
    assert home.final_url == "https://example.com/"
    assert home.page_title == "OMNI Home"
    assert home.meta_description == "Home summary."
    assert [(h.level, h.text) for h in home.headings] == [(1, "Welcome")]
    assert "Research knowledge base." in home.extracted_text
    assert home.http_status == 200
    assert home.crawl_depth == 0
    assert home.parent_url is None


@pytest.mark.anyio
async def test_multiple_pages_crawled_in_fifo_order_and_sequentially(tmp_path: Path) -> None:
    """Verify BFS/FIFO crawl ordering, parent tracking, and zero concurrent requests."""
    requested_order: list[str] = []
    in_flight = 0
    max_in_flight = 0

    async def fake_fetcher(
        url: str,
        *,
        settings: Settings | None = None,
        resolver: object = None,
        transport: object = None,
        same_origin_as: str | None = None,
        user_agent: str | None = None,
    ) -> FetchedPage:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0)
        requested_order.append(url)
        try:
            pages = {
                "https://example.com/robots.txt": (200, "text/plain", b"User-agent: *\nAllow: /\n"),
                "https://example.com/": (
                    200,
                    "text/html",
                    b"<a href='/a'>A</a><a href='/b'>B</a><a href='/a'>DupA</a>",
                ),
                "https://example.com/a": (
                    200,
                    "text/html",
                    b"<p>Page A</p><a href='/c'>C</a><a href='https://other.org/x'>Ext</a>",
                ),
                "https://example.com/b": (200, "text/html", b"<p>Page B</p>"),
                "https://example.com/c": (200, "text/html", b"<p>Page C</p>"),
            }
            status, ctype, body = pages[url]
            return FetchedPage(
                requested_url=url,
                final_url=url,
                status_code=status,
                content_type=ctype,
                headers={"content-type": ctype},
                body=body,
            )
        finally:
            in_flight -= 1

    result = await crawl_website(
        "https://example.com/",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        sleep_fn=_noop_sleep,
        fetcher=fake_fetcher,
    )

    assert max_in_flight == 1
    assert requested_order == [
        "https://example.com/robots.txt",
        "https://example.com/",
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    ]
    assert [(p.final_url, p.crawl_depth, p.parent_url) for p in result.pages] == [
        ("https://example.com/", 0, None),
        ("https://example.com/a", 1, "https://example.com/"),
        ("https://example.com/b", 1, "https://example.com/"),
        ("https://example.com/c", 2, "https://example.com/a"),
    ]
    assert result.rejected_links_count == 1
    assert result.pages_crawled == 4


@pytest.mark.anyio
async def test_robots_allow_and_disallow_rules_respected(tmp_path: Path) -> None:
    """Verify robots.txt Allow and Disallow rules block disallowed paths."""
    fetched_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        fetched_urls.append(url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/plain"},
                content=(
                    b"User-agent: OMNIResearchBot\n"
                    b"Disallow: /private/\n"
                    b"Allow: /private/public-ok\n"
                ),
            )
        if url == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=(
                    b"<a href='/private/secret'>Secret</a>"
                    b"<a href='/private/public-ok'>Public Exception</a>"
                    b"<a href='/open'>Open</a>"
                ),
            )
        return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<p>Allowed</p>")

    result = await crawl_website(
        "https://example.com/",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert "https://example.com/private/secret" not in fetched_urls
    assert "https://example.com/private/public-ok" in fetched_urls
    assert "https://example.com/open" in fetched_urls
    assert result.pages_skipped_by_robots == 1
    assert result.pages_crawled == 3


@pytest.mark.anyio
@pytest.mark.parametrize("robots_status", [404, 410])
async def test_robots_404_and_410_allow_crawling_without_rules(
    tmp_path: Path,
    robots_status: int,
) -> None:
    """Verify robots.txt HTTP 404 and 410 proceed as no published robots rules."""

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.com/robots.txt":
            return httpx.Response(robots_status, headers={"Content-Type": "text/plain"})
        return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<p>Home</p>")

    result = await crawl_website(
        "https://example.com/",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert result.pages_crawled == 1
    assert result.pages_skipped_by_robots == 0


@pytest.mark.anyio
@pytest.mark.parametrize("robots_status", [401, 403, 500, 503])
async def test_robots_401_403_and_5xx_stop_crawling(
    tmp_path: Path,
    robots_status: int,
) -> None:
    """Verify robots.txt 401, 403, and 5xx stop the crawl with RobotsPolicyError."""
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(robots_status, headers={"Content-Type": "text/plain"})

    with pytest.raises(RobotsPolicyError) as exc_info:
        await crawl_website(
            "https://example.com/",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
            sleep_fn=_noop_sleep,
        )

    assert exc_info.value.status_code == robots_status
    assert requested_urls == ["https://example.com/robots.txt"]


@pytest.mark.anyio
async def test_robots_network_failure_and_cross_origin_redirect_stop_crawling(
    tmp_path: Path,
) -> None:
    """Verify robots.txt network failures and cross-origin redirects raise RobotsPolicyError."""

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network down", request=request)

    with pytest.raises(RobotsPolicyError):
        await crawl_website(
            "https://example.com/",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(failing_handler),
            sleep_fn=_noop_sleep,
        )

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://other.org/robots.txt"})

    with pytest.raises(RobotsPolicyError):
        await crawl_website(
            "https://example.com/",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(redirect_handler),
            sleep_fn=_noop_sleep,
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("robots_body", "min_delay", "expected_delay"),
    [
        (b"User-agent: *\nCrawl-delay: 4\n", 1.0, 4.0),
        (b"User-agent: *\nRequest-rate: 1/6\n", 1.0, 6.0),
        (b"User-agent: *\nCrawl-delay: 2\nRequest-rate: 2/10\n", 1.0, 5.0),
        (b"User-agent: *\nAllow: /\n", 1.0, 1.0),
        (b"User-agent: *\nCrawl-delay: 1\n", 2.5, 2.5),
    ],
)
async def test_request_rate_crawl_delay_and_min_delay_use_injected_sleep(
    tmp_path: Path,
    robots_body: bytes,
    min_delay: float,
    expected_delay: float,
) -> None:
    """Verify crawl-delay, request-rate, and configured minimum delay via sleep_fn."""
    recorded_sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded_sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(200, headers={"Content-Type": "text/plain"}, content=robots_body)
        if url == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<a href='/p2'>Two</a><a href='/p3'>Three</a>",
            )
        return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<p>Page</p>")

    result = await crawl_website(
        "https://example.com/",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
        min_delay_seconds=min_delay,
    )

    assert result.applied_delay_seconds == expected_delay
    assert recorded_sleeps == [expected_delay, expected_delay]


@pytest.mark.anyio
async def test_max_pages_enforced_with_no_extra_requests(tmp_path: Path) -> None:
    """Verify max_pages caps page requests and sets limit_reached."""
    requested_pages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(404, headers={"Content-Type": "text/plain"})
        requested_pages.append(url)
        if url == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<a href='/p1'>P1</a><a href='/p2'>P2</a><a href='/p3'>P3</a>",
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<a href='/deep'>Deep</a>",
        )

    result = await crawl_website(
        "https://example.com/",
        policy=CrawlPolicy(max_pages=2, max_depth=2),
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert len(requested_pages) == 2
    assert requested_pages == ["https://example.com/", "https://example.com/p1"]
    assert result.pages_attempted == 2
    assert result.pages_crawled == 2
    assert result.limit_reached is True


@pytest.mark.anyio
async def test_duplicate_page_prevention_across_pages(tmp_path: Path) -> None:
    """Verify duplicate links across pages are deduplicated and never refetched."""
    requested_pages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(404, headers={"Content-Type": "text/plain"})
        requested_pages.append(url)
        if url == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<a href='/p1'>P1</a><a href='/p2'>P2</a>",
            )
        if url == "https://example.com/p1":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<a href='/'>Home Dup</a><a href='/p2#sec'>P2 Dup</a>",
            )
        return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<p>P2</p>")

    result = await crawl_website(
        "https://example.com/",
        policy=CrawlPolicy(max_pages=5, max_depth=2),
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert requested_pages == [
        "https://example.com/",
        "https://example.com/p1",
        "https://example.com/p2",
    ]
    assert result.pages_attempted == 3
    assert result.pages_crawled == 3
    assert result.duplicate_links_count == 2
    assert result.limit_reached is False


@pytest.mark.anyio
async def test_max_depth_stops_scheduling_deeper_pages(tmp_path: Path) -> None:
    """Verify max_depth prevents crawling links deeper than configured depth."""
    requested_pages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(404, headers={"Content-Type": "text/plain"})
        requested_pages.append(url)
        if url == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<a href='/d1'>Depth 1</a>",
            )
        if url == "https://example.com/d1":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<a href='/d2'>Depth 2</a>",
            )
        raise AssertionError(f"Should not fetch deeper URL: {url}")

    result = await crawl_website(
        "https://example.com/",
        policy=CrawlPolicy(max_pages=10, max_depth=1),
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert requested_pages == ["https://example.com/", "https://example.com/d1"]
    assert result.limit_reached is True


@pytest.mark.anyio
async def test_cross_origin_and_private_ip_redirects_rejected_per_page(
    tmp_path: Path,
) -> None:
    """Verify cross-origin and private-IP redirects are recorded without crashing."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(404, headers={"Content-Type": "text/plain"})
        if url == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=(
                    b"<a href='/redir-ext'>Ext</a>"
                    b"<a href='/redir-priv'>Priv</a>"
                    b"<a href='/ok'>OK</a>"
                ),
            )
        if url == "https://example.com/redir-ext":
            return httpx.Response(302, headers={"Location": "https://evil.org/trap"})
        if url == "https://example.com/redir-priv":
            return httpx.Response(302, headers={"Location": "http://10.0.0.1/internal"})
        if url == "https://example.com/ok":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<p>Safe</p>",
            )
        raise AssertionError(f"Unexpected URL requested: {url}")

    result = await crawl_website(
        "https://example.com/",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert result.pages_crawled == 2
    assert result.pages_failed == 2
    assert result.pages_skipped_by_url_policy == 2
    assert all(f.stage == "url_policy" for f in result.failures)


@pytest.mark.anyio
async def test_page_fetch_and_extraction_failures_recorded_without_crashing(
    tmp_path: Path,
) -> None:
    """Verify HTTP 404/500 fetch failures and non-HTML extraction failures do not abort crawl."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(404, headers={"Content-Type": "text/plain"})
        if url == "https://example.com/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=(
                    b"<a href='/missing'>Missing</a>"
                    b"<a href='/data.json'>JSON</a>"
                    b"<a href='/healthy'>Healthy</a>"
                ),
            )
        if url == "https://example.com/missing":
            return httpx.Response(404, headers={"Content-Type": "text/html"}, content=b"404")
        if url == "https://example.com/data.json":
            return httpx.Response(200, headers={"Content-Type": "application/json"}, content=b"{}")
        if url == "https://example.com/healthy":
            return httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<p>OK</p>")
        raise AssertionError(f"Unexpected URL: {url}")

    result = await crawl_website(
        "https://example.com/",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert result.pages_attempted == 4
    assert result.pages_crawled == 2
    assert result.pages_failed == 2
    assert [(f.url, f.stage, f.status_code) for f in result.failures] == [
        ("https://example.com/missing", "fetch", 404),
        ("https://example.com/data.json", "extract", None),
    ]


@pytest.mark.anyio
async def test_cancellation_propagates_cleanly(tmp_path: Path) -> None:
    """Verify asyncio.CancelledError is never swallowed during crawling."""

    async def cancelling_sleep(_delay: float) -> None:
        raise asyncio.CancelledError

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/robots.txt":
            return httpx.Response(404, headers={"Content-Type": "text/plain"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<a href='/next'>Next</a>",
        )

    with pytest.raises(asyncio.CancelledError):
        await crawl_website(
            "https://example.com/",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
            sleep_fn=cancelling_sleep,
        )
