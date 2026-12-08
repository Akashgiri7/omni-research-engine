"""Offline unit tests for SearXNGSearchProvider."""

import asyncio
import json
import socket
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import anyio
import httpx
import pytest

from omni_research import __version__
from omni_research.core.config import Settings
from omni_research.crawling.pinned_transport import PinnedAsyncHTTPTransport
from omni_research.search import SearchAggregator, SearchProvider, SearchQuery
from omni_research.search.providers import (
    CrossrefSearchProvider,
    PubMedSearchProvider,
    SearXNGProviderError,
    SearXNGSearchProvider,
)
from omni_research.search.providers.searxng import SEARXNG_HTTP_403_GUIDANCE


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure SearXNG provider unit tests never perform real DNS or TCP/HTTP calls."""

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


def _searxng_payload(results: list[object], *, query: str = "test") -> bytes:
    """Serialize a synthetic SearXNG JSON response."""
    return json.dumps(
        {
            "query": query,
            "number_of_results": len(results),
            "results": results,
        }
    ).encode("utf-8")


def _json_response(payload: bytes, status_code: int = 200) -> httpx.Response:
    """Construct an HTTPX JSON response."""
    return httpx.Response(
        status_code,
        headers={"Content-Type": "application/json; charset=utf-8"},
        content=payload,
    )


def test_searxng_provider_protocol_and_base_url_validation() -> None:
    """Verify SearchProvider protocol, zero-network init, and strict base_url validation."""
    provider = SearXNGSearchProvider("https://search.example.org")
    assert isinstance(provider, SearchProvider)
    assert provider.name == "searxng"
    assert provider.base_url == "https://search.example.org"
    assert provider.origin == "https://search.example.org"
    assert provider.min_interval_seconds == 1.0

    prefixed = SearXNGSearchProvider("https://example.org/searxng/")
    assert prefixed.base_url == "https://example.org/searxng"
    assert prefixed.origin == "https://example.org"

    with pytest.raises(ValueError):
        SearXNGSearchProvider("https://search.example.org", min_interval_seconds=-0.1)

    with pytest.raises(ValueError):
        SearXNGSearchProvider("https://search.example.org", user_agent="   ")

    for bad_base_url in (
        "",
        "   ",
        "http://search.example.org",
        "ftp://search.example.org",
        "https://user:secret@search.example.org",
        "https://admin@search.example.org",
        "https://search.example.org?q=1",
        "https://search.example.org#fragment",
        "https://search.example.org:8443",
        "https://localhost",
        "https://searx.internal",
        "https://127.0.0.1",
        "https://192.168.1.50",
        "https://169.254.169.254",
        "https://search.example.org/../admin",
        "not-a-url",
    ):
        with pytest.raises(SearXNGProviderError):
            SearXNGSearchProvider(bad_base_url)


@pytest.mark.anyio
async def test_searxng_endpoint_params_language_and_metadata_parsing(tmp_path: Path) -> None:
    """Verify /search endpoint, path-prefix, params, URL normalization, and ordering."""
    captured_requests: list[httpx.Request] = []
    resolver_hosts: list[str] = []

    def tracking_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        resolver_hosts.append(host)
        return _public_resolver(host, port)

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return _json_response(
            _searxng_payload(
                [
                    {
                        "title": "  OMNI   Docs  ",
                        "url": "https://Docs.Example.ORG:443/guide?page=2&lang=en#section-1",
                        "content": "  Clean   snippet text.  ",
                        "engine": "duckduckgo",
                        "category": "general",
                    },
                    {
                        "title": "Minimal Result",
                        "url": "http://example.net:80",
                    },
                ]
            )
        )

    provider = SearXNGSearchProvider(
        "https://example.org/searxng",
        settings=_test_settings(tmp_path),
        resolver=tracking_resolver,
        transport=httpx.MockTransport(handler),
        min_interval_seconds=0.0,
        user_agent=f"OMNIResearchEngine/{__version__}",
    )

    results = list(
        await provider.search(
            SearchQuery(query="omni & search", max_results=10, language="en-US")
        )
    )

    assert resolver_hosts == ["example.org", "example.org"]
    assert len(captured_requests) == 1
    req = captured_requests[0]
    parsed = urlsplit(str(req.url))
    assert parsed.scheme == "https"
    assert parsed.netloc == "example.org"
    assert parsed.path == "/searxng/search"
    assert parse_qs(parsed.query) == {
        "q": ["omni & search"],
        "format": ["json"],
        "language": ["en-US"],
    }
    assert req.headers["user-agent"] == f"OMNIResearchEngine/{__version__}"

    assert len(results) == 2
    first, second = results
    assert first.title == "OMNI Docs"
    assert first.url == "https://Docs.Example.ORG:443/guide?page=2&lang=en#section-1"
    assert first.normalized_url == "https://docs.example.org/guide?page=2&lang=en"
    assert first.snippet == "Clean snippet text."
    assert first.provider == "searxng"
    assert first.rank == 1
    assert first.retrieved_at.tzinfo is not None

    assert second.title == "Minimal Result"
    assert second.normalized_url == "http://example.net/"
    assert second.snippet == ""
    assert second.rank == 2


@pytest.mark.anyio
async def test_searxng_omits_language_when_none_and_caps_max_results(tmp_path: Path) -> None:
    """Verify language param is omitted when None and invalid/excess items are handled."""
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return _json_response(
            _searxng_payload(
                [
                    "not-a-dict",
                    {"url": "https://example.com/no-title"},
                    {"title": "   ", "url": "https://example.com/blank-title"},
                    {"title": "Missing URL"},
                    {"title": "FTP URL", "url": "ftp://example.com/file.zip"},
                    {"title": "JS URL", "url": "javascript:alert(1)"},
                    {"title": "Cred URL", "url": "https://user:pass@example.com/secret"},
                    {"title": "Valid One", "url": "https://example.com/1", "content": "One"},
                    {"title": "Valid Two", "url": "https://example.com/2", "content": "Two"},
                    {"title": "Valid Three", "url": "https://example.com/3", "content": "Three"},
                ]
            )
        )

    provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        min_interval_seconds=0.0,
    )

    results = list(await provider.search(SearchQuery(query="no lang", max_results=2)))
    assert "language=" not in captured_urls[0]
    assert urlsplit(captured_urls[0]).path == "/search"
    assert [(r.title, r.normalized_url, r.rank) for r in results] == [
        ("Valid One", "https://example.com/1", 1),
        ("Valid Two", "https://example.com/2", 2),
    ]


@pytest.mark.anyio
async def test_searxng_empty_results_and_malformed_json_handling(tmp_path: Path) -> None:
    """Verify empty results return [] and invalid JSON / missing results raise."""
    empty_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(_searxng_payload([]))),
        min_interval_seconds=0.0,
    )
    assert list(await empty_provider.search(SearchQuery(query="empty"))) == []

    for bad_body in (
        b"{bad-json",
        b"[]",
        b'{"query": "missing results"}',
        b'{"results": "not-a-list"}',
    ):
        bad_provider = SearXNGSearchProvider(
            "https://search.example.org",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(lambda req, body=bad_body: _json_response(body)),
            min_interval_seconds=0.0,
        )
        with pytest.raises(SearXNGProviderError):
            await bad_provider.search(SearchQuery(query="malformed"))


@pytest.mark.anyio
async def test_searxng_http_403_returns_json_format_guidance_without_html_fallback(
    tmp_path: Path,
) -> None:
    """Verify HTTP 403 returns actionable settings.yml JSON guidance with single request."""
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(403, headers={"Content-Type": "text/html"}, content=b"Forbidden")

    provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        min_interval_seconds=0.0,
    )

    with pytest.raises(SearXNGProviderError) as exc_info:
        await provider.search(SearchQuery(query="blocked json"))

    assert request_count == 1
    assert exc_info.value.status_code == 403
    assert str(exc_info.value) == SEARXNG_HTTP_403_GUIDANCE
    assert "search.formats" in str(exc_info.value)
    assert "settings.yml" in str(exc_info.value)


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [400, 401, 429, 500])
async def test_searxng_http_errors_fail_without_retries(
    tmp_path: Path,
    status_code: int,
) -> None:
    """Verify HTTP 400/401/429/500 fail cleanly with a single request attempt."""
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(status_code, headers={"Content-Type": "application/json"})

    provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        min_interval_seconds=0.0,
    )

    with pytest.raises(SearXNGProviderError) as exc_info:
        await provider.search(SearchQuery(query="secret-query-token"))

    assert request_count == 1
    assert exc_info.value.status_code == status_code
    assert "secret-query-token" not in str(exc_info.value)


@pytest.mark.anyio
async def test_searxng_unsupported_content_type_timeout_connection_and_security_blocks(
    tmp_path: Path,
) -> None:
    """Verify unsupported content type, timeout, connection failure, redirect, and private DNS."""
    html_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<html><body>Not JSON</body></html>",
            )
        ),
        min_interval_seconds=0.0,
    )
    with pytest.raises(SearXNGProviderError, match="unexpected content type"):
        await html_provider.search(SearchQuery(query="html"))

    pdf_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"Content-Type": "application/pdf"},
                content=b"%",
            )
        ),
        min_interval_seconds=0.0,
    )
    with pytest.raises(SearXNGProviderError, match="unsupported content type"):
        await pdf_provider.search(SearchQuery(query="pdf"))

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(timeout_handler),
        min_interval_seconds=0.0,
    )
    with pytest.raises(SearXNGProviderError, match="timed out") as timeout_exc:
        await timeout_provider.search(SearchQuery(query="private-query"))
    assert "private-query" not in str(timeout_exc.value)

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    connect_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(connect_handler),
        min_interval_seconds=0.0,
    )
    with pytest.raises(SearXNGProviderError, match="network request failed") as conn_exc:
        await connect_provider.search(SearchQuery(query="private-query"))
    assert "private-query" not in str(conn_exc.value)

    redirect_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(302, headers={"Location": "https://evil.example/search"})
        ),
        min_interval_seconds=0.0,
    )
    with pytest.raises(SearXNGProviderError, match="URL safety policy"):
        await redirect_provider.search(SearchQuery(query="redirect"))

    def private_dns_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    private_dns_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=private_dns_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(_searxng_payload([]))),
        min_interval_seconds=0.0,
    )
    with pytest.raises(SearXNGProviderError, match="URL safety policy"):
        await private_dns_provider.search(SearchQuery(query="rebinding"))


@pytest.mark.anyio
async def test_searxng_rate_limiting_serialization_and_cancellation(tmp_path: Path) -> None:
    """Verify rate limiting with fake clock/sleep, concurrency lock, and cancellation."""
    sleep_calls: list[float] = []
    now = 10.0

    def fake_time() -> float:
        return now

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleep_calls.append(seconds)
        now += seconds

    limited_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(_searxng_payload([]))),
        sleep_fn=fake_sleep,
        time_fn=fake_time,
        min_interval_seconds=1.0,
    )

    await limited_provider.search(SearchQuery(query="first"))
    assert sleep_calls == []

    now += 0.4
    await limited_provider.search(SearchQuery(query="second"))
    assert sleep_calls == [pytest.approx(0.6)]

    in_flight = 0
    max_in_flight = 0

    class _SlowTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.01)
                return _json_response(
                    _searxng_payload([{"title": "Seq", "url": "https://example.com/seq"}])
                )
            finally:
                in_flight -= 1

    seq_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=_SlowTransport(),
        min_interval_seconds=0.0,
    )
    r1, r2 = await asyncio.gather(
        seq_provider.search(SearchQuery(query="a")),
        seq_provider.search(SearchQuery(query="b")),
    )
    assert max_in_flight == 1
    assert len(r1) == 1
    assert len(r2) == 1

    class _CancelTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise asyncio.CancelledError()

    cancel_provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=_CancelTransport(),
        min_interval_seconds=0.0,
    )
    with pytest.raises(asyncio.CancelledError):
        await cancel_provider.search(SearchQuery(query="cancel"))


@pytest.mark.anyio
async def test_searxng_uses_pinned_transport_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify PinnedAsyncHTTPTransport is used by default when transport is None."""
    created_transports: list[PinnedAsyncHTTPTransport] = []
    original_init = PinnedAsyncHTTPTransport.__init__

    def spy_init(self: PinnedAsyncHTTPTransport, **kwargs: object) -> None:
        original_init(self, **kwargs)
        created_transports.append(self)

    async def fake_handle_async_request(
        self: PinnedAsyncHTTPTransport,
        request: httpx.Request,
    ) -> httpx.Response:
        return _json_response(
            _searxng_payload([{"title": "Pinned SearXNG", "url": "https://example.com/pinned"}])
        )

    monkeypatch.setattr(PinnedAsyncHTTPTransport, "__init__", spy_init)
    monkeypatch.setattr(
        PinnedAsyncHTTPTransport,
        "handle_async_request",
        fake_handle_async_request,
    )

    provider = SearXNGSearchProvider(
        "https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        min_interval_seconds=0.0,
    )
    results = list(await provider.search(SearchQuery(query="pinned")))

    assert len(created_transports) == 1
    assert len(results) == 1
    assert results[0].title == "Pinned SearXNG"


@pytest.mark.anyio
async def test_searxng_crossref_and_pubmed_integrate_in_search_aggregator(
    tmp_path: Path,
) -> None:
    """Verify SearXNG works alongside Crossref and PubMed in SearchAggregator."""

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        return _json_response(
            json.dumps(
                {
                    "status": "ok",
                    "message": {
                        "items": [{"DOI": "10.1000/cr-1", "title": ["Crossref Paper"]}]
                    },
                }
            ).encode("utf-8")
        )

    def pubmed_handler(request: httpx.Request) -> httpx.Response:
        if urlsplit(str(request.url)).path.endswith("/esearch.fcgi"):
            return _json_response(
                json.dumps({"esearchresult": {"idlist": ["555"]}}).encode("utf-8")
            )
        return _json_response(
            json.dumps(
                {"result": {"uids": ["555"], "555": {"uid": "555", "title": "PubMed Paper"}}}
            ).encode("utf-8")
        )

    def searxng_handler(request: httpx.Request) -> httpx.Response:
        return _json_response(
            _searxng_payload([{"title": "Web Result", "url": "https://example.org/web"}])
        )

    aggregator = SearchAggregator(
        [
            CrossrefSearchProvider(
                min_interval_seconds=0.0,
                settings=_test_settings(tmp_path),
                resolver=_public_resolver,
                transport=httpx.MockTransport(crossref_handler),
            ),
            PubMedSearchProvider(
                min_interval_seconds=0.0,
                settings=_test_settings(tmp_path),
                resolver=_public_resolver,
                transport=httpx.MockTransport(pubmed_handler),
            ),
            SearXNGSearchProvider(
                "https://search.example.org",
                min_interval_seconds=0.0,
                settings=_test_settings(tmp_path),
                resolver=_public_resolver,
                transport=httpx.MockTransport(searxng_handler),
            ),
        ]
    )

    response = await aggregator.search(SearchQuery(query="omni multi provider"))
    assert response.total_results == 3
    assert [(r.provider, r.normalized_url) for r in response.results] == [
        ("crossref", "https://doi.org/10.1000/cr-1"),
        ("pubmed", "https://pubmed.ncbi.nlm.nih.gov/555/"),
        ("searxng", "https://example.org/web"),
    ]
    assert [(s.provider, s.status) for s in response.provider_statuses] == [
        ("crossref", "success"),
        ("pubmed", "success"),
        ("searxng", "success"),
    ]
