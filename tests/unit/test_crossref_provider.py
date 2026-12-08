"""Offline unit tests for CrossrefSearchProvider."""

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
from omni_research.search.providers import CrossrefProviderError, CrossrefSearchProvider


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure Crossref provider unit tests never perform real DNS or TCP/HTTP calls."""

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


def _crossref_payload(items: list[object]) -> bytes:
    """Serialize a synthetic Crossref /works JSON response."""
    return json.dumps(
        {
            "status": "ok",
            "message-type": "work-list",
            "message-version": "1.0.0",
            "message": {
                "items": items,
            },
        }
    ).encode("utf-8")


def _json_response(payload: bytes, status_code: int = 200) -> httpx.Response:
    """Construct an HTTPX JSON response."""
    return httpx.Response(
        status_code,
        headers={"Content-Type": "application/json; charset=utf-8"},
        content=payload,
    )


def test_crossref_provider_implements_protocol_and_validates_config() -> None:
    """Verify CrossrefSearchProvider satisfies SearchProvider and validates config."""
    provider = CrossrefSearchProvider()
    assert isinstance(provider, SearchProvider)
    assert provider.name == "crossref"
    assert provider.min_interval_seconds == 1.0

    with pytest.raises(ValueError):
        CrossrefSearchProvider(min_interval_seconds=-0.1)

    for bad_email in ("", "   ", "user\n@example.org", "not-an-email", "@example.org"):
        with pytest.raises(ValueError):
            CrossrefSearchProvider(contact_email=bad_email)


@pytest.mark.anyio
async def test_crossref_endpoint_encoding_headers_and_metadata_extraction(tmp_path: Path) -> None:
    """Verify endpoint URL, query encoding, headers, DOI URL, and metadata fields."""
    captured_requests: list[httpx.Request] = []
    resolver_hosts: list[str] = []

    def tracking_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        resolver_hosts.append(host)
        return _public_resolver(host, port)

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return _json_response(
            _crossref_payload(
                [
                    {
                        "DOI": "10.1038/s41586-020-2649-2",
                        "title": ["", "  Quantum   Error Mitigation  "],
                        "publisher": "Springer Nature",
                        "container-title": ["Nature"],
                        "published-print": {"date-parts": [[2024, 5, 1]]},
                        "published-online": {"date-parts": [[2023, 12, 10]]},
                    },
                    {
                        "DOI": "10.1145/12345.67890",
                        "title": ["Online First Paper"],
                        "published-online": {"date-parts": [[2025, 2]]},
                    },
                    {
                        "DOI": "10.5555/fallback-year",
                        "title": ["Fallback Year Paper"],
                        "issued": {"date-parts": [[2021]]},
                    },
                ]
            )
        )

    provider = CrossrefSearchProvider(
        contact_email="research@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=tracking_resolver,
        transport=httpx.MockTransport(handler),
    )

    results = list(
        await provider.search(
            SearchQuery(query="quantum error & mitigation", max_results=5)
        )
    )

    assert resolver_hosts == ["api.crossref.org", "api.crossref.org"]
    assert len(captured_requests) == 1
    req = captured_requests[0]
    parsed_url = urlsplit(str(req.url))
    assert parsed_url.scheme == "https"
    assert parsed_url.netloc == "api.crossref.org"
    assert parsed_url.path == "/works"
    query_params = parse_qs(parsed_url.query)
    assert query_params == {
        "query.bibliographic": ["quantum error & mitigation"],
        "rows": ["5"],
        "mailto": ["research@example.org"],
    }
    assert req.headers["user-agent"] == f"OMNIResearchEngine/{__version__}"

    assert len(results) == 3
    first, second, third = results

    assert first.title == "Quantum Error Mitigation"
    assert first.url == "https://doi.org/10.1038/s41586-020-2649-2"
    assert first.normalized_url == "https://doi.org/10.1038/s41586-020-2649-2"
    assert first.snippet == "Journal: Nature | Publisher: Springer Nature | Year: 2024"
    assert first.provider == "crossref"
    assert first.rank == 1
    assert first.retrieved_at.tzinfo is not None

    assert second.title == "Online First Paper"
    assert second.snippet == "Year: 2025"
    assert second.rank == 2

    assert third.title == "Fallback Year Paper"
    assert third.snippet == "Year: 2021"
    assert third.rank == 3


@pytest.mark.anyio
async def test_crossref_omits_mailto_by_default_and_handles_missing_optional_metadata(
    tmp_path: Path,
) -> None:
    """Verify mailto is omitted when not set and minimal records stay valid."""
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return _json_response(
            _crossref_payload(
                [
                    {
                        "DOI": "10.1000/minimal#part?v=1",
                        "title": ["Minimal Metadata Record"],
                    }
                ]
            )
        )

    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    results = list(await provider.search(SearchQuery(query="minimal", max_results=10)))
    assert "mailto=" not in captured_urls[0]
    assert len(results) == 1
    assert results[0].url == "https://doi.org/10.1000/minimal%23part%3Fv%3D1"
    assert results[0].normalized_url == "https://doi.org/10.1000/minimal%23part%3Fv%3D1"
    assert results[0].snippet == ""


@pytest.mark.anyio
async def test_crossref_respects_max_results_and_skips_invalid_records(tmp_path: Path) -> None:
    """Verify invalid items are skipped safely and max_results bounds output."""
    items: list[object] = [
        "not-a-dict",
        {"DOI": "10.1000/no-title"},
        {"DOI": "10.1000/empty-title", "title": ["   "]},
        {"title": ["Missing DOI"]},
        {"DOI": "not-a-doi", "title": ["Bad DOI Format"]},
        {"DOI": "10.1000/../../escape", "title": ["Traversal DOI"]},
        {"DOI": "10.1000/valid-1", "title": ["Valid Paper One"]},
        {"DOI": "10.1000/valid-2", "title": ["Valid Paper Two"]},
        {"DOI": "10.1000/valid-3", "title": ["Valid Paper Three"]},
    ]
    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(_crossref_payload(items))),
    )

    results = list(await provider.search(SearchQuery(query="filtering", max_results=2)))
    assert [(r.title, r.rank, r.normalized_url) for r in results] == [
        ("Valid Paper One", 1, "https://doi.org/10.1000/valid-1"),
        ("Valid Paper Two", 2, "https://doi.org/10.1000/valid-2"),
    ]


@pytest.mark.anyio
async def test_crossref_handles_empty_items_list(tmp_path: Path) -> None:
    """Verify an empty items list returns an empty sequence cleanly."""
    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(_crossref_payload([]))),
    )

    results = list(await provider.search(SearchQuery(query="no matches")))
    assert results == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad_body",
    [
        b"{not valid json",
        b"[]",
        b'{"status": "ok"}',
        b'{"message": "not-an-object"}',
        b'{"message": {}}',
        b'{"message": {"items": "not-a-list"}}',
    ],
)
async def test_crossref_rejects_malformed_json_structures(
    tmp_path: Path,
    bad_body: bytes,
) -> None:
    """Verify malformed JSON or unexpected message/items structures raise CrossrefProviderError."""
    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(bad_body)),
    )

    with pytest.raises(CrossrefProviderError):
        await provider.search(SearchQuery(query="bad payload"))


@pytest.mark.anyio
async def test_crossref_rejects_non_json_content_type(tmp_path: Path) -> None:
    """Verify unexpected text/html 200 responses raise CrossrefProviderError."""
    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<html><body>Maintenance</body></html>",
            )
        ),
    )

    with pytest.raises(CrossrefProviderError, match="unexpected content type"):
        await provider.search(SearchQuery(query="html error"))


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [400, 401, 403, 429, 500])
async def test_crossref_http_error_statuses_fail_without_retries(
    tmp_path: Path,
    status_code: int,
) -> None:
    """Verify HTTP 400/401/403/429/500 fail immediately with single request attempt."""
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            status_code,
            headers={"Content-Type": "application/json"},
            content=b'{"status":"error"}',
        )

    provider = CrossrefSearchProvider(
        contact_email="secret-contact@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(CrossrefProviderError) as exc_info:
        await provider.search(SearchQuery(query="errors"))

    assert request_count == 1
    assert exc_info.value.status_code == status_code
    assert "secret-contact@example.org" not in str(exc_info.value)


@pytest.mark.anyio
async def test_crossref_timeout_and_connection_errors_do_not_leak_email(tmp_path: Path) -> None:
    """Verify timeouts and connection failures raise CrossrefProviderError safely."""

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_provider = CrossrefSearchProvider(
        contact_email="private@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(CrossrefProviderError, match="timed out") as timeout_exc:
        await timeout_provider.search(SearchQuery(query="timeout"))
    assert "private@example.org" not in str(timeout_exc.value)

    def connect_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    connect_provider = CrossrefSearchProvider(
        contact_email="private@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(connect_error_handler),
    )
    with pytest.raises(CrossrefProviderError, match="network request failed") as conn_exc:
        await connect_provider.search(SearchQuery(query="connect"))
    assert "private@example.org" not in str(conn_exc.value)


@pytest.mark.anyio
async def test_crossref_blocks_cross_origin_redirects(tmp_path: Path) -> None:
    """Verify same_origin_as prevents Crossref redirects to other domains."""

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "https://evil.example/works"},
        )

    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(redirect_handler),
    )

    with pytest.raises(CrossrefProviderError, match="URL safety policy"):
        await provider.search(SearchQuery(query="redirect"))


@pytest.mark.anyio
async def test_crossref_rate_limiting_with_injected_sleep_and_clock(tmp_path: Path) -> None:
    """Verify first call does not sleep and subsequent rapid calls sleep the remaining interval."""
    sleep_calls: list[float] = []
    now = 100.0

    def fake_time() -> float:
        return now

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleep_calls.append(seconds)
        now += seconds

    provider = CrossrefSearchProvider(
        min_interval_seconds=1.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(_crossref_payload([]))),
        sleep_fn=fake_sleep,
        time_fn=fake_time,
    )

    await provider.search(SearchQuery(query="first"))
    assert sleep_calls == []

    now += 0.25
    await provider.search(SearchQuery(query="second"))
    assert sleep_calls == [pytest.approx(0.75)]


@pytest.mark.anyio
async def test_crossref_serializes_concurrent_calls_on_single_instance(tmp_path: Path) -> None:
    """Verify concurrent search calls on one provider instance execute sequentially."""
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
                    _crossref_payload(
                        [{"DOI": "10.1000/seq", "title": ["Sequential Result"]}]
                    )
                )
            finally:
                in_flight -= 1

    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=_SlowTransport(),
    )

    res1, res2 = await asyncio.gather(
        provider.search(SearchQuery(query="one")),
        provider.search(SearchQuery(query="two")),
    )
    assert max_in_flight == 1
    assert len(res1) == 1
    assert len(res2) == 1


@pytest.mark.anyio
async def test_crossref_propagates_cancellation(tmp_path: Path) -> None:
    """Verify asyncio.CancelledError propagates directly without being swallowed."""

    class _CancelTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise asyncio.CancelledError()

    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=_CancelTransport(),
    )

    with pytest.raises(asyncio.CancelledError):
        await provider.search(SearchQuery(query="cancel"))


@pytest.mark.anyio
async def test_crossref_uses_pinned_transport_by_default(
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
            _crossref_payload([{"DOI": "10.1000/pinned", "title": ["Pinned Default"]}])
        )

    monkeypatch.setattr(PinnedAsyncHTTPTransport, "__init__", spy_init)
    monkeypatch.setattr(
        PinnedAsyncHTTPTransport,
        "handle_async_request",
        fake_handle_async_request,
    )

    provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
    )
    results = list(await provider.search(SearchQuery(query="pinned")))

    assert len(created_transports) == 1
    assert len(results) == 1
    assert results[0].title == "Pinned Default"


@pytest.mark.anyio
async def test_crossref_integrates_with_search_aggregator_and_failure_isolation(
    tmp_path: Path,
) -> None:
    """Verify CrossrefSearchProvider works inside SearchAggregator for success and failure."""
    ok_provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(
            lambda req: _json_response(
                _crossref_payload(
                    [
                        {
                            "DOI": "10.1000/agg-1",
                            "title": ["Aggregator Integration"],
                            "publisher": "OMNI Press",
                            "published-print": {"date-parts": [[2026]]},
                        }
                    ]
                )
            )
        ),
    )

    aggregator = SearchAggregator([ok_provider])
    response = await aggregator.search(SearchQuery(query="aggregator"))
    assert response.total_results == 1
    assert response.results[0].provider == "crossref"
    assert response.results[0].normalized_url == "https://doi.org/10.1000/agg-1"
    assert response.provider_statuses[0].status == "success"

    failing_provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: httpx.Response(503)),
    )
    failed_response = await SearchAggregator([failing_provider]).search(SearchQuery(query="fail"))
    assert failed_response.total_results == 0
    assert failed_response.provider_statuses[0].status == "failed"
    assert failed_response.provider_statuses[0].error_type == "CrossrefProviderError"
