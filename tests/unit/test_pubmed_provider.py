"""Offline unit tests for PubMedSearchProvider."""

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
    PubMedProviderError,
    PubMedSearchProvider,
)


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure PubMed provider unit tests never perform real DNS or TCP/HTTP calls."""

    def _fail_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected real DNS lookup attempted for {host}:{port}")

    async def _fail_tcp(*args: object, **kwargs: object) -> object:
        raise AssertionError("Unexpected real TCP connection attempted")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_dns)
    monkeypatch.setattr(anyio, "connect_tcp", _fail_tcp)


def _public_resolver(host: str, port: int) -> list[tuple[object, ...]]:
    """Deterministic offline DNS resolver returning a public IPv4 address."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("130.14.29.110", port))]


def _test_settings(tmp_path: Path) -> Settings:
    """Create isolated lightweight Settings without touching local .env."""
    return Settings(
        _env_file=None,
        environment="testing",
        request_timeout_seconds=5.0,
        data_dir=tmp_path / "data",
    )


def _esearch_payload(idlist: list[object]) -> bytes:
    """Serialize a synthetic NCBI ESearch JSON response."""
    return json.dumps(
        {
            "header": {"type": "esearch", "version": "0.3"},
            "esearchresult": {
                "count": str(len(idlist)),
                "retmax": str(len(idlist)),
                "idlist": idlist,
            },
        }
    ).encode("utf-8")


def _esummary_payload(uids: list[object], records: dict[str, object]) -> bytes:
    """Serialize a synthetic NCBI ESummary JSON response."""
    result: dict[str, object] = {"uids": uids}
    result.update(records)
    return json.dumps(
        {
            "header": {"type": "esummary", "version": "0.3"},
            "result": result,
        }
    ).encode("utf-8")


def _json_response(payload: bytes, status_code: int = 200) -> httpx.Response:
    """Construct an HTTPX JSON response."""
    return httpx.Response(
        status_code,
        headers={"Content-Type": "application/json; charset=utf-8"},
        content=payload,
    )


def test_pubmed_provider_implements_protocol_and_validates_config() -> None:
    """Verify PubMedSearchProvider satisfies SearchProvider and validates config."""
    provider = PubMedSearchProvider()
    assert isinstance(provider, SearchProvider)
    assert provider.name == "pubmed"
    assert provider.min_interval_seconds == 1.0

    with pytest.raises(ValueError):
        PubMedSearchProvider(min_interval_seconds=-0.5)

    for bad_email in ("", "   ", "bad\n@example.org", "not-an-email", "@example.org"):
        with pytest.raises(ValueError):
            PubMedSearchProvider(email=bad_email)


@pytest.mark.anyio
async def test_pubmed_esearch_esummary_endpoints_params_and_metadata(tmp_path: Path) -> None:
    """Verify ESearch + ESummary parameters, order preservation, and metadata mapping."""
    captured_requests: list[httpx.Request] = []
    resolver_hosts: list[str] = []

    def tracking_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        resolver_hosts.append(host)
        return _public_resolver(host, port)

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        path = urlsplit(str(request.url)).path
        if path.endswith("/esearch.fcgi"):
            return _json_response(_esearch_payload(["38000001", "38000002", "38000003"]))
        if path.endswith("/esummary.fcgi"):
            return _json_response(
                _esummary_payload(
                    # Deliberately reversed in uids to verify ESearch order preservation
                    ["38000003", "38000002", "38000001"],
                    {
                        "38000001": {
                            "uid": "38000001",
                            "title": "  CRISPR   Gene Editing Review. ",
                            "authors": [
                                {"name": "Smith J"},
                                {"name": "Doe A"},
                            ],
                            "source": "Nature",
                            "pubdate": "2024 May 15",
                            "articleids": [
                                {"idtype": "pubmed", "value": "38000001"},
                                {"idtype": "doi", "value": "10.1038/s41586-024-00001-1"},
                            ],
                        },
                        "38000002": {
                            "uid": "38000002",
                            "title": "Study Without DOI or Authors.",
                            "fulljournalname": "Journal of Clinical Research",
                            "epubdate": "2025 Jan 2",
                        },
                        "38000003": {
                            "uid": "38000003",
                            "title": "Elocation DOI Fallback Study.",
                            "authors": [{"name": f"Author {i}"} for i in range(1, 8)],
                            "elocationid": "doi: 10.1145/99999.11111",
                        },
                    },
                )
            )
        raise AssertionError(f"Unexpected request path: {path}")

    provider = PubMedSearchProvider(
        email="dev@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=tracking_resolver,
        transport=httpx.MockTransport(handler),
    )

    results = list(
        await provider.search(SearchQuery(query="crispr & gene editing", max_results=7))
    )

    assert resolver_hosts == ["eutils.ncbi.nlm.nih.gov"] * 4
    assert len(captured_requests) == 2

    esearch_req, esummary_req = captured_requests
    esearch_url = urlsplit(str(esearch_req.url))
    assert esearch_url.scheme == "https"
    assert esearch_url.netloc == "eutils.ncbi.nlm.nih.gov"
    assert esearch_url.path == "/entrez/eutils/esearch.fcgi"
    assert parse_qs(esearch_url.query) == {
        "db": ["pubmed"],
        "term": ["crispr & gene editing"],
        "retmax": ["7"],
        "retmode": ["json"],
        "tool": ["OMNIResearchEngine"],
        "email": ["dev@example.org"],
    }
    assert esearch_req.headers["user-agent"] == f"OMNIResearchEngine/{__version__}"

    esummary_url = urlsplit(str(esummary_req.url))
    assert esummary_url.scheme == "https"
    assert esummary_url.netloc == "eutils.ncbi.nlm.nih.gov"
    assert esummary_url.path == "/entrez/eutils/esummary.fcgi"
    assert parse_qs(esummary_url.query) == {
        "db": ["pubmed"],
        "id": ["38000001,38000002,38000003"],
        "retmode": ["json"],
        "tool": ["OMNIResearchEngine"],
        "email": ["dev@example.org"],
    }

    assert len(results) == 3
    r1, r2, r3 = results

    assert r1.title == "CRISPR Gene Editing Review."
    assert r1.url == "https://pubmed.ncbi.nlm.nih.gov/38000001/"
    assert r1.normalized_url == "https://pubmed.ncbi.nlm.nih.gov/38000001/"
    assert r1.snippet == (
        "Authors: Smith J, Doe A | Journal: Nature | "
        "Published: 2024 May 15 | DOI: 10.1038/s41586-024-00001-1"
    )
    assert r1.provider == "pubmed"
    assert r1.rank == 1
    assert r1.retrieved_at.tzinfo is not None

    assert r2.title == "Study Without DOI or Authors."
    assert r2.url == "https://pubmed.ncbi.nlm.nih.gov/38000002/"
    assert r2.snippet == "Journal: Journal of Clinical Research | Published: 2025 Jan 2"
    assert r2.rank == 2

    assert r3.title == "Elocation DOI Fallback Study."
    assert r3.url == "https://pubmed.ncbi.nlm.nih.gov/38000003/"
    assert r3.snippet == (
        "Authors: Author 1, Author 2, Author 3, Author 4, Author 5, et al. | "
        "DOI: 10.1145/99999.11111"
    )
    assert r3.rank == 3


@pytest.mark.anyio
async def test_pubmed_omits_email_by_default_and_skips_invalid_pmids_and_records(
    tmp_path: Path,
) -> None:
    """Verify email is omitted when unset and invalid PMIDs/records are skipped safely."""
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        path = urlsplit(str(request.url)).path
        if path.endswith("/esearch.fcgi"):
            return _json_response(
                _esearch_payload(
                    ["not-numeric", "12-3", "", "²", 12345, "1001", "1002", "1001", "1003"]
                )
            )
        return _json_response(
            _esummary_payload(
                ["1001", "1002", "1003"],
                {
                    "1001": {"uid": "1001", "title": "   "},
                    "1002": {"uid": "1002", "title": "Valid Record 1002"},
                    # 1003 intentionally omitted from result dict
                },
            )
        )

    provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    results = list(await provider.search(SearchQuery(query="valid", max_results=2)))
    assert all("email=" not in url for url in captured_urls)
    assert parse_qs(urlsplit(captured_urls[1]).query)["id"] == ["1001,1002"]
    assert [(r.title, r.url, r.rank) for r in results] == [
        ("Valid Record 1002", "https://pubmed.ncbi.nlm.nih.gov/1002/", 1)
    ]


@pytest.mark.anyio
async def test_pubmed_empty_esearch_does_not_call_esummary(tmp_path: Path) -> None:
    """Verify empty ESearch idlist returns [] without making an ESummary request."""
    paths_called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths_called.append(urlsplit(str(request.url)).path)
        return _json_response(_esearch_payload([]))

    provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    results = list(await provider.search(SearchQuery(query="nonexistent topic")))
    assert results == []
    assert paths_called == ["/entrez/eutils/esearch.fcgi"]


@pytest.mark.anyio
async def test_pubmed_empty_esummary_returns_empty_list(tmp_path: Path) -> None:
    """Verify an empty ESummary uids list returns [] cleanly."""

    def handler(request: httpx.Request) -> httpx.Response:
        if urlsplit(str(request.url)).path.endswith("/esearch.fcgi"):
            return _json_response(_esearch_payload(["99999"]))
        return _json_response(_esummary_payload([], {}))

    provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    results = list(await provider.search(SearchQuery(query="empty summary")))
    assert results == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad_esearch_body",
    [
        b"{invalid-json",
        b"[]",
        b'{"header": {}}',
        b'{"esearchresult": "not-a-dict"}',
        b'{"esearchresult": {}}',
        b'{"esearchresult": {"idlist": "not-a-list"}}',
    ],
)
async def test_pubmed_rejects_malformed_esearch_payloads(
    tmp_path: Path,
    bad_esearch_body: bytes,
) -> None:
    """Verify malformed ESearch JSON or missing fields raise PubMedProviderError."""
    provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(lambda req: _json_response(bad_esearch_body)),
    )

    with pytest.raises(PubMedProviderError):
        await provider.search(SearchQuery(query="bad esearch"))


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad_esummary_body",
    [
        b"{invalid-json",
        b"[]",
        b'{"header": {}}',
        b'{"result": "not-a-dict"}',
        b'{"result": {}}',
        b'{"result": {"uids": "not-a-list"}}',
    ],
)
async def test_pubmed_rejects_malformed_esummary_payloads(
    tmp_path: Path,
    bad_esummary_body: bytes,
) -> None:
    """Verify malformed ESummary JSON or missing result/uids raise PubMedProviderError."""

    def handler(request: httpx.Request) -> httpx.Response:
        if urlsplit(str(request.url)).path.endswith("/esearch.fcgi"):
            return _json_response(_esearch_payload(["12345"]))
        return _json_response(bad_esummary_body)

    provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PubMedProviderError):
        await provider.search(SearchQuery(query="bad esummary"))


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [400, 401, 403, 429, 500])
async def test_pubmed_http_errors_fail_without_retries(
    tmp_path: Path,
    status_code: int,
) -> None:
    """Verify HTTP 400/401/403/429/500 fail immediately without retry loops."""
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            status_code,
            headers={"Content-Type": "application/json"},
            content=b'{"error": "failed"}',
        )

    provider = PubMedSearchProvider(
        email="secret-dev@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PubMedProviderError) as exc_info:
        await provider.search(SearchQuery(query="status check"))

    assert request_count == 1
    assert exc_info.value.status_code == status_code
    assert "secret-dev@example.org" not in str(exc_info.value)


@pytest.mark.anyio
async def test_pubmed_timeout_connection_and_redirect_errors_do_not_leak_email(
    tmp_path: Path,
) -> None:
    """Verify timeouts, connection failures, and cross-origin redirects raise safely."""

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_provider = PubMedSearchProvider(
        email="private@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(PubMedProviderError, match="timed out") as timeout_exc:
        await timeout_provider.search(SearchQuery(query="timeout"))
    assert "private@example.org" not in str(timeout_exc.value)

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    connect_provider = PubMedSearchProvider(
        email="private@example.org",
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(connect_handler),
    )
    with pytest.raises(PubMedProviderError, match="network request failed") as conn_exc:
        await connect_provider.search(SearchQuery(query="connect"))
    assert "private@example.org" not in str(conn_exc.value)

    redirect_provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(302, headers={"Location": "https://evil.example/esearch"})
        ),
    )
    with pytest.raises(PubMedProviderError, match="URL safety policy"):
        await redirect_provider.search(SearchQuery(query="redirect"))


@pytest.mark.anyio
async def test_pubmed_rate_limiting_between_esearch_esummary_and_repeated_searches(
    tmp_path: Path,
) -> None:
    """Verify 1s rate limiting applies between ESearch/ESummary and across searches."""
    sleep_calls: list[float] = []
    now = 50.0

    def fake_time() -> float:
        return now

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleep_calls.append(seconds)
        now += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        if urlsplit(str(request.url)).path.endswith("/esearch.fcgi"):
            return _json_response(_esearch_payload(["12345"]))
        return _json_response(
            _esummary_payload(["12345"], {"12345": {"uid": "12345", "title": "Paper"}})
        )

    provider = PubMedSearchProvider(
        min_interval_seconds=1.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
        time_fn=fake_time,
    )

    # First search: ESearch does not sleep; ESummary sleeps 1.0s
    await provider.search(SearchQuery(query="first"))
    assert sleep_calls == [pytest.approx(1.0)]

    # Second search after 0.3s: ESearch sleeps 0.7s, then ESummary sleeps 1.0s
    now += 0.3
    await provider.search(SearchQuery(query="second"))
    assert sleep_calls == [
        pytest.approx(1.0),
        pytest.approx(0.7),
        pytest.approx(1.0),
    ]


@pytest.mark.anyio
async def test_pubmed_serializes_concurrent_searches_and_propagates_cancellation(
    tmp_path: Path,
) -> None:
    """Verify concurrent searches on one instance serialize and CancelledError propagates."""
    in_flight = 0
    max_in_flight = 0

    class _SlowTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.01)
                if urlsplit(str(request.url)).path.endswith("/esearch.fcgi"):
                    return _json_response(_esearch_payload(["111"]))
                return _json_response(
                    _esummary_payload(["111"], {"111": {"uid": "111", "title": "Seq"}})
                )
            finally:
                in_flight -= 1

    provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=_SlowTransport(),
    )

    r1, r2 = await asyncio.gather(
        provider.search(SearchQuery(query="a")),
        provider.search(SearchQuery(query="b")),
    )
    assert max_in_flight == 1
    assert len(r1) == 1
    assert len(r2) == 1

    class _CancelTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise asyncio.CancelledError()

    cancel_provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=_CancelTransport(),
    )
    with pytest.raises(asyncio.CancelledError):
        await cancel_provider.search(SearchQuery(query="cancel"))


@pytest.mark.anyio
async def test_pubmed_uses_pinned_transport_by_default(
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
        if urlsplit(str(request.url)).path.endswith("/esearch.fcgi"):
            return _json_response(_esearch_payload(["222"]))
        return _json_response(
            _esummary_payload(["222"], {"222": {"uid": "222", "title": "Pinned PubMed"}})
        )

    monkeypatch.setattr(PinnedAsyncHTTPTransport, "__init__", spy_init)
    monkeypatch.setattr(
        PinnedAsyncHTTPTransport,
        "handle_async_request",
        fake_handle_async_request,
    )

    provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
    )
    results = list(await provider.search(SearchQuery(query="pinned")))

    assert len(created_transports) == 2
    assert len(results) == 1
    assert results[0].title == "Pinned PubMed"


@pytest.mark.anyio
async def test_pubmed_and_crossref_work_together_in_search_aggregator(tmp_path: Path) -> None:
    """Verify PubMedSearchProvider and CrossrefSearchProvider integrate in SearchAggregator."""

    def pubmed_handler(request: httpx.Request) -> httpx.Response:
        if urlsplit(str(request.url)).path.endswith("/esearch.fcgi"):
            return _json_response(_esearch_payload(["777"]))
        return _json_response(
            _esummary_payload(["777"], {"777": {"uid": "777", "title": "PubMed Result"}})
        )

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        return _json_response(
            json.dumps(
                {
                    "status": "ok",
                    "message": {
                        "items": [
                            {"DOI": "10.1000/cr-1", "title": ["Crossref Result"]},
                        ]
                    },
                }
            ).encode("utf-8")
        )

    crossref_provider = CrossrefSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(crossref_handler),
    )
    pubmed_provider = PubMedSearchProvider(
        min_interval_seconds=0.0,
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(pubmed_handler),
    )

    aggregator = SearchAggregator([crossref_provider, pubmed_provider])
    response = await aggregator.search(SearchQuery(query="biomedical research"))

    assert response.total_results == 2
    assert [(r.provider, r.normalized_url) for r in response.results] == [
        ("crossref", "https://doi.org/10.1000/cr-1"),
        ("pubmed", "https://pubmed.ncbi.nlm.nih.gov/777/"),
    ]
    assert [(s.provider, s.status) for s in response.provider_statuses] == [
        ("crossref", "success"),
        ("pubmed", "success"),
    ]
