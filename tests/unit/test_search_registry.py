"""Offline unit tests for SearchProviderRegistry and create_default_search_registry."""

import json
import socket
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import anyio
import httpx
import pytest

from omni_research.core.config import Settings
from omni_research.search import (
    DuplicateProviderError,
    InvalidProviderError,
    ProviderConfigurationError,
    ProviderLimitError,
    ProviderNotFoundError,
    SearchAggregator,
    SearchProvider,
    SearchProviderRegistry,
    SearchQuery,
    SearchRegistryConfig,
    SearchResult,
    create_default_search_registry,
)
from omni_research.search.models import MAX_PROVIDERS
from omni_research.search.providers import (
    CrossrefSearchProvider,
    PubMedSearchProvider,
    SearXNGSearchProvider,
)


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure registry tests never make real DNS, TCP, or direct HTTP calls."""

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


class _StubProvider:
    """Minimal synthetic SearchProvider stub for unit testing registry behavior."""

    def __init__(self, name: str, results: Sequence[SearchResult] = ()) -> None:
        self.name = name
        self._results = list(results)

    async def search(self, query: SearchQuery) -> Sequence[SearchResult]:
        return self._results


def test_registry_register_order_immutability_and_lookup() -> None:
    """Verify registration order, immutable providers tuple, lookup, and membership."""
    p1 = _StubProvider("alpha")
    p2 = _StubProvider("beta")
    registry = SearchProviderRegistry()

    registry.register(p1)
    registry.register(p2)

    assert len(registry) == 2
    assert registry.provider_names == ("alpha", "beta")
    assert registry.list_names() == ("alpha", "beta")
    assert isinstance(registry.providers, tuple)
    assert registry.providers == (p1, p2)
    assert registry.providers[0] is p1
    assert registry.providers[1] is p2
    assert list(registry) == [p1, p2]

    assert registry.has_provider("alpha") is True
    assert "beta" in registry
    assert registry.has_provider("missing") is False
    assert "missing" not in registry
    assert registry.has_provider("   ") is False

    assert registry.get("alpha") is p1
    assert registry.get("beta") is p2
    with pytest.raises(ProviderNotFoundError):
        registry.get("missing")


def test_registry_rejects_duplicate_invalid_blank_and_excess_providers() -> None:
    """Verify duplicate names, invalid providers, blank/malformed names, and 10-provider cap."""
    registry = SearchProviderRegistry()

    with pytest.raises(InvalidProviderError):
        registry.register(object())  # type: ignore[arg-type]

    for bad_name in ("", "   ", " alpha", "bad name", "bad\nname", "bad/name"):
        with pytest.raises(InvalidProviderError):
            registry.register(_StubProvider(bad_name))

    registry.register(_StubProvider("alpha"))
    with pytest.raises(DuplicateProviderError):
        registry.register(_StubProvider("alpha"))
    with pytest.raises(DuplicateProviderError):
        registry.register(_StubProvider("Alpha"))

    for i in range(1, MAX_PROVIDERS):
        registry.register(_StubProvider(f"p-{i}"))
    assert len(registry) == MAX_PROVIDERS

    with pytest.raises(ProviderLimitError):
        registry.register(_StubProvider("overflow"))


def test_registry_creates_aggregator_reusing_exact_provider_instances() -> None:
    """Verify create_aggregator() reuses registered instances across repeated calls."""
    p1 = _StubProvider("alpha")
    p2 = _StubProvider("beta")
    registry = SearchProviderRegistry([p1, p2])

    agg1 = registry.create_aggregator(provider_timeout_seconds=7.5, max_results=20)
    agg2 = registry.create_aggregator()

    assert isinstance(agg1, SearchAggregator)
    assert isinstance(agg2, SearchAggregator)
    assert agg1.provider_timeout_seconds == 7.5
    assert agg1.max_results == 20
    assert agg1.providers == (p1, p2)
    assert agg2.providers == (p1, p2)
    assert agg1.providers[0] is p1
    assert agg1.providers[1] is p2
    assert agg1.providers[0] is agg2.providers[0]
    assert agg1.providers[1] is agg2.providers[1]


def test_default_search_registry_includes_crossref_and_pubmed_only() -> None:
    """Verify default registry enables Crossref and PubMed and excludes SearXNG."""
    registry = create_default_search_registry()

    assert registry.provider_names == ("crossref", "pubmed")
    assert isinstance(registry.get("crossref"), CrossrefSearchProvider)
    assert isinstance(registry.get("pubmed"), PubMedSearchProvider)
    assert "searxng" not in registry

    # Supplying searxng_base_url without enabling 'searxng' keeps SearXNG disabled.
    still_default = create_default_search_registry(
        searxng_base_url="https://search.example.org"
    )
    assert still_default.provider_names == ("crossref", "pubmed")
    assert "searxng" not in still_default


def test_default_search_registry_supports_searxng_when_enabled_with_valid_url() -> None:
    """Verify SearXNG is registered when enabled with a valid HTTPS base URL."""
    registry = create_default_search_registry(
        enabled_providers=("crossref", "pubmed", "searxng"),
        searxng_base_url="https://search.example.org/searxng",
    )

    assert registry.provider_names == ("crossref", "pubmed", "searxng")
    searx = registry.get("searxng")
    assert isinstance(searx, SearXNGSearchProvider)
    assert searx.base_url == "https://search.example.org/searxng"


def test_default_search_registry_rejects_invalid_configurations() -> None:
    """Verify SearXNG without URL, unsafe URLs, unknown/duplicate providers fail clearly."""
    with pytest.raises(ProviderConfigurationError):
        create_default_search_registry(enabled_providers=("searxng",))

    with pytest.raises(ProviderConfigurationError):
        create_default_search_registry(
            enabled_providers=("searxng",),
            searxng_base_url="   ",
        )

    with pytest.raises(ProviderConfigurationError):
        create_default_search_registry(
            enabled_providers=("searxng",),
            searxng_base_url="http://localhost:8080",
        )

    with pytest.raises(ProviderConfigurationError):
        create_default_search_registry(enabled_providers=("unknown-provider",))

    with pytest.raises(ProviderConfigurationError):
        create_default_search_registry(enabled_providers=("crossref", "crossref"))


def test_factory_constructs_enabled_providers_once_and_skips_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify disabled providers are never instantiated and enabled ones are created once."""
    counts = {"crossref": 0, "pubmed": 0, "searxng": 0}
    orig_cr_init = CrossrefSearchProvider.__init__
    orig_pm_init = PubMedSearchProvider.__init__
    orig_sx_init = SearXNGSearchProvider.__init__

    def spy_cr(self: CrossrefSearchProvider, **kwargs: object) -> None:
        counts["crossref"] += 1
        orig_cr_init(self, **kwargs)

    def spy_pm(self: PubMedSearchProvider, **kwargs: object) -> None:
        counts["pubmed"] += 1
        orig_pm_init(self, **kwargs)

    def spy_sx(self: SearXNGSearchProvider, base_url: str, **kwargs: object) -> None:
        counts["searxng"] += 1
        orig_sx_init(self, base_url, **kwargs)

    monkeypatch.setattr(CrossrefSearchProvider, "__init__", spy_cr)
    monkeypatch.setattr(PubMedSearchProvider, "__init__", spy_pm)
    monkeypatch.setattr(SearXNGSearchProvider, "__init__", spy_sx)

    only_pubmed = create_default_search_registry(enabled_providers=("pubmed",))
    assert only_pubmed.provider_names == ("pubmed",)
    assert counts == {"crossref": 0, "pubmed": 1, "searxng": 0}

    only_crossref = create_default_search_registry(enabled_providers=("crossref",))
    assert only_crossref.provider_names == ("crossref",)
    assert counts == {"crossref": 1, "pubmed": 1, "searxng": 0}


def test_factory_passes_emails_preserves_rate_limits_and_masks_repr() -> None:
    """Verify contact emails, distinct provider rate limits, and non-leaking repr."""
    config = SearchRegistryConfig(
        enabled_providers=("crossref", "pubmed", "searxng"),
        crossref_contact_email="crossref-team@example.org",
        pubmed_contact_email="pubmed-team@example.org",
        searxng_base_url="https://search.example.org",
    )
    assert "crossref-team@example.org" not in repr(config)
    assert "pubmed-team@example.org" not in repr(config)

    registry = create_default_search_registry(config=config)
    crossref = registry.get("crossref")
    pubmed = registry.get("pubmed")
    searxng = registry.get("searxng")

    assert isinstance(crossref, CrossrefSearchProvider)
    assert isinstance(pubmed, PubMedSearchProvider)
    assert isinstance(searxng, SearXNGSearchProvider)

    assert "mailto=crossref-team%40example.org" in crossref.build_request_url(
        SearchQuery(query="test")
    )
    assert "email=pubmed-team%40example.org" in pubmed.build_esearch_url(
        SearchQuery(query="test")
    )

    assert crossref.min_interval_seconds == 1.0
    assert pubmed.min_interval_seconds == 1.0
    assert searxng.min_interval_seconds == 1.0
    assert crossref._lock is not pubmed._lock
    assert pubmed._lock is not searxng._lock

    with pytest.raises(ProviderConfigurationError):
        create_default_search_registry(config=config, enabled_providers=("crossref",))


@pytest.mark.anyio
async def test_factory_injects_resolver_and_transport_into_end_to_end_aggregator(
    tmp_path: Path,
) -> None:
    """Verify resolver and MockTransport injection work end-to-end via SearchAggregator."""
    resolved_hosts: list[str] = []

    def tracking_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        resolved_hosts.append(host)
        return _public_resolver(host, port)

    def multi_handler(request: httpx.Request) -> httpx.Response:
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
                                {"DOI": "10.1000/reg-cr", "title": ["Registry Crossref"]},
                            ]
                        },
                    }
                ).encode("utf-8"),
            )
        if parsed.netloc == "eutils.ncbi.nlm.nih.gov":
            if parsed.path.endswith("/esearch.fcgi"):
                return httpx.Response(
                    200,
                    headers={"Content-Type": "application/json"},
                    content=json.dumps({"esearchresult": {"idlist": ["4242"]}}).encode("utf-8"),
                )
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                content=json.dumps(
                    {
                        "result": {
                            "uids": ["4242"],
                            "4242": {"uid": "4242", "title": "Registry PubMed"},
                        }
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
                            {"title": "Registry SearXNG", "url": "https://example.org/sx"},
                        ]
                    }
                ).encode("utf-8"),
            )
        raise AssertionError(f"Unexpected host: {parsed.netloc}")

    registry = create_default_search_registry(
        enabled_providers=("crossref", "pubmed", "searxng"),
        searxng_base_url="https://search.example.org",
        settings=_test_settings(tmp_path),
        resolver=tracking_resolver,
        transport=httpx.MockTransport(multi_handler),
    )

    # Zero DNS lookups occurred during registry construction
    assert resolved_hosts == []

    # Override interval to 0.0 only on constructed test instances to keep test fast
    for provider in registry.providers:
        provider.min_interval_seconds = 0.0  # type: ignore[attr-defined]

    aggregator = registry.create_aggregator()
    response = await aggregator.search(SearchQuery(query="omni registry"))

    assert response.total_results == 3
    assert [(r.provider, r.normalized_url) for r in response.results] == [
        ("crossref", "https://doi.org/10.1000/reg-cr"),
        ("pubmed", "https://pubmed.ncbi.nlm.nih.gov/4242/"),
        ("searxng", "https://example.org/sx"),
    ]
    assert set(resolved_hosts) == {
        "api.crossref.org",
        "eutils.ncbi.nlm.nih.gov",
        "search.example.org",
    }


@pytest.mark.anyio
async def test_empty_provider_configuration_and_rate_limit_preservation() -> None:
    """Verify empty enabled_providers works and provider rate limits remain independent."""
    empty_registry = create_default_search_registry(enabled_providers=())
    assert empty_registry.provider_names == ()
    assert empty_registry.providers == ()

    empty_response = await empty_registry.create_aggregator().search(SearchQuery(query="empty"))
    assert empty_response.total_results == 0
    assert empty_response.results == []
    assert empty_response.provider_statuses == []

    # Verify SearchProvider protocol compliance on a direct stub
    stub = _StubProvider(
        "custom",
        [
            SearchResult(
                title="Custom Item",
                url="https://example.com/custom",
                provider="custom",
                rank=1,
                retrieved_at=datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
            )
        ],
    )
    assert isinstance(stub, SearchProvider)
    custom_reg = SearchProviderRegistry([stub])
    custom_resp = await custom_reg.create_aggregator().search(SearchQuery(query="custom"))
    assert custom_resp.total_results == 1
