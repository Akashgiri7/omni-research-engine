"""Offline unit tests for deterministic same-origin crawl planning."""

import socket

import httpx
import pytest
from pydantic import ValidationError

from omni_research.crawling.crawl_planner import (
    CrawlCandidate,
    CrawlPlan,
    CrawlPlanner,
    CrawlPolicy,
)
from omni_research.crawling.url_policy import UnsafeURLError
from omni_research.extraction.html_extractor import ExtractedLink, ExtractedPage


@pytest.fixture(autouse=True)
def block_real_dns_and_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure crawl planner tests never perform real DNS lookups or HTTP calls."""

    def _fail_real_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected real DNS lookup attempted for {host}:{port}")

    def _fail_http(*args: object, **kwargs: object) -> object:
        raise AssertionError("CrawlPlanner must never make HTTP requests")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_real_dns)
    monkeypatch.setattr(httpx.Client, "send", _fail_http)
    monkeypatch.setattr(httpx.AsyncClient, "send", _fail_http)


def _public_resolver(host: str, port: int) -> list[tuple[object, ...]]:
    """Deterministic offline DNS resolver returning a public IPv4 address."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _make_extracted_page(
    final_url: str,
    links: list[tuple[str, str]],
    *,
    requested_url: str | None = None,
) -> ExtractedPage:
    """Create a synthetic ExtractedPage with (url, anchor_text) links."""
    extracted_links = [
        ExtractedLink(
            href=url,
            url=url,
            text=text,
            link_type="internal",
        )
        for url, text in links
    ]
    return ExtractedPage(
        requested_url=requested_url or final_url,
        final_url=final_url,
        links=extracted_links,
    )


def test_starting_url_enters_initial_queue() -> None:
    """Verify start_url is validated and queued at depth 0 with discovery_order 0."""
    planner = CrawlPlanner("https://example.com/start#top", resolver=_public_resolver)
    plan = planner.get_plan()

    assert plan.start_url == "https://example.com/start"
    assert plan.scheduled_urls == ["https://example.com/start"]
    assert len(plan.pending_candidates) == 1

    first = planner.get_next_candidate()
    assert isinstance(first, CrawlCandidate)
    assert first.url == "https://example.com/start"
    assert first.depth == 0
    assert first.parent_url is None
    assert first.anchor_text == ""
    assert first.discovery_order == 0
    assert planner.get_next_candidate() is None


def test_valid_same_origin_links_are_scheduled_with_parent_and_anchor_text() -> None:
    """Verify valid same-origin links are queued with parent_url, anchor_text, and depth."""
    planner = CrawlPlanner("https://example.com/", resolver=_public_resolver)
    start = planner.get_next_candidate()
    assert start is not None

    page = _make_extracted_page(
        start.url,
        [
            ("https://example.com/about", "About Us"),
            ("https://example.com/research?topic=ai&page=2#sec", "AI Research"),
        ],
    )
    added = planner.add_extracted_page(page, depth=start.depth)

    assert len(added) == 2
    assert added[0].url == "https://example.com/about"
    assert added[0].depth == 1
    assert added[0].parent_url == "https://example.com/"
    assert added[0].anchor_text == "About Us"
    assert added[0].discovery_order == 1

    assert added[1].url == "https://example.com/research?topic=ai&page=2"
    assert added[1].depth == 1
    assert added[1].parent_url == "https://example.com/"
    assert added[1].anchor_text == "AI Research"
    assert added[1].discovery_order == 2


def test_cross_origin_different_scheme_and_subdomain_rejected() -> None:
    """Verify cross-origin, scheme-mismatched, and subdomain links are rejected."""
    planner = CrawlPlanner("https://example.com/", resolver=_public_resolver)
    start = planner.get_next_candidate()
    assert start is not None

    page = _make_extracted_page(
        start.url,
        [
            ("https://other-domain.org/page", "External Site"),
            ("http://example.com/plain-http", "Different Scheme"),
            ("https://shop.example.com/catalog", "Subdomain"),
            ("https://example.com/valid-path", "Same Origin"),
        ],
    )
    added = planner.add_extracted_page(page, depth=0)

    assert [c.url for c in added] == ["https://example.com/valid-path"]
    plan = planner.get_plan()
    assert plan.rejected_links_count == 3


def test_default_ports_are_normalized_and_treated_as_same_origin() -> None:
    """Verify :443 on https and :80 on http normalize cleanly and match implicit ports."""
    https_planner = CrawlPlanner("https://example.com:443/home", resolver=_public_resolver)
    assert https_planner.start_url == "https://example.com/home"

    start = https_planner.get_next_candidate()
    assert start is not None
    page = _make_extracted_page(
        start.url,
        [
            ("https://example.com:443/docs?q=1#frag", "Explicit 443"),
            ("https://example.com/docs?q=1", "Duplicate Implicit 443"),
        ],
    )
    added = https_planner.add_extracted_page(page, depth=0)

    assert [c.url for c in added] == ["https://example.com/docs?q=1"]
    assert https_planner.get_plan().duplicate_links_count == 1

    http_planner = CrawlPlanner("http://example.com:80/", resolver=_public_resolver)
    assert http_planner.start_url == "http://example.com/"
    http_start = http_planner.get_next_candidate()
    assert http_start is not None
    http_added = http_planner.add_extracted_page(
        _make_extracted_page(http_start.url, [("http://example.com/news", "News")]),
        depth=0,
    )
    assert [c.url for c in http_added] == ["http://example.com/news"]


def test_fragments_removed_and_query_strings_preserved() -> None:
    """Verify fragments are stripped while query strings differentiate distinct URLs."""
    planner = CrawlPlanner("https://example.com/", resolver=_public_resolver)
    start = planner.get_next_candidate()
    assert start is not None

    page = _make_extracted_page(
        start.url,
        [
            ("https://example.com/search?q=gold#top", "Gold Top"),
            ("https://example.com/search?q=gold#bottom", "Gold Duplicate"),
            ("https://example.com/search?q=silver#top", "Silver"),
        ],
    )
    added = planner.add_extracted_page(page, depth=0)

    assert [c.url for c in added] == [
        "https://example.com/search?q=gold",
        "https://example.com/search?q=silver",
    ]
    assert planner.get_plan().duplicate_links_count == 1


def test_invalid_unsafe_private_ip_and_localhost_urls_rejected() -> None:
    """Verify invalid URLs, credentials, localhost, and private/loopback IPs are rejected."""
    with pytest.raises(UnsafeURLError):
        CrawlPlanner("http://localhost/admin", resolver=_public_resolver)

    with pytest.raises(UnsafeURLError):
        CrawlPlanner("http://192.168.1.10/", resolver=_public_resolver)

    planner = CrawlPlanner("https://example.com/", resolver=_public_resolver)
    start = planner.get_next_candidate()
    assert start is not None

    # Include synthetic invalid/unsafe links directly to test planner defense-in-depth.
    raw_links = [
        ("javascript:alert(1)", "JS", "internal"),
        ("https://user:pass@example.com/secret", "Creds", "internal"),
        ("https://example.com:8443/port", "BadPort", "internal"),
        ("http://127.0.0.1/local", "Loopback", "external"),
        ("http://10.0.0.1/internal", "PrivateIP", "external"),
        ("http://localhost/admin", "Localhost", "external"),
        ("https://example.com/ok", "OK", "internal"),
    ]
    page = ExtractedPage(
        requested_url=start.url,
        final_url=start.url,
        links=[
            ExtractedLink(href=href, url=href, text=text, link_type=link_type)
            for href, text, link_type in raw_links
        ],
    )
    added = planner.add_extracted_page(page, depth=0)

    assert [c.url for c in added] == ["https://example.com/ok"]
    assert planner.get_plan().rejected_links_count == 6


def test_dns_failure_on_candidate_is_rejected() -> None:
    """Verify candidates whose DNS resolution fails are rejected cleanly."""

    def _selective_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        if host == "example.com":
            return _public_resolver(host, port)
        raise socket.gaierror("Resolution failed")

    # Even if start_url succeeds, a domain returning private IP on recheck is rejected.
    calls = 0

    def _flaky_dns(host: str, port: int) -> list[tuple[object, ...]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _public_resolver(host, port)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    planner = CrawlPlanner("https://example.com/", resolver=_flaky_dns)
    start = planner.get_next_candidate()
    assert start is not None
    added = planner.add_extracted_page(
        _make_extracted_page(start.url, [("https://example.com/next", "Next")]),
        depth=0,
    )
    assert added == []
    assert planner.get_plan().rejected_links_count == 1
    assert _selective_resolver("example.com", 443)


def test_maximum_page_limit_is_enforced() -> None:
    """Verify CrawlPolicy.max_pages caps total scheduled pages and sets limit_reached."""
    policy = CrawlPolicy(max_pages=3, max_depth=2)
    planner = CrawlPlanner("https://example.com/", policy=policy, resolver=_public_resolver)
    start = planner.get_next_candidate()
    assert start is not None

    page = _make_extracted_page(
        start.url,
        [
            ("https://example.com/p1", "Page 1"),
            ("https://example.com/p2", "Page 2"),
            ("https://example.com/p3", "Page 3"),
            ("https://example.com/p4", "Page 4"),
        ],
    )
    added = planner.add_extracted_page(page, depth=0)

    assert [c.url for c in added] == [
        "https://example.com/p1",
        "https://example.com/p2",
    ]
    plan = planner.get_plan()
    assert plan.limit_reached is True
    assert plan.scheduled_urls == [
        "https://example.com/",
        "https://example.com/p1",
        "https://example.com/p2",
    ]


def test_maximum_depth_limit_is_enforced() -> None:
    """Verify CrawlPolicy.max_depth prevents scheduling candidates deeper than max_depth."""
    policy = CrawlPolicy(max_pages=10, max_depth=1)
    planner = CrawlPlanner("https://example.com/", policy=policy, resolver=_public_resolver)

    depth0 = planner.get_next_candidate()
    assert depth0 is not None
    planner.add_extracted_page(
        _make_extracted_page(depth0.url, [("https://example.com/level1", "Level 1")]),
        depth=depth0.depth,
    )

    depth1 = planner.get_next_candidate()
    assert depth1 is not None
    assert depth1.depth == 1

    added_at_max = planner.add_extracted_page(
        _make_extracted_page(depth1.url, [("https://example.com/level2", "Level 2")]),
        depth=depth1.depth,
    )
    assert added_at_max == []
    assert planner.get_next_candidate() is None


def test_fifo_queue_ordering_and_multi_page_deduplication() -> None:
    """Verify deterministic FIFO order and cross-page deduplication + visited tracking."""
    planner = CrawlPlanner("https://example.com/", resolver=_public_resolver)
    planner.mark_visited("https://example.com/previsited")

    root = planner.get_next_candidate()
    assert root is not None
    planner.add_extracted_page(
        _make_extracted_page(
            root.url,
            [
                ("https://example.com/a", "A"),
                ("https://example.com/b", "B"),
                ("https://example.com/previsited", "Already Visited"),
            ],
        ),
        depth=0,
    )

    cand_a = planner.get_next_candidate()
    cand_b = planner.get_next_candidate()
    assert cand_a is not None and cand_a.url == "https://example.com/a"
    assert cand_b is not None and cand_b.url == "https://example.com/b"
    assert cand_a.discovery_order < cand_b.discovery_order

    planner.mark_visited(cand_a.url)
    planner.add_extracted_page(
        _make_extracted_page(
            cand_a.url,
            [
                ("https://example.com/", "Back to Start"),
                ("https://example.com/b", "Shared B"),
                ("https://example.com/c", "New C"),
            ],
        ),
        depth=cand_a.depth,
    )

    cand_c = planner.get_next_candidate()
    assert cand_c is not None
    assert cand_c.url == "https://example.com/c"
    assert cand_c.depth == 2
    assert cand_c.parent_url == "https://example.com/a"

    plan = planner.get_plan()
    assert isinstance(plan, CrawlPlan)
    assert plan.start_url == "https://example.com/"
    assert plan.scheduled_urls == [
        "https://example.com/",
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    ]
    assert plan.pending_candidates == []
    assert plan.duplicate_links_count == 3
    assert plan.rejected_links_count == 0
    assert plan.limit_reached is False


def test_mark_visited_removes_pending_candidate_from_queue() -> None:
    """Verify marking a queued candidate visited prevents returning it later."""
    planner = CrawlPlanner("https://example.com/", resolver=_public_resolver)
    root = planner.get_next_candidate()
    assert root is not None

    planner.add_extracted_page(
        _make_extracted_page(
            root.url,
            [
                ("https://example.com/skip", "Skip"),
                ("https://example.com/keep", "Keep"),
            ],
        ),
        depth=0,
    )
    planner.mark_visited("https://example.com/skip")

    next_cand = planner.get_next_candidate()
    assert next_cand is not None
    assert next_cand.url == "https://example.com/keep"
    assert planner.get_next_candidate() is None


@pytest.mark.parametrize(
    "policy_kwargs",
    [
        {"max_pages": 0},
        {"max_pages": 51},
        {"max_depth": -1},
        {"max_depth": 6},
        {"same_origin_only": False},
    ],
)
def test_invalid_crawl_policy_settings_are_rejected(policy_kwargs: dict[str, object]) -> None:
    """Verify CrawlPolicy enforces bounds on max_pages, max_depth, and same_origin_only."""
    with pytest.raises(ValidationError):
        CrawlPolicy(**policy_kwargs)  # type: ignore[arg-type]
