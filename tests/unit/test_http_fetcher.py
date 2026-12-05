"""Offline unit tests for the controlled asynchronous HTTP fetching engine."""

import socket
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from omni_research.core.config import Settings
from omni_research.crawling.http_fetcher import (
    MAX_RESPONSE_BYTES,
    FetchError,
    ResponseTooLargeError,
    TooManyRedirectsError,
    UnsupportedContentTypeError,
    _build_async_client,
    fetch_public_page,
)
from omni_research.crawling.url_policy import UnsafeURLError


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests never trigger real external DNS lookups."""

    def _fail_real_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected real DNS lookup attempted for {host}:{port}")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_real_dns)


def _public_resolver(host: str, port: int) -> list[tuple[object, ...]]:
    """Deterministic offline DNS resolver returning a public IPv4 address."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _test_settings(tmp_path: Path) -> Settings:
    """Create isolated lightweight Settings without touching real .env."""
    return Settings(
        _env_file=None,
        environment="testing",
        request_timeout_seconds=5.0,
        data_dir=tmp_path / "data",
    )


class _ChunkedStream(httpx.AsyncByteStream):
    """Async byte stream yielding fixed chunks to test bounded streaming."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.chunks_yielded = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.chunks_yielded += 1
            yield chunk


@pytest.mark.anyio
async def test_successful_html_response_and_safe_headers(tmp_path: Path) -> None:
    """Verify successful HTML response, final URL, bytes body, and header filtering."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert "cookie" not in request.headers
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/html; charset=utf-8",
                "Cache-Control": "max-age=60",
                "Set-Cookie": "session=secret123; HttpOnly",
                "X-Internal-Secret": "should-be-stripped",
            },
            content=b"<html><body><h1>OMNI</h1></body></html>",
        )

    transport = httpx.MockTransport(handler)
    page = await fetch_public_page(
        "https://example.com/article?id=7#top",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=transport,
    )

    assert page.requested_url == "https://example.com/article?id=7#top"
    assert page.final_url == "https://example.com/article?id=7"
    assert page.status_code == 200
    assert page.content_type == "text/html"
    assert page.body == b"<html><body><h1>OMNI</h1></body></html>"
    assert page.redirect_history == []
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    assert page.headers["cache-control"] == "max-age=60"
    assert "set-cookie" not in page.headers
    assert "x-internal-secret" not in page.headers


@pytest.mark.anyio
async def test_successful_plain_text_response(tmp_path: Path) -> None:
    """Verify text/plain responses are fetched and preserved as bytes."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/plain; charset=utf-8"},
            content=b"Plain text research note.",
        )
    )

    page = await fetch_public_page(
        "https://example.com/notes.txt",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=transport,
    )

    assert page.status_code == 200
    assert page.content_type == "text/plain"
    assert page.body == b"Plain text research note."


@pytest.mark.anyio
async def test_successful_json_response(tmp_path: Path) -> None:
    """Verify application/json responses are fetched and preserved as bytes."""
    payload = b'{"title": "OMNI", "verified": true}'
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=payload,
        )
    )

    page = await fetch_public_page(
        "https://api.example.com/summary.json",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=transport,
    )

    assert page.status_code == 200
    assert page.content_type == "application/json"
    assert page.body == payload


@pytest.mark.anyio
async def test_relative_and_multiple_redirects_with_history(tmp_path: Path) -> None:
    """Verify manual relative/multi-hop redirects, final_url, and redirect_history."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/start":
            return httpx.Response(301, headers={"Location": "/step-1?from=start"})
        if url == "https://example.com/step-1?from=start":
            return httpx.Response(302, headers={"Location": "https://cdn.example.com/step-2"})
        if url == "https://cdn.example.com/step-2":
            return httpx.Response(307, headers={"Location": "/final#section"})
        if url == "https://cdn.example.com/final":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=b"<p>Arrived</p>",
            )
        raise AssertionError(f"Unexpected URL requested: {url}")

    page = await fetch_public_page(
        "https://example.com/start",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
    )

    assert page.requested_url == "https://example.com/start"
    assert page.final_url == "https://cdn.example.com/final"
    assert page.redirect_history == [
        "https://example.com/start",
        "https://example.com/step-1?from=start",
        "https://cdn.example.com/step-2",
    ]
    assert page.body == b"<p>Arrived</p>"


@pytest.mark.anyio
async def test_redirect_to_localhost_is_rejected_without_auto_following(
    tmp_path: Path,
) -> None:
    """Verify redirects targeting localhost are rejected before any second request."""
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://localhost/admin"})

    with pytest.raises(UnsafeURLError):
        await fetch_public_page(
            "https://example.com/go-local",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
        )

    assert requested_urls == ["https://example.com/go-local"]


@pytest.mark.anyio
async def test_redirect_to_private_ip_is_rejected(tmp_path: Path) -> None:
    """Verify redirects targeting private IP addresses are rejected."""
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://10.0.0.5/internal"})

    with pytest.raises(UnsafeURLError):
        await fetch_public_page(
            "https://example.com/go-private",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
        )

    assert requested_urls == ["https://example.com/go-private"]


@pytest.mark.anyio
async def test_redirect_loop_is_rejected(tmp_path: Path) -> None:
    """Verify circular redirects raise TooManyRedirectsError."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://example.com/a":
            return httpx.Response(302, headers={"Location": "/b"})
        if url == "https://example.com/b":
            return httpx.Response(302, headers={"Location": "/a"})
        raise AssertionError(f"Unexpected URL: {url}")

    with pytest.raises(TooManyRedirectsError, match="loop"):
        await fetch_public_page(
            "https://example.com/a",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
        )


@pytest.mark.anyio
async def test_more_than_five_redirects_is_rejected(tmp_path: Path) -> None:
    """Verify exceeding 5 redirects raises TooManyRedirectsError."""

    def handler(request: httpx.Request) -> httpx.Response:
        hop = int(request.url.path.rsplit("/", maxsplit=1)[-1])
        return httpx.Response(302, headers={"Location": f"/hop/{hop + 1}"})

    with pytest.raises(TooManyRedirectsError, match="maximum of 5 redirects"):
        await fetch_public_page(
            "https://example.com/hop/0",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content_type",
    [
        "application/pdf",
        "application/octet-stream",
        "image/png",
        "video/mp4",
        None,
    ],
)
async def test_unsupported_content_type_is_rejected(
    tmp_path: Path,
    content_type: str | None,
) -> None:
    """Verify unsupported or missing Content-Type headers are rejected."""
    headers = {"Content-Type": content_type} if content_type is not None else {}
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, headers=headers, content=b"binary")
    )

    with pytest.raises(UnsupportedContentTypeError):
        await fetch_public_page(
            "https://example.com/file",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=transport,
        )


@pytest.mark.anyio
async def test_content_length_above_2mib_is_rejected_before_reading_body(
    tmp_path: Path,
) -> None:
    """Verify declared Content-Length > 2 MiB is rejected prior to streaming body."""
    stream = _ChunkedStream([b"a" * 1024, b"b" * 1024])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={
                "Content-Type": "text/plain",
                "Content-Length": str(MAX_RESPONSE_BYTES + 1),
            },
            stream=stream,
        )
    )

    with pytest.raises(ResponseTooLargeError, match="Content-Length"):
        await fetch_public_page(
            "https://example.com/huge.txt",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=transport,
        )

    assert stream.chunks_yielded == 0


@pytest.mark.anyio
async def test_streamed_body_exceeding_2mib_is_rejected_while_streaming(
    tmp_path: Path,
) -> None:
    """Verify streamed payloads exceeding 2 MiB abort early with ResponseTooLargeError."""
    chunk_size = 512 * 1024
    # 6 chunks = 3 MiB total; limit is 2 MiB (4 chunks), so reading stops at chunk 5.
    stream = _ChunkedStream([b"x" * chunk_size for _ in range(6)])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            stream=stream,
        )
    )

    with pytest.raises(ResponseTooLargeError, match="Streamed response body"):
        await fetch_public_page(
            "https://example.com/stream.html",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=transport,
        )

    assert stream.chunks_yielded == 5


@pytest.mark.anyio
async def test_http_404_raises_fetch_error(tmp_path: Path) -> None:
    """Verify HTTP 404 is handled cleanly via FetchError with status_code."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            404,
            headers={"Content-Type": "text/html"},
            content=b"Not Found",
        )
    )

    with pytest.raises(FetchError) as exc_info:
        await fetch_public_page(
            "https://example.com/missing",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=transport,
        )

    assert exc_info.value.status_code == 404
    assert "404" in str(exc_info.value)


@pytest.mark.anyio
async def test_http_500_raises_fetch_error(tmp_path: Path) -> None:
    """Verify HTTP 500 is handled cleanly via FetchError with status_code."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            500,
            headers={"Content-Type": "text/plain"},
            content=b"Internal Server Error",
        )
    )

    with pytest.raises(FetchError) as exc_info:
        await fetch_public_page(
            "https://example.com/error",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=transport,
        )

    assert exc_info.value.status_code == 500
    assert "500" in str(exc_info.value)


@pytest.mark.anyio
async def test_connection_failure_raises_fetch_error(tmp_path: Path) -> None:
    """Verify network/connection errors are wrapped cleanly in FetchError."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with pytest.raises(FetchError, match="Network or HTTP transport error"):
        await fetch_public_page(
            "https://example.com/unreachable",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
        )


@pytest.mark.anyio
async def test_timeout_raises_fetch_error(tmp_path: Path) -> None:
    """Verify HTTPX timeouts are wrapped cleanly in FetchError."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out reading response", request=request)

    with pytest.raises(FetchError, match="timed out"):
        await fetch_public_page(
            "https://example.com/slow",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
        )


@pytest.mark.anyio
async def test_async_client_disables_auto_redirects_and_env_proxies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify httpx.AsyncClient disables follow_redirects and trust_env/env proxies."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9999")

    settings = _test_settings(tmp_path)
    async with _build_async_client(settings) as client:
        assert client.follow_redirects is False
        assert client.trust_env is False
        assert client._mounts == {}

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/plain"},
            content=b"direct-ok",
        )
    )
    page = await fetch_public_page(
        "https://example.com/direct",
        settings=settings,
        resolver=_public_resolver,
        transport=transport,
    )
    assert page.body == b"direct-ok"


@pytest.mark.anyio
async def test_same_origin_as_allows_same_origin_redirects(tmp_path: Path) -> None:
    """Verify same_origin_as permits redirects within the exact same origin."""

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.com/start":
            return httpx.Response(302, headers={"Location": "https://example.com:443/end"})
        if str(request.url) == "https://example.com/end":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/plain"},
                content=b"same-origin-ok",
            )
        raise AssertionError(f"Unexpected request URL: {request.url}")

    page = await fetch_public_page(
        "https://example.com/start",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        same_origin_as="https://example.com/",
    )

    assert page.final_url == "https://example.com:443/end"
    assert page.body == b"same-origin-ok"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "redirect_target",
    [
        "https://other.example.org/landing",
        "https://shop.example.com/landing",
        "http://example.com/downgrade",
    ],
)
async def test_same_origin_as_rejects_cross_origin_redirects(
    tmp_path: Path,
    redirect_target: str,
) -> None:
    """Verify same_origin_as rejects cross-origin redirects before second request."""
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": redirect_target})

    with pytest.raises(UnsafeURLError, match="Cross-origin"):
        await fetch_public_page(
            "https://example.com/start",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=httpx.MockTransport(handler),
            same_origin_as="https://example.com/",
        )

    assert requested_urls == ["https://example.com/start"]


@pytest.mark.anyio
async def test_same_origin_as_rejects_cross_origin_initial_url(tmp_path: Path) -> None:
    """Verify same_origin_as rejects an initial URL from a different origin."""
    requested_urls: list[str] = []
    transport = httpx.MockTransport(
        lambda request: requested_urls.append(str(request.url))
        or httpx.Response(200, headers={"Content-Type": "text/plain"}, content=b"ok")
    )

    with pytest.raises(UnsafeURLError, match="Cross-origin"):
        await fetch_public_page(
            "https://other.example.org/page",
            settings=_test_settings(tmp_path),
            resolver=_public_resolver,
            transport=transport,
            same_origin_as="https://example.com/",
        )

    assert requested_urls == []


@pytest.mark.anyio
async def test_custom_user_agent_is_sent_when_supplied(tmp_path: Path) -> None:
    """Verify custom user_agent overrides default User-Agent header cleanly."""
    seen_agents: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_agents.append(request.headers["user-agent"])
        return httpx.Response(200, headers={"Content-Type": "text/plain"}, content=b"ok")

    await fetch_public_page(
        "https://example.com/bot-check",
        settings=_test_settings(tmp_path),
        resolver=_public_resolver,
        transport=httpx.MockTransport(handler),
        user_agent="OMNIResearchBot/0.1",
    )

    assert seen_agents == ["OMNIResearchBot/0.1"]
