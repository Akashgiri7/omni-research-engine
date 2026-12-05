"""Offline security tests for connection-time IP pinning in pinned_transport."""

import socket
import ssl
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import anyio
import httpcore
import httpx
import pytest

from omni_research.core.config import Settings
from omni_research.crawling.http_fetcher import fetch_public_page
from omni_research.crawling.pinned_transport import (
    PinnedAsyncHTTPTransport,
    PinnedAsyncNetworkBackend,
    SocketOption,
)
from omni_research.crawling.url_policy import UnsafeURLError


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def block_real_dns_and_tcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero real DNS lookups or real TCP socket connections occur."""

    def _fail_real_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected real DNS lookup attempted for {host}:{port}")

    async def _fail_real_tcp(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"Unexpected real TCP connect attempted: {args}, {kwargs}")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_real_dns)
    monkeypatch.setattr(anyio, "connect_tcp", _fail_real_tcp)


class _FakeNetworkStream(httpcore.AsyncNetworkStream):
    """In-memory AsyncNetworkStream capturing TLS SNI, peer checks, and HTTP bytes."""

    def __init__(
        self,
        *,
        server_addr: tuple[Any, ...] | None,
        response_bytes: bytes = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/html; charset=utf-8\r\n"
            b"Content-Length: 13\r\n"
            b"Connection: close\r\n"
            b"\r\n"
            b"<p>Pinned</p>"
        ),
    ) -> None:
        self._server_addr = server_addr
        self._remaining = response_bytes
        self.written_chunks: list[bytes] = []
        self.tls_calls: list[tuple[ssl.SSLContext, str | None, float | None]] = []
        self.closed = False

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if not self._remaining:
            return b""
        chunk = self._remaining[:max_bytes]
        self._remaining = self._remaining[max_bytes:]
        return chunk

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.written_chunks.append(buffer)

    async def aclose(self) -> None:
        self.closed = True

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self.tls_calls.append((ssl_context, server_hostname, timeout))
        return self

    def get_extra_info(self, info: str) -> Any:
        if info == "server_addr":
            return self._server_addr
        if info == "is_readable":
            return False
        return None


class _FakeInnerBackend(httpcore.AsyncNetworkBackend):
    """Fake inner backend recording connect_tcp calls without real sockets."""

    def __init__(
        self,
        *,
        peer_ip_override: str | None = None,
        peer_port_override: int | None = None,
        omit_server_addr: bool = False,
        responses_by_ip: dict[str, bytes] | None = None,
    ) -> None:
        self.connect_calls: list[tuple[str, int]] = []
        self.streams: list[_FakeNetworkStream] = []
        self._peer_ip_override = peer_ip_override
        self._peer_port_override = peer_port_override
        self._omit_server_addr = omit_server_addr
        self._responses_by_ip = responses_by_ip or {}

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self.connect_calls.append((host, port))
        peer_ip = self._peer_ip_override if self._peer_ip_override is not None else host
        peer_port = self._peer_port_override if self._peer_port_override is not None else port
        server_addr = None if self._omit_server_addr else (peer_ip, peer_port)

        kwargs: dict[str, Any] = {"server_addr": server_addr}
        if host in self._responses_by_ip:
            kwargs["response_bytes"] = self._responses_by_ip[host]

        stream = _FakeNetworkStream(**kwargs)
        self.streams.append(stream)
        return stream

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise AssertionError("connect_unix_socket should never be delegated")

    async def sleep(self, seconds: float) -> None:
        return None


def _resolver_for(records: list[tuple[object, ...]]) -> Any:
    """Create a deterministic offline resolver returning fixed addrinfo records."""

    def _resolve(host: str, port: int) -> list[tuple[object, ...]]:
        return records

    return _resolve


@pytest.mark.anyio
async def test_public_ipv4_dns_connects_by_numeric_ip_with_sni_and_host() -> None:
    """Verify public IPv4 DNS connects by IP while preserving TLS SNI and Host header."""
    resolve_calls: list[tuple[str, int]] = []

    def resolver(host: str, port: int) -> list[tuple[object, ...]]:
        resolve_calls.append((host, port))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    inner = _FakeInnerBackend()
    transport = PinnedAsyncHTTPTransport(resolver=resolver, inner_backend=inner)

    async with httpx.AsyncClient(
        transport=transport,
        trust_env=False,
        follow_redirects=False,
    ) as client:
        response = await client.get("https://example.com/research?q=1")

    assert response.status_code == 200
    assert response.content == b"<p>Pinned</p>"
    # Resolver called once; inner backend receives numeric IP, never hostname.
    assert resolve_calls == [("example.com", 443)]
    assert inner.connect_calls == [("93.184.216.34", 443)]

    stream = inner.streams[0]
    assert len(stream.tls_calls) == 1
    ssl_context, sni_hostname, _ = stream.tls_calls[0]
    assert sni_hostname == "example.com"
    assert ssl_context.verify_mode == ssl.CERT_REQUIRED
    assert ssl_context.check_hostname is True

    raw_request = b"".join(stream.written_chunks)
    assert b"GET /research?q=1 HTTP/1.1\r\n" in raw_request
    assert b"Host: example.com\r\n" in raw_request


@pytest.mark.anyio
async def test_public_ipv6_dns_result_accepted_and_pinned() -> None:
    """Verify public IPv6 DNS resolution connects by compressed IPv6 and preserves SNI."""
    ipv6 = "2606:2800:220:1:248:1893:25c8:1946"
    inner = _FakeInnerBackend()
    transport = PinnedAsyncHTTPTransport(
        resolver=_resolver_for([(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ipv6, 443, 0, 0))]),
        inner_backend=inner,
    )

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        response = await client.get("https://ipv6.example.org/docs")

    assert response.status_code == 200
    assert inner.connect_calls == [(ipv6, 443)]
    assert inner.streams[0].tls_calls[0][1] == "ipv6.example.org"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad_ip",
    [
        "10.0.0.1",
        "192.168.1.50",
        "172.16.0.1",
        "127.0.0.1",
        "::1",
        "169.254.169.254",
        "fe80::1",
        "fc00::1",
    ],
)
async def test_non_global_dns_results_rejected_before_connect(bad_ip: str) -> None:
    """Verify private, loopback, link-local, and metadata DNS results are rejected."""
    family = socket.AF_INET6 if ":" in bad_ip else socket.AF_INET
    addr = (bad_ip, 443, 0, 0) if ":" in bad_ip else (bad_ip, 443)
    inner = _FakeInnerBackend()
    transport = PinnedAsyncHTTPTransport(
        resolver=_resolver_for([(family, socket.SOCK_STREAM, 6, "", addr)]),
        inner_backend=inner,
    )

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        with pytest.raises(UnsafeURLError):
            await client.get("https://rebound.example.com/")

    assert inner.connect_calls == []


@pytest.mark.anyio
async def test_mixed_public_and_private_dns_results_rejected() -> None:
    """Verify entire DNS answer is rejected if any returned IP is non-global."""
    inner = _FakeInnerBackend()
    mixed = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.2", 443)),
    ]
    transport = PinnedAsyncHTTPTransport(
        resolver=_resolver_for(mixed),
        inner_backend=inner,
    )

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        with pytest.raises(UnsafeURLError, match="Non-global IP"):
            await client.get("https://mixed.example.com/")

    assert inner.connect_calls == []


@pytest.mark.anyio
async def test_empty_dns_and_dns_failure_rejected() -> None:
    """Verify empty DNS results and gaierror failures raise UnsafeURLError."""
    inner = _FakeInnerBackend()
    empty_transport = PinnedAsyncHTTPTransport(resolver=_resolver_for([]), inner_backend=inner)

    async with httpx.AsyncClient(transport=empty_transport, trust_env=False) as client:
        with pytest.raises(UnsafeURLError, match="returned no addresses"):
            await client.get("https://empty.example.com/")

    def failing_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        raise socket.gaierror("DNS lookup failed")

    fail_transport = PinnedAsyncHTTPTransport(resolver=failing_resolver, inner_backend=inner)
    async with httpx.AsyncClient(transport=fail_transport, trust_env=False) as client:
        with pytest.raises(UnsafeURLError, match="DNS resolution failed"):
            await client.get("https://missing.example.com/")

    assert inner.connect_calls == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"peer_ip_override": "127.0.0.1"},
        {"peer_ip_override": "8.8.8.8"},
        {"peer_port_override": 8443},
        {"omit_server_addr": True},
    ],
)
async def test_peer_address_mismatch_closes_stream_without_sending_bytes(
    override_kwargs: dict[str, Any],
) -> None:
    """Verify peer IP/port mismatches close the stream before TLS or HTTP bytes."""
    inner = _FakeInnerBackend(**override_kwargs)
    public_record = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    transport = PinnedAsyncHTTPTransport(
        resolver=_resolver_for(public_record),
        inner_backend=inner,
    )

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        with pytest.raises(UnsafeURLError):
            await client.get("https://example.com/")

    assert len(inner.streams) == 1
    stream = inner.streams[0]
    assert stream.closed is True
    assert stream.tls_calls == []
    assert stream.written_chunks == []


@pytest.mark.anyio
async def test_tls_verification_and_env_proxy_protections_enforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify TLS verification cannot be disabled and env proxies cannot bypass transport."""
    with pytest.raises(ValueError, match="TLS certificate verification"):
        PinnedAsyncHTTPTransport(verify=False)

    insecure_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    insecure_ctx.check_hostname = False
    insecure_ctx.verify_mode = ssl.CERT_NONE
    with pytest.raises(ValueError, match="Custom SSLContext"):
        PinnedAsyncHTTPTransport(verify=insecure_ctx)

    with pytest.raises(ValueError, match="trust_env=True"):
        PinnedAsyncHTTPTransport(trust_env=True)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9999")

    inner = _FakeInnerBackend()
    public_record = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    transport = PinnedAsyncHTTPTransport(
        resolver=_resolver_for(public_record),
        inner_backend=inner,
    )
    assert isinstance(transport._pool, httpcore.AsyncConnectionPool)
    assert transport.ssl_context.verify_mode == ssl.CERT_REQUIRED
    assert transport.ssl_context.check_hostname is True

    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        response = await client.get("https://example.com/")

    assert response.status_code == 200
    assert inner.connect_calls == [("93.184.216.34", 443)]


@pytest.mark.anyio
async def test_unix_socket_rejected_on_pinned_backend() -> None:
    """Verify connect_unix_socket is unconditionally rejected."""
    backend = PinnedAsyncNetworkBackend(inner_backend=_FakeInnerBackend())
    with pytest.raises(UnsafeURLError, match="Unix domain sockets"):
        await backend.connect_unix_socket("/var/run/docker.sock")


@pytest.mark.anyio
async def test_dns_rebinding_between_preflight_and_connect_is_blocked(
    tmp_path: Path,
) -> None:
    """Verify connection-time pinning blocks DNS rebinding after preflight validation."""
    call_count = 0

    def rebinding_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    inner = _FakeInnerBackend()
    transport = PinnedAsyncHTTPTransport(resolver=rebinding_resolver, inner_backend=inner)
    settings = Settings(
        _env_file=None,
        environment="testing",
        request_timeout_seconds=5.0,
        data_dir=tmp_path / "data",
    )

    with pytest.raises(UnsafeURLError, match="Non-global IP"):
        await fetch_public_page(
            "https://rebind.example.com/",
            settings=settings,
            resolver=rebinding_resolver,
            transport=transport,
        )

    assert call_count == 2
    assert inner.connect_calls == []


@pytest.mark.anyio
async def test_redirects_with_pinned_transport_protect_every_hop(tmp_path: Path) -> None:
    """Verify redirect destinations remain protected by URL policy and pinned IP."""
    ip_start = "93.184.216.34"
    ip_next = "93.184.216.35"

    def resolver(host: str, port: int) -> list[tuple[object, ...]]:
        if host == "start.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_start, port))]
        if host == "cdn.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_next, port))]
        raise AssertionError(f"Unexpected host lookup: {host}")

    inner = _FakeInnerBackend(
        responses_by_ip={
            ip_start: (
                b"HTTP/1.1 302 Found\r\n"
                b"Location: https://cdn.example.com/final\r\n"
                b"Content-Length: 0\r\n"
                b"Connection: close\r\n"
                b"\r\n"
            ),
            ip_next: (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/html\r\n"
                b"Content-Length: 11\r\n"
                b"Connection: close\r\n"
                b"\r\n"
                b"<p>Done</p>"
            ),
        }
    )
    transport = PinnedAsyncHTTPTransport(resolver=resolver, inner_backend=inner)
    settings = Settings(
        _env_file=None,
        environment="testing",
        request_timeout_seconds=5.0,
        data_dir=tmp_path / "data",
    )

    page = await fetch_public_page(
        "https://start.example.com/go",
        settings=settings,
        resolver=resolver,
        transport=transport,
    )

    assert page.final_url == "https://cdn.example.com/final"
    assert page.redirect_history == ["https://start.example.com/go"]
    assert page.body == b"<p>Done</p>"
    assert inner.connect_calls == [(ip_start, 443), (ip_next, 443)]
    assert inner.streams[0].tls_calls[0][1] == "start.example.com"
    assert inner.streams[1].tls_calls[0][1] == "cdn.example.com"


@pytest.mark.anyio
async def test_default_client_uses_pinned_transport_and_mock_transport_still_works(
    tmp_path: Path,
) -> None:
    """Verify default client uses PinnedAsyncHTTPTransport while MockTransport works."""
    from omni_research.crawling.http_fetcher import _build_async_client

    settings = Settings(
        _env_file=None,
        environment="testing",
        request_timeout_seconds=5.0,
        data_dir=tmp_path / "data",
    )
    resolver = _resolver_for([(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))])
    async with _build_async_client(settings, resolver=resolver) as client:
        assert isinstance(client._transport, PinnedAsyncHTTPTransport)

    mock_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/plain"},
            content=b"mock-ok",
        )
    )
    page = await fetch_public_page(
        "https://example.com/mock",
        settings=settings,
        resolver=resolver,
        transport=mock_transport,
    )
    assert page.body == b"mock-ok"
