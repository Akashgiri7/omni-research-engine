"""Connection-time IP-pinned HTTPX transport and httpcore network backend.

Mitigates DNS rebinding (TOCTOU) in the outbound TCP connection path by
resolving hostnames and validating every returned IP address at the actual
connection boundary, then connecting strictly by validated numeric IP address
and verifying the connected socket's peer address before any TLS handshake or
HTTP request bytes are sent.

How Connection-Time IP Pinning Works:
1. ``PinnedAsyncNetworkBackend.connect_tcp()`` receives the destination
   hostname and port from ``httpcore.AsyncConnectionPool``.
2. Domain names are resolved via ``resolve_public_ips()`` (using
   ``socket.getaddrinfo`` or an injected ``Resolver``). Empty results, DNS
   failures, and result sets containing *any* non-global/private/loopback/
   link-local/metadata IP are rejected immediately.
3. The backend connects using *only* the selected validated numeric IP string
   (IPv4 or uncompressed/compressed IPv6 without brackets) via the inner
   ``httpcore.AsyncNetworkBackend``. Because ``anyio.connect_tcp()`` detects
   literal IP addresses via ``ipaddress.ip_address()``, no second hostname DNS
   lookup is performed by the socket layer during connection.
4. Before returning the stream to ``httpcore``, ``_verify_connected_peer()``
   inspects ``stream.get_extra_info("server_addr")`` (falling back to
   ``socket.getpeername()``), confirms the connected peer IP matches the
   selected IP and is globally routable, and closes the stream immediately on
   any mismatch.
5. ``httpcore`` then performs TLS via ``stream.start_tls()`` using the original
   hostname for SNI and certificate hostname verification, and HTTP/1.1 sends
   the original ``Host`` header.

Remaining SSRF Limitations:
- User-space Python cannot protect against malicious local routing tables,
  compromised upstream BGP/network paths, or host-level firewall gaps.
- For multi-tenant or publicly exposed deployments, outbound traffic should
  still be routed through an isolated egress network/proxy with OS-level
  egress firewall rules. Do not expose crawling endpoints publicly yet.
"""

import ssl
from collections.abc import Iterable
from typing import Any

import httpcore
import httpx

from omni_research.crawling.url_policy import (
    IPAddress,
    Resolver,
    UnsafeURLError,
    ensure_public_ip,
    parse_ip_literal,
    resolve_public_ips,
    validate_domain_hostname,
)

SocketOption = (
    tuple[int, int, int]
    | tuple[int, int, bytes | bytearray]
    | tuple[int, int, None, int]
)

DEFAULT_PINNED_LIMITS = httpx.Limits(
    max_connections=4,
    max_keepalive_connections=2,
    keepalive_expiry=5.0,
)


async def _safe_close_stream(stream: httpcore.AsyncNetworkStream) -> None:
    """Close a network stream defensively without masking original errors."""
    try:
        await stream.aclose()
    except Exception:
        return


def _normalize_connect_host(host: str) -> str:
    """Normalize a TCP target hostname or bracketed IPv6 literal."""
    if not isinstance(host, str) or not host.strip():
        raise UnsafeURLError("Connection target host must be a non-empty string.")
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    cleaned = cleaned.rstrip(".").lower()
    if not cleaned or "%" in cleaned or any(ch.isspace() for ch in cleaned):
        raise UnsafeURLError("Connection target host is malformed.")
    return cleaned


def _extract_peer_address(stream: httpcore.AsyncNetworkStream) -> tuple[str, int]:
    """Read connected peer (ip, port) from stream metadata or raw socket."""
    server_addr: Any = stream.get_extra_info("server_addr")
    if server_addr is None:
        raw_socket = stream.get_extra_info("socket")
        if raw_socket is not None and hasattr(raw_socket, "getpeername"):
            try:
                server_addr = raw_socket.getpeername()
            except OSError as exc:
                raise UnsafeURLError("Failed to inspect connected socket peer address.") from exc

    if not isinstance(server_addr, tuple) or len(server_addr) < 2:
        raise UnsafeURLError("Unable to determine connected peer address.")

    raw_ip, raw_port = server_addr[0], server_addr[1]
    if not isinstance(raw_ip, str) or "%" in raw_ip:
        raise UnsafeURLError("Invalid connected peer IP address.")

    try:
        peer_port = int(raw_port)
    except (TypeError, ValueError) as exc:
        raise UnsafeURLError("Invalid connected peer port.") from exc

    return raw_ip, peer_port


def _verify_connected_peer(
    stream: httpcore.AsyncNetworkStream,
    *,
    expected_ip: IPAddress,
    expected_port: int,
) -> None:
    """Ensure the connected TCP socket peer matches the pinned public IP and port."""
    raw_peer_ip, peer_port = _extract_peer_address(stream)
    normalized_peer = raw_peer_ip.strip()
    if normalized_peer.startswith("[") and normalized_peer.endswith("]"):
        normalized_peer = normalized_peer[1:-1]

    peer_ip = parse_ip_literal(normalized_peer)
    if peer_ip is None:
        raise UnsafeURLError(f"Unparseable connected peer IP: '{raw_peer_ip}'.")

    ensure_public_ip(peer_ip, source="connected peer")

    actual_ip = getattr(peer_ip, "ipv4_mapped", None) or peer_ip
    if actual_ip != expected_ip:
        raise UnsafeURLError(
            f"Connected peer IP '{peer_ip}' does not match pinned IP '{expected_ip}'."
        )
    if peer_port != expected_port:
        raise UnsafeURLError(
            f"Connected peer port {peer_port} does not match expected port {expected_port}."
        )


class PinnedAsyncNetworkBackend(httpcore.AsyncNetworkBackend):
    """AsyncNetworkBackend that validates DNS at connect time and pins the IP."""

    def __init__(
        self,
        *,
        resolver: Resolver | None = None,
        inner_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self._resolver = resolver
        self._inner_backend: httpcore.AsyncNetworkBackend = (
            inner_backend if inner_backend is not None else httpcore.AnyIOBackend()
        )

    def _select_pinned_ip(self, host: str, port: int) -> IPAddress:
        """Validate host/DNS and return an approved global IP literal."""
        if not 1 <= port <= 65535:
            raise UnsafeURLError(f"Invalid TCP port for connection: {port}.")

        normalized = _normalize_connect_host(host)
        ip_literal = parse_ip_literal(normalized)
        if ip_literal is not None:
            ensure_public_ip(ip_literal, source="connection target")
            return ip_literal

        validated_domain = validate_domain_hostname(normalized)
        validated_ips = resolve_public_ips(
            validated_domain,
            port,
            resolver=self._resolver,
        )
        return validated_ips[0]

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        """Resolve and validate host, connect by numeric IP, and verify peer."""
        selected_ip = self._select_pinned_ip(host, port)

        # Never connect with the original hostname; connect strictly by numeric IP.
        stream = await self._inner_backend.connect_tcp(
            host=selected_ip.compressed,
            port=port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )
        try:
            _verify_connected_peer(
                stream,
                expected_ip=selected_ip,
                expected_port=port,
            )
        except Exception:
            await _safe_close_stream(stream)
            raise

        return stream

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[SocketOption] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        """Reject Unix domain socket connections unconditionally."""
        raise UnsafeURLError("Unix domain sockets are disabled by pinned transport policy.")

    async def sleep(self, seconds: float) -> None:
        """Delegate async sleep to the underlying network backend."""
        await self._inner_backend.sleep(seconds)


class PinnedAsyncHTTPTransport(httpx.AsyncHTTPTransport):
    """HTTPX AsyncHTTPTransport enforcing connection-time IP pinning and TLS checks."""

    def __init__(
        self,
        *,
        verify: ssl.SSLContext | str | bool = True,
        cert: Any = None,
        trust_env: bool = False,
        http1: bool = True,
        http2: bool = False,
        limits: httpx.Limits = DEFAULT_PINNED_LIMITS,
        local_address: str | None = None,
        retries: int = 0,
        socket_options: Iterable[SocketOption] | None = None,
        resolver: Resolver | None = None,
        network_backend: PinnedAsyncNetworkBackend | None = None,
        inner_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        if verify is False:
            raise ValueError(
                "TLS certificate verification cannot be disabled on PinnedAsyncHTTPTransport."
            )
        if trust_env:
            raise ValueError(
                "Environment proxy support (trust_env=True) is disabled on "
                "PinnedAsyncHTTPTransport."
            )
        if isinstance(verify, ssl.SSLContext) and (
            not verify.check_hostname or verify.verify_mode != ssl.CERT_REQUIRED
        ):
            raise ValueError(
                "Custom SSLContext must enforce CERT_REQUIRED and check_hostname=True."
            )

        ssl_context = httpx.create_ssl_context(verify=verify, cert=cert, trust_env=False)
        if network_backend is not None:
            if not isinstance(network_backend, PinnedAsyncNetworkBackend):
                raise TypeError("network_backend must be a PinnedAsyncNetworkBackend instance.")
            pinned_backend = network_backend
        else:
            pinned_backend = PinnedAsyncNetworkBackend(
                resolver=resolver,
                inner_backend=inner_backend,
            )

        self.network_backend: PinnedAsyncNetworkBackend = pinned_backend
        self.ssl_context: ssl.SSLContext = ssl_context
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            max_connections=limits.max_connections,
            max_keepalive_connections=limits.max_keepalive_connections,
            keepalive_expiry=limits.keepalive_expiry,
            http1=http1,
            http2=http2,
            retries=retries,
            local_address=local_address,
            socket_options=socket_options,
            network_backend=pinned_backend,
        )
