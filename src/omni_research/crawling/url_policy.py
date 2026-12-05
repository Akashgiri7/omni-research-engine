"""Strict public HTTP/HTTPS URL validation policy for OMNI Research Engine.

This module provides pre-fetch validation to reduce Server-Side Request Forgery
(SSRF) and unsafe URL risks before any HTTP client or crawler performs network
requests.

Security Policy Summary:
- Permits only ``http`` and ``https`` schemes.
- Permits only standard scheme/port pairs (``http`` on port 80, ``https`` on
  port 443).
- Rejects malformed URLs, control characters/whitespace, and embedded
  credentials (username/password).
- Rejects ``localhost``, ``.localhost``, ``.local``, ``.internal``, and other
  local-only or single-label hostnames, as well as known cloud metadata
  hostnames and IP addresses.
- Rejects loopback, private, link-local, multicast, reserved, unspecified,
  CGNAT, and non-global IPv4/IPv6 addresses (including IPv4-mapped IPv6).
- Resolves domain names via ``socket.getaddrinfo`` (or an injected resolver for
  testing) and rejects domains that fail resolution or return any non-global IP.
- Strips URL fragments while preserving valid query parameters.

Important Security Limitations:
- **DNS Rebinding (TOCTOU):** Validating DNS results before a separate HTTP
  request does *not* by itself prevent DNS rebinding attacks. A malicious DNS
  server can return a public IP during validation and a private/internal IP
  shortly afterward when the HTTP client opens its connection. Stronger SSRF
  protection requires transport-level IP pinning or socket-level validation at
  connection time.
- **HTTP Redirects:** Future HTTP fetching code must disable automatic
  redirects or re-validate every redirect target with this policy.
"""

import ipaddress
import re
import socket
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlsplit, urlunsplit

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
Resolver = Callable[[str, int], Sequence[tuple[Any, ...]]]

ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
SCHEME_DEFAULT_PORTS: dict[str, int] = {
    "http": 80,
    "https": 443,
}

LOCAL_ONLY_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
    ".lan",
    ".home",
    ".corp",
    ".intranet",
)

BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.goog",
        "metadata.google.internal",
        "metadata.azure.internal",
        "instance-data",
    }
)

CLOUD_METADATA_IPS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "100.100.100.200",
        "fd00:ec2::254",
    }
)

_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


class UnsafeURLError(ValueError):
    """Raised when a URL fails public HTTP/HTTPS safety validation."""


def parse_ip_literal(host: str) -> IPAddress | None:
    """Parse an IPv4 or IPv6 literal, returning None for domain names."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def ensure_public_ip(ip: IPAddress, *, source: str) -> None:
    """Validate that an IP address is strictly global public unicast."""
    if str(ip) in CLOUD_METADATA_IPS:
        raise UnsafeURLError(f"Cloud metadata IP address is blocked ({source}): {ip}")

    ipv4_mapped = getattr(ip, "ipv4_mapped", None)
    if ipv4_mapped is not None:
        ensure_public_ip(ipv4_mapped, source=f"{source} ipv4-mapped")

    is_disallowed = (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or getattr(ip, "is_site_local", False)
    )
    if is_disallowed:
        raise UnsafeURLError(f"Non-global IP address is not allowed ({source}): {ip}")


def validate_domain_hostname(hostname: str) -> str:
    """Validate a domain name (non-IP) against local-only and syntax rules."""
    if "%" in hostname or "\\" in hostname:
        raise UnsafeURLError("Malformed hostname characters are not allowed.")

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(LOCAL_ONLY_SUFFIXES):
        raise UnsafeURLError(f"Local or internal hostname is not allowed: {hostname}")

    try:
        ascii_host = hostname.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise UnsafeURLError(f"Invalid internationalized hostname: {hostname}") from exc

    if len(ascii_host) > 253 or "." not in ascii_host:
        raise UnsafeURLError(f"Hostname must be a valid public domain name: {hostname}")

    if ascii_host in BLOCKED_HOSTNAMES or ascii_host.endswith(LOCAL_ONLY_SUFFIXES):
        raise UnsafeURLError(f"Local or internal hostname is not allowed: {hostname}")

    labels = ascii_host.split(".")
    if any(not _HOSTNAME_LABEL_RE.match(label) for label in labels):
        raise UnsafeURLError(f"Malformed domain hostname: {hostname}")

    # Public DNS top-level domains are never purely numeric (blocks octal/short IP forms).
    if not any("a" <= ch <= "z" for ch in labels[-1]):
        raise UnsafeURLError(f"Invalid top-level domain in hostname: {hostname}")

    return ascii_host


def _validate_port(parsed_netloc: str, parsed_port: int | None, scheme: str) -> int:
    """Validate that the URL port matches the allowed standard port for the scheme."""
    host_port_part = parsed_netloc.rsplit("]", maxsplit=1)[-1]
    if ":" in host_port_part:
        _, _, raw_port = host_port_part.partition(":")
        if not raw_port or not raw_port.isdigit():
            raise UnsafeURLError("Malformed port in URL.")

    expected_port = SCHEME_DEFAULT_PORTS[scheme]
    if parsed_port is None:
        return expected_port
    if parsed_port != expected_port:
        raise UnsafeURLError(
            f"Port {parsed_port} is not allowed for scheme '{scheme}' "
            f"(only standard port {expected_port} is permitted)."
        )
    return parsed_port


def resolve_public_ips(
    hostname: str,
    port: int,
    *,
    resolver: Resolver | None = None,
) -> list[IPAddress]:
    """Resolve hostname via DNS and validate every returned address is public."""
    active_resolver = resolver if resolver is not None else socket.getaddrinfo
    try:
        results = active_resolver(hostname, port)
    except OSError as exc:
        raise UnsafeURLError(f"DNS resolution failed for host '{hostname}'.") from exc

    if not results:
        raise UnsafeURLError(f"DNS resolution returned no addresses for host '{hostname}'.")

    validated_ips: list[IPAddress] = []
    for entry in results:
        if not isinstance(entry, tuple) or len(entry) < 5:
            raise UnsafeURLError(f"Malformed DNS resolution entry for host '{hostname}'.")
        sockaddr = entry[4]
        if not isinstance(sockaddr, tuple) or not sockaddr:
            raise UnsafeURLError(f"Malformed socket address in DNS response for '{hostname}'.")

        raw_ip = sockaddr[0]
        if not isinstance(raw_ip, str) or "%" in raw_ip:
            raise UnsafeURLError(f"Invalid resolved IP address for host '{hostname}'.")

        resolved_ip = parse_ip_literal(raw_ip)
        if resolved_ip is None:
            raise UnsafeURLError(f"Unparseable resolved IP address '{raw_ip}' for '{hostname}'.")

        ensure_public_ip(resolved_ip, source=f"DNS result for '{hostname}'")
        validated_ips.append(resolved_ip)

    return validated_ips


def validate_public_http_url(
    url: str,
    *,
    resolver: Resolver | None = None,
) -> str:
    """Validate that a URL targets a public HTTP or HTTPS resource.

    Performs structural checks, credential rejection, local/metadata hostname
    blocking, scheme/port validation, IP classification, DNS resolution checks,
    and fragment removal while preserving query parameters.

    Note:
        Pre-request DNS validation does not by itself prevent DNS rebinding
        (TOCTOU) attacks. See module documentation for details.

    Args:
        url: Candidate URL string to validate.
        resolver: Optional DNS resolver callable matching ``socket.getaddrinfo``
            signature ``(host, port) -> sequence`` for dependency injection in
            tests. Defaults to ``socket.getaddrinfo``.

    Returns:
        Sanitized URL string with normalized scheme/host and fragment removed.

    Raises:
        UnsafeURLError: If the URL violates any security or structural rule.
    """
    if not isinstance(url, str) or not url:
        raise UnsafeURLError("URL must be a non-empty string.")

    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise UnsafeURLError("URL must not contain whitespace or control characters.")

    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise UnsafeURLError("Malformed URL.") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UnsafeURLError(f"Unsupported URL scheme: '{parsed.scheme}'.")

    if not parsed.netloc or "\\" in parsed.netloc:
        raise UnsafeURLError("URL must contain a valid network location.")

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")

    try:
        parsed_port = parsed.port
    except ValueError as exc:
        raise UnsafeURLError("Malformed port in URL.") from exc

    port = _validate_port(parsed.netloc, parsed_port, scheme)

    raw_hostname = parsed.hostname
    if not raw_hostname:
        raise UnsafeURLError("URL must include a valid hostname.")

    normalized_host = raw_hostname.rstrip(".").lower()
    if not normalized_host or "%" in normalized_host:
        raise UnsafeURLError("URL must include a valid hostname.")

    ip_literal = parse_ip_literal(normalized_host)
    if ip_literal is not None:
        ensure_public_ip(ip_literal, source="URL host")
        canonical_host = (
            f"[{ip_literal.compressed}]" if ip_literal.version == 6 else ip_literal.compressed
        )
    else:
        canonical_host = validate_domain_hostname(normalized_host)
        resolve_public_ips(canonical_host, port, resolver=resolver)

    sanitized_netloc = (
        f"{canonical_host}:{parsed_port}" if parsed_port is not None else canonical_host
    )

    return urlunsplit((scheme, sanitized_netloc, parsed.path, parsed.query, ""))
