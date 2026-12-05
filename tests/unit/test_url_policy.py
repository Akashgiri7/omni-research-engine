"""Unit tests for the secure public URL validation policy."""

import socket

import pytest

from omni_research.crawling.url_policy import UnsafeURLError, validate_public_http_url

PUBLIC_IPV4_ADDRINFO = [
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
]

PUBLIC_IPV6_ADDRINFO = [
    (
        socket.AF_INET6,
        socket.SOCK_STREAM,
        6,
        "",
        ("2606:2800:220:1:248:1893:25c8:1946", 443, 0, 0),
    ),
]


@pytest.fixture(autouse=True)
def block_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent accidental external DNS lookups during unit tests."""

    def _fail_real_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise AssertionError(f"Unexpected real DNS lookup attempted for {host}:{port}")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_real_dns)


def _mock_public_dns(
    monkeypatch: pytest.MonkeyPatch,
    records: list[tuple[object, ...]] | None = None,
) -> None:
    """Monkeypatch socket.getaddrinfo to return deterministic DNS records."""
    resolved = PUBLIC_IPV4_ADDRINFO if records is None else records

    def _fake_getaddrinfo(
        host: str,
        port: int,
        *args: object,
        **kwargs: object,
    ) -> list[tuple[object, ...]]:
        return resolved

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)


def test_valid_https_url_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify valid HTTPS URLs resolve cleanly and return normalized URL."""
    _mock_public_dns(monkeypatch)

    result = validate_public_http_url("https://Example.COM/articles/ai")

    assert result == "https://example.com/articles/ai"


def test_valid_http_url_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify valid HTTP URLs (including explicit port 80) are accepted."""
    _mock_public_dns(monkeypatch)

    assert validate_public_http_url("http://example.com/docs") == "http://example.com/docs"
    assert validate_public_http_url("http://example.com:80/docs") == "http://example.com:80/docs"


def test_valid_public_ip_literals_are_accepted() -> None:
    """Verify public IPv4 and IPv6 literals are accepted without DNS lookup."""
    assert validate_public_http_url("https://93.184.216.34/page") == "https://93.184.216.34/page"
    assert (
        validate_public_http_url("https://[2606:2800:220:1:248:1893:25c8:1946]:443/page")
        == "https://[2606:2800:220:1:248:1893:25c8:1946]:443/page"
    )


def test_fragments_removed_and_query_parameters_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify URL fragments are stripped while query parameters remain intact."""
    _mock_public_dns(monkeypatch, PUBLIC_IPV6_ADDRINFO)

    url = "https://example.com/search?q=omni+research&page=2&sort=desc#results-section"
    result = validate_public_http_url(url)

    assert result == "https://example.com/search?q=omni+research&page=2&sort=desc"


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "ftp://example.com/archive.tar.gz",
        "file:///etc/passwd",
        "file://localhost/C:/Windows/System32",
        "javascript:alert(1)",
        "data:text/plain,hello",
        "gopher://example.com:70/1",
    ],
)
def test_non_http_schemes_are_rejected(unsafe_url: str) -> None:
    """Verify FTP, file, and other non-HTTP(S) schemes are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "https://user:secret@example.com/private",
        "http://admin@example.com/",
        "https://:password@example.com/",
        "https://@example.com/",
    ],
)
def test_urls_with_embedded_credentials_are_rejected(unsafe_url: str) -> None:
    """Verify URLs embedding usernames or passwords are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://localhost/admin",
        "https://localhost./admin",
        "http://api.localhost/v1",
        "https://sub.domain.localhost./",
        "http://service.local/status",
        "https://db.internal/query",
        "http://redis/",
    ],
)
def test_localhost_and_local_hostnames_are_rejected(unsafe_url: str) -> None:
    """Verify localhost, localhost subdomains, and local-only hostnames are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://10.0.0.1/",
        "https://10.255.255.254/internal",
        "http://172.16.0.1/",
        "http://172.31.255.254/",
        "https://192.168.1.100/router",
        "http://100.64.0.1/",
    ],
)
def test_private_ipv4_addresses_are_rejected(unsafe_url: str) -> None:
    """Verify private and shared non-global IPv4 addresses are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://127.0.0.1/",
        "https://127.0.0.1/health",
        "http://127.0.1.1/",
        "http://127.255.255.254/",
        "http://[::ffff:127.0.0.1]/",
    ],
)
def test_loopback_ipv4_addresses_are_rejected(unsafe_url: str) -> None:
    """Verify IPv4 loopback and IPv4-mapped loopback addresses are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://169.254.0.1/",
        "http://169.254.10.20/status",
        "http://[fe80::1]/",
        "http://[fe80::1%25eth0]/",
    ],
)
def test_link_local_addresses_are_rejected(unsafe_url: str) -> None:
    """Verify IPv4 and IPv6 link-local addresses are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://[::1]/",
        "https://[::1]/admin",
        "http://[fc00::1]/",
        "https://[fd12:3456:789a::1]/",
        "http://[::]/",
        "http://[ff02::1]/",
    ],
)
def test_ipv6_loopback_and_private_addresses_are_rejected(unsafe_url: str) -> None:
    """Verify IPv6 loopback, ULA private, unspecified, and multicast addresses are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.170.2/v2/credentials",
        "http://100.100.100.200/latest/meta-data/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://metadata.goog/computeMetadata/v1/",
        "http://metadata/computeMetadata/v1/",
    ],
)
def test_metadata_service_addresses_are_rejected(unsafe_url: str) -> None:
    """Verify cloud metadata IPs and internal metadata hostnames are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://example.com:8080/",
        "https://example.com:8443/",
        "http://example.com:22/",
        "https://example.com:6379/",
        "http://example.com:443/",
        "https://example.com:80/",
    ],
)
def test_unexpected_ports_and_scheme_mismatches_are_rejected(unsafe_url: str) -> None:
    """Verify non-standard ports and mismatched HTTP/HTTPS ports are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(unsafe_url)


@pytest.mark.parametrize(
    "malformed_url",
    [
        "",
        "   ",
        "not-a-url",
        "/relative/path",
        "https://",
        "https:///path",
        "https://example.com:",
        "https://example.com:abc/path",
        "https://example.com:99999/path",
        "https://[::1",
        "https://example.com/path with spaces",
        "https://example.com/\nheader",
        "http://0.0.0.0/",
        "http://224.0.0.1/",
        "http://240.0.0.1/",
        "http://2130706433/",
        "http://0177.0.0.1/",
        "https://evil.com\\@127.0.0.1/",
    ],
)
def test_invalid_and_malformed_urls_are_rejected(malformed_url: str) -> None:
    """Verify malformed, unspecified, multicast, reserved, and obfuscated URLs are rejected."""
    with pytest.raises(UnsafeURLError):
        validate_public_http_url(malformed_url)


def test_dns_resolution_failure_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify domains failing DNS resolution are rejected."""

    def _failing_dns(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", _failing_dns)

    with pytest.raises(UnsafeURLError, match="DNS resolution failed"):
        validate_public_http_url("https://nonexistent.example.com/data")


def test_empty_dns_result_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify domains returning an empty DNS answer are rejected."""
    _mock_public_dns(monkeypatch, records=[])

    with pytest.raises(UnsafeURLError, match="returned no addresses"):
        validate_public_http_url("https://empty.example.com/data")


def test_mixed_public_and_private_dns_results_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify domains resolving to both public and private IPs are rejected."""
    mixed_records = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443)),
    ]
    _mock_public_dns(monkeypatch, records=mixed_records)

    with pytest.raises(UnsafeURLError, match="Non-global IP address"):
        validate_public_http_url("https://dual-homed.example.com/report")


def test_injected_resolver_supports_direct_unit_testing() -> None:
    """Verify custom resolver injection works independently of socket.getaddrinfo."""

    def _custom_resolver(host: str, port: int) -> list[tuple[object, ...]]:
        assert host == "research.example.org"
        assert port == 443
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    validated = validate_public_http_url(
        "https://research.example.org/paper?id=42#top",
        resolver=_custom_resolver,
    )
    assert validated == "https://research.example.org/paper?id=42"
