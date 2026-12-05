"""HTML content and metadata extraction engine for OMNI Research Engine.

Transforms downloaded HTML pages (``FetchedPage``) into clean, structured
``ExtractedPage`` records using Python's standard-library ``HTMLParser`` and
``urllib.parse``, without executing scripts or making network requests.

Security & Trust Boundaries:
- All extracted text, headings, metadata, and links are **untrusted data** and
  must never be interpreted as executable code, HTML, or system instructions.
- JavaScript is never executed; ``<script>``, ``<style>``, ``<noscript>``,
  ``<template>``, ``<svg>``, ``<canvas>``, ``<iframe>``, ``<nav>``, form
  controls, comments, and detectable hidden elements are excluded from
  extracted content.
- Extracted URLs are normalized and syntax-filtered only; extraction does
  **not** prove a link is safe to fetch. Any future fetch of an extracted URL
  must pass through ``omni_research.crawling.url_policy.validate_public_http_url``.
"""

import codecs
import re
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import urljoin, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field

from omni_research.crawling.http_fetcher import FetchedPage

MAX_HTML_BYTES: int = 2 * 1024 * 1024  # 2 MiB
MAX_EXTRACTED_TEXT_CHARS: int = 100_000
MAX_HEADINGS: int = 100
MAX_LINKS: int = 200

SUPPORTED_HTML_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
    }
)

IGNORED_SUBTREE_TAGS: frozenset[str] = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "iframe",
        "nav",
        "button",
        "input",
        "select",
        "textarea",
        "option",
        "optgroup",
        "datalist",
        "fieldset",
        "label",
    }
)

VOID_TAGS: frozenset[str] = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

BLOCK_BOUNDARY_TAGS: frozenset[str] = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tr",
        "ul",
    }
)

HEADING_TAGS: dict[str, int] = {
    "h1": 1,
    "h2": 2,
    "h3": 3,
    "h4": 4,
    "h5": 5,
    "h6": 6,
}

_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v\xa0]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_HIDDEN_STYLE_RE = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden)",
    re.IGNORECASE,
)
_CHARSET_HEADER_RE = re.compile(r"charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", re.IGNORECASE)
_META_CHARSET_RE = re.compile(
    rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)


class ExtractionError(Exception):
    """Base exception raised when HTML extraction cannot proceed."""


class UnsupportedContentTypeError(ExtractionError):
    """Raised when FetchedPage does not contain an HTML/XHTML content type."""


class HTMLTooLargeError(ExtractionError):
    """Raised when the HTML payload exceeds MAX_HTML_BYTES (2 MiB)."""


class ExtractedHeading(BaseModel):
    """Structured heading extracted from an HTML document."""

    model_config = ConfigDict(frozen=True)

    level: int = Field(ge=1, le=6, description="Heading level from 1 to 6.")
    text: str = Field(description="Cleaned heading text.")


class ExtractedLink(BaseModel):
    """Structured hyperlink extracted from an HTML document."""

    model_config = ConfigDict(frozen=True)

    href: str = Field(description="Original href attribute value from the anchor tag.")
    url: str = Field(description="Resolved absolute HTTP(S) URL with fragment removed.")
    text: str = Field(description="Cleaned anchor text.")
    link_type: Literal["internal", "external"] = Field(
        description="Whether the resolved URL targets the same host as final_url."
    )


class ExtractedPage(BaseModel):
    """Structured metadata, readable text, headings, and links from an HTML page."""

    model_config = ConfigDict(frozen=True)

    requested_url: str = Field(description="Original URL requested before redirects.")
    final_url: str = Field(description="Final fetched URL used to resolve relative links.")
    page_title: str | None = Field(default=None, description="Document <title> text.")
    meta_description: str | None = Field(default=None, description="Meta description content.")
    og_title: str | None = Field(default=None, description="Open Graph og:title content.")
    og_description: str | None = Field(
        default=None,
        description="Open Graph og:description content.",
    )
    meta_robots: str | None = Field(default=None, description="Meta robots directive.")
    language: str | None = Field(default=None, description="Document language attribute.")
    canonical_url: str | None = Field(default=None, description="Normalized canonical URL.")
    headings: list[ExtractedHeading] = Field(
        default_factory=list,
        description="Extracted H1-H6 headings up to MAX_HEADINGS.",
    )
    main_text: str = Field(default="", description="Cleaned human-readable body text.")
    links: list[ExtractedLink] = Field(
        default_factory=list,
        description="Unique extracted HTTP/HTTPS links up to MAX_LINKS.",
    )
    word_count: int = Field(default=0, ge=0, description="Word count of main_text.")
    extraction_warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal warnings observed during decoding or extraction.",
    )


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace while preserving meaningful paragraph boundaries."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _HORIZONTAL_WS_RE.sub(" ", normalized)
    lines = [line.strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    collapsed = _EXCESS_NEWLINES_RE.sub("\n\n", joined)
    return collapsed.strip()


def normalise_page_url(base_url: str, candidate_url: str) -> str | None:
    """Resolve and normalize a candidate hyperlink against base_url.

    Returns an absolute ``http`` or ``https`` URL with its fragment removed,
    or ``None`` if the link is empty, fragment-only, malformed, or uses a
    disallowed scheme (such as ``javascript:``, ``data:``, ``mailto:``, ``tel:``).

    Note:
        This function performs syntactic normalization only and does not verify
        SSRF/DNS safety. Future fetches must use ``validate_public_http_url()``.
    """
    if not isinstance(candidate_url, str):
        return None
    stripped = candidate_url.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
        return None

    try:
        candidate_parts = urlsplit(stripped)
    except ValueError:
        return None

    if candidate_parts.scheme and candidate_parts.scheme.lower() not in {"http", "https"}:
        return None

    try:
        resolved = urljoin(base_url, stripped)
        parsed = urlsplit(resolved)
        _ = parsed.port
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None

    hostname = parsed.hostname
    if not parsed.netloc or not hostname or "\\" in parsed.netloc:
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None

    host_part = f"[{hostname.lower()}]" if ":" in hostname else hostname.lower()
    netloc = f"{host_part}:{parsed.port}" if parsed.port is not None else host_part

    return urlunsplit((scheme, netloc, parsed.path, parsed.query, ""))


def _extract_declared_charset(fetched_page: FetchedPage) -> str | None:
    """Extract declared charset from Content-Type header or leading HTML meta."""
    header_ct = fetched_page.headers.get("content-type", "")
    header_match = _CHARSET_HEADER_RE.search(header_ct)
    if header_match:
        return header_match.group(1).strip()

    head_bytes = fetched_page.body[:2048]
    meta_match = _META_CHARSET_RE.search(head_bytes)
    if meta_match:
        return meta_match.group(1).decode("ascii", errors="ignore").strip()
    return None


def _decode_html_bytes(fetched_page: FetchedPage) -> tuple[str, list[str]]:
    """Decode HTML bytes using a valid declared charset or safe UTF-8 fallback."""
    warnings: list[str] = []
    declared_charset = _extract_declared_charset(fetched_page)

    encoding = "utf-8"
    if declared_charset:
        try:
            codec_info = codecs.lookup(declared_charset)
            if getattr(codec_info, "_is_text_encoding", True):
                encoding = codec_info.name
            else:
                warnings.append(
                    f"Non-text charset '{declared_charset}' ignored; fell back to utf-8."
                )
        except LookupError:
            warnings.append(
                f"Invalid charset '{declared_charset}' ignored; fell back to utf-8."
            )

    try:
        decoded = fetched_page.body.decode(encoding, errors="replace")
    except LookupError:
        warnings.append(f"Charset '{encoding}' failed; fell back to utf-8.")
        decoded = fetched_page.body.decode("utf-8", errors="replace")

    if "\ufffd" in decoded:
        warnings.append("Replacement characters inserted while decoding HTML bytes.")

    return decoded, warnings


def _has_hidden_attribute(attrs: dict[str, str | None]) -> bool:
    """Detect whether an element is explicitly marked hidden via HTML attributes."""
    if "hidden" in attrs:
        return True
    aria_hidden = (attrs.get("aria-hidden") or "").strip().lower()
    if aria_hidden == "true":
        return True
    style = attrs.get("style") or ""
    return bool(_HIDDEN_STYLE_RE.search(style))


class _OmniHTMLParser(HTMLParser):
    """Streaming, fault-tolerant HTMLParser for metadata, text, headings, and links."""

    def __init__(self, *, base_url: str, warnings: list[str]) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._base_host = (urlsplit(base_url).hostname or "").lower()
        self._warnings = warnings

        self._tag_stack: list[tuple[str, bool]] = []
        self._ignore_depth: int = 0
        self._head_depth: int = 0

        self.page_title: str | None = None
        self.meta_description: str | None = None
        self.og_title: str | None = None
        self.og_description: str | None = None
        self.meta_robots: str | None = None
        self.language: str | None = None
        self.canonical_url: str | None = None

        self._in_title = False
        self._title_parts: list[str] = []

        self._active_heading_level: int | None = None
        self._heading_parts: list[str] = []
        self.headings: list[ExtractedHeading] = []
        self._heading_limit_warned = False

        self._active_link_href: str | None = None
        self._link_parts: list[str] = []
        self._seen_link_urls: set[str] = set()
        self.links: list[ExtractedLink] = []
        self._link_limit_warned = False

        self._text_parts: list[str] = []
        self._raw_text_char_budget = 500_000
        self._raw_text_chars = 0
        self._raw_text_truncated = False

    def _is_content_visible(self) -> bool:
        return self._ignore_depth == 0 and self._head_depth == 0

    def _append_text_part(self, text: str) -> None:
        if self._raw_text_chars >= self._raw_text_char_budget:
            self._raw_text_truncated = True
            return
        self._text_parts.append(text)
        self._raw_text_chars += len(text)

    def _handle_meta_tag(self, attrs: dict[str, str | None]) -> None:
        content = clean_extracted_text(attrs.get("content") or "")
        if not content:
            return
        name = (attrs.get("name") or "").strip().lower()
        prop = (attrs.get("property") or "").strip().lower()

        if name == "description" and self.meta_description is None:
            self.meta_description = content
        elif name == "robots" and self.meta_robots is None:
            self.meta_robots = content
        elif (prop == "og:title" or name == "og:title") and self.og_title is None:
            self.og_title = content
        elif (
            prop == "og:description" or name == "og:description"
        ) and self.og_description is None:
            self.og_description = content

    def _handle_link_tag(self, attrs: dict[str, str | None]) -> None:
        rel_tokens = (attrs.get("rel") or "").lower().split()
        if "canonical" in rel_tokens and self.canonical_url is None:
            href = attrs.get("href") or ""
            normalized = normalise_page_url(self._base_url, href)
            if normalized is not None:
                self.canonical_url = normalized

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        attrs_dict = dict(attrs)

        # In malformed HTML, <body> implicitly closes an unclosed <head> / <title>.
        if tag_lower == "body" and self._head_depth > 0:
            self.handle_endtag("head")

        if tag_lower == "html" and self.language is None:
            lang = clean_extracted_text(attrs_dict.get("lang") or "")
            if lang:
                self.language = lang

        if tag_lower == "meta":
            self._handle_meta_tag(attrs_dict)
        elif tag_lower == "link":
            self._handle_link_tag(attrs_dict)

        is_ignored_root = (
            tag_lower in IGNORED_SUBTREE_TAGS or _has_hidden_attribute(attrs_dict)
        )

        if tag_lower not in VOID_TAGS:
            self._tag_stack.append((tag_lower, is_ignored_root))
            if is_ignored_root:
                self._ignore_depth += 1
            if tag_lower == "head":
                self._head_depth += 1

        if tag_lower == "title" and self._ignore_depth == 0 and self.page_title is None:
            self._in_title = True
            self._title_parts = []
            return

        if not self._is_content_visible():
            return

        if tag_lower in BLOCK_BOUNDARY_TAGS and self._active_heading_level is not None:
            self._finalize_heading()

        if tag_lower in {"br", "hr"}:
            self._append_text_part("\n")
            if self._active_heading_level is not None:
                self._heading_parts.append(" ")
            if self._active_link_href is not None:
                self._link_parts.append(" ")
        elif tag_lower == "li":
            self._append_text_part("\n")
        elif tag_lower in BLOCK_BOUNDARY_TAGS:
            self._append_text_part("\n\n")

        if tag_lower in HEADING_TAGS and self._active_heading_level is None:
            self._active_heading_level = HEADING_TAGS[tag_lower]
            self._heading_parts = []

        if tag_lower == "a":
            if self._active_link_href is not None:
                self._finalize_link()
            href = attrs_dict.get("href")
            if href is not None:
                self._active_link_href = href
                self._link_parts = []

    def _finalize_title(self) -> None:
        if self._in_title:
            cleaned = clean_extracted_text("".join(self._title_parts))
            if cleaned and self.page_title is None:
                self.page_title = cleaned
            self._in_title = False
            self._title_parts = []

    def _finalize_heading(self) -> None:
        if self._active_heading_level is None:
            return
        level = self._active_heading_level
        text = clean_extracted_text("".join(self._heading_parts))
        self._active_heading_level = None
        self._heading_parts = []
        if not text:
            return
        if len(self.headings) < MAX_HEADINGS:
            self.headings.append(ExtractedHeading(level=level, text=text))
        elif not self._heading_limit_warned:
            self._heading_limit_warned = True
            self._warnings.append(
                f"Heading limit of {MAX_HEADINGS} reached; additional headings omitted."
            )

    def _finalize_link(self) -> None:
        if self._active_link_href is None:
            return
        raw_href = self._active_link_href
        anchor_text = clean_extracted_text("".join(self._link_parts))
        self._active_link_href = None
        self._link_parts = []

        normalized_url = normalise_page_url(self._base_url, raw_href)
        if normalized_url is None or normalized_url in self._seen_link_urls:
            return

        if len(self.links) >= MAX_LINKS:
            if not self._link_limit_warned:
                self._link_limit_warned = True
                self._warnings.append(
                    f"Link limit of {MAX_LINKS} reached; additional links omitted."
                )
            return

        self._seen_link_urls.add(normalized_url)
        link_host = (urlsplit(normalized_url).hostname or "").lower()
        link_type: Literal["internal", "external"] = (
            "internal" if link_host == self._base_host else "external"
        )
        self.links.append(
            ExtractedLink(
                href=raw_href,
                url=normalized_url,
                text=anchor_text,
                link_type=link_type,
            )
        )

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in VOID_TAGS:
            return

        if tag_lower == "title":
            self._finalize_title()

        if tag_lower in HEADING_TAGS and self._active_heading_level == HEADING_TAGS[tag_lower]:
            self._finalize_heading()

        if tag_lower == "a":
            self._finalize_link()

        if self._is_content_visible() and tag_lower in BLOCK_BOUNDARY_TAGS:
            self._append_text_part("\n\n" if tag_lower != "li" else "\n")

        for idx in range(len(self._tag_stack) - 1, -1, -1):
            if self._tag_stack[idx][0] == tag_lower:
                while len(self._tag_stack) > idx:
                    popped_tag, was_ignored = self._tag_stack.pop()
                    if was_ignored:
                        self._ignore_depth = max(0, self._ignore_depth - 1)
                    if popped_tag == "head":
                        self._head_depth = max(0, self._head_depth - 1)
                    if popped_tag == "title":
                        self._finalize_title()
                    if (
                        popped_tag in HEADING_TAGS
                        and self._active_heading_level == HEADING_TAGS[popped_tag]
                    ):
                        self._finalize_heading()
                    if popped_tag == "a":
                        self._finalize_link()
                break

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if not self._is_content_visible():
            return

        self._append_text_part(data)
        if self._active_heading_level is not None:
            self._heading_parts.append(data)
        if self._active_link_href is not None:
            self._link_parts.append(data)

    def handle_comment(self, data: str) -> None:
        """Explicitly ignore HTML comments."""
        return

    def finalize(self) -> None:
        """Flush any unclosed title, heading, or link tags on malformed HTML."""
        self._finalize_title()
        self._finalize_heading()
        self._finalize_link()

    def build_main_text(self) -> str:
        """Assemble, normalize, and cap readable document text."""
        cleaned = clean_extracted_text("".join(self._text_parts))
        if len(cleaned) > MAX_EXTRACTED_TEXT_CHARS:
            self._warnings.append(
                f"Extracted text truncated to {MAX_EXTRACTED_TEXT_CHARS} characters."
            )
            cleaned = cleaned[:MAX_EXTRACTED_TEXT_CHARS].rstrip()
        elif self._raw_text_truncated:
            self._warnings.append(
                f"Extracted text truncated to {MAX_EXTRACTED_TEXT_CHARS} characters."
            )
        return cleaned


def extract_html_page(fetched_page: FetchedPage) -> ExtractedPage:
    """Extract metadata, headings, readable text, and links from a FetchedPage.

    Args:
        fetched_page: A fetched HTTP/HTTPS page produced by ``fetch_public_page``.

    Returns:
        Structured ``ExtractedPage`` containing normalized metadata, headings,
        cleaned text, deduplicated HTTP(S) links, word count, and warnings.

    Raises:
        UnsupportedContentTypeError: If ``fetched_page.content_type`` is not
            ``text/html`` or ``application/xhtml+xml``.
        HTMLTooLargeError: If ``fetched_page.body`` exceeds ``MAX_HTML_BYTES``.
    """
    content_type = fetched_page.content_type.split(";", maxsplit=1)[0].strip().lower()
    if content_type not in SUPPORTED_HTML_CONTENT_TYPES:
        raise UnsupportedContentTypeError(
            f"Unsupported content type '{fetched_page.content_type}' for HTML extraction."
        )

    if len(fetched_page.body) > MAX_HTML_BYTES:
        raise HTMLTooLargeError(
            f"HTML body size ({len(fetched_page.body)} bytes) exceeds limit of "
            f"{MAX_HTML_BYTES} bytes."
        )

    html_text, warnings = _decode_html_bytes(fetched_page)
    parser = _OmniHTMLParser(base_url=fetched_page.final_url, warnings=warnings)
    parser.feed(html_text)
    parser.close()
    parser.finalize()

    main_text = parser.build_main_text()
    word_count = len(main_text.split()) if main_text else 0

    return ExtractedPage(
        requested_url=fetched_page.requested_url,
        final_url=fetched_page.final_url,
        page_title=parser.page_title,
        meta_description=parser.meta_description,
        og_title=parser.og_title,
        og_description=parser.og_description,
        meta_robots=parser.meta_robots,
        language=parser.language,
        canonical_url=parser.canonical_url,
        headings=parser.headings,
        main_text=main_text,
        links=parser.links,
        word_count=word_count,
        extraction_warnings=warnings,
    )
