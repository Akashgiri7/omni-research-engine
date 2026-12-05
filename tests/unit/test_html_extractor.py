"""Offline unit tests for the OMNI HTML content extraction engine."""

import pytest

from omni_research.crawling.http_fetcher import FetchedPage
from omni_research.extraction.html_extractor import (
    MAX_EXTRACTED_TEXT_CHARS,
    MAX_HEADINGS,
    MAX_HTML_BYTES,
    MAX_LINKS,
    HTMLTooLargeError,
    UnsupportedContentTypeError,
    clean_extracted_text,
    extract_html_page,
    normalise_page_url,
)


def _make_fetched_page(
    html: str | bytes,
    *,
    requested_url: str = "https://example.com/start",
    final_url: str = "https://example.com/articles/omni",
    content_type: str = "text/html",
    headers: dict[str, str] | None = None,
) -> FetchedPage:
    """Build a synthetic FetchedPage instance for offline extraction tests."""
    body = html.encode("utf-8") if isinstance(html, str) else html
    default_headers = {"content-type": f"{content_type}; charset=utf-8"}
    if headers is not None:
        default_headers = headers
    return FetchedPage(
        requested_url=requested_url,
        final_url=final_url,
        status_code=200,
        content_type=content_type,
        headers=default_headers,
        body=body,
        redirect_history=[],
    )


def test_metadata_extraction_title_description_language_canonical_og_robots() -> None:
    """Verify title, description, lang, canonical URL, Open Graph, and robots metadata."""
    html = """<!DOCTYPE html>
    <html lang="en-US">
      <head>
        <title>  OMNI   Research   Guide  </title>
        <meta name="description" content="Comprehensive guide to evidence verification." />
        <meta name="robots" content="index, follow" />
        <meta property="og:title" content="OMNI OG Title" />
        <meta property="og:description" content="OG description summary." />
        <link rel="canonical" href="/canonical/guide#fragment" />
      </head>
      <body><p>Body text.</p></body>
    </html>"""
    page = extract_html_page(_make_fetched_page(html))

    assert page.page_title == "OMNI Research Guide"
    assert page.meta_description == "Comprehensive guide to evidence verification."
    assert page.meta_robots == "index, follow"
    assert page.og_title == "OMNI OG Title"
    assert page.og_description == "OG description summary."
    assert page.language == "en-US"
    assert page.canonical_url == "https://example.com/canonical/guide"


def test_missing_optional_metadata_remains_none() -> None:
    """Verify missing optional metadata fields remain None rather than invented."""
    page = extract_html_page(_make_fetched_page("<html><body><p>Hello</p></body></html>"))

    assert page.page_title is None
    assert page.meta_description is None
    assert page.og_title is None
    assert page.og_description is None
    assert page.meta_robots is None
    assert page.language is None
    assert page.canonical_url is None


def test_h1_to_h6_headings_paragraphs_and_list_content_extracted() -> None:
    """Verify H1-H6 headings, paragraphs, and list items are cleanly extracted."""
    html = """<html><body>
      <main>
        <h1>Main <span>Title</span></h1>
        <p>First paragraph with <strong>important</strong> context.</p>
        <h2>Section Two</h2>
        <ul>
          <li>First bullet item</li>
          <li>Second bullet item</li>
        </ul>
        <h3>Level Three</h3>
        <h4>Level Four</h4>
        <h5>Level Five</h5>
        <h6>Level Six</h6>
      </main>
    </body></html>"""
    page = extract_html_page(_make_fetched_page(html))

    assert [(h.level, h.text) for h in page.headings] == [
        (1, "Main Title"),
        (2, "Section Two"),
        (3, "Level Three"),
        (4, "Level Four"),
        (5, "Level Five"),
        (6, "Level Six"),
    ]
    assert "First paragraph with important context." in page.main_text
    assert "First bullet item" in page.main_text
    assert "Second bullet item" in page.main_text
    assert page.word_count == len(page.main_text.split())
    assert page.word_count > 0


def test_script_style_nav_comments_and_hidden_elements_excluded() -> None:
    """Verify scripts, styles, navigation, forms, comments, and hidden text are excluded."""
    html = """<html>
      <head>
        <style>body { color: red; } .hidden { display: none; }</style>
        <script>console.log("should_not_appear");</script>
      </head>
      <body>
        <!-- Secret HTML comment text -->
        <nav>
          <a href="/home">Nav Home</a>
          <a href="/pricing">Nav Pricing</a>
        </nav>
        <noscript>Enable JavaScript notice</noscript>
        <template><p>Template hidden snippet</p></template>
        <svg><text>SVG graphic label</text></svg>
        <iframe src="https://ads.example.com/frame">Fallback iframe text</iframe>
        <div hidden>Hidden attribute content</div>
        <div aria-hidden="true">Screen reader hidden content</div>
        <div style="display: none;">Inline CSS hidden content</div>
        <button>Click Me</button>
        <article>
          <h1>Visible Article</h1>
          <p>Only this readable content should remain.</p>
        </article>
        <script>alert("xss");</script>
      </body>
    </html>"""
    page = extract_html_page(_make_fetched_page(html))

    forbidden_snippets = [
        "color: red",
        "should_not_appear",
        "Secret HTML comment text",
        "Nav Home",
        "Nav Pricing",
        "Enable JavaScript notice",
        "Template hidden snippet",
        "SVG graphic label",
        "Fallback iframe text",
        "Hidden attribute content",
        "Screen reader hidden content",
        "Inline CSS hidden content",
        "Click Me",
        'alert("xss")',
    ]
    for snippet in forbidden_snippets:
        assert snippet not in page.main_text

    assert "Visible Article" in page.main_text
    assert "Only this readable content should remain." in page.main_text
    assert page.links == []


def test_whitespace_normalisation() -> None:
    """Verify clean_extracted_text collapses extra spaces and excessive blank lines."""
    raw = "  First\t\tline  \r\n\r\n\r\n\r\n   Second \xa0\xa0 paragraph   here. \n  "
    cleaned = clean_extracted_text(raw)
    assert cleaned == "First line\n\nSecond paragraph here."


def test_link_extraction_resolution_classification_dedup_and_filtering() -> None:
    """Verify relative/absolute links, internal/external types, filtering, and dedup."""
    html = """<html><body>
      <p>
        <a href="/docs/intro#section-1">Docs Intro</a>
        <a href="subpage.html?v=2#top">Relative Subpage</a>
        <a href="https://example.com/docs/intro#duplicate">Docs Duplicate</a>
        <a href="https://external.org/report?id=9#fig2">External Report</a>
        <a href="javascript:void(0)">JS Link</a>
        <a href="data:text/html,<h1>hi</h1>">Data Link</a>
        <a href="mailto:team@example.com">Email Us</a>
        <a href="tel:+15550100">Call Us</a>
        <a href="#only-fragment">Jump Top</a>
        <a href="https://bad.example.com:notaport/broken">Malformed Port</a>
        <a href="">Empty Href</a>
      </p>
    </body></html>"""
    page = extract_html_page(
        _make_fetched_page(html, final_url="https://example.com/articles/omni")
    )

    assert len(page.links) == 3

    assert page.links[0].href == "/docs/intro#section-1"
    assert page.links[0].url == "https://example.com/docs/intro"
    assert page.links[0].text == "Docs Intro"
    assert page.links[0].link_type == "internal"

    assert page.links[1].href == "subpage.html?v=2#top"
    assert page.links[1].url == "https://example.com/articles/subpage.html?v=2"
    assert page.links[1].text == "Relative Subpage"
    assert page.links[1].link_type == "internal"

    assert page.links[2].href == "https://external.org/report?id=9#fig2"
    assert page.links[2].url == "https://external.org/report?id=9"
    assert page.links[2].text == "External Report"
    assert page.links[2].link_type == "external"


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ("/path#frag", "https://example.com/path"),
        ("https://other.org/a?x=1#y", "https://other.org/a?x=1"),
        ("javascript:alert(1)", None),
        ("data:text/plain,abc", None),
        ("mailto:info@example.com", None),
        ("tel:+123456789", None),
        ("#section", None),
        ("https://example.com:99999/bad", None),
        ("   ", None),
    ],
)
def test_normalise_page_url_cases(candidate: str, expected: str | None) -> None:
    """Verify normalise_page_url resolves valid links and rejects unsafe/malformed ones."""
    assert normalise_page_url("https://example.com/base", candidate) == expected


def test_link_count_limit_enforced() -> None:
    """Verify at most MAX_LINKS (200) links are extracted per page."""
    anchors = "\n".join(
        f'<a href="https://example.com/item/{i}">Item {i}</a>'
        for i in range(MAX_LINKS + 25)
    )
    page = extract_html_page(_make_fetched_page(f"<html><body>{anchors}</body></html>"))

    assert len(page.links) == MAX_LINKS
    assert any("Link limit" in w for w in page.extraction_warnings)


def test_heading_limit_enforced() -> None:
    """Verify at most MAX_HEADINGS (100) headings are extracted per page."""
    headings_html = "\n".join(
        f"<h2>Heading {i}</h2>" for i in range(MAX_HEADINGS + 15)
    )
    page = extract_html_page(_make_fetched_page(f"<html><body>{headings_html}</body></html>"))

    assert len(page.headings) == MAX_HEADINGS
    assert any("Heading limit" in w for w in page.extraction_warnings)


def test_text_length_limit_enforced() -> None:
    """Verify extracted main_text is capped at MAX_EXTRACTED_TEXT_CHARS (100,000)."""
    long_paragraph = "word " * 30_000  # 150,000 characters
    html = f"<html><body><p>{long_paragraph}</p></body></html>"
    page = extract_html_page(_make_fetched_page(html))

    assert len(page.main_text) <= MAX_EXTRACTED_TEXT_CHARS
    assert any("truncated" in w.lower() for w in page.extraction_warnings)


def test_html_input_size_limit_enforced() -> None:
    """Verify HTML payloads exceeding 2 MiB raise HTMLTooLargeError."""
    oversized_body = b"a" * (MAX_HTML_BYTES + 1)
    fetched = _make_fetched_page(oversized_body)

    with pytest.raises(HTMLTooLargeError, match="exceeds limit"):
        extract_html_page(fetched)


def test_invalid_charset_falls_back_safely_to_utf8() -> None:
    """Verify invalid declared charsets fall back to UTF-8 with replacement and warning."""
    raw_bytes = b"<html><body><p>Valid ASCII \xff\xfe end</p></body></html>"
    fetched = _make_fetched_page(
        raw_bytes,
        headers={"content-type": "text/html; charset=bogus-invalid-999"},
    )
    page = extract_html_page(fetched)

    assert "Valid ASCII" in page.main_text
    assert "end" in page.main_text
    assert any("Invalid charset" in w for w in page.extraction_warnings)


def test_empty_html_handled_safely() -> None:
    """Verify empty HTML documents return a clean empty ExtractedPage."""
    page = extract_html_page(_make_fetched_page(""))

    assert page.page_title is None
    assert page.headings == []
    assert page.links == []
    assert page.main_text == ""
    assert page.word_count == 0


def test_malformed_html_handled_without_crashing() -> None:
    """Verify unclosed tags and mismatched nesting extract safely without crashing."""
    malformed = (
        "<html><head><title>Broken Page</title><body>"
        "<div><h1>Broken Heading<p>First unclosed para"
        "<nav><ul><li>Skipped Nav</ul></nav>"
        "<p>Recovered paragraph with <a href='/good'>Good Link"
    )
    page = extract_html_page(_make_fetched_page(malformed))

    assert page.page_title == "Broken Page"
    assert [(h.level, h.text) for h in page.headings] == [(1, "Broken Heading")]
    assert "First unclosed para" in page.main_text
    assert "Recovered paragraph with Good Link" in page.main_text
    assert "Skipped Nav" not in page.main_text
    assert len(page.links) == 1
    assert page.links[0].url == "https://example.com/good"

    unclosed_title_page = extract_html_page(_make_fetched_page("<title>Only Title"))
    assert unclosed_title_page.page_title == "Only Title"


@pytest.mark.parametrize("content_type", ["application/json", "text/plain", "application/pdf"])
def test_unsupported_content_type_rejected(content_type: str) -> None:
    """Verify non-HTML content types raise UnsupportedContentTypeError."""
    fetched = _make_fetched_page(
        b'{"ok": true}',
        content_type=content_type,
        headers={"content-type": content_type},
    )

    with pytest.raises(UnsupportedContentTypeError):
        extract_html_page(fetched)


def test_extraction_preserves_requested_and_final_urls() -> None:
    """Verify requested_url and final_url are preserved verbatim on ExtractedPage."""
    fetched = _make_fetched_page(
        "<html><body><p>Content</p></body></html>",
        requested_url="https://example.com/original?src=1",
        final_url="https://www.example.com/redirected/final",
    )
    page = extract_html_page(fetched)

    assert page.requested_url == "https://example.com/original?src=1"
    assert page.final_url == "https://www.example.com/redirected/final"
