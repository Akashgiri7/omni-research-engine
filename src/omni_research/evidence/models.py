"""Structured evidence and crawl-run provenance models for OMNI Research Engine.

Defines immutable, strictly validated Pydantic models used to persist and
retrieve extracted research evidence without storing raw HTML or executing
untrusted webpage content.
"""

import hashlib
import re
from datetime import UTC, datetime
from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from omni_research.crawling.website_crawler import CrawledPage, CrawlFailure, CrawlResult
from omni_research.extraction.html_extractor import (
    MAX_EXTRACTED_TEXT_CHARS,
    MAX_HEADINGS,
    MAX_LINKS,
    ExtractedHeading,
    ExtractedLink,
)

MAX_EXTRACTION_WARNINGS: int = 100
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def compute_content_sha256(text: str) -> str:
    """Return the deterministic lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _require_timezone_aware(value: datetime) -> datetime:
    """Validate that a datetime carries an explicit timezone offset."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware.")
    return value


def _require_non_blank(value: str, *, field_name: str) -> str:
    """Validate that a required string field is not blank."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    return stripped


class EvidenceRecord(BaseModel):
    """Immutable extracted research evidence item with full source provenance."""

    model_config = ConfigDict(frozen=True)

    evidence_id: UUID = Field(
        default_factory=uuid4,
        description="Unique UUID identifier for this evidence record.",
    )
    crawl_id: str | None = Field(
        default=None,
        description="Optional crawl session identifier linking to CrawlRunRecord.",
    )
    requested_url: str = Field(
        min_length=1,
        description="Original URL requested before any redirects.",
    )
    final_url: str = Field(
        min_length=1,
        description="Final validated source URL from which evidence was extracted.",
    )
    page_title: str | None = Field(default=None, description="Extracted document title.")
    meta_description: str | None = Field(default=None, description="Extracted meta description.")
    headings: list[ExtractedHeading] = Field(
        default_factory=list,
        max_length=MAX_HEADINGS,
        description="Structured H1-H6 headings extracted from the page.",
    )
    extracted_text: str = Field(
        default="",
        max_length=MAX_EXTRACTED_TEXT_CHARS,
        description="Cleaned readable text content (untrusted data).",
    )
    links: list[ExtractedLink] = Field(
        default_factory=list,
        max_length=MAX_LINKS,
        description="Normalized HTTP/HTTPS links discovered on the page.",
    )
    http_status: int = Field(ge=100, le=599, description="Final HTTP status code.")
    crawl_depth: int = Field(default=0, ge=0, description="Non-negative crawl depth.")
    parent_url: str | None = Field(
        default=None,
        description="Parent URL that discovered this source when crawled.",
    )
    retrieved_at: datetime = Field(
        description="Timezone-aware timestamp recording when the page was retrieved.",
    )
    word_count: int = Field(default=0, ge=0, description="Word count of extracted_text.")
    extraction_warnings: list[str] = Field(
        default_factory=list,
        max_length=MAX_EXTRACTION_WARNINGS,
        description="Non-fatal warnings observed during HTML extraction.",
    )
    content_sha256: str = Field(
        default="",
        description="Lowercase SHA-256 hex digest of extracted_text encoded as UTF-8.",
    )

    @field_validator("requested_url", "final_url")
    @classmethod
    def _validate_urls_non_blank(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "url")
        return _require_non_blank(value, field_name=field_name)

    @field_validator("crawl_id")
    @classmethod
    def _validate_optional_crawl_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, field_name="crawl_id")

    @field_validator("retrieved_at")
    @classmethod
    def _validate_retrieved_at(cls, value: datetime) -> datetime:
        return _require_timezone_aware(value)

    @model_validator(mode="after")
    def _validate_or_populate_content_sha256(self) -> Self:
        expected_hash = compute_content_sha256(self.extracted_text)
        if not self.content_sha256:
            object.__setattr__(self, "content_sha256", expected_hash)
            return self

        normalized_hash = self.content_sha256.strip().lower()
        if not _SHA256_HEX_RE.match(normalized_hash):
            raise ValueError("content_sha256 must be a valid 64-character SHA-256 hex digest.")
        if normalized_hash != expected_hash:
            raise ValueError("content_sha256 does not match extracted_text UTF-8 digest.")
        object.__setattr__(self, "content_sha256", normalized_hash)
        return self

    @classmethod
    def from_crawled_page(
        cls,
        page: CrawledPage,
        *,
        crawl_id: str | None = None,
    ) -> Self:
        """Convert a CrawledPage into a validated EvidenceRecord preserving provenance."""
        return cls(
            crawl_id=crawl_id,
            requested_url=page.requested_url,
            final_url=page.final_url,
            page_title=page.page_title,
            meta_description=page.meta_description,
            headings=page.headings,
            extracted_text=page.extracted_text,
            links=page.extracted_links,
            http_status=page.http_status,
            crawl_depth=page.crawl_depth,
            parent_url=page.parent_url,
            retrieved_at=page.fetched_at,
            word_count=page.word_count,
            extraction_warnings=page.extraction_warnings,
            content_sha256=compute_content_sha256(page.extracted_text),
        )


class CrawlRunRecord(BaseModel):
    """Structured record summarizing a completed website crawl session."""

    model_config = ConfigDict(frozen=True)

    crawl_id: str = Field(
        default_factory=lambda: str(uuid4()),
        min_length=1,
        description="Unique identifier for the crawl session.",
    )
    start_url: str = Field(min_length=1, description="Normalized starting URL of the crawl.")
    user_agent: str = Field(
        default="OMNIResearchBot/0.1",
        min_length=1,
        description="Crawler User-Agent used during the run.",
    )
    started_at: datetime = Field(description="Timezone-aware crawl start timestamp.")
    finished_at: datetime = Field(description="Timezone-aware crawl finish timestamp.")
    pages_attempted: int = Field(default=0, ge=0, description="Total page fetch attempts.")
    pages_crawled: int = Field(default=0, ge=0, description="Pages successfully crawled.")
    pages_failed: int = Field(default=0, ge=0, description="Pages that failed fetch/extraction.")
    pages_skipped_by_robots: int = Field(
        default=0,
        ge=0,
        description="Pages skipped due to robots.txt rules.",
    )
    pages_skipped_by_url_policy: int = Field(
        default=0,
        ge=0,
        description="Pages skipped due to URL or same-origin policy.",
    )
    duplicate_links_count: int = Field(
        default=0,
        ge=0,
        description="Duplicate links skipped by CrawlPlanner.",
    )
    rejected_links_count: int = Field(
        default=0,
        ge=0,
        description="Links rejected by CrawlPlanner safety or origin rules.",
    )
    total_extracted_words: int = Field(
        default=0,
        ge=0,
        description="Aggregate extracted word count across crawled pages.",
    )
    applied_delay_seconds: float = Field(
        default=1.0,
        ge=0.0,
        description="Politeness delay applied between page requests.",
    )
    limit_reached: bool = Field(
        default=False,
        description="Whether configured crawl limits stopped further scheduling.",
    )
    failures: list[CrawlFailure] = Field(
        default_factory=list,
        description="Summaries of page-level failures encountered during the run.",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Timezone-aware timestamp when the run record was created.",
    )

    @field_validator("crawl_id", "start_url", "user_agent")
    @classmethod
    def _validate_non_blank_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "value")
        return _require_non_blank(value, field_name=field_name)

    @field_validator("started_at", "finished_at", "created_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime) -> datetime:
        return _require_timezone_aware(value)

    @model_validator(mode="after")
    def _validate_timestamp_order(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must not precede started_at.")
        return self

    @classmethod
    def from_crawl_result(
        cls,
        crawl_result: CrawlResult,
        *,
        crawl_id: str | None = None,
    ) -> Self:
        """Create a CrawlRunRecord directly from a CrawlResult."""
        return cls(
            crawl_id=crawl_id if crawl_id is not None else str(uuid4()),
            start_url=crawl_result.start_url,
            user_agent=crawl_result.user_agent,
            started_at=crawl_result.started_at,
            finished_at=crawl_result.finished_at,
            pages_attempted=crawl_result.pages_attempted,
            pages_crawled=crawl_result.pages_crawled,
            pages_failed=crawl_result.pages_failed,
            pages_skipped_by_robots=crawl_result.pages_skipped_by_robots,
            pages_skipped_by_url_policy=crawl_result.pages_skipped_by_url_policy,
            duplicate_links_count=crawl_result.duplicate_links_count,
            rejected_links_count=crawl_result.rejected_links_count,
            total_extracted_words=crawl_result.total_extracted_words,
            applied_delay_seconds=crawl_result.applied_delay_seconds,
            limit_reached=crawl_result.limit_reached,
            failures=crawl_result.failures,
        )
