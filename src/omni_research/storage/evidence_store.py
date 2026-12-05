"""SQLite-backed EvidenceStore for persisting and querying research evidence.

Stores structured ``CrawlRunRecord`` and ``EvidenceRecord`` provenance records
using parameterized SQLite transactions without storing raw HTML, executing
stored content, or making network requests.
"""

import json
import re
import sqlite3
from datetime import UTC, datetime
from uuid import UUID

from omni_research.crawling.website_crawler import CrawlResult
from omni_research.evidence.models import CrawlRunRecord, EvidenceRecord
from omni_research.storage.database import Database

DEFAULT_PAGE_LIMIT: int = 50
MAX_PAGE_LIMIT: int = 200
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class StorageError(Exception):
    """Base exception raised by EvidenceStore operations."""


class StorageIntegrityError(StorageError):
    """Raised when an evidence or crawl persistence constraint is violated."""


def _validate_pagination(limit: int, offset: int) -> tuple[int, int]:
    """Validate bounded pagination parameters."""
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_PAGE_LIMIT:
        raise ValueError(f"limit must be an integer between 1 and {MAX_PAGE_LIMIT}.")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("offset must be a non-negative integer.")
    return limit, offset


def _row_to_evidence_record(row: sqlite3.Row) -> EvidenceRecord:
    """Reconstruct and strictly validate an EvidenceRecord from a SQLite row."""
    return EvidenceRecord.model_validate(
        {
            "evidence_id": UUID(row["evidence_id"]),
            "crawl_id": row["crawl_id"],
            "requested_url": row["requested_url"],
            "final_url": row["final_url"],
            "page_title": row["page_title"],
            "meta_description": row["meta_description"],
            "headings": json.loads(row["headings_json"]),
            "extracted_text": row["extracted_text"],
            "links": json.loads(row["links_json"]),
            "http_status": row["http_status"],
            "crawl_depth": row["crawl_depth"],
            "parent_url": row["parent_url"],
            "retrieved_at": datetime.fromisoformat(row["retrieved_at"]),
            "word_count": row["word_count"],
            "extraction_warnings": json.loads(row["extraction_warnings_json"]),
            "content_sha256": row["content_sha256"],
        }
    )


def _row_to_crawl_run_record(row: sqlite3.Row) -> CrawlRunRecord:
    """Reconstruct and strictly validate a CrawlRunRecord from a SQLite row."""
    return CrawlRunRecord.model_validate(
        {
            "crawl_id": row["crawl_id"],
            "start_url": row["start_url"],
            "user_agent": row["user_agent"],
            "started_at": datetime.fromisoformat(row["started_at"]),
            "finished_at": datetime.fromisoformat(row["finished_at"]),
            "pages_attempted": row["pages_attempted"],
            "pages_crawled": row["pages_crawled"],
            "pages_failed": row["pages_failed"],
            "pages_skipped_by_robots": row["pages_skipped_by_robots"],
            "pages_skipped_by_url_policy": row["pages_skipped_by_url_policy"],
            "duplicate_links_count": row["duplicate_links_count"],
            "rejected_links_count": row["rejected_links_count"],
            "total_extracted_words": row["total_extracted_words"],
            "applied_delay_seconds": row["applied_delay_seconds"],
            "limit_reached": bool(row["limit_reached"]),
            "failures": json.loads(row["failures_json"]),
            "created_at": datetime.fromisoformat(row["created_at"]),
        }
    )


class EvidenceStore:
    """Repository for atomic persistence and retrieval of EvidenceRecord objects."""

    def __init__(self, database: Database) -> None:
        self._db: Database = database

    def _insert_evidence_in_tx(
        self,
        conn: sqlite3.Connection,
        record: EvidenceRecord,
    ) -> EvidenceRecord:
        """Insert an EvidenceRecord inside an active transaction, honoring idempotency."""
        if record.crawl_id is not None:
            existing_crawl_dup = conn.execute(
                """
                SELECT * FROM evidence_records
                WHERE crawl_id = ? AND final_url = ? AND content_sha256 = ?
                LIMIT 1
                """,
                (record.crawl_id, record.final_url, record.content_sha256),
            ).fetchone()
            if existing_crawl_dup is not None:
                return _row_to_evidence_record(existing_crawl_dup)

        existing_by_id = conn.execute(
            "SELECT * FROM evidence_records WHERE evidence_id = ? LIMIT 1",
            (str(record.evidence_id),),
        ).fetchone()
        if existing_by_id is not None:
            same_content = (
                existing_by_id["final_url"] == record.final_url
                and existing_by_id["content_sha256"] == record.content_sha256
                and existing_by_id["crawl_id"] == record.crawl_id
            )
            if same_content:
                return _row_to_evidence_record(existing_by_id)
            raise StorageIntegrityError(
                f"Evidence ID '{record.evidence_id}' already exists with different content."
            )

        created_at_iso = datetime.now(UTC).isoformat()
        try:
            conn.execute(
                """
                INSERT INTO evidence_records (
                    evidence_id,
                    crawl_id,
                    requested_url,
                    final_url,
                    page_title,
                    meta_description,
                    headings_json,
                    extracted_text,
                    links_json,
                    http_status,
                    crawl_depth,
                    parent_url,
                    retrieved_at,
                    word_count,
                    extraction_warnings_json,
                    content_sha256,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record.evidence_id),
                    record.crawl_id,
                    record.requested_url,
                    record.final_url,
                    record.page_title,
                    record.meta_description,
                    json.dumps([heading.model_dump() for heading in record.headings]),
                    record.extracted_text,
                    json.dumps([link.model_dump() for link in record.links]),
                    record.http_status,
                    record.crawl_depth,
                    record.parent_url,
                    record.retrieved_at.isoformat(),
                    record.word_count,
                    json.dumps(record.extraction_warnings),
                    record.content_sha256,
                    created_at_iso,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise StorageIntegrityError(
                f"Database integrity constraint failed for evidence '{record.evidence_id}': {exc}"
            ) from exc

        return record

    def _insert_crawl_run_in_tx(
        self,
        conn: sqlite3.Connection,
        run_record: CrawlRunRecord,
    ) -> CrawlRunRecord:
        """Insert a CrawlRunRecord inside an active transaction."""
        existing = conn.execute(
            "SELECT * FROM crawl_runs WHERE crawl_id = ? LIMIT 1",
            (run_record.crawl_id,),
        ).fetchone()
        if existing is not None:
            if existing["start_url"] == run_record.start_url:
                return _row_to_crawl_run_record(existing)
            raise StorageIntegrityError(
                f"Crawl ID '{run_record.crawl_id}' already exists for a different start_url."
            )

        try:
            conn.execute(
                """
                INSERT INTO crawl_runs (
                    crawl_id,
                    start_url,
                    user_agent,
                    started_at,
                    finished_at,
                    pages_attempted,
                    pages_crawled,
                    pages_failed,
                    pages_skipped_by_robots,
                    pages_skipped_by_url_policy,
                    duplicate_links_count,
                    rejected_links_count,
                    total_extracted_words,
                    applied_delay_seconds,
                    limit_reached,
                    failures_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_record.crawl_id,
                    run_record.start_url,
                    run_record.user_agent,
                    run_record.started_at.isoformat(),
                    run_record.finished_at.isoformat(),
                    run_record.pages_attempted,
                    run_record.pages_crawled,
                    run_record.pages_failed,
                    run_record.pages_skipped_by_robots,
                    run_record.pages_skipped_by_url_policy,
                    run_record.duplicate_links_count,
                    run_record.rejected_links_count,
                    run_record.total_extracted_words,
                    run_record.applied_delay_seconds,
                    1 if run_record.limit_reached else 0,
                    json.dumps(
                        [failure.model_dump(mode="json") for failure in run_record.failures]
                    ),
                    run_record.created_at.isoformat(),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise StorageIntegrityError(
                f"Database integrity constraint failed for crawl '{run_record.crawl_id}': {exc}"
            ) from exc

        return run_record

    def save_crawl_result(
        self,
        crawl_result: CrawlResult,
        *,
        crawl_id: str | None = None,
    ) -> CrawlRunRecord:
        """Atomically persist a CrawlResult and all converted EvidenceRecord items."""
        run_record = CrawlRunRecord.from_crawl_result(crawl_result, crawl_id=crawl_id)
        evidence_records = [
            EvidenceRecord.from_crawled_page(page, crawl_id=run_record.crawl_id)
            for page in crawl_result.pages
        ]

        with self._db.transaction() as conn:
            stored_run = self._insert_crawl_run_in_tx(conn, run_record)
            for record in evidence_records:
                self._insert_evidence_in_tx(conn, record)

        return stored_run

    def save_evidence(self, evidence_record: EvidenceRecord) -> EvidenceRecord:
        """Persist a single validated EvidenceRecord inside a transaction."""
        validated = EvidenceRecord.model_validate(evidence_record)
        with self._db.transaction() as conn:
            return self._insert_evidence_in_tx(conn, validated)

    def get_evidence(self, evidence_id: UUID | str) -> EvidenceRecord | None:
        """Retrieve a single EvidenceRecord by UUID, or None if not found."""
        try:
            normalized_id = str(UUID(str(evidence_id)))
        except ValueError as exc:
            raise ValueError(f"Invalid evidence_id UUID: '{evidence_id}'.") from exc

        with self._db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM evidence_records WHERE evidence_id = ? LIMIT 1",
                (normalized_id,),
            ).fetchone()
            return _row_to_evidence_record(row) if row is not None else None

    def list_evidence(
        self,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> list[EvidenceRecord]:
        """List stored EvidenceRecord objects with deterministic ordering and pagination."""
        bounded_limit, bounded_offset = _validate_pagination(limit, offset)
        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM evidence_records
                ORDER BY retrieved_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (bounded_limit, bounded_offset),
            ).fetchall()
            return [_row_to_evidence_record(row) for row in rows]

    def find_by_content_hash(
        self,
        content_sha256: str,
        *,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> list[EvidenceRecord]:
        """Find all stored EvidenceRecord entries matching a SHA-256 content hash."""
        normalized_hash = content_sha256.strip().lower()
        if not _SHA256_HEX_RE.match(normalized_hash):
            raise ValueError("content_sha256 must be a valid 64-character hex digest.")
        bounded_limit, bounded_offset = _validate_pagination(limit, offset)

        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM evidence_records
                WHERE content_sha256 = ?
                ORDER BY retrieved_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (normalized_hash, bounded_limit, bounded_offset),
            ).fetchall()
            return [_row_to_evidence_record(row) for row in rows]

    def get_crawl_run(self, crawl_id: str) -> CrawlRunRecord | None:
        """Retrieve a stored CrawlRunRecord by crawl_id, or None if absent."""
        stripped_id = crawl_id.strip()
        if not stripped_id:
            raise ValueError("crawl_id must not be blank.")

        with self._db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM crawl_runs WHERE crawl_id = ? LIMIT 1",
                (stripped_id,),
            ).fetchone()
            return _row_to_crawl_run_record(row) if row is not None else None

    def list_evidence_for_crawl(
        self,
        crawl_id: str,
        *,
        limit: int = MAX_PAGE_LIMIT,
        offset: int = 0,
    ) -> list[EvidenceRecord]:
        """List all EvidenceRecord items belonging to a specific crawl session."""
        stripped_id = crawl_id.strip()
        if not stripped_id:
            raise ValueError("crawl_id must not be blank.")
        bounded_limit, bounded_offset = _validate_pagination(limit, offset)

        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM evidence_records
                WHERE crawl_id = ?
                ORDER BY crawl_depth ASC, rowid ASC
                LIMIT ? OFFSET ?
                """,
                (stripped_id, bounded_limit, bounded_offset),
            ).fetchall()
            return [_row_to_evidence_record(row) for row in rows]
