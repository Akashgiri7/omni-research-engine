"""Offline unit tests for structured evidence models and SQLite storage."""

import hashlib
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from omni_research.core.config import Settings
from omni_research.crawling.website_crawler import CrawledPage, CrawlFailure, CrawlResult
from omni_research.evidence.models import (
    CrawlRunRecord,
    EvidenceRecord,
    compute_content_sha256,
)
from omni_research.extraction.html_extractor import ExtractedHeading, ExtractedLink
from omni_research.storage.database import (
    CURRENT_SCHEMA_VERSION,
    Database,
    DatabaseNotInitializedError,
    SchemaVersionError,
)
from omni_research.storage.evidence_store import (
    MAX_PAGE_LIMIT,
    EvidenceStore,
    StorageIntegrityError,
)


def _sample_crawled_page(
    *,
    requested_url: str = "https://example.com/start",
    final_url: str = "https://example.com/article",
    text: str = "OMNI research verified paragraph.",
    depth: int = 1,
    parent_url: str | None = "https://example.com/",
    fetched_at: datetime | None = None,
) -> CrawledPage:
    ts = fetched_at or datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)
    return CrawledPage(
        requested_url=requested_url,
        final_url=final_url,
        page_title="Example Article",
        meta_description="Structured summary.",
        headings=[
            ExtractedHeading(level=1, text="Main Heading"),
            ExtractedHeading(level=2, text="Subheading"),
        ],
        extracted_text=text,
        extracted_links=[
            ExtractedLink(
                href="/related",
                url="https://example.com/related",
                text="Related",
                link_type="internal",
            ),
            ExtractedLink(
                href="https://source.org/paper",
                url="https://source.org/paper",
                text="External Source",
                link_type="external",
            ),
        ],
        word_count=len(text.split()),
        http_status=200,
        crawl_depth=depth,
        parent_url=parent_url,
        fetched_at=ts,
        extraction_warnings=["Minor charset notice"],
    )


def _sample_crawl_result(
    *,
    pages: list[CrawledPage] | None = None,
    failures: list[CrawlFailure] | None = None,
) -> CrawlResult:
    started = datetime(2026, 12, 5, 11, 59, 0, tzinfo=UTC)
    finished = datetime(2026, 12, 5, 12, 1, 0, tzinfo=UTC)
    actual_pages = pages if pages is not None else [_sample_crawled_page()]
    actual_failures = failures or []
    return CrawlResult(
        start_url="https://example.com/",
        user_agent="OMNIResearchBot/0.1",
        pages=actual_pages,
        failures=actual_failures,
        pages_attempted=len(actual_pages) + len(actual_failures),
        pages_crawled=len(actual_pages),
        pages_failed=len(actual_failures),
        pages_skipped_by_robots=1,
        pages_skipped_by_url_policy=0,
        duplicate_links_count=2,
        rejected_links_count=3,
        total_extracted_words=sum(p.word_count for p in actual_pages),
        applied_delay_seconds=1.5,
        started_at=started,
        finished_at=finished,
        limit_reached=False,
    )


def _init_store(tmp_path: Path) -> tuple[Database, EvidenceStore]:
    db = Database(db_path=tmp_path / "data" / "omni.db")
    db.initialize()
    return db, EvidenceStore(db)


def test_evidence_record_creation_uuid_and_sha256() -> None:
    """Verify EvidenceRecord generates UUIDv4 and deterministic UTF-8 SHA-256."""
    text = "Verified UTF-8 evidence: café — ₹100."
    expected_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    now = datetime(2026, 12, 5, 12, 30, 0, tzinfo=UTC)

    record_a = EvidenceRecord(
        requested_url="https://example.com/raw",
        final_url="https://example.com/final",
        extracted_text=text,
        http_status=200,
        retrieved_at=now,
        word_count=5,
    )
    record_b = EvidenceRecord(
        requested_url="https://example.com/raw",
        final_url="https://example.com/final",
        extracted_text=text,
        http_status=200,
        retrieved_at=now,
        word_count=5,
    )

    assert isinstance(record_a.evidence_id, UUID)
    assert record_a.evidence_id.version == 4
    assert record_a.evidence_id != record_b.evidence_id
    assert record_a.content_sha256 == expected_hash
    assert compute_content_sha256(text) == expected_hash


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"retrieved_at": datetime(2026, 12, 5, 12, 0, 0)},  # naive datetime
        {"requested_url": "   "},
        {"final_url": ""},
        {"http_status": 99},
        {"http_status": 600},
        {"crawl_depth": -1},
        {"word_count": -1},
        {"content_sha256": "0" * 64},  # mismatches extracted_text
        {"content_sha256": "not-a-sha256"},
    ],
)
def test_invalid_evidence_record_is_rejected(bad_kwargs: dict[str, object]) -> None:
    """Verify strict Pydantic validation rejects invalid EvidenceRecord fields."""
    base: dict[str, object] = {
        "requested_url": "https://example.com/a",
        "final_url": "https://example.com/b",
        "extracted_text": "Valid body text.",
        "http_status": 200,
        "retrieved_at": datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC),
        "word_count": 3,
    }
    base.update(bad_kwargs)

    with pytest.raises(ValidationError):
        EvidenceRecord(**base)  # type: ignore[arg-type]


def test_settings_and_database_init_do_not_create_directories_until_initialize(
    tmp_path: Path,
) -> None:
    """Verify neither Settings nor Database creates directories prior to initialize()."""
    data_dir = tmp_path / "lazy_omni_data"
    settings = Settings(_env_file=None, data_dir=data_dir)
    assert not data_dir.exists()

    db = Database(settings=settings)
    assert db.db_path == data_dir / "omni.db"
    assert not data_dir.exists()
    assert not db.db_path.exists()

    with pytest.raises(DatabaseNotInitializedError):
        db.get_schema_version()

    version = db.initialize()
    assert version == CURRENT_SCHEMA_VERSION
    assert data_dir.exists()
    assert db.db_path.exists()


def test_sqlite_schema_indexes_and_no_raw_html_columns(tmp_path: Path) -> None:
    """Verify tables, indexes, foreign keys, and absence of raw HTML columns."""
    db, _ = _init_store(tmp_path)

    with db.read_connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        evidence_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(evidence_records)").fetchall()
        }
        run_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(crawl_runs)").fetchall()
        }
        fk_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]

    assert {"crawl_runs", "evidence_records"}.issubset(tables)
    assert {
        "idx_evidence_final_url",
        "idx_evidence_crawl_id",
        "idx_evidence_content_sha256",
        "uq_evidence_crawl_url_hash",
    }.issubset(indexes)
    assert fk_enabled == 1
    assert "raw_html" not in evidence_cols
    assert "body" not in evidence_cols
    assert "raw_html" not in run_cols


def test_unsupported_future_schema_version_is_refused_without_reset(
    tmp_path: Path,
) -> None:
    """Verify higher PRAGMA user_version raises SchemaVersionError non-destructively."""
    db, store = _init_store(tmp_path)
    store.save_evidence(
        EvidenceRecord(
            requested_url="https://example.com/",
            final_url="https://example.com/",
            extracted_text="Keep this intact.",
            http_status=200,
            retrieved_at=datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC),
            word_count=3,
        )
    )

    conn = sqlite3.connect(db.db_path)
    try:
        conn.execute("PRAGMA user_version = 99")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(SchemaVersionError):
        db.initialize()

    with pytest.raises(SchemaVersionError):
        store.list_evidence()

    # Confirm existing data was NOT wiped.
    conn = sqlite3.connect(db.db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM evidence_records").fetchone()[0]
    finally:
        conn.close()
    assert count == 1


def test_save_and_retrieve_crawl_result_with_json_and_provenance(tmp_path: Path) -> None:
    """Verify save_crawl_result persists run stats, failures, headings, links, and URLs."""
    _, store = _init_store(tmp_path)
    failure = CrawlFailure(
        url="https://example.com/missing",
        depth=1,
        parent_url="https://example.com/",
        stage="fetch",
        error_type="FetchError",
        error_message="HTTP 404 error",
        status_code=404,
        occurred_at=datetime(2026, 12, 5, 12, 0, 30, tzinfo=UTC),
    )
    crawl_result = _sample_crawl_result(failures=[failure])

    run = store.save_crawl_result(crawl_result, crawl_id="crawl-001")
    loaded_run = store.get_crawl_run("crawl-001")
    evidence_list = store.list_evidence_for_crawl("crawl-001")

    assert isinstance(run, CrawlRunRecord)
    assert loaded_run is not None
    assert loaded_run.crawl_id == run.crawl_id == "crawl-001"
    assert loaded_run.start_url == "https://example.com/"
    assert loaded_run.pages_attempted == 2
    assert loaded_run.pages_crawled == 1
    assert loaded_run.pages_failed == 1
    assert loaded_run.pages_skipped_by_robots == 1
    assert loaded_run.duplicate_links_count == 2
    assert loaded_run.rejected_links_count == 3
    assert loaded_run.started_at == crawl_result.started_at
    assert loaded_run.finished_at == crawl_result.finished_at
    assert len(loaded_run.failures) == 1
    assert loaded_run.failures[0].status_code == 404

    assert len(evidence_list) == 1
    ev = evidence_list[0]
    assert ev.requested_url == "https://example.com/start"
    assert ev.final_url == "https://example.com/article"
    assert ev.retrieved_at == datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)
    assert [(h.level, h.text) for h in ev.headings] == [
        (1, "Main Heading"),
        (2, "Subheading"),
    ]
    assert len(ev.links) == 2
    assert ev.links[1].link_type == "external"
    assert ev.extraction_warnings == ["Minor charset notice"]

    fetched_by_id = store.get_evidence(ev.evidence_id)
    assert fetched_by_id == ev
    assert store.get_evidence("00000000-0000-4000-8000-000000000000") is None
    assert store.get_crawl_run("nonexistent-crawl") is None


def test_list_evidence_pagination_and_deterministic_ordering(tmp_path: Path) -> None:
    """Verify deterministic ordering, pagination slicing, and invalid limit rejection."""
    _, store = _init_store(tmp_path)
    base_time = datetime(2026, 12, 5, 10, 0, 0, tzinfo=UTC)

    records = [
        EvidenceRecord(
            requested_url=f"https://example.com/p{i}",
            final_url=f"https://example.com/p{i}",
            extracted_text=f"Document body {i}",
            http_status=200,
            retrieved_at=base_time + timedelta(minutes=i),
            word_count=3,
        )
        for i in range(5)
    ]
    for rec in records:
        store.save_evidence(rec)

    page1 = store.list_evidence(limit=2, offset=0)
    page2 = store.list_evidence(limit=2, offset=2)
    page3 = store.list_evidence(limit=2, offset=4)

    assert [r.final_url for r in page1] == [
        "https://example.com/p4",
        "https://example.com/p3",
    ]
    assert [r.final_url for r in page2] == [
        "https://example.com/p2",
        "https://example.com/p1",
    ]
    assert [r.final_url for r in page3] == ["https://example.com/p0"]

    with pytest.raises(ValueError):
        store.list_evidence(limit=0)
    with pytest.raises(ValueError):
        store.list_evidence(limit=MAX_PAGE_LIMIT + 1)
    with pytest.raises(ValueError):
        store.list_evidence(limit=10, offset=-1)


def test_duplicate_within_crawl_and_provenance_across_urls_and_crawls(
    tmp_path: Path,
) -> None:
    """Verify intra-crawl deduplication, distinct URL provenance, and cross-crawl history."""
    _, store = _init_store(tmp_path)
    shared_text = "Identical verified article body."
    t1 = datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 5, 13, 0, 0, tzinfo=UTC)

    # Crawl 1 has two pages with identical text at DIFFERENT final URLs, plus a duplicate.
    page_a = _sample_crawled_page(
        requested_url="https://example.com/a",
        final_url="https://example.com/a",
        text=shared_text,
        fetched_at=t1,
    )
    page_a_dup = _sample_crawled_page(
        requested_url="https://example.com/a-alias",
        final_url="https://example.com/a",
        text=shared_text,
        fetched_at=t1,
    )
    page_b = _sample_crawled_page(
        requested_url="https://example.com/b",
        final_url="https://example.com/b",
        text=shared_text,
        fetched_at=t1,
    )

    store.save_crawl_result(_sample_crawl_result(pages=[page_a, page_a_dup, page_b]), crawl_id="c1")
    # Re-saving identical evidence within same crawl is idempotent.
    store.save_evidence(EvidenceRecord.from_crawled_page(page_a, crawl_id="c1"))

    # Crawl 2 retrieves page_a again later -> separate retrieval history preserved.
    page_a_later = _sample_crawled_page(
        requested_url="https://example.com/a",
        final_url="https://example.com/a",
        text=shared_text,
        fetched_at=t2,
    )
    store.save_crawl_result(_sample_crawl_result(pages=[page_a_later]), crawl_id="c2")

    c1_records = store.list_evidence_for_crawl("c1")
    c2_records = store.list_evidence_for_crawl("c2")
    by_hash = store.find_by_content_hash(compute_content_sha256(shared_text))

    assert [r.final_url for r in c1_records] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert len(c2_records) == 1
    assert c2_records[0].retrieved_at == t2
    assert len(by_hash) == 3


def test_atomic_rollback_on_failed_crawl_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a failure mid-crawl rolls back both crawl_runs and prior evidence rows."""
    db, store = _init_store(tmp_path)
    p1 = _sample_crawled_page(final_url="https://example.com/one", text="Page one")
    p2 = _sample_crawled_page(final_url="https://example.com/two", text="Page two")
    crawl_result = _sample_crawl_result(pages=[p1, p2])

    original_insert = store._insert_evidence_in_tx
    calls = 0

    def _failing_second_insert(
        conn: sqlite3.Connection,
        record: EvidenceRecord,
    ) -> EvidenceRecord:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Simulated mid-transaction failure")
        return original_insert(conn, record)

    monkeypatch.setattr(store, "_insert_evidence_in_tx", _failing_second_insert)

    with pytest.raises(RuntimeError, match="Simulated mid-transaction failure"):
        store.save_crawl_result(crawl_result, crawl_id="crawl-atomic-fail")

    assert store.get_crawl_run("crawl-atomic-fail") is None
    assert store.list_evidence() == []
    assert db.get_schema_version() == CURRENT_SCHEMA_VERSION


def test_sql_injection_payload_treated_strictly_as_data(tmp_path: Path) -> None:
    """Verify SQL injection-like strings are stored safely via parameterized SQL."""
    _, store = _init_store(tmp_path)
    payload = "'; DROP TABLE evidence_records; --"
    record = EvidenceRecord(
        requested_url=f"https://example.com/?q={payload}",
        final_url=f"https://example.com/?q={payload}",
        page_title=payload,
        extracted_text=payload,
        http_status=200,
        retrieved_at=datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC),
        word_count=5,
    )

    store.save_evidence(record)
    loaded = store.get_evidence(record.evidence_id)

    assert loaded is not None
    assert loaded.page_title == payload
    assert loaded.extracted_text == payload
    assert store.get_crawl_run(payload) is None


def test_foreign_key_constraint_enforced_and_empty_crawl_supported(tmp_path: Path) -> None:
    """Verify FK prevents orphan crawl_id references and empty crawls save cleanly."""
    _, store = _init_store(tmp_path)

    orphan = EvidenceRecord(
        crawl_id="missing-crawl-id",
        requested_url="https://example.com/",
        final_url="https://example.com/",
        extracted_text="Orphan record.",
        http_status=200,
        retrieved_at=datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC),
        word_count=2,
    )
    with pytest.raises(StorageIntegrityError):
        store.save_evidence(orphan)

    empty_run = store.save_crawl_result(_sample_crawl_result(pages=[]), crawl_id="empty-crawl")
    assert empty_run.pages_crawled == 0
    assert store.get_crawl_run("empty-crawl") is not None
    assert store.list_evidence_for_crawl("empty-crawl") == []


def test_database_connections_close_reliably(tmp_path: Path) -> None:
    """Verify SQLite file handles are released cleanly after reads and failed writes."""
    db, store = _init_store(tmp_path)
    record = EvidenceRecord(
        requested_url="https://example.com/",
        final_url="https://example.com/",
        extracted_text="Close check.",
        http_status=200,
        retrieved_at=datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC),
        word_count=2,
    )
    store.save_evidence(record)
    assert store.get_evidence(record.evidence_id) is not None

    with pytest.raises(RuntimeError):
        with db.transaction() as conn:
            conn.execute("SELECT 1")
            raise RuntimeError("Abort")

    # On Windows, an unclosed sqlite3 handle prevents renaming/removing the file.
    renamed = db.db_path.with_name("omni_closed.db")
    db.db_path.rename(renamed)
    assert renamed.exists()
