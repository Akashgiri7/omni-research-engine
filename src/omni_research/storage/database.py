"""Lightweight local SQLite database manager for OMNI Research Engine.

Provides explicit schema initialization, ``PRAGMA user_version`` validation,
foreign-key enforcement, and atomic transaction management using Python's
standard-library ``sqlite3`` module with zero global mutable connections.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from omni_research.core.config import Settings, get_settings

CURRENT_SCHEMA_VERSION: int = 1
DEFAULT_DB_FILENAME: str = "omni.db"
DEFAULT_SQLITE_TIMEOUT_SECONDS: float = 10.0

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS crawl_runs (
        crawl_id TEXT PRIMARY KEY,
        start_url TEXT NOT NULL,
        user_agent TEXT NOT NULL,
        started_at TEXT NOT NULL,
        finished_at TEXT NOT NULL,
        pages_attempted INTEGER NOT NULL CHECK (pages_attempted >= 0),
        pages_crawled INTEGER NOT NULL CHECK (pages_crawled >= 0),
        pages_failed INTEGER NOT NULL CHECK (pages_failed >= 0),
        pages_skipped_by_robots INTEGER NOT NULL CHECK (pages_skipped_by_robots >= 0),
        pages_skipped_by_url_policy INTEGER NOT NULL CHECK (pages_skipped_by_url_policy >= 0),
        duplicate_links_count INTEGER NOT NULL CHECK (duplicate_links_count >= 0),
        rejected_links_count INTEGER NOT NULL CHECK (rejected_links_count >= 0),
        total_extracted_words INTEGER NOT NULL CHECK (total_extracted_words >= 0),
        applied_delay_seconds REAL NOT NULL CHECK (applied_delay_seconds >= 0.0),
        limit_reached INTEGER NOT NULL CHECK (limit_reached IN (0, 1)),
        failures_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS evidence_records (
        evidence_id TEXT PRIMARY KEY,
        crawl_id TEXT REFERENCES crawl_runs(crawl_id) ON DELETE CASCADE,
        requested_url TEXT NOT NULL,
        final_url TEXT NOT NULL,
        page_title TEXT,
        meta_description TEXT,
        headings_json TEXT NOT NULL,
        extracted_text TEXT NOT NULL,
        links_json TEXT NOT NULL,
        http_status INTEGER NOT NULL CHECK (http_status >= 100 AND http_status <= 599),
        crawl_depth INTEGER NOT NULL CHECK (crawl_depth >= 0),
        parent_url TEXT,
        retrieved_at TEXT NOT NULL,
        word_count INTEGER NOT NULL CHECK (word_count >= 0),
        extraction_warnings_json TEXT NOT NULL,
        content_sha256 TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_evidence_final_url
    ON evidence_records (final_url)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_evidence_crawl_id
    ON evidence_records (crawl_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_evidence_content_sha256
    ON evidence_records (content_sha256)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_evidence_crawl_url_hash
    ON evidence_records (crawl_id, final_url, content_sha256)
    WHERE crawl_id IS NOT NULL
    """,
)


class DatabaseError(Exception):
    """Base exception raised for SQLite database errors."""


class DatabaseNotInitializedError(DatabaseError):
    """Raised when accessing a database before initialize() has been run."""


class SchemaVersionError(DatabaseError):
    """Raised when an existing database has an unsupported schema version."""


class Database:
    """Short-lived, transaction-safe SQLite database manager."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db_path: Path | str | None = None,
        timeout_seconds: float = DEFAULT_SQLITE_TIMEOUT_SECONDS,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        resolved_settings = settings if settings is not None else get_settings()
        target_path = (
            Path(db_path)
            if db_path is not None
            else resolved_settings.data_dir / DEFAULT_DB_FILENAME
        )

        self.db_path: Path = target_path
        self.timeout_seconds: float = float(timeout_seconds)

    def _open_raw_connection(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with foreign keys and low cache."""
        conn = sqlite3.connect(
            self.db_path,
            timeout=self.timeout_seconds,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(f"PRAGMA busy_timeout = {int(self.timeout_seconds * 1000)}")
        conn.execute("PRAGMA cache_size = -2000")
        return conn

    def get_schema_version(self) -> int:
        """Read PRAGMA user_version from an existing database."""
        if not self.db_path.exists():
            raise DatabaseNotInitializedError(
                f"Database file '{self.db_path}' does not exist; call initialize() first."
            )
        conn = self._open_raw_connection()
        try:
            row = conn.execute("PRAGMA user_version").fetchone()
            return int(row[0]) if row is not None else 0
        finally:
            conn.close()

    def initialize(self) -> int:
        """Create the database directory if needed and initialize/verify schema."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._open_raw_connection()
        try:
            row = conn.execute("PRAGMA user_version").fetchone()
            existing_version = int(row[0]) if row is not None else 0

            if existing_version < 0 or existing_version > CURRENT_SCHEMA_VERSION:
                raise SchemaVersionError(
                    f"Unsupported database schema version {existing_version}; "
                    f"maximum supported version is {CURRENT_SCHEMA_VERSION}."
                )

            conn.execute("BEGIN")
            try:
                for statement in _SCHEMA_STATEMENTS:
                    conn.execute(statement)
                if existing_version == 0:
                    conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

            updated_row = conn.execute("PRAGMA user_version").fetchone()
            return int(updated_row[0]) if updated_row is not None else CURRENT_SCHEMA_VERSION
        finally:
            conn.close()

    def _open_verified_connection(self) -> sqlite3.Connection:
        """Open a connection after confirming initialization and schema version."""
        if not self.db_path.exists():
            raise DatabaseNotInitializedError(
                f"Database file '{self.db_path}' does not exist; call initialize() first."
            )
        conn = self._open_raw_connection()
        try:
            row = conn.execute("PRAGMA user_version").fetchone()
            version = int(row[0]) if row is not None else 0
            if version != CURRENT_SCHEMA_VERSION:
                raise SchemaVersionError(
                    f"Unsupported or uninitialized schema version {version}; "
                    f"expected {CURRENT_SCHEMA_VERSION}."
                )
            return conn
        except Exception:
            conn.close()
            raise

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection inside an atomic BEGIN/COMMIT/ROLLBACK block."""
        conn = self._open_verified_connection()
        try:
            conn.execute("BEGIN")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a short-lived read connection and close it reliably."""
        conn = self._open_verified_connection()
        try:
            yield conn
        finally:
            conn.close()
