"""SQLite storage for LLM configurations, parsed runs, score reports, and script artifacts.

This module is the platform's single persistence layer. It is pure Python
and has no UI imports, so it can be used and tested on its own.

Tables:
    configs   - Saved experiment configs. Each row stores the full
                ConfigRecord as JSON plus searchable metadata (model,
                task type, status, author, notes). Configs with identical
                functional settings share a fingerprint and are rejected
                as duplicates. An optional display name (e.g. "C1") can
                be set for citing configs in papers; renaming never
                changes the fingerprint.
    runs      - Parsed SLURM/stdout logs. A log is identified by the
                SHA-256 of its bytes, so uploading the same log for the
                same config again reuses the existing run.
    scores    - One evaluation report per run (accuracy, F1, empty and
                invalid rates). Re-scoring replaces the old report.
    artifacts - Script bundles saved when a user clicks Download: the
                generated script, requirements.txt, config.json, and
                check results. Downloading an identical script again
                keeps a single row.

Traceability:
    Together the tables link score -> run -> artifact -> config, so any
    result can be traced back to the exact script and settings that
    produced it. find_artifact_by_sha() identifies which config produced
    a script file by hashing its contents.

Behaviour:
    - init_db() creates missing tables and columns without touching
      existing rows, so older databases upgrade automatically.
    - Deleting a config also deletes its saved artifacts.
    - Timestamps are stored as UTC ISO-8601 text so they sort correctly.

Issue #10: configuration CRUD; Issue #36: runs and scores persistence;
Issue #56: script artifacts and config display names.
All public functions accept an optional ``db_path`` (or the
LLM_CONFIG_DB_PATH environment variable) for test isolation.
"""

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.schemas import ConfigRecord, config_fingerprint


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "platform.db"


def _database_path(db_path: str | Path | None = None) -> Path:
    """Find the requested database, an environment override, or the default."""
    if db_path is not None:
        return Path(db_path)
    return Path(os.environ.get("LLM_CONFIG_DB_PATH", str(DEFAULT_DB_PATH)))


def _utc_now() -> str:
    """Timestamp for sortable SQLite text columns."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _source_sha256(source_path: str | Path) -> str:
    """Hash original file bytes without loading a possibly large log into memory."""
    sha256 = hashlib.sha256()
    with open(source_path, "rb") as log_file:
        for chunk in iter(lambda: log_file.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def init_db(db_path: str | Path | None = None) -> None:
    """Create or migrate tables without deleting existing M1 configuration rows."""
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS configs (
                    config_id TEXT PRIMARY KEY,
                    config_hash TEXT UNIQUE NOT NULL,
                    model_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    run_status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    created_by TEXT,
                    notes TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    config_id TEXT REFERENCES configs(config_id),
                    source_path TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    family TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    UNIQUE (config_id, source_sha256)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scores (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            # Issue #56: generated scripts, saved when the user downloads them.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    config_id TEXT NOT NULL REFERENCES configs(config_id),
                    script_filename TEXT NOT NULL,
                    script_sha256 TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    UNIQUE (config_id, script_sha256)
                )
                """
            )
            # Display name such as "C1", kept out of payload_json.
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(configs)")
            }
            if "name" not in columns:
                conn.execute("ALTER TABLE configs ADD COLUMN name TEXT")
            if "parent_config_id" not in columns:
                conn.execute(
                    "ALTER TABLE configs ADD COLUMN parent_config_id TEXT "
                    "REFERENCES configs(config_id)"
                )


def find_by_hash(
    config_hash: str, db_path: str | Path | None = None
) -> str | None:
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        row = conn.execute(
            "SELECT config_id FROM configs WHERE config_hash = ?",
            (config_hash,),
        ).fetchone()
    return row[0] if row is not None else None


def _validate_parent_link(
    conn: sqlite3.Connection,
    config_id: str,
    parent_config_id: str | None,
) -> str | None:
    """Validate and normalize an optional parent fine-tune config link."""
    clean_parent = (parent_config_id or "").strip() or None
    if clean_parent is None:
        return None
    if clean_parent == config_id:
        raise ValueError("A configuration cannot be its own parent.")
    parent_row = conn.execute(
        "SELECT task_type FROM configs WHERE config_id = ?",
        (clean_parent,),
    ).fetchone()
    if parent_row is None:
        raise ValueError(f"Parent configuration not found: {clean_parent}")
    if parent_row[0] != "fine_tune":
        raise ValueError(
            f"Parent configuration {clean_parent} must have task_type 'fine_tune', "
            f"got '{parent_row[0]}'."
        )
    return clean_parent


def insert_config(
    cfg: ConfigRecord,
    db_path: str | Path | None = None,
    *,
    parent_config_id: str | None = None,
) -> str:
    """Save cfg and return its ID; reject identical functional settings.

    The fingerprint comes from config_fingerprint in app/schemas.py.
    The source object is not modified. SQLite's UNIQUE constraint also protects
    against duplicate saves that happen at nearly the same time.
    """
    init_db(db_path)
    fingerprint = config_fingerprint(cfg)
    saved_cfg = cfg.model_copy(update={"config_hash": fingerprint}, deep=True)

    try:
        with closing(sqlite3.connect(_database_path(db_path))) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                clean_parent = _validate_parent_link(
                    conn, saved_cfg.config_id, parent_config_id
                )
                conn.execute(
                    """
                    INSERT INTO configs (
                        config_id, config_hash, model_id, task_type,
                        run_status, created_at, created_by, notes,
                        payload_json, parent_config_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        saved_cfg.config_id,
                        fingerprint,
                        saved_cfg.model_id,
                        saved_cfg.task_type,
                        saved_cfg.run_status,
                        saved_cfg.created_at,
                        saved_cfg.created_by,
                        saved_cfg.notes,
                        saved_cfg.model_dump_json(),
                        clean_parent,
                    ),
                )
    except sqlite3.IntegrityError as exc:
        existing_id = find_by_hash(fingerprint, db_path)
        if existing_id is not None:
            raise ValueError(
                f"An identical experiment config already exists "
                f"(ID: {existing_id})"
            ) from exc
        raise

    return saved_cfg.config_id


def list_configs(db_path: str | Path | None = None) -> list[dict]:
    """Return saved record metadata, sorted by created_at descending."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT config_id, config_hash, model_id, task_type,
                   run_status, created_at, created_by, notes, name,
                   parent_config_id
            FROM configs
            ORDER BY created_at DESC, config_id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_config(
    config_id: str, db_path: str | Path | None = None
) -> ConfigRecord | None:
    """Return the full saved ConfigRecord for config_id if present."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        row = conn.execute(
            "SELECT payload_json FROM configs WHERE config_id = ?",
            (config_id,),
        ).fetchone()
    if row is None:
        return None
    return ConfigRecord.model_validate_json(row[0])


def rename_config(
    config_id: str, name: str | None, db_path: str | Path | None = None
) -> str | None:
    """Set a display name such as "C1"; a blank name clears it.

    The name is not part of payload_json, so renaming never changes the
    fingerprint. Names are unique (case-insensitive) so they can be cited.
    """
    init_db(db_path)
    clean = (name or "").strip() or None

    with closing(sqlite3.connect(_database_path(db_path))) as conn, conn:
        if conn.execute(
            "SELECT 1 FROM configs WHERE config_id = ?", (config_id,)
        ).fetchone() is None:
            raise ValueError(f"Configuration not found: {config_id}")
        if clean is not None:
            taken = conn.execute(
                "SELECT config_id FROM configs "
                "WHERE lower(name) = lower(?) AND config_id != ?",
                (clean, config_id),
            ).fetchone()
            if taken is not None:
                raise ValueError(
                    f'The name "{clean}" is already used by config {taken[0][:8]}'
                )
        conn.execute(
            "UPDATE configs SET name = ? WHERE config_id = ?", (clean, config_id)
        )
    return clean


def set_parent_config(
    config_id: str,
    parent_config_id: str | None,
    db_path: str | Path | None = None,
) -> None:
    """Link an inference config to its parent fine-tune config (or clear with None)."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            if conn.execute(
                "SELECT 1 FROM configs WHERE config_id = ?", (config_id,)
            ).fetchone() is None:
                raise ValueError(f"Configuration not found: {config_id}")
            clean_parent = _validate_parent_link(conn, config_id, parent_config_id)
            conn.execute(
                "UPDATE configs SET parent_config_id = ? WHERE config_id = ?",
                (clean_parent, config_id),
            )


def get_parent_config_id(
    config_id: str, db_path: str | Path | None = None
) -> str | None:
    """Return the linked parent fine-tune config_id for ``config_id``, or None."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        row = conn.execute(
            "SELECT parent_config_id FROM configs WHERE config_id = ?",
            (config_id,),
        ).fetchone()
    return row[0] if row is not None else None


def delete_config(config_id: str, db_path: str | Path | None = None) -> None:
    """Permanently remove a saved configuration by its ID."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn, conn:
        conn.execute(
            "UPDATE configs SET parent_config_id = NULL WHERE parent_config_id = ?",
            (config_id,),
        )
        conn.execute("DELETE FROM artifacts WHERE config_id = ?", (config_id,))
        conn.execute("DELETE FROM configs WHERE config_id = ?", (config_id,))


def duplicate_config(
    config_id: str, db_path: str | Path | None = None
) -> ConfigRecord:
    """Build an unsaved copy with new identity and a fresh UTC timestamp.

    The settings remain identical, so the fingerprint is cleared and the copy
    must be edited before it can be saved without triggering deduplication.
    """
    original = get_config(config_id, db_path)
    if original is None:
        raise ValueError(f"Configuration not found: {config_id}")

    return original.model_copy(
        deep=True,
        update={
            "config_id": str(uuid4()),
            "config_hash": "",
            "created_at": _utc_now(),
            "run_status": "pending",
        },
    )


# Issue #36: parsed runs and evaluation score reports.

def _decode_run(row: sqlite3.Row) -> dict:
    """Expose row metadata along with a decoded ParseResult as 'payload'."""
    record = dict(row)
    record["payload"] = json.loads(record["payload_json"])
    return record


def insert_run(
    result: dict, config_id: str | None, db_path: str | Path | None = None
) -> str:
    """Store one ParseResult and return its ID; reuse the same log/config ID.

    A byte-level SHA-256 hash identifies the log even if its path changes.
    The log must still exist when saving so its original bytes can be hashed.
    """
    init_db(db_path)
    path = str(result["source_path"])
    digest = _source_sha256(path)
    run_id = str(uuid4())

    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            if config_id is None:
                # SQLite UNIQUE allows repeated NULL values: handle unlinked logs
                # explicitly so repeated uploads of the same log reuse one run.
                existing = conn.execute(
                    "SELECT run_id FROM runs WHERE config_id IS NULL "
                    "AND source_sha256 = ? LIMIT 1",
                    (digest,),
                ).fetchone()
                if existing is not None:
                    return existing[0]
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, config_id, source_path, source_sha256,
                    family, status, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (config_id, source_sha256) DO NOTHING
                """,
                (
                    run_id,
                    config_id,
                    path,
                    digest,
                    result["family"],
                    result["status"],
                    _utc_now(),
                    json.dumps(result),
                ),
            )
            row = conn.execute(
                """
                SELECT run_id FROM runs
                WHERE config_id IS ? AND source_sha256 = ?
                ORDER BY created_at DESC, run_id DESC LIMIT 1
                """,
                (config_id, digest),
            ).fetchone()
    return row[0] if row is not None else run_id


def get_run(run_id: str, db_path: str | Path | None = None) -> dict | None:
    """Retrieve one run with its stored ParseResult under the 'payload' key."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    return _decode_run(row) if row is not None else None


def list_runs(
    config_id: str | None = None, db_path: str | Path | None = None
) -> list[dict]:
    """List runs newest first, optionally restricted to a saved config."""
    init_db(db_path)
    sql = "SELECT * FROM runs"
    args: tuple = ()
    if config_id is not None:
        sql += " WHERE config_id = ?"
        args = (config_id,)
    sql += " ORDER BY created_at DESC, run_id DESC"
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, args).fetchall()
    return [_decode_run(row) for row in rows]


def upsert_score(
    run_id: str, report: dict, db_path: str | Path | None = None
) -> None:
    """Insert or replace a run's single ScoreReport, keeping one score row."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute(
                """
                INSERT INTO scores (run_id, created_at, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    created_at = excluded.created_at,
                    payload_json = excluded.payload_json
                """,
                (run_id, _utc_now(), json.dumps(report)),
            )


def get_score(
    run_id: str, db_path: str | Path | None = None
) -> dict | None:
    """Return the stored ScoreReport or None when a run is not yet scored."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        row = conn.execute(
            "SELECT payload_json FROM scores WHERE run_id = ?", (run_id,)
        ).fetchone()
    return json.loads(row[0]) if row is not None else None


def list_scores_for_config(
    config_id: str, db_path: str | Path | None = None
) -> list[dict]:
    """Return score history for a config, newest score first."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT s.run_id, r.config_id, r.source_path, r.family, r.status,
                   s.created_at, s.payload_json
            FROM scores AS s
            JOIN runs AS r ON r.run_id = s.run_id
            WHERE r.config_id = ?
            ORDER BY s.created_at DESC, s.run_id DESC
            """,
            (config_id,),
        ).fetchall()
    return [dict(row, report=json.loads(row["payload_json"])) for row in rows]


# Issue #56: generated script bundles, saved on Download.

def _decode_artifact(row: sqlite3.Row) -> dict:
    """Expose row metadata along with a decoded GenerationResult as 'payload'."""
    record = dict(row)
    record["payload"] = json.loads(record["payload_json"])
    return record


def insert_artifact(result: dict, db_path: str | Path | None = None) -> str:
    """Store one downloaded GenerationResult and return its ID.

    The config must already be saved. Downloading the same script again for
    the same config reuses the existing row.
    """
    init_db(db_path)
    config_id = result["config_id"]
    artifact_id = str(uuid4())

    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            exists = conn.execute(
                "SELECT 1 FROM configs WHERE config_id = ?", (config_id,)
            ).fetchone()
            if exists is None:
                raise ValueError(
                    f"Configuration not saved: {config_id}. "
                    "Save the config before storing its generated script."
                )
            conn.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, config_id, script_filename, script_sha256,
                    task_type, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (config_id, script_sha256) DO NOTHING
                """,
                (
                    artifact_id,
                    config_id,
                    result["script_filename"],
                    result["script_sha256"],
                    result["task_type"],
                    _utc_now(),
                    json.dumps(result),
                ),
            )
            row = conn.execute(
                "SELECT artifact_id FROM artifacts "
                "WHERE config_id = ? AND script_sha256 = ?",
                (config_id, result["script_sha256"]),
            ).fetchone()
    return row[0] if row is not None else artifact_id


def get_artifact(
    artifact_id: str, db_path: str | Path | None = None
) -> dict | None:
    """Return one stored artifact with its GenerationResult under 'payload'."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
        ).fetchone()
    return _decode_artifact(row) if row is not None else None


def list_artifacts(
    config_id: str, db_path: str | Path | None = None
) -> list[dict]:
    """List the scripts downloaded for a config, newest first."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM artifacts WHERE config_id = ?
            ORDER BY created_at DESC, artifact_id DESC
            """,
            (config_id,),
        ).fetchall()
    return [_decode_artifact(row) for row in rows]


def find_artifact_by_sha(
    script_sha256: str, db_path: str | Path | None = None
) -> dict | None:
    """Find which saved config produced a script, given the script's SHA-256."""
    init_db(db_path)
    with closing(sqlite3.connect(_database_path(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT * FROM artifacts WHERE script_sha256 = ?
            ORDER BY created_at DESC, artifact_id DESC LIMIT 1
            """,
            (script_sha256.lower(),),
        ).fetchone()
    return _decode_artifact(row) if row is not None else None