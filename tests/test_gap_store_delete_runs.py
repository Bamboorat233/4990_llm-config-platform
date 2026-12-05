"""Deleting a saved config must not leave orphaned runs and scores behind.

Found in the browser walkthrough: after deleting a config in the left drawer,
SELECT * FROM runs still contains its runs (and scores) pointing at a config_id
that no longer exists. delete_config() removes artifacts only and runs without
PRAGMA foreign_keys, so the runs.config_id REFERENCES clause is never enforced.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

import app.store as store
from app.registry import MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord


@pytest.fixture(autouse=True)
def isolated_env_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_CONFIG_DB_PATH", str(tmp_path / "env-default.db"))


def _run_result(path) -> dict:
    return {
        "source_path": str(path), "family": "inference", "status": "success",
        "script": None, "model_id": None, "scenario": "inference_success",
        "phases": [], "failed_phase": None, "output_format": None,
        "started_at": None, "finished_at": None, "duration_seconds": None,
        "progress": {}, "errors": [], "warnings": [], "evidence": [], "notes": [],
    }


def _count(db, table: str) -> int:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


@pytest.mark.xfail(
    strict=True,
    reason="BUG: store.delete_config leaves the config's runs and scores in the "
    "database as orphans (no cascade, foreign keys not enabled)",
)
def test_delete_config_removes_its_runs_and_scores(tmp_path):
    db = tmp_path / "gap.db"
    config = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    store.insert_config(config, db)
    log = tmp_path / "run.log"
    log.write_text("hello\n", encoding="utf-8")
    run_id = store.insert_run(_run_result(log), config.config_id, db)
    store.upsert_score(run_id, {"accuracy": 1.0}, db)
    assert _count(db, "runs") == 1 and _count(db, "scores") == 1

    store.delete_config(config.config_id, db)

    assert _count(db, "runs") == 0
    assert _count(db, "scores") == 0
