"""Gap tests for app/store.py: migrations, duplicates, parent links, runs, scores, artifacts.

Every test uses a tmp_path database; LLM_CONFIG_DB_PATH is redirected so the
real data/platform.db is never touched.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

import pytest

import app.store as store
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord, config_fingerprint


@pytest.fixture(autouse=True)
def isolated_env_db(tmp_path, monkeypatch):
    """Point the implicit DB path at tmp_path so a forgotten db_path is harmless."""
    monkeypatch.setenv("LLM_CONFIG_DB_PATH", str(tmp_path / "env-default.db"))


@pytest.fixture
def db(tmp_path):
    return tmp_path / "gap.db"


def cfg(model=MISTRAL_ID, task="inference", **overrides) -> ConfigRecord:
    payload = defaults_for(model, task)
    for dotted, value in overrides.items():
        node = payload
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return ConfigRecord(**payload)


def parse_result(path: Path, family="inference", status="success", **extra) -> dict:
    return {
        "source_path": str(path), "family": family, "status": status,
        "script": None, "model_id": None, "scenario": f"{family}_{status}",
        "phases": [], "failed_phase": None, "output_format": None,
        "started_at": None, "finished_at": None, "duration_seconds": None,
        "progress": {}, "errors": [], "warnings": [], "evidence": [], "notes": [],
        **extra,
    }


def log_file(tmp_path: Path, name: str, content: bytes = b"log\r\n") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def gen_result(config_id: str, code: str = "print(1)", filename="inference_x_abcd1234.py") -> dict:
    return {
        "config_id": config_id, "script_filename": filename,
        "script_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "task_type": "inference", "script_code": code,
    }


# ----------------------------------------------------------- init / paths


def test_env_var_selects_the_database(tmp_path, monkeypatch):
    target = tmp_path / "sub" / "dir" / "via-env.db"
    monkeypatch.setenv("LLM_CONFIG_DB_PATH", str(target))
    store.insert_config(cfg())
    assert target.exists()
    assert len(store.list_configs()) == 1


def test_explicit_db_path_beats_env_var(tmp_path, db):
    store.insert_config(cfg(), db)
    assert store.list_configs(db) and not store.list_configs()


def test_init_db_creates_parent_directories_and_is_idempotent(tmp_path):
    path = tmp_path / "a" / "b" / "c.db"
    store.init_db(path)
    store.init_db(path)
    with sqlite3.connect(path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"configs", "runs", "scores", "artifacts"} <= tables


def test_init_db_migrates_legacy_schema_and_keeps_rows(tmp_path):
    path = tmp_path / "legacy.db"
    legacy = cfg()
    with sqlite3.connect(path) as conn:
        conn.execute(
            """CREATE TABLE configs (
                config_id TEXT PRIMARY KEY, config_hash TEXT UNIQUE NOT NULL,
                model_id TEXT NOT NULL, task_type TEXT NOT NULL,
                run_status TEXT NOT NULL DEFAULT 'pending', created_at TEXT NOT NULL,
                created_by TEXT, notes TEXT, payload_json TEXT NOT NULL)"""
        )
        conn.execute(
            "INSERT INTO configs VALUES (?,?,?,?,?,?,?,?,?)",
            (legacy.config_id, config_fingerprint(legacy), legacy.model_id, legacy.task_type,
             "pending", legacy.created_at, None, None, legacy.model_dump_json()),
        )
    store.init_db(path)
    rows = store.list_configs(path)
    assert [r["config_id"] for r in rows] == [legacy.config_id]
    assert rows[0]["name"] is None and rows[0]["parent_config_id"] is None
    assert store.get_config(legacy.config_id, path).config_id == legacy.config_id
    store.rename_config(legacy.config_id, "C1", path)  # new column usable


def test_unwritable_database_location_raises(tmp_path):
    folder = tmp_path / "is_a_dir.db"
    folder.mkdir()
    with pytest.raises(sqlite3.Error):
        store.init_db(folder)


# ---------------------------------------------------------------- configs


def test_insert_returns_id_and_does_not_mutate_source(db):
    config = cfg()
    assert config.config_hash == ""
    cid = store.insert_config(config, db)
    assert cid == config.config_id
    assert config.config_hash == ""  # source untouched
    assert store.get_config(cid, db).config_hash == config_fingerprint(config)


def test_get_config_roundtrip_preserves_every_section(db):
    config = cfg(DEEPSEEK_ID, "fine_tune", notes=None)
    store.insert_config(config, db)
    loaded = store.get_config(config.config_id, db)
    assert loaded.model_dump(exclude={"config_hash"}) == config.model_dump(exclude={"config_hash"})
    assert loaded.b.pad_token == config.b.pad_token  # non-ASCII token survives


def test_get_config_unknown_id_returns_none(db):
    assert store.get_config("does-not-exist", db) is None


def test_bookkeeping_only_changes_are_duplicates(db):
    first = cfg()
    store.insert_config(first, db)
    twin = first.model_copy(deep=True, update={
        "config_id": "another-id", "created_by": "someone", "notes": "different note",
        "run_status": "running",
    })
    with pytest.raises(ValueError, match="identical experiment config"):
        store.insert_config(twin, db)
    assert len(store.list_configs(db)) == 1


def test_duplicate_error_mentions_existing_id(db):
    first = cfg()
    store.insert_config(first, db)
    with pytest.raises(ValueError) as err:
        store.insert_config(cfg(), db)
    assert first.config_id in str(err.value)


def test_functional_change_is_not_a_duplicate(db):
    store.insert_config(cfg(), db)
    store.insert_config(cfg(**{"f.temperature": 0.5}), db)
    store.insert_config(cfg(**{"p.system_prompt": "other"}), db)
    assert len(store.list_configs(db)) == 3


def test_blank_adapter_path_hashes_like_unset(db):
    a = cfg()
    b = cfg(**{"a.adapter_path": "   "})
    assert config_fingerprint(a) == config_fingerprint(b)
    store.insert_config(a, db)
    with pytest.raises(ValueError):
        store.insert_config(b, db)
    c = cfg(**{"a.adapter_path": "adapters/run1"})
    assert config_fingerprint(c) != config_fingerprint(a)
    store.insert_config(c, db)


def test_same_config_id_twice_raises_integrity_error(db):
    first = cfg()
    store.insert_config(first, db)
    changed = first.model_copy(deep=True)
    changed.f.temperature = 0.9
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_config(changed, db)


def test_list_configs_newest_first_with_expected_columns(db):
    old = cfg().model_copy(update={"created_at": "2025-01-01T00:00:00Z"})
    new = cfg(**{"f.temperature": 0.4}).model_copy(update={"created_at": "2026-01-01T00:00:00Z"})
    store.insert_config(old, db)
    store.insert_config(new, db)
    rows = store.list_configs(db)
    assert [r["config_id"] for r in rows] == [new.config_id, old.config_id]
    assert set(rows[0]) == {
        "config_id", "config_hash", "model_id", "task_type", "run_status",
        "created_at", "created_by", "notes", "name", "parent_config_id",
    }


def test_list_configs_empty_database(db):
    assert store.list_configs(db) == []


def test_find_by_hash(db):
    config = cfg()
    store.insert_config(config, db)
    assert store.find_by_hash(config_fingerprint(config), db) == config.config_id
    assert store.find_by_hash("sha256:nothing", db) is None


def test_concurrent_identical_inserts_store_exactly_one(db):
    store.init_db(db)
    results: list[object] = []

    def worker():
        try:
            results.append(store.insert_config(cfg(), db))
        except Exception as exc:  # noqa: BLE001 - collected for the assertion
            results.append(exc)

    # Different config_ids but the same functional settings.
    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(store.list_configs(db)) == 1
    assert sum(isinstance(r, str) for r in results) == 1
    assert all(isinstance(r, (str, ValueError)) for r in results)


# ----------------------------------------------------------------- rename


def test_rename_sets_trims_and_clears_name(db):
    config = cfg()
    store.insert_config(config, db)
    assert store.rename_config(config.config_id, "  C1  ", db) == "C1"
    assert store.list_configs(db)[0]["name"] == "C1"
    assert store.rename_config(config.config_id, "   ", db) is None
    assert store.list_configs(db)[0]["name"] is None
    assert store.rename_config(config.config_id, None, db) is None


def test_rename_does_not_change_hash(db):
    config = cfg()
    store.insert_config(config, db)
    before = store.list_configs(db)[0]["config_hash"]
    store.rename_config(config.config_id, "Baseline", db)
    assert store.list_configs(db)[0]["config_hash"] == before
    assert store.get_config(config.config_id, db).config_hash == before


def test_rename_names_are_unique_case_insensitively(db):
    a, b = cfg(), cfg(**{"f.temperature": 0.7})
    store.insert_config(a, db)
    store.insert_config(b, db)
    store.rename_config(a.config_id, "Run", db)
    with pytest.raises(ValueError, match="already used"):
        store.rename_config(b.config_id, "rUN", db)
    # Re-saving the same name on the same config is allowed.
    assert store.rename_config(a.config_id, "RUN", db) == "RUN"


def test_rename_unknown_config_raises(db):
    with pytest.raises(ValueError, match="not found"):
        store.rename_config("nope", "x", db)


# ------------------------------------------------------------ parent links


def test_parent_link_rules(db):
    ft = cfg(task="fine_tune")
    inf = cfg()
    inf2 = cfg(**{"f.temperature": 0.6})
    for c in (ft, inf, inf2):
        store.insert_config(c, db)

    store.set_parent_config(inf.config_id, ft.config_id, db)
    assert store.get_parent_config_id(inf.config_id, db) == ft.config_id
    assert store.list_configs(db)  # column exposed
    with pytest.raises(ValueError, match="own parent"):
        store.set_parent_config(inf.config_id, inf.config_id, db)
    with pytest.raises(ValueError, match="not found"):
        store.set_parent_config(inf.config_id, "ghost", db)
    with pytest.raises(ValueError, match="must have task_type 'fine_tune'"):
        store.set_parent_config(inf.config_id, inf2.config_id, db)
    with pytest.raises(ValueError, match="Configuration not found"):
        store.set_parent_config("ghost", ft.config_id, db)

    store.set_parent_config(inf.config_id, None, db)
    assert store.get_parent_config_id(inf.config_id, db) is None
    store.set_parent_config(inf.config_id, "   ", db)  # blank clears too
    assert store.get_parent_config_id(inf.config_id, db) is None


def test_failed_parent_link_leaves_previous_link_intact(db):
    ft, inf = cfg(task="fine_tune"), cfg()
    store.insert_config(ft, db)
    store.insert_config(inf, db)
    store.set_parent_config(inf.config_id, ft.config_id, db)
    with pytest.raises(ValueError):
        store.set_parent_config(inf.config_id, "ghost", db)
    assert store.get_parent_config_id(inf.config_id, db) == ft.config_id


def test_insert_with_parent_and_invalid_parent(db):
    ft, inf = cfg(task="fine_tune"), cfg()
    store.insert_config(ft, db)
    store.insert_config(inf, db, parent_config_id=ft.config_id)
    assert store.get_parent_config_id(inf.config_id, db) == ft.config_id
    other = cfg(**{"f.temperature": 0.2})
    with pytest.raises(ValueError, match="not found"):
        store.insert_config(other, db, parent_config_id="ghost")
    assert store.get_config(other.config_id, db) is None  # nothing half-saved


def test_get_parent_config_id_unknown_config(db):
    assert store.get_parent_config_id("ghost", db) is None


def test_deleting_parent_clears_child_link(db):
    ft, inf = cfg(task="fine_tune"), cfg()
    store.insert_config(ft, db)
    store.insert_config(inf, db, parent_config_id=ft.config_id)
    store.delete_config(ft.config_id, db)
    assert store.get_parent_config_id(inf.config_id, db) is None
    assert store.get_config(inf.config_id, db) is not None


# ------------------------------------------------------- delete / duplicate


def test_delete_unknown_config_is_a_noop(db):
    store.init_db(db)
    store.delete_config("ghost", db)
    assert store.list_configs(db) == []


def test_delete_removes_config_and_its_artifacts(db):
    config = cfg()
    store.insert_config(config, db)
    aid = store.insert_artifact(gen_result(config.config_id), db)
    store.delete_config(config.config_id, db)
    assert store.get_config(config.config_id, db) is None
    assert store.get_artifact(aid, db) is None
    assert store.list_artifacts(config.config_id, db) == []


def test_after_delete_the_same_settings_can_be_saved_again(db):
    config = cfg()
    store.insert_config(config, db)
    store.delete_config(config.config_id, db)
    again = cfg()
    assert store.insert_config(again, db) == again.config_id


def test_duplicate_config_gives_unsaved_copy_that_collides_until_edited(db):
    original = cfg()
    store.insert_config(original, db)
    copy = store.duplicate_config(original.config_id, db)
    assert copy.config_id != original.config_id
    assert copy.config_hash == "" and copy.run_status == "pending"
    assert copy.created_at.endswith("Z")
    assert copy.model_dump(exclude={"config_id", "config_hash", "created_at"}) == original.model_dump(
        exclude={"config_id", "config_hash", "created_at"}
    )
    with pytest.raises(ValueError, match="identical"):
        store.insert_config(copy, db)
    copy.f.temperature = 0.33
    store.insert_config(copy, db)
    assert len(store.list_configs(db)) == 2


def test_duplicate_does_not_alias_original_nested_objects(db):
    original = cfg()
    store.insert_config(original, db)
    copy = store.duplicate_config(original.config_id, db)
    copy.c.label_values.append("Extra")
    assert "Extra" not in store.get_config(original.config_id, db).c.label_values


def test_duplicate_unknown_config_raises(db):
    with pytest.raises(ValueError, match="not found"):
        store.duplicate_config("ghost", db)


def test_duplicate_resets_run_status(db):
    original = cfg(run_status="success")
    store.insert_config(original, db)
    assert store.duplicate_config(original.config_id, db).run_status == "pending"


# -------------------------------------------------------------------- runs


def test_run_dedupe_per_config_and_bytes(tmp_path, db):
    config_a, config_b = cfg(), cfg(**{"f.temperature": 0.5})
    store.insert_config(config_a, db)
    store.insert_config(config_b, db)
    log = log_file(tmp_path, "a.log")
    copy_of_log = log_file(tmp_path, "copy.log")  # same bytes, other path

    r1 = store.insert_run(parse_result(log), config_a.config_id, db)
    r2 = store.insert_run(parse_result(copy_of_log), config_a.config_id, db)
    r3 = store.insert_run(parse_result(log), config_b.config_id, db)
    assert r1 == r2
    assert r3 != r1
    assert len(store.list_runs(db_path=db)) == 2
    assert len(store.list_runs(config_a.config_id, db)) == 1


def test_changed_bytes_make_a_new_run(tmp_path, db):
    config = cfg()
    store.insert_config(config, db)
    log = log_file(tmp_path, "a.log", b"one")
    r1 = store.insert_run(parse_result(log), config.config_id, db)
    log.write_bytes(b"two")
    r2 = store.insert_run(parse_result(log), config.config_id, db)
    assert r1 != r2
    assert {r["run_id"] for r in store.list_runs(config.config_id, db)} == {r1, r2}


def test_unlinked_runs_dedupe_by_bytes(tmp_path, db):
    log = log_file(tmp_path, "a.log")
    assert store.insert_run(parse_result(log), None, db) == store.insert_run(parse_result(log), None, db)
    other = log_file(tmp_path, "b.log", b"different")
    assert store.insert_run(parse_result(other), None, db) != store.insert_run(parse_result(log), None, db)
    assert len(store.list_runs(db_path=db)) == 2


def test_linked_and_unlinked_run_of_same_bytes_are_separate(tmp_path, db):
    config = cfg()
    store.insert_config(config, db)
    log = log_file(tmp_path, "a.log")
    linked = store.insert_run(parse_result(log), config.config_id, db)
    unlinked = store.insert_run(parse_result(log), None, db)
    assert linked != unlinked


def test_insert_run_for_missing_log_file_raises(tmp_path, db):
    with pytest.raises(OSError):
        store.insert_run(parse_result(tmp_path / "gone.log"), None, db)
    assert store.list_runs(db_path=db) == []


def test_insert_run_for_unknown_config_violates_foreign_key(tmp_path, db):
    log = log_file(tmp_path, "a.log")
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_run(parse_result(log), "ghost-config", db)
    assert store.list_runs(db_path=db) == []


def test_run_payload_roundtrip_and_columns(tmp_path, db):
    log = log_file(tmp_path, "a.log", b"abc")
    result = parse_result(log, family="fine_tune", status="error", notes=["n"], extra_key=1)
    rid = store.insert_run(result, None, db)
    run = store.get_run(rid, db)
    assert run["payload"] == result
    assert run["family"] == "fine_tune" and run["status"] == "error"
    assert run["source_sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert run["config_id"] is None
    assert store.get_run("ghost", db) is None


def test_list_runs_filters_by_config(tmp_path, db):
    config = cfg()
    store.insert_config(config, db)
    store.insert_run(parse_result(log_file(tmp_path, "a.log", b"1")), config.config_id, db)
    store.insert_run(parse_result(log_file(tmp_path, "b.log", b"2")), None, db)
    assert len(store.list_runs(db_path=db)) == 2
    assert len(store.list_runs(config.config_id, db)) == 1
    assert store.list_runs("ghost", db) == []


def test_large_log_is_hashed_in_chunks(tmp_path, db):
    data = b"x" * (3 * 1024 * 1024 + 17)
    log = log_file(tmp_path, "big.log", data)
    rid = store.insert_run(parse_result(log), None, db)
    assert store.get_run(rid, db)["source_sha256"] == hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ scores


def test_score_upsert_replaces_and_get_returns_latest(tmp_path, db):
    rid = store.insert_run(parse_result(log_file(tmp_path, "a.log")), None, db)
    assert store.get_score(rid, db) is None
    store.upsert_score(rid, {"accuracy": 0.5}, db)
    store.upsert_score(rid, {"accuracy": 0.9, "extra": [1, 2]}, db)
    assert store.get_score(rid, db) == {"accuracy": 0.9, "extra": [1, 2]}
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 1


def test_score_for_unknown_run_violates_foreign_key(db):
    with pytest.raises(sqlite3.IntegrityError):
        store.upsert_score("ghost", {"accuracy": 1}, db)


def test_list_scores_for_config_only_scored_runs_newest_first(tmp_path, db):
    config = cfg()
    store.insert_config(config, db)
    r1 = store.insert_run(parse_result(log_file(tmp_path, "1.log", b"1")), config.config_id, db)
    r2 = store.insert_run(parse_result(log_file(tmp_path, "2.log", b"2")), config.config_id, db)
    store.insert_run(parse_result(log_file(tmp_path, "3.log", b"3")), config.config_id, db)  # unscored
    store.upsert_score(r1, {"accuracy": 0.1}, db)
    store.upsert_score(r2, {"accuracy": 0.2}, db)
    history = store.list_scores_for_config(config.config_id, db)
    assert [h["run_id"] for h in history] == [r2, r1]
    assert history[0]["report"] == {"accuracy": 0.2}
    assert {"run_id", "config_id", "source_path", "family", "status", "created_at", "report"} <= set(history[0])
    assert store.list_scores_for_config("ghost", db) == []


def test_real_score_report_roundtrips_through_the_store(tmp_path, db):
    from app.scoring import score_verdicts

    report = score_verdicts(
        [{"index": 0, "raw": "True", "parsed": "True", "kind": "exact"}], ["True", "False"],
        marker="m", labels=["True", "False", "Conflicting"], source="parsed",
    )
    rid = store.insert_run(parse_result(log_file(tmp_path, "a.log")), None, db)
    store.upsert_score(rid, report, db)
    assert store.get_score(rid, db) == report


# --------------------------------------------------------------- artifacts


def test_artifact_requires_a_saved_config(db):
    with pytest.raises(ValueError, match="not saved"):
        store.insert_artifact(gen_result("ghost"), db)


def test_artifact_dedupe_and_distinct_scripts(db):
    config = cfg()
    store.insert_config(config, db)
    a1 = store.insert_artifact(gen_result(config.config_id, "print(1)"), db)
    a2 = store.insert_artifact(gen_result(config.config_id, "print(1)"), db)
    a3 = store.insert_artifact(gen_result(config.config_id, "print(2)"), db)
    assert a1 == a2 and a3 != a1
    assert {a["artifact_id"] for a in store.list_artifacts(config.config_id, db)} == {a1, a3}


def test_same_script_for_two_configs_is_two_artifacts(db):
    a, b = cfg(), cfg(**{"f.temperature": 0.8})
    store.insert_config(a, db)
    store.insert_config(b, db)
    x = store.insert_artifact(gen_result(a.config_id), db)
    y = store.insert_artifact(gen_result(b.config_id), db)
    assert x != y


def test_find_artifact_by_sha_is_case_insensitive_and_returns_latest(db):
    config = cfg()
    store.insert_config(config, db)
    result = gen_result(config.config_id)
    aid = store.insert_artifact(result, db)
    found = store.find_artifact_by_sha(result["script_sha256"].upper(), db)
    assert found["artifact_id"] == aid and found["config_id"] == config.config_id
    assert found["payload"]["script_code"] == "print(1)"
    assert store.find_artifact_by_sha("0" * 64, db) is None


def test_get_artifact_unknown_and_list_for_unknown_config(db):
    assert store.get_artifact("ghost", db) is None
    assert store.list_artifacts("ghost", db) == []


def test_artifact_payload_survives_non_ascii_code(db):
    config = cfg()
    store.insert_config(config, db)
    code = "# café ｜ token\nprint('ok')\n"
    aid = store.insert_artifact(gen_result(config.config_id, code), db)
    assert store.get_artifact(aid, db)["payload"]["script_code"] == code


def test_payload_json_columns_hold_valid_json(tmp_path, db):
    config = cfg()
    store.insert_config(config, db)
    with sqlite3.connect(db) as conn:
        text = conn.execute("SELECT payload_json FROM configs").fetchone()[0]
    assert json.loads(text)["config_id"] == config.config_id
