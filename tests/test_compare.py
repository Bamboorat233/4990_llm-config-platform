"""Tests for issue #64: comparing two saved experiments.

The oracle is ``specs/interfaces.md`` section 7 (``ComparisonReport``).
Configs come from the real registry defaults and score reports from the
real ``score_verdicts``, so the tests exercise the same shapes the UI sees.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from app.compare import (
    DELTA_KEYS,
    check_comparable,
    compare_experiments,
    compare_runs,
    diff_configs,
    render_comparison_markdown,
)
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord, config_fingerprint
from app.scoring import score_verdicts
from app.store import insert_config, insert_run, upsert_score

LABELS = ["True", "False", "Conflicting"]
MARKER = "### Response: Verdict: "
REPORT_KEYS = {
    "config_a_id", "config_b_id", "same_model", "same_task_type",
    "param_diffs", "run_a", "run_b", "score_a", "score_b",
    "exact_deltas", "inclusive_deltas",
}


@pytest.fixture
def db_path(tmp_path):
    """Each test gets its own temporary database file."""
    return tmp_path / "compare.db"


def make_config(model_id: str = MISTRAL_ID, task_type: str = "inference") -> ConfigRecord:
    return ConfigRecord(**defaults_for(model_id, task_type))


def make_run(tmp_path: Path, name: str, status: str = "success") -> dict:
    """A minimal ParseResult whose log file exists, as insert_run requires."""
    log = tmp_path / name
    log.write_bytes(f"log for {name}\r\n".encode())
    return {
        "source_path": str(log),
        "script": "inferenceMistral.py",
        "model_id": None,
        "family": "inference",
        "status": status,
        "scenario": "inference_success",
        "phases": [],
        "failed_phase": None,
        "output_format": "banner",
        "started_at": None,
        "finished_at": None,
        "duration_seconds": None,
        "progress": {"records_done": 4, "records_expected": 4},
        "errors": [],
        "warnings": [],
        "evidence": [],
        "notes": [],
    }


def verdict(index: int, kind: str, parsed: str | None) -> dict:
    return {"index": index, "raw": parsed or "", "parsed": parsed, "kind": kind}


GOLD = ["True", "False", "Conflicting", "True"]


def score_a() -> dict:
    """2 exact correct, 1 recovered correct, 1 empty."""
    return score_verdicts(
        [
            verdict(0, "exact", "True"),
            verdict(1, "exact", "False"),
            verdict(2, "recovered", "Conflicting"),
            verdict(3, "empty", None),
        ],
        GOLD, marker=MARKER, labels=LABELS, source="parsed",
    )


def score_b() -> dict:
    """4 exact, all correct."""
    return score_verdicts(
        [verdict(i, "exact", label) for i, label in enumerate(GOLD)],
        GOLD, marker=MARKER, labels=LABELS, source="parsed",
    )


def score_unfinished() -> dict:
    """Only the first two records have verdicts (a terminated run)."""
    return score_verdicts(
        [verdict(0, "exact", "True"), verdict(1, "exact", "False")],
        GOLD, marker=MARKER, labels=LABELS, source="parsed",
    )


def save_pair(db_path) -> tuple[ConfigRecord, ConfigRecord]:
    """Two saved configs that differ only in temperature."""
    cfg_a = make_config()
    cfg_b = make_config()
    cfg_b.f.temperature = 0.7
    insert_config(cfg_a, db_path)
    insert_config(cfg_b, db_path)
    return cfg_a, cfg_b


# ---------------------------------------------------------------- diff_configs


def test_identical_settings_have_no_diffs():
    cfg_a, cfg_b = make_config(), make_config()
    assert config_fingerprint(cfg_a) == config_fingerprint(cfg_b)
    assert diff_configs(cfg_a, cfg_b) == []


def test_bookkeeping_fields_are_not_diffs():
    cfg_a, cfg_b = make_config(), make_config()
    cfg_b.notes = "second try"
    cfg_b.created_by = "tiziana"
    cfg_b.run_status = "success"
    # config_id and created_at already differ between the two records.
    assert cfg_a.config_id != cfg_b.config_id
    assert diff_configs(cfg_a, cfg_b) == []


def test_one_changed_setting_uses_its_field_path():
    cfg_a, cfg_b = make_config(), make_config()
    cfg_b.f.temperature = 0.7
    assert diff_configs(cfg_a, cfg_b) == [
        {"field": "f.temperature", "value_a": cfg_a.f.temperature, "value_b": 0.7}
    ]


def test_nested_fields_keep_intermediate_keys_and_lists_are_leaves():
    cfg_a = make_config(DEEPSEEK_ID, "fine_tune")
    cfg_b = make_config(DEEPSEEK_ID, "fine_tune")
    cfg_b.d.lora.r = 16
    cfg_b.d.lora.target_modules = ["q_proj", "v_proj"]
    diffs = {item["field"]: item for item in diff_configs(cfg_a, cfg_b)}
    assert set(diffs) == {"d.lora.r", "d.lora.target_modules"}
    assert diffs["d.lora.target_modules"]["value_b"] == ["q_proj", "v_proj"]
    assert isinstance(diffs["d.lora.target_modules"]["value_a"], list)


def test_optional_argument_set_in_only_one_config():
    cfg_a, cfg_b = make_config(), make_config()
    cfg_b.h = {"generate": {"top_k": 50}}
    assert diff_configs(cfg_a, cfg_b) == [
        {"field": "h.generate.top_k", "value_a": None, "value_b": 50}
    ]


def test_optional_argument_dict_value_stays_one_field():
    cfg_a, cfg_b = make_config(), make_config()
    cfg_a.h = {"load_model": {"max_memory": {"0": "20GiB"}}}
    cfg_b.h = {"load_model": {"max_memory": {"0": "40GiB"}}}
    assert diff_configs(cfg_a, cfg_b) == [
        {
            "field": "h.load_model.max_memory",
            "value_a": {"0": "20GiB"},
            "value_b": {"0": "40GiB"},
        }
    ]


def test_empty_optional_stage_adds_no_diff():
    cfg_a, cfg_b = make_config(), make_config()
    cfg_b.h = {"generate": {}}
    assert diff_configs(cfg_a, cfg_b) == []


def test_diffs_are_sorted_by_field():
    cfg_a = make_config(MISTRAL_ID, "inference")
    cfg_b = make_config(DEEPSEEK_ID, "inference")
    fields = [item["field"] for item in diff_configs(cfg_a, cfg_b)]
    assert fields == sorted(fields)
    assert "model_id" in fields and "a.model_id" in fields


# ------------------------------------------------------- compare_experiments


def test_all_eleven_keys_present_without_runs(db_path):
    cfg_a, cfg_b = save_pair(db_path)
    report = compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    assert set(report) == REPORT_KEYS
    assert report["config_a_id"] == cfg_a.config_id
    assert report["config_b_id"] == cfg_b.config_id
    assert report["same_model"] is True
    assert report["same_task_type"] is True
    assert [d["field"] for d in report["param_diffs"]] == ["f.temperature"]
    for key in ("run_a", "run_b", "score_a", "score_b", "exact_deltas", "inclusive_deltas"):
        assert report[key] is None


def test_different_model_and_task_type_are_flagged(db_path):
    cfg_a = make_config(MISTRAL_ID, "inference")
    cfg_b = make_config(DEEPSEEK_ID, "fine_tune")
    insert_config(cfg_a, db_path)
    insert_config(cfg_b, db_path)
    report = compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    assert report["same_model"] is False
    assert report["same_task_type"] is False


def test_unknown_config_raises_key_error(db_path):
    cfg_a, _ = save_pair(db_path)
    with pytest.raises(KeyError, match="missing-id"):
        compare_experiments(cfg_a.config_id, "missing-id", db_path=db_path)


def test_run_without_score_gives_no_deltas(db_path, tmp_path):
    cfg_a, cfg_b = save_pair(db_path)
    run_id_a = insert_run(make_run(tmp_path, "a.log"), cfg_a.config_id, db_path)
    upsert_score(run_id_a, score_a(), db_path)
    insert_run(make_run(tmp_path, "b.log"), cfg_b.config_id, db_path)

    report = compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    assert report["run_a"]["run_id"] == run_id_a
    assert report["run_b"] is not None
    assert report["score_a"] == score_a()
    assert report["score_b"] is None
    assert report["exact_deltas"] is None
    assert report["inclusive_deltas"] is None


def test_run_payload_is_decoded_without_raw_json(db_path, tmp_path):
    cfg_a, cfg_b = save_pair(db_path)
    insert_run(make_run(tmp_path, "a.log"), cfg_a.config_id, db_path)
    report = compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    assert "payload_json" not in report["run_a"]
    assert report["run_a"]["payload"]["family"] == "inference"
    assert report["run_a"]["config_id"] == cfg_a.config_id


def test_deltas_are_b_minus_a(db_path, tmp_path):
    cfg_a, cfg_b = save_pair(db_path)
    run_id_a = insert_run(make_run(tmp_path, "a.log"), cfg_a.config_id, db_path)
    run_id_b = insert_run(make_run(tmp_path, "b.log"), cfg_b.config_id, db_path)
    upsert_score(run_id_a, score_a(), db_path)
    upsert_score(run_id_b, score_b(), db_path)
    report = compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)

    a, b = score_a(), score_b()
    for deltas_key, block in (("exact_deltas", "exact_metrics"), ("inclusive_deltas", "inclusive_metrics")):
        deltas = report[deltas_key]
        assert list(deltas) == list(DELTA_KEYS)
        assert deltas["accuracy"] == pytest.approx(b[block]["accuracy"] - a[block]["accuracy"], abs=1e-4)
        assert deltas["macro_f1"] == pytest.approx(b[block]["macro_f1"] - a[block]["macro_f1"], abs=1e-4)
        # The two rates live only at the top level of a ScoreReport.
        assert deltas["empty_rate"] == pytest.approx(b["empty_rate"] - a["empty_rate"], abs=1e-4)
        assert deltas["invalid_rate"] == pytest.approx(b["invalid_rate"] - a["invalid_rate"], abs=1e-4)

    # A had one empty record out of four; B had none.
    assert report["exact_deltas"]["empty_rate"] == pytest.approx(-0.25)
    # Exact and inclusive differ because A's recovered verdict counts only in inclusive.
    assert report["exact_deltas"]["macro_f1"] != report["inclusive_deltas"]["macro_f1"]


def test_swapping_a_and_b_negates_deltas(db_path, tmp_path):
    cfg_a, cfg_b = save_pair(db_path)
    run_id_a = insert_run(make_run(tmp_path, "a.log"), cfg_a.config_id, db_path)
    run_id_b = insert_run(make_run(tmp_path, "b.log"), cfg_b.config_id, db_path)
    upsert_score(run_id_a, score_a(), db_path)
    upsert_score(run_id_b, score_b(), db_path)
    forward = compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    backward = compare_experiments(cfg_b.config_id, cfg_a.config_id, db_path=db_path)
    for key in DELTA_KEYS:
        assert backward["exact_deltas"][key] == pytest.approx(-forward["exact_deltas"][key])
    assert backward["param_diffs"][0]["value_a"] == forward["param_diffs"][0]["value_b"]


def test_latest_run_is_used_even_when_older_one_is_scored(db_path, tmp_path):
    cfg_a, cfg_b = save_pair(db_path)
    old_run = insert_run(make_run(tmp_path, "old.log"), cfg_a.config_id, db_path)
    upsert_score(old_run, score_a(), db_path)
    new_run = insert_run(make_run(tmp_path, "new.log"), cfg_a.config_id, db_path)

    report = compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    assert report["run_a"]["run_id"] == new_run
    assert report["score_a"] is None  # rule 4: the score of the latest run


# --------------------------------------------------------------- compare_runs


def test_compare_runs_uses_the_runs_chosen(db_path, tmp_path):
    cfg_a, cfg_b = save_pair(db_path)
    old_run = insert_run(make_run(tmp_path, "old.log"), cfg_a.config_id, db_path)
    upsert_score(old_run, score_a(), db_path)
    insert_run(make_run(tmp_path, "new.log"), cfg_a.config_id, db_path)  # latest, unscored
    run_b = insert_run(make_run(tmp_path, "b.log"), cfg_b.config_id, db_path)
    upsert_score(run_b, score_b(), db_path)

    report = compare_runs(old_run, run_b, db_path=db_path)
    assert set(report) == REPORT_KEYS
    assert report["run_a"]["run_id"] == old_run
    assert "payload_json" not in report["run_a"]
    assert report["config_a_id"] == cfg_a.config_id
    assert report["config_b_id"] == cfg_b.config_id
    assert report["score_a"] == score_a()
    assert report["exact_deltas"] is not None
    # The latest-run comparison of the same configs has no score for A.
    assert compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)["score_a"] is None


def test_compare_runs_of_the_same_config_has_no_param_diffs(db_path, tmp_path):
    cfg_a, _ = save_pair(db_path)
    first = insert_run(make_run(tmp_path, "first.log"), cfg_a.config_id, db_path)
    second = insert_run(make_run(tmp_path, "second.log"), cfg_a.config_id, db_path)
    report = compare_runs(first, second, db_path=db_path)
    assert report["config_a_id"] == report["config_b_id"] == cfg_a.config_id
    assert report["param_diffs"] == []


def test_compare_runs_unknown_run_raises_key_error(db_path, tmp_path):
    cfg_a, _ = save_pair(db_path)
    run_id = insert_run(make_run(tmp_path, "a.log"), cfg_a.config_id, db_path)
    with pytest.raises(KeyError, match="missing-run"):
        compare_runs(run_id, "missing-run", db_path=db_path)


def test_compare_runs_unlinked_run_raises_value_error(db_path, tmp_path):
    cfg_a, _ = save_pair(db_path)
    linked = insert_run(make_run(tmp_path, "a.log"), cfg_a.config_id, db_path)
    unlinked = insert_run(make_run(tmp_path, "loose.log"), None, db_path)
    with pytest.raises(ValueError, match="not linked"):
        compare_runs(linked, unlinked, db_path=db_path)


# ----------------------------------------------------------- check_comparable


def _report_with(first: dict | None, second: dict | None) -> dict:
    return {"score_a": first, "score_b": second}


def test_same_scoring_setup_has_no_warnings():
    assert check_comparable(_report_with(score_a(), score_b())) == []


def test_missing_score_has_no_warnings():
    assert check_comparable(_report_with(score_a(), None)) == []
    assert check_comparable(_report_with(None, None)) == []


def test_different_gold_sizes_are_flagged():
    smaller = score_verdicts(
        [verdict(0, "exact", "True"), verdict(1, "exact", "False")],
        ["True", "False"], marker=MARKER, labels=LABELS, source="parsed",
    )
    assert check_comparable(_report_with(score_a(), smaller)) == [
        "A was scored on 4 gold records and B on 2, so they may not use the same test set."
    ]


def test_different_labels_marker_and_source_are_flagged():
    other = score_verdicts(
        [verdict(i, "exact", label) for i, label in enumerate(["Supports", "Refutes", "Supports", "Refutes"])],
        ["Supports", "Refutes", "Supports", "Refutes"],
        marker="Verdict: ", labels=["Supports", "Refutes"], source="script_table",
    )
    warnings = check_comparable(_report_with(score_a(), other))
    assert len(warnings) == 3
    assert warnings[0].startswith("A and B use different label sets")
    assert warnings[1] == "A and B searched for different verdict markers."
    assert warnings[2] == "A's verdicts come from parsed output and B's from script_table output."


def test_each_unfinished_run_is_flagged():
    warnings = check_comparable(_report_with(score_unfinished(), score_unfinished()))
    assert warnings == [
        "Run A did not finish: 2 of 4 records count as invalid.",
        "Run B did not finish: 2 of 4 records count as invalid.",
    ]


# ------------------------------------------------- render_comparison_markdown


def _scored_report(db_path, tmp_path, second_score=score_b) -> dict:
    cfg_a, cfg_b = save_pair(db_path)
    run_id_a = insert_run(make_run(tmp_path, "a.log"), cfg_a.config_id, db_path)
    run_id_b = insert_run(make_run(tmp_path, "b.log", "terminated"), cfg_b.config_id, db_path)
    upsert_score(run_id_a, score_a(), db_path)
    upsert_score(run_id_b, second_score(), db_path)
    return compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)


def test_markdown_without_scores(db_path):
    cfg_a, cfg_b = save_pair(db_path)
    text = render_comparison_markdown(
        compare_experiments(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    )
    assert text.endswith("\n")
    assert "no run yet" in text
    assert "| `f.temperature` |" in text
    assert "Metrics need a scored run for both A and B." in text
    assert all(line == line.rstrip() for line in text.splitlines())


def test_markdown_with_scores_shows_both_views(db_path, tmp_path):
    report = _scored_report(db_path, tmp_path)
    text = render_comparison_markdown(report)
    assert "**Exact Match**" in text
    assert "**Inclusive (Exact + Recovered)**" in text
    assert "| empty_rate | 0.2500 | 0.0000 | -0.2500 |" in text
    assert "did not finish" not in text
    assert "Check before reading" not in text
    assert all(line == line.rstrip() for line in text.splitlines())


def test_markdown_notes_an_unfinished_run(db_path, tmp_path):
    report = _scored_report(db_path, tmp_path, second_score=score_unfinished)
    assert report["score_b"]["complete"] is False
    text = render_comparison_markdown(report)
    assert "**Check before reading the deltas:**" in text
    assert "- Run B did not finish: 2 of 4 records count as invalid." in text


def test_markdown_escapes_pipes_and_marks_unset_values():
    cfg_a, cfg_b = make_config(), make_config()
    cfg_b.p.system_prompt = "Answer True | False"
    cfg_b.h = {"generate": {"top_k": 50}}
    report = {
        "config_a_id": "a", "config_b_id": "b",
        "same_model": True, "same_task_type": True,
        "param_diffs": diff_configs(cfg_a, cfg_b),
        "run_a": None, "run_b": None, "score_a": None, "score_b": None,
        "exact_deltas": None, "inclusive_deltas": None,
    }
    text = render_comparison_markdown(report)
    assert "True \\| False" in text
    assert "| `h.generate.top_k` | (not set) | 50 |" in text


def test_compare_module_does_not_import_nicegui():
    source = Path(__file__).resolve().parents[1].joinpath("app", "compare.py").read_text("utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "nicegui" not in imported