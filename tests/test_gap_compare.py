"""Gap tests for app/compare.py and the pure view-model helpers of app/ui/compare.py."""

from __future__ import annotations

from pathlib import Path

import pytest

import app.compare as compare
from app.compare import (
    DELTA_KEYS,
    check_comparable,
    compare_experiments,
    compare_runs,
    diff_configs,
    render_comparison_markdown,
)
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord
from app.scoring import score_verdicts
from app.store import (
    delete_config,
    insert_config,
    insert_run,
    upsert_score,
)
from app.ui import compare as ui_compare

LABELS = ["True", "False", "Conflicting"]
MARKER = "### Response: Verdict: "


@pytest.fixture
def db(tmp_path):
    return tmp_path / "gap-compare.db"


def make(model=MISTRAL_ID, task="inference", h=None, **overrides) -> ConfigRecord:
    payload = defaults_for(model, task)
    for dotted, value in overrides.items():
        node = payload
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    if h is not None:
        payload["h"] = h
    return ConfigRecord(**payload)


def report_for(correct: int, total: int = 4, *, labels=LABELS, marker=MARKER, source="parsed",
               missing: int = 0, kind="exact"):
    gold = [labels[i % len(labels)] for i in range(total)]
    verdicts = []
    for i in range(total - missing):
        parsed = gold[i] if i < correct else labels[(i + 1) % len(labels)]
        verdicts.append({"index": i, "raw": parsed, "parsed": parsed, "kind": kind})
    return score_verdicts(verdicts, gold, marker=marker, labels=labels, source=source)


def save_run(tmp_path, db, config, name, report=None, status="success"):
    log = tmp_path / f"{name}.log"
    log.write_bytes(f"log {name}\r\n".encode())
    run_id = insert_run(
        {"source_path": str(log), "family": "inference", "status": status}, config.config_id, db
    )
    if report is not None:
        upsert_score(run_id, report, db)
    return run_id


# ------------------------------------------------------------ diff_configs


def test_identical_configs_have_no_diffs_even_with_different_bookkeeping():
    a = make()
    b = a.model_copy(deep=True, update={"config_id": "z", "created_by": "q", "notes": "n", "run_status": "error"})
    assert diff_configs(a, b) == []


def test_diff_is_sorted_and_symmetric_with_swapped_values():
    a = make(**{"f.temperature": 0.1, "a.dtype": "auto", "c.max_samples": 5})
    b = make(**{"f.temperature": 0.9, "a.dtype": "bfloat16", "c.max_samples": None})
    forward = diff_configs(a, b)
    backward = diff_configs(b, a)
    assert [d["field"] for d in forward] == sorted(d["field"] for d in forward)
    assert [d["field"] for d in forward] == ["a.dtype", "c.max_samples", "f.temperature"]
    for f, r in zip(forward, backward):
        assert (f["value_a"], f["value_b"]) == (r["value_b"], r["value_a"])


def test_diff_item_shape_and_dotted_nested_paths():
    a = make(task="fine_tune")
    b = make(task="fine_tune", **{"d.lora.r": 8, "d.sft.seed": 1})
    diffs = diff_configs(a, b)
    assert {d["field"] for d in diffs} == {"d.lora.r", "d.sft.seed"}
    assert all(set(d) == {"field", "value_a", "value_b"} for d in diffs)


def test_list_values_are_compared_as_leaves():
    a = make()
    b = make(**{"c.label_values": ["True", "False"]})
    diffs = diff_configs(a, b)
    assert [d["field"] for d in diffs] == ["c.label_values"]
    assert diffs[0]["value_b"] == ["True", "False"]


def test_h_arguments_added_removed_and_changed():
    a = make(h={"generate": {"top_k": 5, "num_beams": 2}})
    b = make(h={"generate": {"top_k": 6}, "encode": {"padding": True}})
    by_field = {d["field"]: d for d in diff_configs(a, b)}
    assert by_field["h.generate.top_k"]["value_a"] == 5 and by_field["h.generate.top_k"]["value_b"] == 6
    assert by_field["h.generate.num_beams"] == {"field": "h.generate.num_beams", "value_a": 2, "value_b": None}
    assert by_field["h.encode.padding"]["value_a"] is None


def test_h_argument_with_dict_value_is_one_leaf():
    a = make(h={"load_model": {"quantization_config": {"bits": 4}}})
    b = make(h={"load_model": {"quantization_config": {"bits": 8}}})
    diffs = diff_configs(a, b)
    assert [d["field"] for d in diffs] == ["h.load_model.quantization_config"]
    assert diffs[0]["value_a"] == {"bits": 4}


def test_empty_h_stage_adds_no_paths():
    assert diff_configs(make(h={"generate": {}}), make()) == []


def test_different_model_and_task_show_up_as_diffs():
    diffs = {d["field"] for d in diff_configs(make(MISTRAL_ID, "inference"), make(DEEPSEEK_ID, "fine_tune"))}
    assert {"model_id", "task_type", "a.model_id", "b.pad_token"} <= diffs


def test_adapter_path_none_vs_set_is_a_diff():
    diffs = diff_configs(make(), make(**{"a.adapter_path": "adapters/x"}))
    assert [d["field"] for d in diffs] == ["a.adapter_path"]


# ------------------------------------------------------ compare_experiments


def test_unknown_ids_raise_keyerror_naming_each_missing_id(db):
    a = make()
    insert_config(a, db)
    with pytest.raises(KeyError) as err:
        compare_experiments("ghost-1", "ghost-2", db_path=db)
    assert "ghost-1" in str(err.value) and "ghost-2" in str(err.value)
    with pytest.raises(KeyError) as err2:
        compare_experiments(a.config_id, "ghost-2", db_path=db)
    assert "ghost-2" in str(err2.value) and a.config_id not in str(err2.value)


def test_configs_without_runs_still_compare(db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    rep = compare_experiments(a.config_id, b.config_id, db_path=db)
    assert rep["run_a"] is None and rep["run_b"] is None
    assert rep["score_a"] is None and rep["score_b"] is None
    assert rep["exact_deltas"] is None and rep["inclusive_deltas"] is None
    assert rep["same_model"] is True and rep["same_task_type"] is True
    assert [d["field"] for d in rep["param_diffs"]] == ["f.temperature"]


def test_unscored_run_gives_run_but_no_deltas(tmp_path, db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    save_run(tmp_path, db, a, "a", report_for(4))
    save_run(tmp_path, db, b, "b")  # not scored
    rep = compare_experiments(a.config_id, b.config_id, db_path=db)
    assert rep["run_b"] is not None and rep["score_b"] is None
    assert rep["score_a"] is not None
    assert rep["exact_deltas"] is None


def test_deltas_are_b_minus_a_for_exact_and_inclusive(tmp_path, db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    score_a, score_b = report_for(2), report_for(4)
    save_run(tmp_path, db, a, "a", score_a)
    save_run(tmp_path, db, b, "b", score_b)
    rep = compare_experiments(a.config_id, b.config_id, db_path=db)
    assert set(rep["exact_deltas"]) == set(DELTA_KEYS) == set(rep["inclusive_deltas"])
    assert rep["exact_deltas"]["accuracy"] == pytest.approx(score_b["accuracy"] - score_a["accuracy"], abs=1e-4)
    assert rep["exact_deltas"]["accuracy"] > 0
    swapped = compare_experiments(b.config_id, a.config_id, db_path=db)
    assert swapped["exact_deltas"]["accuracy"] == pytest.approx(-rep["exact_deltas"]["accuracy"], abs=1e-4)


def test_compare_with_itself_has_zero_deltas_and_no_param_diffs(tmp_path, db):
    a = make()
    insert_config(a, db)
    save_run(tmp_path, db, a, "a", report_for(3))
    rep = compare_experiments(a.config_id, a.config_id, db_path=db)
    assert rep["param_diffs"] == []
    assert all(v == 0 for v in rep["exact_deltas"].values())
    assert all(v == 0 for v in rep["inclusive_deltas"].values())


def test_latest_run_is_the_one_reported(tmp_path, db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    save_run(tmp_path, db, a, "a1", report_for(1))
    newest = save_run(tmp_path, db, a, "a2", report_for(4))
    save_run(tmp_path, db, b, "b", report_for(2))
    rep = compare_experiments(a.config_id, b.config_id, db_path=db)
    assert rep["run_a"]["run_id"] == newest
    assert "payload_json" not in rep["run_a"] and "payload" in rep["run_a"]


def test_report_has_exactly_the_eleven_contract_keys(db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    assert set(compare_experiments(a.config_id, b.config_id, db_path=db)) == {
        "config_a_id", "config_b_id", "same_model", "same_task_type", "param_diffs",
        "run_a", "run_b", "score_a", "score_b", "exact_deltas", "inclusive_deltas",
    }


def test_same_model_and_task_flags(db):
    a = make(MISTRAL_ID, "inference")
    b = make(DEEPSEEK_ID, "fine_tune")
    insert_config(a, db)
    insert_config(b, db)
    rep = compare_experiments(a.config_id, b.config_id, db_path=db)
    assert rep["same_model"] is False and rep["same_task_type"] is False


# ------------------------------------------------------------ compare_runs


def test_compare_runs_picks_specific_runs(tmp_path, db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    old = save_run(tmp_path, db, a, "a1", report_for(1))
    save_run(tmp_path, db, a, "a2", report_for(4))
    rb = save_run(tmp_path, db, b, "b", report_for(2))
    rep = compare_runs(old, rb, db_path=db)
    assert rep["run_a"]["run_id"] == old
    assert rep["config_a_id"] == a.config_id and rep["config_b_id"] == b.config_id
    assert rep["exact_deltas"] is not None


def test_compare_runs_errors(tmp_path, db):
    a = make()
    insert_config(a, db)
    ra = save_run(tmp_path, db, a, "a", report_for(1))
    log = tmp_path / "free.log"
    log.write_bytes(b"free")
    unlinked = insert_run({"source_path": str(log), "family": "inference", "status": "success"}, None, db)
    with pytest.raises(KeyError, match="ghost-run"):
        compare_runs(ra, "ghost-run", db_path=db)
    with pytest.raises(ValueError, match="not linked"):
        compare_runs(ra, unlinked, db_path=db)


def test_compare_runs_with_deleted_config_raises_keyerror(tmp_path, db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    ra = save_run(tmp_path, db, a, "a", report_for(1))
    rb = save_run(tmp_path, db, b, "b", report_for(1))
    delete_config(b.config_id, db)
    with pytest.raises(KeyError):
        compare_runs(ra, rb, db_path=db)


# --------------------------------------------------------- check_comparable


def _report(score_a, score_b):
    return {"score_a": score_a, "score_b": score_b}


def test_check_comparable_clean_and_missing_scores():
    assert check_comparable(_report(report_for(2), report_for(3))) == []
    assert check_comparable(_report(None, report_for(3))) == []
    assert check_comparable(_report(None, None)) == []


def test_check_comparable_each_warning():
    base = report_for(2)
    cases = {
        "gold records": report_for(2, total=6),
        "label sets": report_for(2, labels=["True", "False"]),
        "verdict markers": report_for(2, marker="### Other: "),
        "output": report_for(2, source="script_table"),
    }
    for needle, other in cases.items():
        warnings = check_comparable(_report(base, other))
        assert any(needle in w for w in warnings), (needle, warnings)
    unfinished = report_for(1, missing=2)
    warnings = check_comparable(_report(base, unfinished))
    assert any("Run B did not finish" in w and "2 of 4" in w for w in warnings)
    warnings = check_comparable(_report(unfinished, base))
    assert any("Run A did not finish" in w for w in warnings)


def test_check_comparable_does_not_mutate_report():
    rep = _report(report_for(2), report_for(2, total=5))
    before = (dict(rep["score_a"]), dict(rep["score_b"]))
    check_comparable(rep)
    assert (rep["score_a"], rep["score_b"]) == before


# ------------------------------------------------------------- markdown


def md_for(tmp_path, db, a, b, score_a=None, score_b=None):
    insert_config(a, db)
    insert_config(b, db)
    if score_a is not None:
        save_run(tmp_path, db, a, "a", score_a)
    if score_b is not None:
        save_run(tmp_path, db, b, "b", score_b)
    return render_comparison_markdown(compare_experiments(a.config_id, b.config_id, db_path=db))


def test_markdown_without_runs(tmp_path, db):
    md = md_for(tmp_path, db, make(), make(**{"f.temperature": 0.5}))
    assert md.startswith("## Experiment comparison\n")
    assert "no run yet" in md
    assert "Metrics need a scored run for both A and B." in md
    assert "| `f.temperature` | 0.15 | 0.5 |" in md
    assert md.endswith("\n") and all(line == line.rstrip() for line in md.split("\n"))


def test_markdown_identical_configs_say_no_settings_differ(tmp_path, db):
    a = make()
    insert_config(a, db)
    md = render_comparison_markdown(compare_experiments(a.config_id, a.config_id, db_path=db))
    assert "No settings differ." in md
    assert "Same model: yes; same task type: yes." in md


def test_markdown_with_scores_has_both_tables_and_signed_deltas(tmp_path, db):
    md = md_for(tmp_path, db, make(), make(**{"f.temperature": 0.5}), report_for(2), report_for(4))
    assert "**Exact Match**" in md and "**Inclusive (Exact + Recovered)**" in md
    assert "| accuracy |" in md and "+0.5000" in md
    assert "scored" in md


def test_markdown_shows_comparability_warnings(tmp_path, db):
    md = md_for(tmp_path, db, make(), make(**{"f.temperature": 0.5}), report_for(2), report_for(2, total=6))
    assert "**Check before reading the deltas:**" in md
    assert "gold records" in md


def test_markdown_escapes_pipes_newlines_and_truncates_long_values(tmp_path, db):
    a = make(**{"p.system_prompt": "a | b\nsecond line"})
    b = make(**{"p.system_prompt": "x" * 200})
    md = md_for(tmp_path, db, a, b)
    row = next(line for line in md.split("\n") if line.startswith("| `p.system_prompt`"))
    assert "a \\| b second line" in row
    assert "x" * 77 + "..." in row and "x" * 78 not in row.replace("x" * 77 + "...", "")


def test_markdown_none_values_render_as_not_set(tmp_path, db):
    md = md_for(tmp_path, db, make(), make(**{"f.top_k": None}))
    assert "(not set)" in md


def test_markdown_float_values_use_compact_format(tmp_path, db):
    md = md_for(tmp_path, db, make(**{"f.temperature": 0.25}), make(**{"f.temperature": 1e-5}))
    assert "| `f.temperature` | 0.25 | 1e-05 |" in md


def test_render_comparison_for_unscored_one_side(tmp_path, db):
    md = md_for(tmp_path, db, make(), make(**{"f.temperature": 0.5}), report_for(2), None)
    assert "not scored" in md or "no run yet" in md
    assert "Metrics need a scored run" in md


# ------------------------------------------------------ UI view-model layer


def test_format_param_value():
    f = ui_compare.format_param_value
    assert f(None) == "(not set)" and f(True) == "true" and f(False) == "false"
    assert f(0.25) == "0.25" and f(3) == "3" and f("x") == "x"
    assert f(["a", "b"]) == '["a", "b"]' and f({"k": 1}) == '{"k": 1}'
    assert f("é") == "é"
    assert f(["é"]) == '["\\u00e9"]'


def test_build_param_rows_diffs_only_and_all():
    a = make()
    b = make(**{"f.temperature": 0.5})
    diff_rows = ui_compare.build_param_rows(a, b)
    assert [r.field for r in diff_rows] == ["f.temperature"] and diff_rows[0].changed
    all_rows = ui_compare.build_param_rows(a, b, diffs_only=False)
    assert len(all_rows) > 40
    assert [r.field for r in all_rows] == sorted(r.field for r in all_rows)
    assert {r.field for r in all_rows if r.changed} == {"f.temperature"}
    assert "config_id" not in {r.field for r in all_rows}


def test_build_config_option_label():
    label = ui_compare.build_config_option_label(
        {"config_id": "abcdef1234567890", "model_id": MISTRAL_ID, "task_type": "inference", "name": "C1"}
    )
    assert label.startswith("C1") and "abcdef12" in label and "inference" in label
    assert "mistralai/" not in label
    bare = ui_compare.build_config_option_label({"config_id": "abcdef1234567890", "model_id": "x/y", "task_type": "fine_tune"})
    assert bare == "abcdef12 · y (fine_tune)"
    assert ui_compare.build_config_option_label({}) == " ·  ()"


def test_build_run_options_defaults_to_latest_scored(tmp_path, db):
    a = make()
    insert_config(a, db)
    assert ui_compare.build_run_options(None, db_path=db) == ({}, None)
    assert ui_compare.build_run_options(a.config_id, db_path=db) == ({}, None)
    scored = save_run(tmp_path, db, a, "scored", report_for(3))
    unscored = save_run(tmp_path, db, a, "unscored")
    options, default = ui_compare.build_run_options(a.config_id, db_path=db)
    assert set(options) == {scored, unscored}
    assert default == scored
    assert "scored" in options[scored] and "unscored" in options[unscored]
    assert "75.0%" in options[scored]


def test_build_run_options_without_any_score_defaults_to_a_run(tmp_path, db):
    a = make()
    insert_config(a, db)
    only = save_run(tmp_path, db, a, "only")
    assert ui_compare.build_run_options(a.config_id, db_path=db)[1] == only


def test_evaluate_comparison_not_ready_without_both_ids(db):
    for ids in ((None, None), ("a", None), (None, "b"), ("", "b")):
        state = ui_compare.evaluate_comparison(*ids, db_path=db)
        assert state.ready is False and state.error_message is None


def test_evaluate_comparison_unknown_config_reports_error(db):
    a = make()
    insert_config(a, db)
    state = ui_compare.evaluate_comparison(a.config_id, "ghost", db_path=db)
    assert state.ready is False and "ghost" in state.error_message


def test_evaluate_comparison_full_state(tmp_path, db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    save_run(tmp_path, db, a, "a", report_for(2))
    save_run(tmp_path, db, b, "b", report_for(4))
    state = ui_compare.evaluate_comparison(a.config_id, b.config_id, db_path=db)
    assert state.ready and state.error_message is None
    assert [r.field for r in state.param_rows_diff] == ["f.temperature"]
    assert len(state.exact_cards) == 4 == len(state.inclusive_cards)
    assert state.markdown.startswith("## Experiment comparison")
    by_key = {c.key: c for c in state.exact_cards}
    assert by_key["accuracy"].delta > 0 and by_key["accuracy"].delta_tone == "success"
    assert by_key["invalid_rate"].label
    assert state.warnings == []


def test_metric_card_tones_respect_direction():
    base = report_for(2)
    better = report_for(4)
    rep = {
        "score_a": base, "score_b": better,
        "exact_deltas": compare._deltas(base, better, "exact_metrics"),
        "inclusive_deltas": compare._deltas(base, better, "inclusive_metrics"),
    }
    cards = {c.key: c for c in ui_compare.build_metric_cards(rep)}
    assert cards["accuracy"].delta_tone == "success"
    assert cards["macro_f1"].delta_tone == "success"
    # Lower empty/invalid rate is better; a rise must be an error tone.
    worse = report_for(2, missing=2)
    rep_bad = {
        "score_a": base, "score_b": worse,
        "exact_deltas": compare._deltas(base, worse, "exact_metrics"),
        "inclusive_deltas": compare._deltas(base, worse, "inclusive_metrics"),
    }
    cards_bad = {c.key: c for c in ui_compare.build_metric_cards(rep_bad)}
    assert cards_bad["invalid_rate"].delta > 0 and cards_bad["invalid_rate"].delta_tone == "error"
    same = {
        "score_a": base, "score_b": base,
        "exact_deltas": compare._deltas(base, base, "exact_metrics"),
        "inclusive_deltas": compare._deltas(base, base, "inclusive_metrics"),
    }
    assert {c.delta_tone for c in ui_compare.build_metric_cards(same)} == {"neutral"}


def test_metric_cards_empty_without_scores():
    assert ui_compare.build_metric_cards({"score_a": None, "score_b": None, "exact_deltas": None}) == []
    assert ui_compare.build_metric_cards({"score_a": None, "score_b": None, "inclusive_deltas": None}, mode="inclusive") == []


def test_percentage_cards_use_percent_points():
    base, better = report_for(2), report_for(4)
    rep = {
        "score_a": base, "score_b": better,
        "exact_deltas": compare._deltas(base, better, "exact_metrics"),
        "inclusive_deltas": compare._deltas(base, better, "inclusive_metrics"),
    }
    card = {c.key: c for c in ui_compare.build_metric_cards(rep)}["accuracy"]
    assert card.value_a_text.endswith("%") and card.delta_text.endswith(" pp")
    assert card.value_a_text == "50.00%" and card.value_b_text == "100.00%"
    assert card.delta_text == "+50.00 pp"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: evaluate_comparison() accepts a run_id that belongs to a different config "
        "than config_id_a/b; compare_runs() then reports the run's config as side A, so "
        "the table shows config B's settings as A (state.report['config_a_id'] != config_id_a)."
    ),
)
def test_evaluate_comparison_rejects_run_that_belongs_to_another_config(tmp_path, db):
    a, b = make(), make(**{"f.temperature": 0.5})
    insert_config(a, db)
    insert_config(b, db)
    save_run(tmp_path, db, a, "a", report_for(2))
    rb = save_run(tmp_path, db, b, "b", report_for(4))
    state = ui_compare.evaluate_comparison(a.config_id, b.config_id, run_id_a=rb, db_path=db)
    assert (not state.ready) or state.report["config_a_id"] == a.config_id
