"""Gap tests for browser-free UI helpers: console, prompt preview, generator view,
results view-models and the small pure helpers of app/main.py.

NiceGUI widgets are replaced by recording fakes; no web server is started.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.parsing import parse_log_file
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord
from app.ui import console, generator, prompt_preview, results

FIXTURES = Path(__file__).parent / "fixtures" / "logs"
MARKER = "### Response: Verdict: "
LABELS = ("True", "False", "Conflicting")


def make(model=MISTRAL_ID, task="inference", **overrides) -> ConfigRecord:
    payload = defaults_for(model, task)
    for dotted, value in overrides.items():
        node = payload
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return ConfigRecord(**payload)


class FakeWidget:
    def __init__(self):
        self.calls: list[tuple[str, str | None]] = []

    def props(self, add: str | None = None, *, remove: str | None = None):
        self.calls.append(("add", add) if add is not None else ("remove", remove))
        return self


def issue(field, level="error", msg="boom"):
    return {"field": field, "level": level, "msg": msg}


# ---------------------------------------------------------------- console


def test_evaluate_splits_issues_and_gates_saving():
    cfg = make()
    state = console.evaluate(cfg, [issue("a.x", "warning"), issue("b.y", "error"), issue("c.z", "warning")])
    assert [i["field"] for i in state.errors] == ["b.y"]
    assert [i["field"] for i in state.warnings] == ["a.x", "c.z"]
    assert state.save_enabled is False
    assert console.evaluate(cfg, [issue("a.x", "warning")]).save_enabled is True
    assert console.evaluate(cfg, []).save_enabled is True


def test_evaluate_payload_is_json_mode_and_text_is_pretty_utf8():
    cfg = make(DEEPSEEK_ID, "inference")
    state = console.evaluate(cfg, [])
    assert json.loads(state.json_text) == state.payload
    assert state.payload["model_id"] == DEEPSEEK_ID
    assert "｜" in state.json_text  # fullwidth bar kept, not escaped
    assert state.json_text.startswith("{\n  ")
    assert state.payload["created_at"].endswith("Z")


def test_panel_lines_format():
    assert console.panel_lines([]) == []
    assert console.panel_lines([issue("f.x", "warning", "careful")]) == [("warning", "f.x: careful")]


def test_apply_issue_props_only_highlights_errors_and_clears_first():
    widgets = {"a": FakeWidget(), "b": FakeWidget(), "c": None}
    highlighted = console.apply_issue_props(
        widgets,
        [issue("a", "error", 'say "hi"'), issue("b", "warning"), issue("ghost", "error"), issue("c", "error")],
    )
    assert highlighted == ["a"]
    assert widgets["a"].calls[0] == ("remove", "error error-message")
    assert widgets["a"].calls[1][0] == "add" and "error-message=\"say 'hi'\"" in widgets["a"].calls[1][1]
    assert widgets["b"].calls == [("remove", "error error-message")]


def test_apply_issue_props_twice_does_not_accumulate():
    widgets = {"a": FakeWidget()}
    console.apply_issue_props(widgets, [issue("a")])
    console.apply_issue_props(widgets, [])
    assert widgets["a"].calls[-1] == ("remove", "error error-message")
    console.clear_error_props({"a": None})  # None widgets are skipped


def test_console_constants_are_stable():
    assert (console.SAVE_LABEL, console.VALIDATE_LABEL, console.RESET_LABEL) == (
        "Save to DB", "Validate", "Reset to Defaults",
    )


# --------------------------------------------------------- prompt preview


def test_autoformat_prefixes_headings_and_extracts_samples():
    text, samples = prompt_preview.autoformat_user_prompt(
        "claim: Cats are mammals\nQuestion: {question}\nanswer:\nplain line\n"
    )
    assert text == "### Claim: Cats are mammals\n### Question: {question}\n### Answer: \nplain line\n"
    assert samples["claim"] == "Cats are mammals"
    assert samples["question"] == prompt_preview.SAMPLE_VALUES["question"]


def test_autoformat_strips_quotes_and_handles_empty_input():
    text, samples = prompt_preview.autoformat_user_prompt("## Claim: \"quoted\"")
    assert text == "### Claim: quoted" and samples["claim"] == "quoted"
    assert prompt_preview.autoformat_user_prompt("")[0] == ""
    _, custom = prompt_preview.autoformat_user_prompt("", {"claim": "X", "answer": ""})
    assert custom["claim"] == "X" and custom["answer"] == prompt_preview.SAMPLE_VALUES["answer"]


def test_autoformat_does_not_mutate_module_samples():
    before = dict(prompt_preview.SAMPLE_VALUES)
    prompt_preview.autoformat_user_prompt("claim: other")
    assert prompt_preview.SAMPLE_VALUES == before


def test_fill_user_template_keeps_unknown_placeholders_and_survives_bad_braces():
    out = prompt_preview.fill_user_template("### Claim: {claim}\n{unknown} {question}")
    assert "{unknown}" in out and prompt_preview.SAMPLE_VALUES["claim"] in out
    assert prompt_preview.fill_user_template("{") == "{"
    assert prompt_preview.fill_user_template("{0}") == "{0}"
    assert prompt_preview.fill_user_template("") == ""


def form_state(model, task, **p):
    base = defaults_for(model, task)["p"]
    base.update(p)
    return {"p": base}


def test_preview_mistral_fine_tune_and_inference():
    ft = prompt_preview.render_prompt_preview(form_state(MISTRAL_ID, "fine_tune"), MISTRAL_ID, "fine_tune")
    assert ft.startswith("<s>[SYSTEM_PROMPT]") and "[/SYSTEM_PROMPT][INST]" in ft
    assert ft.endswith("### Response: Verdict: Conflicting</s>")
    inf = prompt_preview.render_prompt_preview(form_state(MISTRAL_ID, "inference"), MISTRAL_ID, "inference")
    assert inf.endswith("[/INST]") and "Verdict: Conflicting" not in inf


def test_preview_mistral_empty_system_shows_default_placeholder():
    out = prompt_preview.render_prompt_preview(
        form_state(MISTRAL_ID, "inference", system_prompt=""), MISTRAL_ID, "inference"
    )
    assert prompt_preview.MISTRAL_DEFAULT_SYSTEM in out


def test_preview_deepseek_templates():
    ft = prompt_preview.render_prompt_preview(form_state(DEEPSEEK_ID, "fine_tune"), DEEPSEEK_ID, "fine_tune")
    assert ft.startswith("<｜begin▁of▁sentence｜>")
    assert prompt_preview.DS_USER_TAG in ft and ft.endswith("<｜end▁of▁sentence｜>")
    inf = prompt_preview.render_prompt_preview(form_state(DEEPSEEK_ID, "inference"), DEEPSEEK_ID, "inference")
    assert inf.endswith(prompt_preview.DS_ASSISTANT_TAG + "<think>\n")


def test_preview_unknown_model_and_missing_sections_are_safe():
    assert prompt_preview.render_prompt_preview({}, "nope/model", "inference") == ""
    out = prompt_preview.render_prompt_preview({}, MISTRAL_ID, "inference")
    assert out.startswith("<s>[SYSTEM_PROMPT]")
    assert prompt_preview.render_prompt_preview({"p": None}, MISTRAL_ID, "fine_tune")


def test_preview_custom_samples_flow_into_user_text():
    out = prompt_preview.render_prompt_preview(
        form_state(MISTRAL_ID, "inference"), MISTRAL_ID, "inference", {"claim": "Custom claim 42"}
    )
    assert "Custom claim 42" in out


# ------------------------------------------------------- generator view-model


def good_result(**over):
    base = {"syntax_ok": True, "syntax_error": None, "parity_ok": True, "parity_diffs": [],
            "pitfall_issues": [], "marker_issues": []}
    base.update(over)
    return base


def test_badges_all_green():
    badges = generator.build_verification_badges(good_result())
    assert [b.key for b in badges] == ["syntax", "parity", "pitfalls", "markers"]
    assert [b.label for b in badges] == ["Syntax OK", "Parameter Parity (0 diffs)", "6/6 Pitfalls Fixed", "Parser-Compatible"]
    assert all(b.passed and b.tone == "success" and b.detail is None for b in badges)


def test_badges_failures_pluralise_and_carry_detail():
    badges = {b.key: b for b in generator.build_verification_badges(good_result(
        syntax_ok=False, syntax_error="SyntaxError: x",
        parity_ok=False, parity_diffs=[{"field": "f.a", "reason": "bad"}, {"reason": "r2"}],
        pitfall_issues=["one"], marker_issues=["m1", "m2"],
    ))}
    assert badges["syntax"].label == "Syntax Error" and badges["syntax"].detail == "SyntaxError: x"
    assert badges["parity"].label == "Parameter Parity (2 diffs)"
    assert badges["parity"].detail == "f.a: bad; ?: r2"
    assert badges["pitfalls"].label == "Pitfalls (1 issue)"
    assert badges["markers"].label == "Parser-Compatible (2 marker issues)"
    assert not any(b.passed for b in badges.values())


def test_badge_parity_flag_false_without_diffs_still_fails_and_missing_keys_are_tolerated():
    badges = {b.key: b for b in generator.build_verification_badges(good_result(parity_ok=False))}
    assert badges["parity"].passed is False and badges["parity"].label == "Parameter Parity (0 diffs)"
    sparse = generator.build_verification_badges({})
    assert sparse[0].label == "Syntax Error" and sparse[0].detail == "Syntax check failed."
    assert sparse[1].passed is False


def test_evaluate_generation_ok_and_blocked():
    ok = generator.evaluate_generation(make(), source_label="draft")
    assert ok.blocked is False and ok.result is not None and len(ok.badges) == 4
    assert ok.config_id == ok.result["config_id"] and ok.source_label == "draft"
    assert ok.error_message is None and ok.result["slurm_script"] is not None
    blocked = generator.evaluate_generation(make(**{"f.temperature": 0.0, "f.do_sample": True}))
    assert blocked.blocked is True and blocked.result is None and blocked.badges == []
    assert [e["field"] for e in blocked.errors] == ["f.do_sample"]
    assert "f.do_sample" in blocked.error_message


def test_evaluate_generation_without_slurm_and_with_warnings():
    state = generator.evaluate_generation(make(DEEPSEEK_ID, "inference", **{"p.system_prompt": "x"}), include_slurm=False)
    assert state.result["slurm_script"] is None
    assert state.warnings and "DeepSeek" in state.warnings[0]


# -------------------------------------------------------- results view-model


def test_preset_log_listing_matches_the_fifteen_logs():
    logs = results.list_fixture_logs()
    assert [p.name[:3] for p in logs] == [f"s{i:02d}" for i in range(1, 16)]
    assert all(not p.name.startswith("synthetic") for p in logs)
    options = results.fixture_log_options()
    assert list(options.values()) == [p.name for p in logs]
    assert list(options) == [str(p) for p in logs]


def test_listing_on_missing_or_empty_directory(tmp_path):
    assert results.list_fixture_logs(tmp_path / "nope") == []
    assert results.list_fixture_logs(tmp_path) == []
    assert results.fixture_log_options(tmp_path) == {}
    (tmp_path / "s01_x.log").write_text("x")
    (tmp_path / "s1_bad.log").write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in results.list_fixture_logs(tmp_path)] == ["s01_x.log"]


def test_error_or_warning_listing_excludes_clean_successes():
    names = [p.name for p in results.list_error_or_warning_fixture_logs()]
    assert "s12_fine_tune_success_warning.log" in names
    assert "s15_inference_terminated.log" in names
    assert "s13_checkpoint_export_success.log" not in names
    assert "s02_inference_success.log" not in names
    assert len(names) == 10


@pytest.mark.parametrize(
    "seconds, text",
    [(None, None), (0, "0s"), (0.4, "0s"), (59.6, "1m 0s"), (60, "1m 0s"), (3661, "1h 1m 1s"), (-5, "0s"), (86400, "24h 0m 0s")],
)
def test_format_duration(seconds, text):
    assert results._format_duration(seconds) == text


@pytest.mark.parametrize(
    "size, text",
    [(0, "0 B"), (1023, "1023 B"), (1024, "1.0 KB"), (1536, "1.5 KB"), (1024 * 1024, "1.0 MB"), (5 * 1024 * 1024 + 1, "5.0 MB")],
)
def test_format_file_size(size, text):
    assert results._format_file_size(size) == text


def test_format_progress_per_family():
    f = results._format_progress
    assert f("fine_tune", None) == [] and f("fine_tune", {}) == []
    full = f("fine_tune", {"step": 1234, "total_steps": 9936, "epoch": 1.5, "last_loss": 0.4, "eval_losses": [0.6, 0.5]})
    assert full == [("Steps", "1,234 / 9,936"), ("Epoch", "1.50"), ("Train loss", "0.4000"), ("Eval loss", "0.6000, 0.5000")]
    assert f("fine_tune", {"step": 5}) == [("Step", "5")]
    assert f("inference", {"records_done": 1234})[0] == ("Records generated by the model", "1,234")
    assert f("inference", {"records_done": None}) == []
    assert f("checkpoint_export", {"x": 1}) == []


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.log")), ids=lambda p: p.name)
def test_summary_for_every_fixture(path):
    result = parse_log_file(path)
    view = results.build_result_summary(result)
    assert view.family == result["family"] and view.status == result["status"]
    assert [p.name for p in view.phases] == [p["name"] for p in result["phases"]]
    assert view.raw is result
    assert view.family_label == results.FAMILY_LABELS[result["family"]]
    for row in view.phases:
        assert row.tone in {"success", "warning", "error", "neutral"}
        assert row.label and row.outcome_label
        if row.outcome == "succeeded":
            assert row.tone == "success"
        if row.outcome == "not_reached":
            assert row.tone == "neutral" and row.evidence_line is None
    errs = result["errors"]
    if result["status"] == "error":
        assert view.status_tone == "error" and view.first_alert.tone == "error"
        assert view.first_alert.title == "First Error Detected"
        assert view.first_alert.message == errs[0]["message"]
        assert not any(r.tone == "warning" for r in view.phases if r.outcome == "failed")
    if result["status"] == "terminated":
        assert view.status_tone == "terminated" and view.first_alert.tone == "warning"
        assert view.first_alert.title == "Process Terminated"
    if result["status"] == "success" and not result["warnings"] and result["failed_phase"] is None:
        assert view.status_tone == "success" and view.first_alert is None


def test_log_12_is_a_yellow_warning_not_a_red_error():
    view = results.build_result_summary(parse_log_file(FIXTURES / "s12_fine_tune_success_warning.log"))
    assert view.status_tone == "warning" and "Warning" in view.status_label
    assert view.first_alert.tone == "warning" and view.first_alert.title == "Post-Core Phase Warning"
    rows = {r.name: r for r in view.phases}
    assert rows["model_saving"].outcome == "failed" and rows["model_saving"].tone == "warning"
    assert rows["fine_tuning"].tone == "success"
    assert view.failed_phase == "model_saving"
    assert view.first_alert.detail and "FileNotFoundError" in view.first_alert.detail
    assert ("Steps", "9,936 / 9,936") in view.progress_metrics
    assert not any(a.tone == "error" for a in view.alerts)


def test_summary_of_sparse_and_odd_results_does_not_crash():
    view = results.build_result_summary({})
    assert view.family == "unknown" and view.status == "unknown" and view.status_tone == "neutral"
    assert view.phases == [] and view.first_alert is None and view.status_label == "Unknown"
    odd = results.build_result_summary({
        "family": "mystery", "status": "weird",
        "phases": [{"name": "custom_phase", "outcome": "surprising", "evidence_line": None}],
    })
    assert odd.family_label == "mystery"
    assert odd.phases[0].label == "Custom Phase" and odd.phases[0].tone == "neutral"
    assert odd.phases[0].outcome_label == "Surprising"


def test_summary_alert_numbering_for_multiple_errors_and_warnings():
    view = results.build_result_summary({
        "family": "fine_tune", "status": "error",
        "errors": [{"kind": "a", "message": "m1", "line": 1, "rank": 0}, {"kind": "b", "message": "m2", "line": 2, "rank": None},
                   {"kind": "c", "line": None}],
        "warnings": [{"kind": "w", "message": "careful", "line": 3, "rank": 1}],
        "notes": ["note one"],
    })
    assert [a.title for a in view.alerts] == ["First Error Detected", "Error #2", "Error #3", "Warning"]
    assert view.alerts[0].notes == ["note one"] and view.alerts[1].notes == []
    assert view.alerts[2].message == "Unknown error" and view.alerts[2].line is None
    assert view.alerts[1].rank is None and view.alerts[3].rank == 1


def test_summary_status_success_with_warning_uses_generic_message_when_empty():
    view = results.build_result_summary({"family": "fine_tune", "status": "success", "failed_phase": "model_saving"})
    assert view.status_tone == "warning"
    assert "model_saving failed after core phase succeeded" in view.first_alert.message


# ---------------------------------------------------------- eval settings


def test_resolve_eval_settings_defaults_mapping_and_record():
    assert results.resolve_eval_settings(None, config_id="abc") == results.ConfigEvalSettings(config_id="abc")
    cfg = make(**{"c.label_values": ["Yes", "No"], "p.verdict_parse_marker": "Answer: ", "c.test_data_file": "  data/t.json  "})
    s = results.resolve_eval_settings(cfg)
    assert s.marker == "Answer: " and s.labels == ("Yes", "No") and s.test_data_file == "data/t.json"
    assert s.model_id == MISTRAL_ID and s.eos_token == "</s>" and s.config_id == cfg.config_id
    m = results.resolve_eval_settings({"config_id": "x", "model_id": DEEPSEEK_ID, "p": {"verdict_parse_marker": ""},
                                       "c": {"label_values": ["", "A", ""], "test_data_file": "  "}})
    assert m.marker == results.DEFAULT_VERDICT_MARKER and m.labels == ("A",) and m.test_data_file is None
    assert m.eos_token and m.config_id == "x"
    bad = results.resolve_eval_settings({"c": {"label_values": "True"}, "model_id": "nope"})
    assert bad.labels == results.DEFAULT_LABELS and bad.eos_token is None


def test_resolve_eval_settings_empty_labels_fall_back_to_default():
    assert results.resolve_eval_settings({"c": {"label_values": []}}).labels == results.DEFAULT_LABELS
    assert results.resolve_eval_settings({"c": {"label_values": [""]}}).labels == results.DEFAULT_LABELS


# ------------------------------------------------------------- gold files


def test_load_gold_labels_file_json_jsonl_and_errors(tmp_path):
    js = tmp_path / "g.json"
    js.write_text(json.dumps([{"label": "True"}, {"label": "False"}]), encoding="utf-8")
    assert results.load_gold_labels_file(js) == ["True", "False"]
    jl = tmp_path / "g.jsonl"
    jl.write_text('{"label": "True"}\n\n{"label": "Conflicting", "x": 1}\n', encoding="utf-8")
    assert results.load_gold_labels_file(jl) == ["True", "Conflicting"]
    as_json_with_lines = tmp_path / "lines.json"
    as_json_with_lines.write_text('{"label": "False"}\n{"label": "True"}\n', encoding="utf-8")
    assert results.load_gold_labels_file(as_json_with_lines) == ["False", "True"]
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        results.load_gold_labels_file(empty)
    for body, message in (
        ('{"nolabel": 1}\n', "no 'label' field"),
        ('{"label": 5}\n', "not a string"),
        ("not json\n", "not valid JSON"),
        ("[1, 2]\n", "no 'label' field"),
    ):
        bad = tmp_path / "bad.jsonl"
        bad.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            results.load_gold_labels_file(bad)
    with pytest.raises(OSError):
        results.load_gold_labels_file(tmp_path / "missing.json")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "NITPICK: a file named *.jsonl that holds a single JSON array is rejected because "
        "the loader skips the JSON-array path for the .jsonl suffix."
    ),
)
def test_jsonl_file_containing_one_json_array_is_accepted(tmp_path):
    path = tmp_path / "array.jsonl"
    path.write_text(json.dumps([{"label": "True"}]), encoding="utf-8")
    assert results.load_gold_labels_file(path) == ["True"]


def test_resolve_gold_labels_path_priority_and_notices(tmp_path):
    uploaded = tmp_path / "up.json"
    uploaded.write_text("[]")
    typed = tmp_path / "typed.json"
    typed.write_text("[]")
    path, notice = results.resolve_gold_labels_path(uploaded_gold_path=uploaded, user_gold_path=str(typed))
    assert path == uploaded and notice is None
    path, notice = results.resolve_gold_labels_path(user_gold_path=str(typed), config_test_data_file="x")
    assert path == typed and notice is None
    path, notice = results.resolve_gold_labels_path(user_gold_path="  /nope/file.json ")
    assert path is None and "/nope/file.json" in notice
    path, notice = results.resolve_gold_labels_path(config_test_data_file="data/missing.json")
    assert path is None and "data/missing.json" in notice
    path, notice = results.resolve_gold_labels_path()
    assert path is None and "No gold-labels file loaded" in notice
    path, notice = results.resolve_gold_labels_path(uploaded_gold_path=tmp_path / "gone.json")
    assert path is None and notice
    rel = "tests/fixtures/logs/expected.json"  # resolved against the repository root
    path, notice = results.resolve_gold_labels_path(config_test_data_file=rel)
    assert path is not None and path.name == "expected.json" and notice is None


# --------------------------------------------------------- verdict review


def v(index, kind, parsed=None, raw=""):
    return {"index": index, "raw": raw, "parsed": parsed, "kind": kind}


def test_out_of_set_counts_sorted_by_count_then_name():
    counts = results.count_out_of_set_values([
        v(0, "out_of_set", "b"), v(1, "out_of_set", "a"), v(2, "out_of_set", "b"),
        v(3, "exact", "True"), v(4, "out_of_set", None),
    ])
    assert counts == [("b", 2), ("a", 1)]
    assert results.count_out_of_set_values([]) == []


@pytest.mark.parametrize(
    "row, anomalous",
    [
        ({"kind": "exact", "gold": "True", "parsed": "True"}, False),
        ({"kind": "exact", "gold": "True", "parsed": "False"}, True),
        ({"kind": "exact", "gold": "—", "parsed": "False"}, False),
        ({"kind": "exact", "parsed": "x"}, False),
        ({"kind": "recovered", "gold": "True", "parsed": "True"}, True),
        ({"kind": "empty"}, True),
    ],
)
def test_is_anomalous_verdict_row(row, anomalous):
    assert results.is_anomalous_verdict_row(row) is anomalous


def test_review_rows_without_gold_and_with_gold():
    verdicts = [v(2, "exact", "True", "True"), v(0, "empty", None, ""), v(5, "exact", "False", "False")]
    rows = results.build_verdict_review_rows(verdicts)
    assert [r["index"] for r in rows] == [0, 2, 5]
    assert rows[0]["parsed"] == "—" and rows[0]["gold"] == "—" and rows[0]["anomalous"] is True
    rows = results.build_verdict_review_rows(verdicts, ["True", "True", "True", "False", "False", "True"])
    by_index = {r["index"]: r for r in rows}
    assert len(rows) == 6
    assert by_index[2]["gold"] == "True" and by_index[2]["anomalous"] is False
    assert by_index[5]["anomalous"] is True  # parsed False vs gold True
    assert by_index[1]["kind"] == "unfinished" and by_index[1]["raw"] == "—"
    assert [r["index"] for r in rows] == sorted(r["index"] for r in rows)


def test_review_rows_ignore_non_integer_indices_and_out_of_range_gold():
    rows = results.build_verdict_review_rows([v("x", "exact", "True"), v(9, "exact", "True")], ["True"])
    assert {r["index"] for r in rows} == {0, 9}
    assert next(r for r in rows if r["index"] == 9)["gold"] == "—"


def test_filter_verdict_rows():
    rows = [{"kind": "exact", "gold": "True", "parsed": "True"}, {"kind": "empty"}]
    assert results.filter_verdict_rows(rows, anomalies_only=False) == rows
    assert results.filter_verdict_rows(rows, anomalies_only=True) == [rows[1]]
    assert results.filter_verdict_rows([], anomalies_only=True) == []


# ------------------------------------------------------- evaluate a log


def parsed(name):
    path = FIXTURES / name
    return parse_log_file(path), path


def test_evaluate_non_inference_log_is_unavailable():
    result, path = parsed("s12_fine_tune_success_warning.log")
    view = results.evaluate_inference_log(result, path)
    assert view.available is False and view.verdicts == [] and view.score_report is None


def test_evaluate_inference_that_never_generated_explains_why():
    result, path = parsed("s01_inference_error.log")
    view = results.evaluate_inference_log(result, path)
    assert view.available is True and view.output_format is None
    assert "stopped before generation" in view.gold_notice


@pytest.mark.parametrize(
    "name, layout",
    [("s02_inference_success.log", "banner"), ("s03_inference_success.log", "banner"),
     ("s04_inference_success.log", "think"), ("s05_inference_error.log", "banner"),
     ("s07_inference_success.log", "table_only"), ("s15_inference_terminated.log", "banner")],
)
def test_evaluate_fixture_without_gold_extracts_but_does_not_score(name, layout):
    result, path = parsed(name)
    view = results.evaluate_inference_log(result, path, gold_notice="load gold")
    assert view.output_format == layout and view.verdicts and view.score_report is None
    assert view.error_message is None and view.gold_notice == "load gold"
    assert view.source == ("script_table" if layout == "table_only" else "parsed")
    assert len(view.review_rows) == len(view.verdicts)


def test_evaluate_fixture_with_gold_scores_and_marks_unfinished():
    result, path = parsed("s15_inference_terminated.log")
    n = max(v_["index"] for v_ in results.evaluate_inference_log(result, path).verdicts) + 1
    gold = [LABELS[i % 3] for i in range(n + 3)]
    view = results.evaluate_inference_log(result, path, gold_labels=gold)
    assert view.score_report is not None and view.score_report["records"] == n + 3
    assert view.score_report["unfinished"] >= 3 and view.score_report["complete"] is False
    assert view.gold_count == n + 3
    assert sum(1 for r in view.review_rows if r["kind"] == "unfinished") == view.score_report["unfinished"]


def test_evaluate_gold_shorter_than_verdicts_reports_error_not_exception():
    result, path = parsed("s02_inference_success.log")
    view = results.evaluate_inference_log(result, path, gold_labels=["True"])
    assert view.score_report is None and view.error_message


def test_evaluate_gold_with_unknown_label_reports_error():
    result, path = parsed("s02_inference_success.log")
    n = len(results.evaluate_inference_log(result, path).verdicts)
    view = results.evaluate_inference_log(result, path, gold_labels=["Bogus"] * n)
    assert view.score_report is None and "not one of the configured labels" in view.error_message


def test_evaluate_gold_from_file_and_bad_gold_file(tmp_path):
    result, path = parsed("s02_inference_success.log")
    n = len(results.evaluate_inference_log(result, path).verdicts)
    good = tmp_path / "gold.json"
    good.write_text(json.dumps([{"label": LABELS[i % 3]} for i in range(n)]), encoding="utf-8")
    view = results.evaluate_inference_log(result, path, gold_path=good)
    assert view.score_report is not None and view.gold_path == str(good) and view.gold_count == n
    bad = tmp_path / "bad.json"
    bad.write_text("{ nope", encoding="utf-8")
    view = results.evaluate_inference_log(result, path, gold_path=bad)
    assert view.score_report is None and view.error_message.startswith("Failed to load gold labels")
    assert view.verdicts  # extraction still shown
    missing = results.evaluate_inference_log(result, path, gold_path=tmp_path / "missing.json")
    assert missing.error_message.startswith("Failed to load gold labels")


def test_evaluate_missing_log_file_reports_error():
    result, _ = parsed("s02_inference_success.log")
    view = results.evaluate_inference_log(result, FIXTURES / "does_not_exist.log")
    assert "not found" in view.error_message and view.verdicts == []


def test_evaluate_uses_custom_marker_and_labels():
    result, path = parsed("s02_inference_success.log")
    settings = results.ConfigEvalSettings(marker="### Response: Verdict: ", labels=("True", "False"))
    view = results.evaluate_inference_log(result, path, settings=settings)
    assert not any(r["parsed"] == "Conflicting" for r in view.verdicts if r["kind"] in ("exact", "recovered"))
    wrong_marker = results.ConfigEvalSettings(marker="NO SUCH MARKER ")
    other = results.evaluate_inference_log(result, path, settings=wrong_marker)
    assert all(r["kind"] == "empty" for r in other.verdicts)


def test_evaluate_table_only_single_table_has_warning_and_no_score(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("Tokenizing Inputs :  2026-01-01 10:00:00.000000\nDone Decoding :  2026-01-01 10:00:01.000000\n0 | Verdict: True\n1 | Verdict: False\n", encoding="utf-8")
    result = parse_log_file(log)
    assert result["output_format"] == "table_only"
    view = results.evaluate_inference_log(result, log, gold_labels=["True", "False"])
    assert view.verdicts == [] and view.warnings and view.score_report is None


# ------------------------------------------------------------ main helpers


def test_prompt_visibility_follows_model_prompts_json():
    main = pytest.importorskip("app.main")
    raw = main.load_model_prompts_config()
    assert set(raw) == {MISTRAL_ID, DEEPSEEK_ID}
    assert main.get_prompt_visibility(MISTRAL_ID, "fine_tune") == {
        "system_prompt": True, "user_prompt_template": True, "assistant_prompt": True,
    }
    assert main.get_prompt_visibility(MISTRAL_ID, "inference")["assistant_prompt"] is False
    assert main.get_prompt_visibility(DEEPSEEK_ID, "inference")["system_prompt"] is False
    unknown = main.get_prompt_visibility("other/model", "fine_tune")
    assert unknown == {"system_prompt": True, "user_prompt_template": True, "assistant_prompt": True}
    assert main.get_prompt_visibility("other/model", "inference")["assistant_prompt"] is False


def test_validate_full_config_combines_cross_field_and_kwargs_issues():
    main = pytest.importorskip("app.main")
    cfg = make(**{"f.temperature": 0.0}).model_copy(update={"h": {"generate": {"zzz": 1}}})
    fields = [i["field"] for i in main.validate_full_config(cfg)]
    assert "f.do_sample" in fields and "h.generate.zzz" in fields
    assert main.validate_full_config(make()) == []


def test_main_option_tables_cover_registry():
    main = pytest.importorskip("app.main")
    assert set(main.MODEL_ID_OPTIONS) == {MISTRAL_ID, DEEPSEEK_ID}
    assert set(main.TASK_TYPE_OPTIONS) == {"fine_tune", "inference"}
    from typing import get_args
    from app.schemas import DataSection
    allowed = set(get_args(DataSection.model_fields["evidence_config"].annotation))
    assert set(main.EVIDENCE_CONFIG_OPTIONS) == allowed
    assert [key for key, *_ in main.PIPELINE_TABS] == list("abcdefgh")
