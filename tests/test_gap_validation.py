"""Gap tests for app/validation.py, app/schemas.py and app/registry.py edge cases."""

from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from app.registry import DEEPSEEK_ID, MISTRAL_ID, MODELS, defaults_for, get_model
from app.schemas import ConfigRecord, config_fingerprint
from app.validation import (
    KWARGS_WHITELISTS,
    parse_kwarg_value,
    validate_cross_fields,
    validate_kwargs_section,
    validate_pair_consistency,
)

MODELS_TASKS = [(m, t) for m in (MISTRAL_ID, DEEPSEEK_ID) for t in ("fine_tune", "inference")]


def make(model=MISTRAL_ID, task="inference", **overrides) -> ConfigRecord:
    payload = defaults_for(model, task)
    for dotted, value in overrides.items():
        node = payload
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return ConfigRecord(**payload)


def fields(issues, level=None):
    return [i["field"] for i in issues if level is None or i["level"] == level]


def resolves(payload: dict, path: str) -> bool:
    node = payload
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


# ------------------------------------------------------------- contract


@pytest.mark.parametrize("model, task", MODELS_TASKS)
def test_defaults_are_valid_for_every_combination(model, task):
    issues = validate_cross_fields(make(model, task))
    assert [i for i in issues if i["level"] == "error"] == []


@pytest.mark.parametrize("model, task", MODELS_TASKS)
def test_issue_shape_and_field_paths_resolve(model, task):
    broken = make(
        model, task,
        **{
            "e.max_length": 40000, "b.pad_token": "<bad>", "b.fix_mistral_regex": False,
            "f.temperature": 0.0, "a.device_map": "auto", "p.verdict_parse_marker": "NOPE",
            "p.system_prompt": "x" if model == DEEPSEEK_ID else "   ",
            "f.batch_size": 4, "b.padding_side": "right",
        },
    )
    issues = validate_cross_fields(broken)
    assert issues
    payload = broken.model_dump()
    for issue in issues:
        assert set(issue) == {"field", "level", "msg"}
        assert issue["level"] in ("error", "warning")
        assert resolves(payload, issue["field"]), issue
        assert issue["msg"].strip()
        assert "\n" not in issue["msg"]


def test_validation_never_mutates_the_config():
    config = make(**{"f.temperature": 0.0})
    before = config.model_dump()
    validate_cross_fields(config)
    assert config.model_dump() == before


def test_unknown_model_skips_model_specific_rules_without_raising():
    config = make().model_copy(update={"model_id": "someone/else-7B"})
    issues = validate_cross_fields(config)
    # Rules 3/4/1 need registry metadata; none of them may fire or raise.
    assert not {"b.pad_token", "b.fix_mistral_regex"} & set(fields(issues))


# ----------------------------------------------------------------- rules


@pytest.mark.parametrize(
    "model, max_length, max_new, expect_error",
    [
        (MISTRAL_ID, 32000, 768, False),   # == 32768
        (MISTRAL_ID, 32000, 769, True),    # one over
        (MISTRAL_ID, None, 32768, False),  # None counts as 0
        (MISTRAL_ID, None, 32769, True),
        (DEEPSEEK_ID, 31744, 1024, False),
        (DEEPSEEK_ID, 31744, 1025, True),
        (MISTRAL_ID, 0, 1, False),
    ],
)
def test_rule1_length_boundaries(model, max_length, max_new, expect_error):
    issues = validate_cross_fields(
        make(model, "inference", **{"e.max_length": max_length, "f.max_new_tokens": max_new})
    )
    assert ("f.max_new_tokens" in fields(issues, "error")) is expect_error


def test_rule1_message_names_the_numbers():
    issues = validate_cross_fields(make(**{"e.max_length": 40000, "f.max_new_tokens": 10}))
    msg = next(i["msg"] for i in issues if i["field"] == "f.max_new_tokens")
    assert "40000" in msg and "40010" in msg and "32768" in msg


@pytest.mark.parametrize(
    "task, batch, side, expect_error",
    [
        ("inference", 2, "right", True),
        ("inference", 2, "left", False),
        ("inference", 1, "right", False),
        ("inference", 16, "right", True),
        ("fine_tune", 8, "right", False),  # only inference generates in batches
    ],
)
def test_rule2_batch_needs_left_padding(task, batch, side, expect_error):
    issues = validate_cross_fields(make(task=task, **{"f.batch_size": batch, "b.padding_side": side}))
    assert ("b.padding_side" in fields(issues, "error")) is expect_error


@pytest.mark.parametrize(
    "model, token, ok",
    [
        (MISTRAL_ID, "<pad>", True),
        (MISTRAL_ID, "</s>", True),
        (MISTRAL_ID, "<myPadToken>", False),
        (MISTRAL_ID, "", False),
        (MISTRAL_ID, "<PAD>", False),
        (DEEPSEEK_ID, "<｜end▁of▁sentence｜>", True),
        (DEEPSEEK_ID, "<pad>", False),
    ],
)
def test_rule3_pad_token(model, token, ok):
    issues = validate_cross_fields(make(model, "inference", **{"b.pad_token": token}))
    assert ("b.pad_token" not in fields(issues, "error")) is ok


@pytest.mark.parametrize(
    "model, value, expect_error",
    [(MISTRAL_ID, False, True), (MISTRAL_ID, True, False), (DEEPSEEK_ID, False, False), (DEEPSEEK_ID, True, False)],
)
def test_rule4_mistral_regex(model, value, expect_error):
    issues = validate_cross_fields(make(model, "inference", **{"b.fix_mistral_regex": value}))
    assert ("b.fix_mistral_regex" in fields(issues, "error")) is expect_error


@pytest.mark.parametrize(
    "temperature, do_sample, expect",
    [
        (0.0, True, "error"),
        (0.0, False, None),
        (0.7, False, "error"),
        (0.7, True, None),
        (1e-9, False, "error"),
        (2.0, True, None),
    ],
)
def test_rule5_temperature_vs_do_sample(temperature, do_sample, expect):
    issues = validate_cross_fields(
        make(**{"f.temperature": temperature, "f.do_sample": do_sample})
    )
    hits = [i for i in issues if i["field"] == "f.do_sample"]
    assert (hits[0]["level"] if hits else None) == expect


@pytest.mark.parametrize(
    "load_best, eval_s, save_s, eval_file, expected",
    [
        (True, "epoch", "epoch", "data/evalData.json", set()),
        (True, "steps", "epoch", "data/evalData.json", {"d.sft.eval_strategy"}),
        (True, "epoch", "epoch", None, {"c.eval_data_file"}),
        (True, "epoch", "epoch", "", {"c.eval_data_file"}),
        (True, "steps", "epoch", None, {"d.sft.eval_strategy", "c.eval_data_file"}),
        (False, "steps", "epoch", None, set()),
    ],
)
def test_rule6_best_model_needs_matching_strategies_and_eval_file(
    load_best, eval_s, save_s, eval_file, expected
):
    config = make(
        task="fine_tune",
        **{
            "d.sft.load_best_model_at_end": load_best, "d.sft.eval_strategy": eval_s,
            "d.sft.save_strategy": save_s, "c.eval_data_file": eval_file,
        },
    )
    got = {f for f in fields(validate_cross_fields(config), "error") if f.startswith(("d.", "c."))}
    assert got == expected


def test_rule6_does_not_apply_to_inference():
    config = make(task="inference", **{"d.sft.load_best_model_at_end": True, "d.sft.eval_strategy": "steps"})
    assert "d.sft.eval_strategy" not in fields(validate_cross_fields(config))


@pytest.mark.parametrize(
    "marker, assistant, error",
    [
        ("### Response: Verdict: ", "### Response: Verdict: ", False),
        ("### Response: Verdict:", "### Response: Verdict: ", False),
        ("  ### Response: Verdict: ", "### Response: Verdict: ", False),
        ("Verdict", "### Response: Verdict: ", False),
        ("### Answer:", "### Response: Verdict: ", True),
        ("", "### Response: Verdict: ", False),   # unset marker is not judged
        ("anything", "", False),                   # unset prompt is not judged
    ],
)
def test_rule7_marker_must_appear_in_assistant_prompt(marker, assistant, error):
    issues = validate_cross_fields(
        make(**{"p.verdict_parse_marker": marker, "p.assistant_prompt": assistant})
    )
    assert ("p.verdict_parse_marker" in fields(issues, "error")) is error


@pytest.mark.parametrize(
    "tp_plan, device_map, error",
    [("auto", "auto", True), ("auto", None, False), (None, "auto", False), (None, None, False), ("", "auto", False), ("auto", "", False)],
)
def test_rule8_tp_plan_excludes_device_map(tp_plan, device_map, error):
    issues = validate_cross_fields(make(**{"a.tp_plan": tp_plan, "a.device_map": device_map}))
    assert ("a.device_map" in fields(issues, "error")) is error


@pytest.mark.parametrize("prompt, error", [("", True), ("   ", True), ("\n\t", True), ("You are a checker.", False)])
def test_rule9_mistral_needs_system_prompt(prompt, error):
    issues = validate_cross_fields(make(**{"p.system_prompt": prompt}))
    assert ("p.system_prompt" in fields(issues, "error")) is error


@pytest.mark.parametrize("prompt, warn", [("", False), ("  ", False), ("Be careful", True)])
def test_rule10_deepseek_system_prompt_is_only_a_warning(prompt, warn):
    issues = validate_cross_fields(make(DEEPSEEK_ID, "inference", **{"p.system_prompt": prompt}))
    levels = [i["level"] for i in issues if i["field"] == "p.system_prompt"]
    assert (levels == ["warning"]) is warn
    assert "error" not in levels


# ------------------------------------------------------------ kwargs


def test_kwargs_whitelist_has_the_four_documented_stages():
    assert set(KWARGS_WHITELISTS) == {"load_model", "load_tokenizer", "encode", "generate"}
    assert all(isinstance(v, frozenset) and v for v in KWARGS_WHITELISTS.values())


@pytest.mark.parametrize("stage", sorted(KWARGS_WHITELISTS))
def test_every_whitelisted_key_passes(stage):
    h = {stage: {key: 1 for key in KWARGS_WHITELISTS[stage]}}
    assert validate_kwargs_section(h) == []


def test_unknown_key_is_an_error_with_a_full_field_path():
    issues = validate_kwargs_section({"generate": {"top_k": 5, "bogus": 1}})
    assert fields(issues) == ["h.generate.bogus"]
    assert issues[0]["level"] == "error"
    assert "bogus" in issues[0]["msg"] and "generate" in issues[0]["msg"]


def test_key_valid_for_another_stage_is_rejected():
    assert fields(validate_kwargs_section({"encode": {"top_k": 1}})) == ["h.encode.top_k"]


def test_unknown_stage_flags_every_key_and_empty_inputs_pass():
    assert fields(validate_kwargs_section({"mystery": {"a": 1, "b": 2}})) == ["h.mystery.a", "h.mystery.b"]
    assert validate_kwargs_section({}) == []
    assert validate_kwargs_section({"generate": {}}) == []
    assert validate_kwargs_section({"generate": None}) == []  # non-dict stage skipped


@pytest.mark.parametrize(
    "text, expected",
    [
        ("true", True), ("TRUE", True), ("False", False), ("null", None), ("None", None),
        ("12", 12), ("-3", -3), ("0.5", 0.5), ("1e-3", 0.001), ("  7  ", 7),
        ("[1, 2, 3]", [1, 2, 3]), ('{"a": 1}', {"a": 1}), ("[1, 2", "[1, 2"),
        ("{bad}", "{bad}"), ("hello", "hello"), ("", ""), ("auto", "auto"),
        ('"quoted"', '"quoted"'),
    ],
)
def test_parse_kwarg_value(text, expected):
    got = parse_kwarg_value(text)
    assert got == expected and type(got) is type(expected)


@pytest.mark.parametrize("text", ["nan", "NaN", "inf", "-inf", "Infinity"])
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: parse_kwarg_value turns 'nan'/'inf' into float('nan')/float('inf'); these "
        "are not valid JSON and render as bare names (nan, inf) in generated scripts."
    ),
)
def test_parse_kwarg_value_keeps_non_finite_words_as_strings(text):
    assert isinstance(parse_kwarg_value(text), str)


# ------------------------------------------------------- pair consistency


def pair(ft_over=None, inf_over=None):
    ft = make(task="fine_tune", **(ft_over or {}))
    inf = make(task="inference", **(inf_over or {}))
    return ft, inf


def test_aligned_pair_has_no_issues():
    assert validate_pair_consistency(*pair()) == []


def test_swapped_roles_report_two_task_type_errors():
    ft, inf = pair()
    issues = validate_pair_consistency(inf, ft)
    assert fields(issues, "error").count("task_type") == 2


def test_different_base_model_is_an_error():
    ft = make(MISTRAL_ID, "fine_tune")
    inf = make(DEEPSEEK_ID, "inference")
    assert "a.model_id" in fields(validate_pair_consistency(ft, inf), "error")


@pytest.mark.parametrize(
    "inf_over, field, level",
    [
        ({"p.verdict_parse_marker": "### Other: "}, "p.verdict_parse_marker", "error"),
        ({"p.verdict_parse_marker": ""}, "p.verdict_parse_marker", "error"),
        ({"c.label_values": ["True", "False"]}, "c.label_values", "error"),
        ({"p.assistant_prompt": "### Response: "}, "p.assistant_prompt", "warning"),
        ({"p.system_prompt": "different"}, "p.system_prompt", "warning"),
        ({"p.user_prompt_template": "Claim: {claim}"}, "p.user_prompt_template", "warning"),
        ({"p.chat_template_override": "{{ x }}"}, "p.chat_template_override", "warning"),
        ({"c.evidence_answers_used": 3}, "c.evidence_answers_used", "warning"),
        ({"c.missing_answer_placeholder": "n/a"}, "c.missing_answer_placeholder", "warning"),
    ],
)
def test_pair_single_difference_reports_expected_issue(inf_over, field, level):
    issues = validate_pair_consistency(*pair(inf_over=inf_over))
    matching = [i for i in issues if i["field"] == field]
    assert matching and matching[0]["level"] == level


def test_pair_marker_whitespace_differences_are_tolerated():
    ft, inf = pair(inf_over={"p.verdict_parse_marker": "  ### Response: Verdict:  "})
    assert "p.verdict_parse_marker" not in fields(validate_pair_consistency(ft, inf))


def test_pair_accepts_plain_dict_payloads():
    ft, inf = pair()
    assert validate_pair_consistency(ft.model_dump(), inf.model_dump()) == []


def test_pair_none_vs_empty_chat_template_is_not_a_difference():
    ft, inf = pair(inf_over={"p.chat_template_override": ""})
    assert "p.chat_template_override" not in fields(validate_pair_consistency(ft, inf))


# ------------------------------------------------------- schemas/registry


def test_unknown_top_level_key_is_rejected():
    payload = defaults_for(MISTRAL_ID, "inference")
    payload["surprise"] = 1
    with pytest.raises(ValidationError):
        ConfigRecord(**payload)


@pytest.mark.parametrize(
    "path, value",
    [
        ("a.dtype", "int8"),
        ("a.quantization", "2bit"),
        ("a.attn_implementation", "flash"),
        ("b.padding_side", "middle"),
        ("c.evidence_config", "everything"),
        ("c.data_format", "csv"),
        ("d.lora.bias", "some"),
        ("e.return_tensors", "np"),
        ("run_status", "paused"),
        ("task_type", "evaluate"),
        ("f.max_new_tokens", "many"),
        ("f.temperature", "hot"),
        ("c.label_values", "True"),
        ("h", [1]),
    ],
)
def test_invalid_values_are_rejected_by_the_schema(path, value):
    payload = defaults_for(MISTRAL_ID, "inference")
    node = payload
    *parents, leaf = path.split(".")
    for key in parents:
        node = node[key]
    node[leaf] = value
    with pytest.raises(ValidationError):
        ConfigRecord(**payload)


def test_unknown_nested_key_is_rejected():
    payload = defaults_for(MISTRAL_ID, "inference")
    payload["f"]["bogus"] = 1
    with pytest.raises(ValidationError):
        ConfigRecord(**payload)


def test_missing_required_section_is_rejected():
    payload = defaults_for(MISTRAL_ID, "inference")
    del payload["p"]
    with pytest.raises(ValidationError):
        ConfigRecord(**payload)


def test_fingerprint_is_stable_prefixed_and_ignores_bookkeeping():
    a = make()
    b = a.model_copy(deep=True, update={"config_id": "x", "created_by": "u", "notes": "n", "run_status": "error"})
    assert config_fingerprint(a) == config_fingerprint(b)
    assert config_fingerprint(a).startswith("sha256:") and len(config_fingerprint(a)) == len("sha256:") + 64


def test_fingerprint_changes_with_any_functional_field():
    base = config_fingerprint(make())
    for override in (
        {"f.top_k": 11}, {"c.max_samples": 5},
        {"p.assistant_prompt": "### Response: Verdict: X"}, {"a.quantization": "4bit"},
        {"c.label_values": ["True", "False"]},
    ):
        assert config_fingerprint(make(**override)) != base, override


def test_fingerprint_depends_on_h_content_and_not_key_order():
    one = make().model_copy(update={"h": {"generate": {"top_k": 1, "num_beams": 2}}})
    two = make().model_copy(update={"h": {"generate": {"num_beams": 2, "top_k": 1}}})
    three = make().model_copy(update={"h": {"generate": {"top_k": 1, "num_beams": 3}}})
    assert config_fingerprint(one) == config_fingerprint(two) != config_fingerprint(three)


def test_config_record_json_roundtrip():
    config = make(DEEPSEEK_ID, "fine_tune")
    again = ConfigRecord.model_validate_json(config.model_dump_json())
    assert again == config
    assert json.loads(config.model_dump_json())["b"]["pad_token"] == config.b.pad_token


def test_config_ids_are_unique_and_created_at_is_utc_z():
    a, b = make(), make()
    assert a.config_id != b.config_id
    assert a.created_at.endswith("Z")


@pytest.mark.parametrize("model, task", MODELS_TASKS)
def test_defaults_for_returns_fresh_objects(model, task):
    first = defaults_for(model, task)
    first["c"]["label_values"].append("X")
    first["d"]["lora"]["target_modules"].append("zzz")
    first["h"]["generate"] = {"top_k": 1}
    second = defaults_for(model, task)
    assert "X" not in second["c"]["label_values"]
    assert "zzz" not in second["d"]["lora"]["target_modules"]
    assert second["h"] == {}
    assert set(second) == {"model_id", "task_type", "run_status", "a", "b", "c", "d", "e", "f", "g", "h", "p"}


def test_defaults_for_rejects_unknown_arguments():
    with pytest.raises(ValueError, match="model_id"):
        defaults_for("nope/model", "inference")
    with pytest.raises(ValueError, match="task_type"):
        defaults_for(MISTRAL_ID, "evaluate")
    with pytest.raises(ValueError, match="model_id"):
        get_model("")


def test_model_specific_defaults_follow_the_spec_table():
    ms_ft, ms_inf = defaults_for(MISTRAL_ID, "fine_tune"), defaults_for(MISTRAL_ID, "inference")
    ds_ft = defaults_for(DEEPSEEK_ID, "fine_tune")
    assert ms_ft["b"]["pad_token"] == "<pad>" and ms_ft["b"]["pad_token_id"] == 11
    assert ms_ft["c"]["train_data_file"] and ms_ft["c"]["test_data_file"] is None
    assert ms_inf["c"]["test_data_file"] and ms_inf["c"]["train_data_file"] is None
    assert ms_ft["e"]["add_generation_prompt"] is False and ms_inf["e"]["add_generation_prompt"] is True
    assert ms_ft["f"]["batch_size"] == 1 and ds_ft["f"]["batch_size"] == 1
    assert ds_ft["p"]["system_prompt"] == "" and ms_ft["p"]["system_prompt"]
    assert ds_ft["f"]["forced_prefix"] == "\n\n" and ms_ft["f"]["forced_prefix"] is None
    assert ds_ft["f"]["top_k"] is None and ms_ft["f"]["top_k"] == 10
    assert ds_ft["b"]["fix_mistral_regex"] is False and ms_ft["b"]["fix_mistral_regex"] is True


def test_registry_models_are_self_consistent():
    for model_id, meta in MODELS.items():
        assert meta.model_id == model_id
        assert meta.pad_token in meta.allowed_pad_tokens
        assert meta.effective_max_seq_len <= meta.max_position_embeddings
        assert meta.eos_token and meta.bos_token


def test_defaults_deepcopy_independent_of_registry_constants():
    snapshot = copy.deepcopy(defaults_for(MISTRAL_ID, "inference"))
    defaults_for(MISTRAL_ID, "inference")["c"]["label_values"].clear()
    assert defaults_for(MISTRAL_ID, "inference") == snapshot
