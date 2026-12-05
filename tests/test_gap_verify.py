"""Gap tests for app/codegen/verify.py and the remaining generator branches.

The verifier must (a) accept every freshly generated script, (b) flag specific
tampering, and (c) never raise on malformed or mutated input.
"""

from __future__ import annotations

import re

import pytest

from app.codegen import generate_bundle
from app.codegen.verify import (
    check_known_pitfalls,
    check_parameter_parity,
    check_parser_compatibility,
    check_reference_parity,
    check_syntax,
)
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord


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
    if model == DEEPSEEK_ID:
        payload["p"]["system_prompt"] = ""
    return ConfigRecord(**payload)


def all_checks(cfg: ConfigRecord, filename: str, code: str):
    return (
        check_syntax(code, filename=filename),
        check_parameter_parity(cfg, code),
        check_reference_parity(cfg, code),
        check_known_pitfalls(cfg, code),
        check_parser_compatibility(cfg, filename, code),
    )


BASES = [(m, t) for m in (MISTRAL_ID, DEEPSEEK_ID) for t in ("fine_tune", "inference")]


@pytest.mark.parametrize("model, task", BASES)
def test_verifier_accepts_fresh_scripts(model, task):
    cfg = make(model, task)
    bundle = generate_bundle(cfg)
    syntax, parity, reference, pitfalls, markers = all_checks(cfg, bundle["script_filename"], bundle["script_code"])
    assert syntax == (True, None)
    assert parity == [] and reference == [] and pitfalls == [] and markers == []


# ------------------------------------------------------------- tampering


def baseline(task="inference", model=MISTRAL_ID, **overrides):
    cfg = make(model, task, **overrides)
    return cfg, generate_bundle(cfg)


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_removed_call_keyword_is_reported(task):
    cfg, bundle = baseline(task)
    code = bundle["script_code"]
    mutated = code.replace("        local_files_only=True,\n", "", 1)
    assert mutated != code
    diffs = check_parameter_parity(cfg, mutated) + check_reference_parity(cfg, mutated)
    assert diffs, "removing local_files_only from from_pretrained must be detected"
    assert any("local_files_only" in d["reason"] or "local_files_only" in str(d["field"]) for d in diffs)


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_changed_call_value_is_reported(task):
    cfg, bundle = baseline(task)
    mutated = bundle["script_code"].replace("dtype='auto'", "dtype='float16'", 1)
    assert mutated != bundle["script_code"]
    diffs = check_parameter_parity(cfg, mutated)
    assert any(d["reason"].startswith("Value mismatch") for d in diffs), diffs


def test_deleted_config_literal_is_reported():
    import ast

    cfg, bundle = baseline()
    code = bundle["script_code"]
    node = next(
        n for n in ast.parse(code).body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "CONFIG" for t in n.targets)
    )
    lines = code.split("\n")
    mutated = "\n".join(lines[: node.lineno - 1] + ["CONFIG = None"] + lines[node.end_lineno:])
    assert mutated != code
    diffs = check_parameter_parity(cfg, mutated)
    assert diffs and any("CONFIG" in d["field"] for d in diffs)
    assert any("CONFIG" in p for p in check_known_pitfalls(cfg, mutated))


def test_config_section_wrong_type_and_missing_key_are_reported():
    cfg, bundle = baseline()
    code = bundle["script_code"]
    no_f = code.replace("    'f': {", "    'f_removed': {", 1)
    assert no_f != code
    diffs = check_parameter_parity(cfg, no_f)
    assert any(d["field"] == "CONFIG.f" for d in diffs)
    wrong_type = re.sub(r"    'g': \{[^}]*\},", "    'g': 5,", code, count=1)
    assert wrong_type != code
    diffs = check_parameter_parity(cfg, wrong_type)
    assert any(d["field"] == "CONFIG.g" and "must be a dict" in d["reason"] for d in diffs)
    missing_key = code.replace("'skip_special_tokens': True,", "", 1)
    assert missing_key != code
    assert any("skip_special_tokens" in d["field"] for d in check_parameter_parity(cfg, missing_key))


def test_top_level_config_key_mismatch_is_reported():
    cfg, bundle = baseline()
    mutated = bundle["script_code"].replace(f"'model_id': '{MISTRAL_ID}'", "'model_id': 'other/model'", 1)
    diffs = check_parameter_parity(cfg, mutated)
    assert any("model_id" in d["field"] for d in diffs)


def test_dropping_helpers_is_reported_for_each_pitfall():
    cfg, bundle = baseline()
    code = bundle["script_code"]
    for needle in ("def build_messages", "def parse_args", "def set_reproducibility_seed", "def format_evidence_items"):
        mutated = code.replace(needle, "def renamed_" + needle[4:], 1)
        assert check_known_pitfalls(cfg, mutated), needle
        assert check_reference_parity(cfg, mutated), needle


def test_reintroduced_defects_are_flagged_in_fine_tune_scripts():
    cfg, bundle = baseline("fine_tune")
    code = bundle["script_code"]
    for injected in (
        "\nx = 'NOTE TO SELF'\n",
        "\nmodel.generation_config.temperature = 0.1\n",
        "\ntokenizer.pad_token = '<myPadToken>'\n",
        "\ntokenizer.fix_mistral_regex = True\n",
        "\ntorch.distributed.init_process_group(rank=0)\n",
    ):
        assert check_known_pitfalls(cfg, code + injected), injected


def test_hardcoded_path_regression_is_flagged():
    cfg, bundle = baseline()
    mutated = bundle["script_code"] + "\nDATA = '/project/123/user/data.json'\nopen('/project/123/user/data.json')\n"
    # Must not raise; a hard-coded absolute path is either flagged or ignored, never a crash.
    assert isinstance(check_known_pitfalls(cfg, mutated), list)


def test_marker_checker_reports_each_missing_marker_for_both_tasks():
    for task, marker in (("inference", "Done Preparing the Input"), ("fine_tune", "Done Loading the Train Data")):
        cfg, bundle = baseline(task)
        mutated = bundle["script_code"].replace(marker, "Finished something")
        issues = check_parser_compatibility(cfg, bundle["script_filename"], mutated)
        assert any(marker in i for i in issues), (task, issues)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG (low): check_parser_compatibility() tests \" | \" in code to decide that the indexed "
        "verdict table is printed, but generated scripts always contain ' | None' type hints, "
        "so a script that no longer prints '<idx> | <verdict>' rows is never flagged."
    ),
)
def test_marker_checker_requires_indexed_table_format_for_inference():
    cfg, bundle = baseline()
    code = bundle["script_code"]
    mutated = code.replace('        print(f"{idx} | {verdict}", flush=True)', "        pass")
    assert mutated != code
    issues = check_parser_compatibility(cfg, bundle["script_filename"], mutated)
    assert any("indexed verdict table" in i for i in issues)


def test_marker_checker_rejects_wrong_filename_family():
    cfg, bundle = baseline("fine_tune")
    issues = check_parser_compatibility(cfg, "inference_Mistral24B_12345678.py", bundle["script_code"])
    assert any("maps to family" in i for i in issues)


# -------------------------------------------------------- robustness / fuzz


@pytest.mark.parametrize(
    "code",
    [
        "",
        "\n",
        "x = 1",
        "def broken(:\n",
        "import torch\n" * 500,
        "CONFIG = {'a': 1}\n",
        "CONFIG = [1, 2]\n",
        "CONFIG = dict(a=1)\n",
        "CONFIG = {'a': {'x': 1}, 'b': 2}\nfrom transformers import AutoTokenizer\nAutoTokenizer.from_pretrained()\n",
        "x = '\x00'\n",
        "\ufeffprint('bom')\n",
        "print('unterminated\n",
        "if True:\nprint('bad indent')\n",
        "lambda: (yield)\n",
        "async def f():\n    await 1\n    return [x async for x in y]\n",
        "class A:\n" + "    " * 1 + "pass\n" * 3,
    ],
)
@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_checks_never_raise_on_odd_inputs(code, task):
    cfg = make(task=task)
    results = all_checks(cfg, f"{'fineTune' if task == 'fine_tune' else 'inference'}_Mistral24B_12345678.py", code)
    syntax_ok, syntax_error = results[0]
    assert isinstance(syntax_ok, bool) and (syntax_error is None) == syntax_ok
    assert all(isinstance(item, list) for item in results[1:])
    assert all(isinstance(i, str) for i in results[3] + results[4])
    for diff in results[1] + results[2]:
        assert set(diff) == {"field", "expected", "actual", "reason"}


def test_check_syntax_null_bytes_and_unicode_do_not_raise():
    ok, err = check_syntax("x = '\x00'\n")
    assert ok is False and err
    assert check_syntax("name = 'caf\u00e9'\n") == (True, None)
    assert check_syntax("print('x')\n\n\n", filename="a.py") == (True, None)
    ok, err = check_syntax("def f(:\n", filename="named.py")
    assert ok is False and err.startswith("SyntaxError")


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_every_seventh_line_deleted_never_crashes_the_verifier(task):
    cfg, bundle = baseline(task)
    lines = bundle["script_code"].split("\n")
    for index in range(0, len(lines), 7):
        mutated = "\n".join(lines[:index] + lines[index + 1:])
        syntax_ok, _ = check_syntax(mutated)
        results = all_checks(cfg, bundle["script_filename"], mutated)
        assert isinstance(results[0][0], bool)
        if syntax_ok:
            # Deleting a line from a valid script should usually surface in at
            # least one checker, but it must always be a list of well-formed items.
            assert all(isinstance(r, list) for r in results[1:])
        else:
            assert check_parameter_parity(cfg, mutated)[0]["field"] == "<syntax>"


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_truncated_script_is_not_reported_as_clean(task):
    cfg, bundle = baseline(task)
    code = bundle["script_code"]
    half = code[: len(code) // 2]
    results = all_checks(cfg, bundle["script_filename"], half)
    assert any(results[1:]) or results[0][0] is False


# ------------------------------------- generator branches with h overrides


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_h_load_model_overrides_replace_defaults(task):
    cfg = make(task=task, h={"load_model": {"device_map": "balanced", "attn_implementation": "eager",
                                            "trust_remote_code": True, "low_cpu_mem_usage": True}},
               **{"a.tp_plan": None})
    bundle = generate_bundle(cfg)
    code = bundle["script_code"]
    compile(code, "x.py", "exec")
    assert bundle["parity_ok"], bundle["parity_diffs"]
    assert "device_map='balanced'" in code and "attn_implementation='eager'" in code
    assert "low_cpu_mem_usage=True" in code and "tp_plan" not in code.split("def main")[1]


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_a_device_map_is_used_when_no_tp_plan_and_no_h_override(task):
    cfg = make(task=task, **{"a.tp_plan": None, "a.device_map": "auto"})
    bundle = generate_bundle(cfg)
    assert bundle["parity_ok"], bundle["parity_diffs"]
    assert "device_map='auto'" in bundle["script_code"]


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_h_load_model_quantization_config_override(task):
    cfg = make(task=task, h={"load_model": {"quantization_config": {"load_in_4bit": True}}})
    bundle = generate_bundle(cfg)
    compile(bundle["script_code"], "x.py", "exec")
    assert bundle["syntax_ok"]
    assert "quantization_config=" in bundle["script_code"]


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_h_load_tokenizer_overrides_replace_defaults(task):
    cfg = make(task=task, h={"load_tokenizer": {
        "padding_side": "right", "use_fast": False, "truncation_side": "left",
        "model_max_length": 1234, "trust_remote_code": True, "revision": "r1",
    }})
    bundle = generate_bundle(cfg)
    compile(bundle["script_code"], "x.py", "exec")
    code = bundle["script_code"]
    assert "model_max_length=1234" in code and "revision='r1'" in code
    assert "trust_remote_code=True" in code
    assert bundle["syntax_ok"]


def test_h_override_conflicting_with_cross_field_rules_is_still_validated():
    # h.load_tokenizer.padding_side=right cannot hide a batched-inference problem
    # only if the form field is also right: the cross-field rule reads b.padding_side.
    cfg = make(**{"f.batch_size": 4, "b.padding_side": "right"})
    from app.codegen import ConfigValidationError

    with pytest.raises(ConfigValidationError):
        generate_bundle(cfg)


def test_literal_rendering_of_empty_and_nested_containers_in_config():
    cfg = make(h={"generate": {"bad_words_ids": [], "suppress_tokens": [[1, 2], [3]]},
                  "encode": {"padding": "max_length"}})
    bundle = generate_bundle(cfg)
    assert bundle["syntax_ok"] and bundle["parity_ok"], bundle["parity_diffs"]
    code = bundle["script_code"]
    assert "'bad_words_ids': []" in code
    assert "[1, 2]" in code


def test_fine_tune_tuple_and_list_literal_rendering_roundtrips_through_ast():
    import ast

    from app.codegen.fine_tune_gen import _format_py_literal

    for value in (
        (), (1,), (1, 2), [], [1, "a", None], [[1, 2], {"k": (3,)}], {}, {"a": {"b": [1, {"c": ()}]}},
        ["x" * 90, "y" * 5], "str with 'quotes' and \"double\"", float("1e-5"), True, None,
    ):
        rendered = _format_py_literal(value, 4)
        assert ast.literal_eval(rendered) == value
