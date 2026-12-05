"""Gap tests for app/codegen: planner, generators, SLURM, deps, bundle, verification.

Every generated script must at least compile; helper functions emitted into
the inference script are extracted by AST and executed against sample data.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import hashlib
import io
import json
import random
import re
import zipfile
from typing import Any

import pytest

from app.codegen import (
    ConfigValidationError,
    build_script_filename,
    build_script_plan,
    build_slurm_filename,
    generate_bundle,
    generate_slurm_script,
    package_bundle_zip,
)
from app.codegen.deps_gen import generate_requirements_txt
from app.codegen.planner import MODEL_TAGS
from app.codegen.verify import (
    check_known_pitfalls,
    check_parameter_parity,
    check_parser_compatibility,
    check_reference_parity,
    check_syntax,
)
from app.parsing.errors import family_for_script
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord, config_fingerprint

RESULT_KEYS = {
    "config_id", "config_hash", "task_type", "model_id", "script_filename",
    "script_code", "requirements_txt", "config_json", "slurm_script",
    "script_sha256", "syntax_ok", "syntax_error", "parity_ok", "parity_diffs",
    "pitfall_issues", "marker_issues", "warnings",
}
EVIDENCE_MODES = [
    "with_evidence", "without_evidence", "random_evidence", "question_only",
    "answer_only", "all_questions_last_answer", "all_questions_all_but_last_answer",
]
BAD_PROMPT = 'He said "hi" and \'bye\' \\ back\\slash """triple""" \'\'\'q\'\'\' {braces} {{x}} %s %(a)s \n tab\t end'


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
    if model == DEEPSEEK_ID and "p.system_prompt" not in overrides:
        payload["p"]["system_prompt"] = ""
    return ConfigRecord(**payload)


def undefined_names(code: str) -> set[str]:
    """Names loaded somewhere but never bound anywhere in the module (approximation)."""
    tree = ast.parse(code)
    bound: set[str] = set(dir(builtins)) | {"__file__", "__name__"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Import):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            bound.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return loaded - bound


def assert_good_bundle(cfg: ConfigRecord, *, slurm: bool = True) -> dict:
    result = generate_bundle(cfg, include_slurm=slurm)
    assert set(result) == RESULT_KEYS
    code = result["script_code"]
    compile(code, result["script_filename"], "exec")
    assert result["syntax_ok"] is True and result["syntax_error"] is None
    assert result["parity_ok"] is True, result["parity_diffs"]
    assert result["parity_diffs"] == []
    assert result["pitfall_issues"] == [], result["pitfall_issues"]
    assert result["marker_issues"] == [], result["marker_issues"]
    assert result["script_sha256"] == hashlib.sha256(code.encode("utf-8")).hexdigest()
    assert family_for_script(result["script_filename"]) == cfg.task_type
    assert re.fullmatch(r"(fineTune|inference)_(Mistral24B|DeepSeek32B)_[0-9A-Za-z]{8}\.py", result["script_filename"])
    assert undefined_names(code) == set(), undefined_names(code)
    assert ConfigRecord.model_validate_json(result["config_json"]).model_dump() == cfg.model_dump()
    assert (result["slurm_script"] is not None) is slurm
    assert "<myPadToken>" not in code
    return result


# --------------------------------------------------------------- matrix

BASE = [(m, t) for m in (MISTRAL_ID, DEEPSEEK_ID) for t in ("fine_tune", "inference")]


@pytest.mark.parametrize("model, task", BASE)
def test_default_bundle_for_every_model_and_task(model, task):
    result = assert_good_bundle(make(model, task))
    assert result["task_type"] == task and result["model_id"] == model
    assert result["config_hash"].startswith("sha256:")


@pytest.mark.parametrize("model, task", BASE)
@pytest.mark.parametrize("mode", EVIDENCE_MODES)
def test_every_evidence_mode_compiles(model, task, mode):
    result = assert_good_bundle(make(model, task, **{"c.evidence_config": mode}))
    assert repr(mode) in result["script_code"]


VARIANTS: dict[str, dict[str, Any]] = {
    "quant4": {"a.quantization": "4bit"},
    "quant8": {"a.quantization": "8bit"},
    "attn_eager": {"a.attn_implementation": "eager"},
    "attn_flash": {"a.attn_implementation": "flash_attention_2"},
    "attn_none": {"a.attn_implementation": None},
    "no_tp_device_map": {"a.tp_plan": None, "a.device_map": "auto"},
    "no_tp_no_map": {"a.tp_plan": None, "a.device_map": None},
    "bf16": {"a.dtype": "bfloat16"},
    "fp16": {"a.dtype": "float16"},
    "fp32": {"a.dtype": "float32"},
    "online": {"a.local_files_only": False},
    "trust_remote": {"a.trust_remote_code": True},
    "template_override": {"p.chat_template_override": "{{ messages }}"},
    "top_k_none": {"f.top_k": None},
    "top_p_none": {"f.top_p": None},
    "greedy": {"f.temperature": 0.0, "f.do_sample": False},
    "max_samples": {"c.max_samples": 3},
    "two_labels": {"c.label_values": ["Yes", "No"]},
    "tokenizer_id": {"b.tokenizer_id": "some/other-tokenizer"},
    "slow_tokenizer": {"b.use_fast": False, "b.truncation_side": "left"},
    "no_model_max_len": {"b.model_max_length": None},
    "no_seq_len": {"c.max_seq_length": None, "e.max_length": None},
    "marker_custom": {"p.assistant_prompt": "Answer is: ", "p.verdict_parse_marker": "Answer is: "},
    "evidence_two": {"c.evidence_answers_used": 3, "c.missing_answer_placeholder": "n/a"},
    "tricky_prompt": {"p.system_prompt": BAD_PROMPT, "p.user_prompt_template": BAD_PROMPT + "{claim} {question} {answer}"},
    "evidence_placeholder": {"p.user_prompt_template": "Claim: {claim}\n{evidence}"},
    "seed_out": {"d.sft.seed": 7, "d.sft.output_dir": "out/dir/"},
}
INFERENCE_ONLY = {
    "batch4": {"f.batch_size": 4},
    "forced_prefix": {"f.forced_prefix": "Verdict: "},
    "adapter": {"a.adapter_path": "fineTuningOutput/final_model"},
    "adapter_win": {"a.adapter_path": "C:\\runs\\final model"},
    "adapter_blank": {"a.adapter_path": "   "},
    "multi_return": {"f.num_return_sequences": 1, "f.repetition_penalty": 1.2, "f.no_repeat_ngram_size": 3},
}
FINE_TUNE_ONLY = {
    "dora": {"d.lora.use_dora": True, "d.lora.init_lora_weights": False},
    "grad_ckpt": {"d.sft.gradient_checkpointing": True, "d.sft.bf16": False},
    "optim_torch": {"d.sft.optim": "adamw_torch"},
    "no_best_model": {"d.sft.load_best_model_at_end": False, "c.eval_data_file": None},
    "strategies_steps": {"d.sft.eval_strategy": "steps", "d.sft.save_strategy": "steps"},
    "modules": {"d.lora.target_modules": ["q_proj"], "d.lora.r": 8, "d.lora.lora_alpha": 32},
    "outdir_backslash": {"d.sft.output_dir": "C:\\out\\dir\\"},
    "outdir_empty": {"d.sft.output_dir": ""},
    "push_hub": {"d.sft.push_to_hub": True},
}


@pytest.mark.parametrize("model", [MISTRAL_ID, DEEPSEEK_ID])
@pytest.mark.parametrize("task", ["fine_tune", "inference"])
@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variant_bundles_compile_and_verify(model, task, name):
    assert_good_bundle(make(model, task, **VARIANTS[name]))


@pytest.mark.parametrize("model", [MISTRAL_ID, DEEPSEEK_ID])
@pytest.mark.parametrize("name", sorted(INFERENCE_ONLY))
def test_inference_only_variants(model, name):
    assert_good_bundle(make(model, "inference", **INFERENCE_ONLY[name]))


@pytest.mark.parametrize("model", [MISTRAL_ID, DEEPSEEK_ID])
@pytest.mark.parametrize("name", sorted(FINE_TUNE_ONLY))
def test_fine_tune_only_variants(model, name):
    assert_good_bundle(make(model, "fine_tune", **FINE_TUNE_ONLY[name]))


H_CASES = {
    "load_model": {"low_cpu_mem_usage": True, "revision": "main", "offload_folder": "off"},
    "load_tokenizer": {"add_prefix_space": False, "clean_up_tokenization_spaces": True, "revision": "r1"},
    "encode": {"add_special_tokens": False, "return_attention_mask": True},
    "generate": {"num_beams": 2, "min_new_tokens": 2, "length_penalty": 0.5, "bad_words_ids": [[1, 2]]},
}


@pytest.mark.parametrize("model, task", BASE)
@pytest.mark.parametrize("stage", sorted(H_CASES))
def test_h_kwargs_reach_the_script_and_pass_parity(model, task, stage):
    h = {stage: dict(H_CASES[stage])}
    result = assert_good_bundle(make(model, task, h=h))
    tree_text = result["script_code"]
    for key in H_CASES[stage]:
        assert repr(key) in tree_text or key in tree_text


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_all_h_stages_at_once(task):
    assert_good_bundle(make(MISTRAL_ID, task, h={k: dict(v) for k, v in H_CASES.items()}))


def test_generation_is_deterministic_for_one_config():
    cfg = make()
    first = generate_bundle(cfg, include_slurm=True)
    second = generate_bundle(cfg, include_slurm=True)
    assert first == second


def test_two_configs_with_different_ids_give_different_filenames_and_hashes():
    a, b = make(), make()
    ra, rb = generate_bundle(a), generate_bundle(b)
    assert ra["script_filename"] != rb["script_filename"]
    assert ra["script_sha256"] != rb["script_sha256"]


# ----------------------------------------------------------------- gate


def test_error_issue_raises_config_validation_error_with_issues():
    bad = make(**{"f.temperature": 0.0, "f.do_sample": True})
    with pytest.raises(ConfigValidationError) as err:
        generate_bundle(bad)
    assert [i["field"] for i in err.value.issues] == ["f.do_sample"]
    assert "f.do_sample" in str(err.value) and "1 error" in str(err.value)
    assert isinstance(err.value, ValueError)


def test_multiple_errors_are_all_reported():
    bad = make(**{"b.pad_token": "<bad>", "b.fix_mistral_regex": False, "p.system_prompt": ""})
    with pytest.raises(ConfigValidationError) as err:
        generate_bundle(bad)
    assert {i["field"] for i in err.value.issues} == {"b.pad_token", "b.fix_mistral_regex", "p.system_prompt"}
    assert all(i["level"] == "error" for i in err.value.issues)


def test_unknown_kwarg_blocks_generation():
    with pytest.raises(ConfigValidationError) as err:
        generate_bundle(make(h={"generate": {"not_a_real_arg": 1}}))
    assert err.value.issues[0]["field"] == "h.generate.not_a_real_arg"


def test_warnings_do_not_block_and_are_returned():
    cfg = make(DEEPSEEK_ID, "inference", **{"p.system_prompt": "Be strict."})
    result = generate_bundle(cfg)
    assert result["warnings"] and "DeepSeek" in result["warnings"][0]
    assert result["syntax_ok"]


def test_config_validation_error_defaults():
    assert str(ConfigValidationError([])) == "Configuration validation failed."
    custom = ConfigValidationError([{"field": "a", "level": "error", "msg": "m"}], "custom text")
    assert str(custom) == "custom text" and custom.issues[0]["field"] == "a"


def test_parent_pair_errors_block_generation():
    parent = make(task="fine_tune")
    child = make(task="inference", **{"p.verdict_parse_marker": "### Other: ", "p.assistant_prompt": "### Other: "})
    with pytest.raises(ConfigValidationError) as err:
        generate_bundle(child, parent_cfg=parent)
    assert "p.verdict_parse_marker" in {i["field"] for i in err.value.issues}


def test_parent_pair_warnings_are_surfaced():
    parent = make(task="fine_tune")
    child = make(task="inference", **{"c.evidence_answers_used": 2})
    result = generate_bundle(child, parent_cfg=parent)
    assert any("evidence_answers_used" in w for w in result["warnings"])


def test_aligned_parent_has_no_warnings_and_plan_records_parent_id():
    parent = make(task="fine_tune")
    child = make(task="inference")
    plan, warnings = build_script_plan(child, parent_cfg=parent)
    assert warnings == [] and plan.parent_config_id == parent.config_id


def test_fine_tune_cfg_with_fine_tune_parent_is_rejected():
    parent = make(task="fine_tune")
    other = make(task="fine_tune", **{"f.temperature": 0.3})
    with pytest.raises(ConfigValidationError):
        generate_bundle(other, parent_cfg=parent)


# -------------------------------------------------------------- planner


@pytest.mark.parametrize(
    "config_id, expected_id8",
    [
        ("0123456789abcdef", "01234567"),
        ("ab-cd-ef-gh-ij-kl", "abcdefgh"),
        ("short", "short"),
        ("---", "00000000"),
        ("", "00000000"),
        ("ünïcode-id-12345", "ncodeid1"),
    ],
)
def test_script_filename_id8_rules(config_id, expected_id8):
    cfg = make().model_copy(update={"config_id": config_id})
    assert build_script_filename(cfg) == f"inference_Mistral24B_{expected_id8}.py"
    assert build_slurm_filename(cfg) == f"run_inference_{expected_id8}.sh"


def test_model_tags_cover_both_registry_models():
    assert MODEL_TAGS[MISTRAL_ID] == "Mistral24B" and MODEL_TAGS[DEEPSEEK_ID] == "DeepSeek32B"
    assert build_script_filename(make(DEEPSEEK_ID, "fine_tune")).startswith("fineTune_DeepSeek32B_")


def test_unknown_base_model_gets_sanitised_tag():
    cfg = make()
    cfg.a.model_id = "someone/Weird-Model_7B.v2"
    assert "_WeirdModel7Bv2_" in build_script_filename(cfg)
    cfg.a.model_id = "///"
    assert "_Model_" in build_script_filename(cfg)


def test_plan_is_frozen_and_kwargs_are_deep_copies():
    cfg = make(h={"generate": {"bad_words_ids": [[1]]}})
    plan, _ = build_script_plan(cfg)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.task_type = "fine_tune"  # type: ignore[misc]
    plan.kwargs["generate"]["bad_words_ids"][0].append(99)
    assert cfg.h["generate"]["bad_words_ids"] == [[1]]
    assert set(plan.kwargs) == {"load_model", "load_tokenizer", "encode", "generate"}


@pytest.mark.parametrize(
    "output_dir, expected",
    [
        ("fineTuningOutput", "fineTuningOutput/final_model"),
        ("out/", "out/final_model"),
        ("out\\sub\\", "out\\sub/final_model"),
        ("", "fineTuningOutput/final_model"),
        ("///", "fineTuningOutput/final_model"),
    ],
)
def test_fine_tune_save_dir(output_dir, expected):
    plan, _ = build_script_plan(make(task="fine_tune", **{"d.sft.output_dir": output_dir}))
    assert plan.save_model_dir == expected


def test_inference_plan_has_no_save_dir_and_trimmed_adapter():
    plan, _ = build_script_plan(make(**{"a.adapter_path": "  adapters/a  "}))
    assert plan.save_model_dir is None and plan.adapter_path == "adapters/a"
    plan2, _ = build_script_plan(make(**{"a.adapter_path": "   "}))
    assert plan2.adapter_path is None


def test_plan_flags_follow_the_model_and_config():
    ms, _ = build_script_plan(make())
    ds, _ = build_script_plan(make(DEEPSEEK_ID, "inference"))
    assert ms.fix_mistral_regex is True and ds.fix_mistral_regex is False
    assert ms.include_system_prompt is True and ds.include_system_prompt is False
    ds_sys, _ = build_script_plan(make(DEEPSEEK_ID, "inference", **{"p.system_prompt": "x"}))
    assert ds_sys.include_system_prompt is True
    no_tp, _ = build_script_plan(make(**{"a.tp_plan": None}))
    assert ms.uses_distributed is True and no_tp.uses_distributed is False
    assert ms.tokenizer_id == MISTRAL_ID
    assert ms.label_values == ("True", "False", "Conflicting")
    assert ms.phase_markers and isinstance(ms.phase_markers, tuple)
    assert ms.config_hash == config_fingerprint(make()) or ms.config_hash.startswith("sha256:")


def test_plan_prefers_saved_hash_over_recomputing():
    cfg = make().model_copy(update={"config_hash": "sha256:custom"})
    plan, _ = build_script_plan(cfg)
    assert plan.config_hash == "sha256:custom"
    assert generate_bundle(cfg)["config_hash"] == "sha256:custom"


def test_plan_max_seq_length_falls_back_to_encoding_length():
    plan, _ = build_script_plan(make(**{"c.max_seq_length": None, "e.max_length": 2048}))
    assert plan.max_seq_length == 2048


# --------------------------------------------------------------- deps/slurm


def reqs(cfg):
    return generate_requirements_txt(cfg).splitlines()


def test_requirements_core_and_conditional_entries():
    base = reqs(make())
    for core in ("torch", "transformers", "accelerate", "datasets", "numpy", "scikit-learn", "safetensors", "sentencepiece", "protobuf"):
        assert any(line.startswith(core + ">=") for line in base)
    assert any(line.startswith("mistral-common") for line in base)
    assert not any(line.startswith(("trl", "peft", "bitsandbytes", "flash-attn")) for line in base)
    assert base[0].startswith("# Auto-generated requirements for inference")


def test_requirements_conditionals():
    ft = reqs(make(task="fine_tune"))
    assert any(l.startswith("trl>=") for l in ft) and any(l.startswith("peft>=") for l in ft)
    assert any(l.startswith("bitsandbytes") for l in ft)  # adamw_8bit optimizer
    assert not any(l.startswith("bitsandbytes") for l in reqs(make(task="fine_tune", **{"d.sft.optim": "adamw_torch"})))
    assert any(l.startswith("bitsandbytes") for l in reqs(make(**{"a.quantization": "4bit"})))
    assert any(l.startswith("bitsandbytes") for l in reqs(make(**{"a.quantization": "8bit"})))
    assert any(l.startswith("peft") for l in reqs(make(**{"a.adapter_path": "x"})))
    assert not any(l.startswith("peft") for l in reqs(make(**{"a.adapter_path": " "})))
    fl = reqs(make(**{"a.attn_implementation": "flash_attention_2"}))
    assert "flash-attn>=2.6.0" in fl
    assert not any(l.startswith("mistral-common") for l in reqs(make(DEEPSEEK_ID, "inference")))
    assert not any(l.startswith("bitsandbytes") for l in reqs(make(DEEPSEEK_ID, "inference")))


def test_requirements_end_with_single_newline():
    text = generate_requirements_txt(make())
    assert text.endswith("\n") and not text.endswith("\n\n")


def slurm_for(cfg, **kw):
    return generate_slurm_script(cfg, **kw)


def sbatch(script: str) -> dict[str, str]:
    return dict(
        re.match(r"#SBATCH --([\w-]+)=(.*)", line).groups()
        for line in script.splitlines() if line.startswith("#SBATCH")
    )


def test_slurm_sizing_rules():
    ms_inf = sbatch(slurm_for(make()))
    assert ms_inf["gpus-per-node"] == "2" and ms_inf["mem"] == "64G" and ms_inf["time"] == "02:00:00"
    ds_ft = sbatch(slurm_for(make(DEEPSEEK_ID, "fine_tune")))
    assert ds_ft["mem"] == "96G" and ds_ft["time"] == "06:00:00"
    single = sbatch(slurm_for(make(**{"a.tp_plan": None})))
    assert single["gpus-per-node"] == "1"
    assert ms_inf["job-name"].startswith("llm-inference-")
    assert sbatch(slurm_for(make(task="fine_tune")))["job-name"].startswith("llm-fine-tune-")


def test_slurm_launch_command_and_offline_flags():
    cfg = make()
    script = slurm_for(cfg)
    name = build_script_filename(cfg)
    assert f"torchrun --nproc_per_node=$SLURM_GPUS_ON_NODE {name}" in script
    assert "export HF_HUB_OFFLINE=1" in script and "export TRANSFORMERS_OFFLINE=1" in script
    single = slurm_for(make(**{"a.tp_plan": None, "a.local_files_only": False}))
    assert "torchrun" not in single and f"python {name}" not in single  # different filename (new id)
    assert re.search(r"^python (inference|fineTune)_\w+\.py$", single, re.M)
    assert "HF_HUB_OFFLINE" not in single and "TOKENIZERS_PARALLELISM=false" in single


def test_slurm_overrides_and_forbidden_daemons():
    script = slurm_for(
        make(), account="def-lab", time_limit="00:30:00", cpus_per_task=8, mem="10G",
        venv_path="/opt/venv/bin/activate", script_filename="custom.py",
    )
    opts = sbatch(script)
    assert (opts["account"], opts["time"], opts["cpus-per-task"], opts["mem"]) == ("def-lab", "00:30:00", "8", "10G")
    assert "/opt/venv/bin/activate" in script and "custom.py" in script
    for word in ("wandb", "mlflow", "tensorboard", "nohup", "nicegui", "uvicorn"):
        assert word not in script.lower()
    assert script.startswith("#!/bin/bash\n") and script.endswith("\n")
    assert "set -euo pipefail" in script


def test_slurm_for_unknown_model_uses_conservative_memory():
    cfg = make()
    cfg.a.model_id = "unknown/model"
    cfg.model_id = "unknown/model"
    assert sbatch(slurm_for(cfg))["mem"] == "96G"


def test_zip_bundle_contents_with_and_without_slurm():
    with_slurm = generate_bundle(make(), include_slurm=True)
    names = zipfile.ZipFile(io.BytesIO(package_bundle_zip(with_slurm))).namelist()
    assert sorted(names) == sorted([with_slurm["script_filename"], "requirements.txt", "config.json", build_slurm_filename(make().model_copy(update={"config_id": with_slurm["config_id"]}))])
    without = generate_bundle(make(), include_slurm=False)
    zf = zipfile.ZipFile(io.BytesIO(package_bundle_zip(without)))
    assert sorted(zf.namelist()) == sorted([without["script_filename"], "requirements.txt", "config.json"])
    assert zf.read(without["script_filename"]).decode() == without["script_code"]
    assert json.loads(zf.read("config.json"))["config_id"] == without["config_id"]
    assert zf.testzip() is None


def test_zip_bundle_skips_blank_slurm_text():
    bundle = dict(generate_bundle(make()), slurm_script="   \n")
    assert len(zipfile.ZipFile(io.BytesIO(package_bundle_zip(bundle))).namelist()) == 3


# ------------------------------------------------------------- verification


def test_check_syntax_accepts_and_rejects():
    assert check_syntax("x = 1\n") == (True, None)
    ok, err = check_syntax("def broken(:\n    pass\n", filename="bad.py")
    assert ok is False and "line 1" in err
    ok, err = check_syntax("return 5\n")
    assert ok is False and err
    assert check_syntax("")[0] is True


def test_parity_detects_tampered_scripts():
    cfg = make()
    code = generate_bundle(cfg)["script_code"]
    assert check_parameter_parity(cfg, code) == []
    tampered = code.replace("'temperature': 0.15", "'temperature': 0.99", 1)
    diffs = check_parameter_parity(cfg, tampered)
    assert diffs and all(set(d) == {"field", "expected", "actual", "reason"} for d in diffs)
    assert any(d["field"].endswith("f.temperature") for d in diffs)


def test_parity_reports_unparseable_code():
    diffs = check_parameter_parity(make(), "def broken(:\n")
    assert diffs and diffs[0]["field"]


def test_reference_parity_on_empty_code_reports_missing_pieces():
    assert check_reference_parity(make(), "x = 1\n")
    assert check_reference_parity(make(task="fine_tune"), "x = 1\n")


@pytest.mark.parametrize(
    "mutation, expected_fragment",
    [
        (lambda c: c.replace("def format_evidence_items", "def renamed_helper", 1), "format_evidence_items"),
        (lambda c: c + "\nx = '<myPadToken>'\n", "myPadToken"),
        (lambda c: c.replace("set_reproducibility_seed(CONFIG", "noop(CONFIG"), "seed"),
    ],
)
def test_pitfall_checker_flags_regressions(mutation, expected_fragment):
    cfg = make()
    code = generate_bundle(cfg)["script_code"]
    assert check_known_pitfalls(cfg, code) == []
    issues = check_known_pitfalls(cfg, mutation(code))
    assert issues and any(expected_fragment.lower() in i.lower() for i in issues)


def test_pitfall_checker_flags_hardcoded_rank_zero():
    cfg = make(task="fine_tune")
    code = generate_bundle(cfg)["script_code"]
    issues = check_known_pitfalls(cfg, code + "\ntorch.distributed.init_process_group(rank=0)\n")
    assert issues


def test_post_load_mistral_regex_assignment_is_flagged():
    cfg = make()
    code = generate_bundle(cfg)["script_code"]
    issues = check_known_pitfalls(cfg, code + "\ntokenizer.fix_mistral_regex = True\n")
    assert issues


@pytest.mark.parametrize("task", ["fine_tune", "inference"])
def test_parser_compatibility_requires_phase_markers(task):
    cfg = make(task=task)
    result = generate_bundle(cfg)
    assert check_parser_compatibility(cfg, result["script_filename"], result["script_code"]) == []
    stripped = result["script_code"].replace("Done Loading the Model", "Finished model")
    stripped = stripped.replace("Done Loading the Tokenizer", "Finished tokenizer")
    stripped = stripped.replace("Done Loading the Eval Data", "Finished eval")
    stripped = stripped.replace("Done Loading the Train Data", "Finished train")
    issues = check_parser_compatibility(cfg, result["script_filename"], stripped)
    assert issues


def test_parser_compatibility_flags_wrong_filename_family():
    cfg = make()
    code = generate_bundle(cfg)["script_code"]
    issues = check_parser_compatibility(cfg, "train_model.py", code)
    assert issues


# --------------------------------------------- behaviour of emitted helpers


def load_helpers(code: str, names: tuple[str, ...]) -> dict[str, Any]:
    tree = ast.parse(code)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in wanted} == set(names)
    module = ast.Module(body=wanted, type_ignores=[])
    ns: dict[str, Any] = {"random": random}
    exec(compile(ast.fix_missing_locations(module), "<helpers>", "exec"), ns)  # noqa: S102 - generated code under test
    return ns


@pytest.fixture(scope="module")
def inference_helpers():
    code = generate_bundle(make())["script_code"]
    return load_helpers(
        code,
        ("_resolve_answer", "select_evidence_items", "format_evidence_items",
         "build_user_prompt", "build_messages", "extract_verdict"),
    )


RECORD = {
    "claim": "Water boils at 100C",
    "evidences": [
        {"questions": "Q1?", "top_k_doc": ["A1a", "A1b"]},
        {"question": "Q2?", "top_k_doc": []},
        {"questions": "Q3?", "top_k_doc": ["A3"]},
    ],
}


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("without_evidence", []),
        ("with_evidence", [("Q1?", "A1a"), ("Q2?", "n/a"), ("Q3?", "A3")]),
        ("question_only", [("Q1?", None), ("Q2?", None), ("Q3?", None)]),
        ("answer_only", [(None, "A1a"), (None, "n/a"), (None, "A3")]),
        ("all_questions_last_answer", [("Q1?", None), ("Q2?", None), ("Q3?", "A3")]),
        ("all_questions_all_but_last_answer", [("Q1?", "A1a"), ("Q2?", "n/a"), ("Q3?", None)]),
    ],
)
def test_emitted_select_evidence_items(inference_helpers, mode, expected):
    items = inference_helpers["select_evidence_items"](RECORD, mode, 1, "n/a", random.Random(0))
    assert [(i["question"], i["answer"]) for i in items] == expected


def test_emitted_answers_used_joins_documents(inference_helpers):
    items = inference_helpers["select_evidence_items"](RECORD, "with_evidence", 2, "n/a", random.Random(0))
    assert items[0]["answer"] == "A1a\nA1b"
    zero = inference_helpers["select_evidence_items"](RECORD, "with_evidence", 0, "n/a", random.Random(0))
    assert zero[0]["answer"] == "A1a"  # at least one answer is always used


def test_emitted_random_evidence_is_a_permutation_and_seeded(inference_helpers):
    pick = inference_helpers["select_evidence_items"]
    one = pick(RECORD, "random_evidence", 1, "n/a", random.Random(5))
    two = pick(RECORD, "random_evidence", 1, "n/a", random.Random(5))
    assert one == two
    assert sorted(i["question"] for i in one) == ["Q1?", "Q2?", "Q3?"]
    donor = [{"questions": "DQ", "top_k_doc": ["DA"]}]
    items = pick(RECORD, "random_evidence", 1, "n/a", random.Random(5), donor_evidences=donor)
    assert [(i["question"], i["answer"]) for i in items] == [("DQ", "DA")]
    assert len(RECORD["evidences"]) == 3  # input untouched


def test_emitted_unknown_mode_raises_and_empty_record_is_fine(inference_helpers):
    with pytest.raises(ValueError, match="Unsupported evidence_config"):
        inference_helpers["select_evidence_items"](RECORD, "bogus", 1, "n/a", random.Random(0))
    assert inference_helpers["select_evidence_items"]({}, "with_evidence", 1, "n/a", random.Random(0)) == []
    assert inference_helpers["select_evidence_items"]({"evidences": None}, "question_only", 1, "n/a", random.Random(0)) == []


def test_emitted_format_keeps_questions_when_answers_are_missing(inference_helpers):
    fmt = inference_helpers["format_evidence_items"]
    assert fmt([]) == ""
    assert fmt([{"question": "Q", "answer": "A"}]) == "### Question: Q\n### Answer: A"
    assert fmt([{"question": "Q", "answer": None}]) == "### Question: Q"
    assert fmt([{"question": None, "answer": "A"}]) == "### Answer: A"
    assert fmt([{"question": None, "answer": None}]) == ""
    assert fmt([{"question": "", "answer": ""}]) == "### Question: \n### Answer: "


def test_emitted_build_user_prompt_variants(inference_helpers):
    build = inference_helpers["build_user_prompt"]
    template = defaults_for(MISTRAL_ID, "inference")["p"]["user_prompt_template"]
    text = build(RECORD, "with_evidence", 1, "n/a", template, random.Random(0))
    assert text.startswith("### Claim: Water boils at 100C\n### Question: Q1?\n### Answer: A1a")
    assert "{question}" not in text and "{answer}" not in text and "{claim}" not in text
    no_ev = build(RECORD, "without_evidence", 1, "n/a", template, random.Random(0))
    assert no_ev == "### Claim: Water boils at 100C"
    with_slot = build(RECORD, "question_only", 1, "n/a", "Claim: {claim}\n{evidence}", random.Random(0))
    assert with_slot == "Claim: Water boils at 100C\n### Question: Q1?\n### Question: Q2?\n### Question: Q3?"
    assert build({}, "with_evidence", 1, "n/a", template, random.Random(0)).startswith("### Claim:")


def test_emitted_build_messages(inference_helpers):
    build = inference_helpers["build_messages"]
    assert build("u", "s", True) == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert build("u", "s", False) == [{"role": "user", "content": "u"}]


@pytest.mark.parametrize(
    "decoded, expected",
    [
        ("... ### Response: Verdict: True", "True"),
        ("### Response: Verdict: False\nextra lines", "False"),
        ("### Response: Verdict: A\n...### Response: Verdict: B", "B"),
        ("no marker here", "No response"),
        ("### Response: Verdict: ", "No response"),
        ("### Response: Verdict:    \n\n", "No response"),
        ("### Response: Verdict: \n  Conflicting", "Conflicting"),
    ],
)
def test_emitted_extract_verdict(inference_helpers, decoded, expected):
    assert inference_helpers["extract_verdict"](decoded, "### Response: Verdict: ") == expected


def test_extract_verdict_agrees_with_the_platform_parser(tmp_path, inference_helpers):
    """The script's verdict line and the platform's banner extractor must agree."""
    from app.parsing.verdicts import extract_verdicts

    marker = "### Response: Verdict: "
    decoded = ["prompt echo ### Response: Verdict: <verdict>\n" + marker + "Conflicting</s>", "no answer"]
    log = []
    for text in decoded:
        log += ["*****INPUTS*****", "prompt", "*****OUTPUT*****", text]
    path = tmp_path / "gen.log"
    path.write_text("\n".join(log) + "\n*****VERDICTS*****\n", encoding="utf-8")
    parsed = extract_verdicts(path, marker=marker, layout="banner")
    script_values = [inference_helpers["extract_verdict"](t, marker) for t in decoded]
    assert script_values == ["Conflicting</s>", "No response"]
    assert [r["kind"] for r in parsed] == ["recovered", "empty"]
    assert parsed[0]["parsed"] == "Conflicting"


# --------------------------------------------------- script content checks


def test_inference_script_prints_parser_banners_and_phase_lines():
    code = generate_bundle(make())["script_code"]
    for needle in ("*****INPUTS*****", "*****OUTPUT*****", "*****VERDICTS*****", "Done Loading the Model",
                   "Done Loading the Tokenizer", "Done Preparing the Input", "Tokenizing Inputs"):
        assert needle in code, needle


def test_fine_tune_script_has_trainer_pieces_and_no_inference_banners():
    code = generate_bundle(make(task="fine_tune"))["script_code"]
    for needle in ("SFTConfig", "SFTTrainer", "LoraConfig", "trainer.train()", "trainer.evaluate()",
                   "save_model", "Done Loading the Train Data", "Done Loading the Eval Data"):
        assert needle in code, needle
    assert "*****VERDICTS*****" not in code


def test_adapter_path_switches_in_peftmodel_only_when_set():
    with_adapter = generate_bundle(make(**{"a.adapter_path": "adapters/run1"}))["script_code"]
    without = generate_bundle(make())["script_code"]
    assert "PeftModel" in with_adapter and "adapters/run1" in with_adapter
    assert "PeftModel" not in without


def test_quantization_emits_bitsandbytes_config():
    code = generate_bundle(make(task="fine_tune", **{"a.quantization": "4bit"}))["script_code"]
    assert "BitsAndBytesConfig" in code
    assert "BitsAndBytesConfig" not in generate_bundle(make(task="fine_tune"))["script_code"]


def test_script_has_no_hardcoded_reference_paths_or_bad_temperature_overwrite():
    for task in ("fine_tune", "inference"):
        code = generate_bundle(make(task=task))["script_code"]
        assert "model.generation_config.temperature" not in code
        assert "NOTE TO SELF" not in code
        assert "/project/" not in code and "/home/" not in code


def test_script_embeds_the_exact_config_hash_and_id():
    cfg = make()
    result = generate_bundle(cfg)
    assert cfg.config_id in result["script_code"]
    assert result["config_hash"] in result["script_code"]
