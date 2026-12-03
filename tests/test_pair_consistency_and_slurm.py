"""Unit and integration tests for Issue #63:

- Pair consistency validation (validate_pair_consistency)
- Optional a.adapter_path on ModelSection with preserved config_fingerprint()
- Adapter-enabled inference generation (PeftModel.from_pretrained + py_compile + verify.py)
- AllianceCan Fir daemon-less SLURM launcher (torchrun vs python) & ZIP packager
- UI support in app/main.py for a.adapter_path, parent_config_id, and pair consistency
"""

from __future__ import annotations

import io
import json
import py_compile
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.codegen import (  # noqa: E402
    ConfigValidationError,
    build_slurm_filename,
    generate_bundle,
    generate_slurm_script,
    package_bundle_zip,
)
from app.codegen.verify import (  # noqa: E402
    check_known_pitfalls,
    check_parameter_parity,
    check_parser_compatibility,
    check_reference_parity,
    check_syntax,
)
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for  # noqa: E402
from app.schemas import ConfigRecord, config_fingerprint  # noqa: E402
from app.store import get_parent_config_id, insert_config  # noqa: E402
from app.validation import validate_pair_consistency  # noqa: E402


def _make_cfg(model_id: str, task_type: str, **overrides: Any) -> ConfigRecord:
    payload = defaults_for(model_id, task_type)  # type: ignore[arg-type]
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key].update(value)
        else:
            payload[key] = value
    return ConfigRecord(**payload)


# ------------------------------------------------------------------
# 1. validate_pair_consistency
# ------------------------------------------------------------------


@pytest.mark.parametrize("model_id", [MISTRAL_ID, DEEPSEEK_ID])
def test_pair_consistency_passes_for_matching_defaults_and_evidence_ablation(
    model_id: str,
) -> None:
    ft = _make_cfg(model_id, "fine_tune")
    inf = _make_cfg(
        model_id,
        "inference",
        c={"evidence_config": "without_evidence"},
    )
    assert validate_pair_consistency(ft, inf) == []


def test_pair_consistency_flags_mismatched_assistant_prompt_and_verdict_marker() -> None:
    ft = _make_cfg(MISTRAL_ID, "fine_tune", p={"assistant_prompt": "### Response: "})
    inf = _make_cfg(
        MISTRAL_ID,
        "inference",
        p={"verdict_parse_marker": "### Response: Verdict: "},
    )
    issues = validate_pair_consistency(ft, inf)
    errors = [i for i in issues if i["level"] == "error"]
    assert any(i["field"] == "p.verdict_parse_marker" for i in errors)

    with pytest.raises(ConfigValidationError) as exc_info:
        generate_bundle(inf, parent_cfg=ft)
    assert any(
        i["field"] == "p.verdict_parse_marker" for i in exc_info.value.issues
    )


def test_pair_consistency_flags_model_labels_and_prompt_evidence_mismatches() -> None:
    ft = _make_cfg(MISTRAL_ID, "fine_tune")
    inf = _make_cfg(
        DEEPSEEK_ID,
        "inference",
        c={
            "label_values": ["Yes", "No"],
            "evidence_answers_used": 3,
            "missing_answer_placeholder": "N/A",
        },
        p={
            "system_prompt": "Different prompt",
            "user_prompt_template": "### Claim: {claim}\n",
            "chat_template_override": "{{ messages[0]['content'] }}",
        },
    )
    issues = validate_pair_consistency(ft, inf)
    by_field = {i["field"]: i for i in issues}
    assert by_field["a.model_id"]["level"] == "error"
    assert by_field["c.label_values"]["level"] == "error"
    assert by_field["p.system_prompt"]["level"] == "warning"
    assert by_field["p.user_prompt_template"]["level"] == "warning"
    assert by_field["p.chat_template_override"]["level"] == "warning"
    assert by_field["c.evidence_answers_used"]["level"] == "warning"
    assert by_field["c.missing_answer_placeholder"]["level"] == "warning"


def test_pair_consistency_warnings_do_not_block_generate_bundle() -> None:
    ft = _make_cfg(MISTRAL_ID, "fine_tune")
    inf = _make_cfg(
        MISTRAL_ID,
        "inference",
        p={"system_prompt": "Slightly adjusted system prompt."},
    )
    bundle = generate_bundle(inf, parent_cfg=ft)
    assert bundle["syntax_ok"] is True
    assert bundle["parity_ok"] is True
    assert any("system_prompt" in w for w in bundle["warnings"])


def test_pair_consistency_rejects_wrong_task_types() -> None:
    ft = _make_cfg(MISTRAL_ID, "inference")
    inf = _make_cfg(MISTRAL_ID, "fine_tune")
    issues = validate_pair_consistency(ft, inf)
    task_errors = [
        i for i in issues if i["field"] == "task_type" and i["level"] == "error"
    ]
    assert len(task_errors) == 2


# ------------------------------------------------------------------
# 2. a.adapter_path schema & config_fingerprint() regression
# ------------------------------------------------------------------


EXPECTED_BASE_HASHES = {
    (MISTRAL_ID, "fine_tune"): (
        "sha256:b7cef08e192189e53b564baab53fca76cd53465deaa1b9bd3daf4f1ebe00a768"
    ),
    (MISTRAL_ID, "inference"): (
        "sha256:8ce3c5603831be2705cbce76c76eb59c6814ad0e8c99b314e7cfb38a8bc42a47"
    ),
    (DEEPSEEK_ID, "fine_tune"): (
        "sha256:709193dfc34f9e8ceb2706a4e9189f8327b50d3ddd7215fd23387c3d9b9b2d32"
    ),
    (DEEPSEEK_ID, "inference"): (
        "sha256:a5acb41dc2d26ac2ec61f7f032c93c44fb1af2428f63333595fa3893bb2248ec"
    ),
}


@pytest.mark.parametrize(("model_id", "task_type"), list(EXPECTED_BASE_HASHES.keys()))
def test_config_fingerprint_unchanged_for_existing_configs(
    model_id: str,
    task_type: str,
) -> None:
    """Adding optional a.adapter_path must keep every existing config_hash identical."""
    cfg_none = _make_cfg(model_id, task_type)
    assert cfg_none.a.adapter_path is None
    assert config_fingerprint(cfg_none) == EXPECTED_BASE_HASHES[(model_id, task_type)]

    cfg_empty = _make_cfg(model_id, task_type, a={"adapter_path": ""})
    assert config_fingerprint(cfg_empty) == EXPECTED_BASE_HASHES[(model_id, task_type)]

    cfg_spaces = _make_cfg(model_id, task_type, a={"adapter_path": "   "})
    assert config_fingerprint(cfg_spaces) == EXPECTED_BASE_HASHES[(model_id, task_type)]


def test_config_fingerprint_changes_when_adapter_path_is_set() -> None:
    base = _make_cfg(MISTRAL_ID, "inference")
    with_adapter = _make_cfg(
        MISTRAL_ID,
        "inference",
        a={"adapter_path": "fineTuningOutput/final_model"},
    )
    assert config_fingerprint(with_adapter) != config_fingerprint(base)


# ------------------------------------------------------------------
# 3. Adapter-enabled inference codegen + py_compile + verify.py
# ------------------------------------------------------------------


@pytest.mark.parametrize("model_id", [MISTRAL_ID, DEEPSEEK_ID])
def test_adapter_inference_script_uses_peft_passes_py_compile_and_verify(
    model_id: str, tmp_path: Path
) -> None:
    adapter_dir = "fineTuningOutput/final_model"
    cfg = _make_cfg(model_id, "inference", a={"adapter_path": adapter_dir})
    bundle = generate_bundle(cfg)

    code = bundle["script_code"]
    assert "from peft import PeftModel" in code
    assert "PeftModel.from_pretrained(" in code
    assert adapter_dir in code
    assert "peft>=0.13.0" in bundle["requirements_txt"]

    script_file = tmp_path / bundle["script_filename"]
    script_file.write_text(code, encoding="utf-8")
    py_compile.compile(str(script_file), doraise=True)

    assert bundle["syntax_ok"] is True
    assert bundle["parity_ok"] is True, bundle["parity_diffs"]
    assert bundle["pitfall_issues"] == []
    assert bundle["marker_issues"] == []
    assert check_syntax(code, filename=bundle["script_filename"]) == (True, None)
    assert check_parameter_parity(cfg, code) == []
    assert check_reference_parity(cfg, code) == []
    assert check_known_pitfalls(cfg, code) == []
    assert check_parser_compatibility(cfg, bundle["script_filename"], code) == []


def test_adapter_inference_mutation_tests_catch_drift() -> None:
    cfg_adapter = _make_cfg(
        MISTRAL_ID,
        "inference",
        a={"adapter_path": "fineTuningOutput/final_model"},
    )
    code = generate_bundle(cfg_adapter)["script_code"]

    # Mutate 1: strip PeftModel.from_pretrained call
    removed_peft = code.replace("PeftModel.from_pretrained(", "dict(")
    diffs_removed = check_parameter_parity(cfg_adapter, removed_peft)
    assert any(d["field"] == "a.adapter_path" for d in diffs_removed)

    # Mutate 2: pass wrong adapter argument instead of CONFIG["adapter_path"]
    wrong_arg = code.replace('CONFIG["adapter_path"]', '"wrong/path"', 1)
    # Wait: the first occurrence is in PeftModel.from_pretrained
    diffs_arg = check_parameter_parity(cfg_adapter, wrong_arg)
    assert any(d["field"] == "a.adapter_path" for d in diffs_arg)

    # Mutate 3: mutate CONFIG["adapter_path"] value
    wrong_cfg_val = code.replace(
        "'adapter_path': 'fineTuningOutput/final_model'",
        "'adapter_path': 'other/dir'",
    )
    diffs_cfg = check_parameter_parity(cfg_adapter, wrong_cfg_val)
    assert any("adapter_path" in d["field"] for d in diffs_cfg)

    # Mutate 4: base inference config must reject unexpected PeftModel.from_pretrained
    cfg_base = _make_cfg(MISTRAL_ID, "inference")
    base_code = generate_bundle(cfg_base)["script_code"]
    assert "PeftModel" not in base_code
    assert check_parameter_parity(cfg_base, base_code) == []
    injected_peft = base_code.replace(
        "    model.eval()",
        '    model = PeftModel.from_pretrained(model, "rogue/adapter")\n    model.eval()',
    )
    diffs_base = check_parameter_parity(cfg_base, injected_peft)
    assert any(d["field"] == "a.adapter_path" for d in diffs_base)


# ------------------------------------------------------------------
# 4 & 5. Fir SLURM launcher & ZIP bundle packager
# ------------------------------------------------------------------


@pytest.mark.parametrize("model_id", [MISTRAL_ID, DEEPSEEK_ID])
@pytest.mark.parametrize("task_type", ["fine_tune", "inference"])
def test_slurm_bundle_torchrun_when_tp_plan_auto_and_daemonless(
    model_id: str,
    task_type: str,
) -> None:
    cfg = _make_cfg(model_id, task_type, a={"tp_plan": "auto", "device_map": None})
    bundle = generate_bundle(cfg, include_slurm=True)
    sh = bundle["slurm_script"]
    assert sh is not None
    assert sh.startswith("#!/bin/bash\n")
    assert "#SBATCH --job-name=" in sh
    assert "#SBATCH --account=" in sh
    assert "#SBATCH --gpus-per-node=2" in sh
    assert "#SBATCH --time=" in sh
    assert "torchrun --nproc_per_node=$SLURM_GPUS_ON_NODE" in sh
    assert bundle["script_filename"] in sh

    lowered = sh.lower()
    for forbidden in ("wandb", "mlflow", "tensorboard", "nohup", "nicegui", "uvicorn"):
        assert forbidden not in lowered


@pytest.mark.parametrize("task_type", ["fine_tune", "inference"])
def test_slurm_bundle_uses_python_for_single_gpu(task_type: str) -> None:
    cfg = _make_cfg(
        MISTRAL_ID,
        task_type,
        a={"tp_plan": None, "device_map": "auto"},
    )
    bundle = generate_bundle(cfg, include_slurm=True)
    sh = bundle["slurm_script"]
    assert sh is not None
    assert "#SBATCH --gpus-per-node=1" in sh
    assert f"python {bundle['script_filename']}" in sh
    assert "torchrun" not in sh

    direct_sh = generate_slurm_script(cfg)
    assert direct_sh == sh


def test_package_bundle_zip_with_and_without_slurm() -> None:
    cfg = _make_cfg(MISTRAL_ID, "inference")

    bundle_with_slurm = generate_bundle(cfg, include_slurm=True)
    zip_bytes = package_bundle_zip(bundle_with_slurm)
    expected_sh = build_slurm_filename(cfg)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert names == {
            bundle_with_slurm["script_filename"],
            "requirements.txt",
            "config.json",
            expected_sh,
        }
        assert zf.read(bundle_with_slurm["script_filename"]).decode("utf-8") == (
            bundle_with_slurm["script_code"]
        )
        assert zf.read("requirements.txt").decode("utf-8") == (
            bundle_with_slurm["requirements_txt"]
        )
        assert json.loads(zf.read("config.json").decode("utf-8"))["config_id"] == (
            cfg.config_id
        )
        assert zf.read(expected_sh).decode("utf-8") == bundle_with_slurm["slurm_script"]

    bundle_no_slurm = generate_bundle(cfg, include_slurm=False)
    assert bundle_no_slurm["slurm_script"] is None
    zip_no_slurm = package_bundle_zip(bundle_no_slurm)
    with zipfile.ZipFile(io.BytesIO(zip_no_slurm), "r") as zf:
        assert set(zf.namelist()) == {
            bundle_no_slurm["script_filename"],
            "requirements.txt",
            "config.json",
        }


def test_slurm_gen_pure_import_without_nicegui() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                "import app.codegen.slurm_gen; "
                "assert 'nicegui' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ------------------------------------------------------------------
# 6. UI support in app/main.py for a.adapter_path & parent_config_id
# ------------------------------------------------------------------


def test_main_ui_adapter_path_parent_link_and_pair_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("nicegui")
    db_path = tmp_path / "ui_pair.db"
    monkeypatch.setenv("LLM_CONFIG_DB_PATH", str(db_path))

    # Pre-seed a fine-tune config with a custom assistant_prompt
    ft_cfg = _make_cfg(
        MISTRAL_ID,
        "fine_tune",
        p={"assistant_prompt": "### CustomVerdict: "},
    )
    insert_config(ft_cfg, db_path)

    from app.main import create_app

    platform = create_app()
    assert "a.adapter_path" in platform.field_widgets
    assert "parent_config_id" in platform.field_widgets
    assert platform.inference_adapter_container.visible is False

    # Switch to inference: adapter path & parent selector become visible
    platform.on_task_type_changed(SimpleNamespace(value="inference"))
    assert platform.inference_adapter_container.visible is True
    assert ft_cfg.config_id in platform.parent_config_select.options

    # Edit adapter_path and link the parent fine-tune config
    platform.field_widgets["a.adapter_path"].value = "fineTuningOutput/final_model"
    platform.parent_config_select.value = ft_cfg.config_id
    platform.on_parent_config_changed(SimpleNamespace(value=ft_cfg.config_id))

    # Mismatched verdict_parse_marker (default vs "### CustomVerdict: ") must block save
    assert platform.console._save_button.enabled is False
    assert "Error" in platform.status_text

    # Fix p.verdict_parse_marker -> pair check passes and Save becomes enabled
    platform.field_widgets["p.verdict_parse_marker"].value = "### CustomVerdict: "
    platform.console.refresh()
    assert platform.console._save_button.enabled is True

    built = platform.build_config_record()
    assert built.a.adapter_path == "fineTuningOutput/final_model"
    platform.save_to_db(built)
    assert get_parent_config_id(built.config_id, db_path) == ft_cfg.config_id

    # Script Export also sees adapter_path and parent_cfg cleanly
    gen_state = platform.generator_panel.generate()
    assert gen_state.blocked is False
    assert gen_state.result is not None
    assert "PeftModel.from_pretrained" in gen_state.result["script_code"]

    # Reset clears adapter_path & parent_config_id; load_saved_config restores them
    platform.reset_to_defaults()
    assert platform.selected_parent_config_id is None
    assert platform.build_config_record().a.adapter_path is None

    platform.load_saved_config(built.config_id)
    assert platform.selected_parent_config_id == ft_cfg.config_id
    assert platform.parent_config_select.value == ft_cfg.config_id
    assert platform.build_config_record().a.adapter_path == "fineTuningOutput/final_model"
