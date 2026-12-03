"""AllianceCan Fir HPC daemon-less SLURM launcher and ZIP bundle packager (issue #63).

This module is pure Python and must never import ``nicegui``.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from app.registry import get_model
from app.schemas import ConfigRecord

if TYPE_CHECKING:
    from app.codegen.planner import ScriptPlan


def _id8_for(config_id: str) -> str:
    """Return up to the first 8 alphanumeric characters of ``config_id``."""
    cleaned = re.sub(r"[^0-9A-Za-z]", "", config_id)
    return cleaned[:8] or "00000000"


def build_slurm_filename(task_type: str, config_id: str) -> str:
    """Return the canonical SLURM launcher filename ``run_<task>_<id8>.sh``."""
    return f"run_{task_type}_{_id8_for(config_id)}.sh"


def generate_slurm_script(
    cfg: ConfigRecord,
    *,
    script_filename: str | None = None,
    plan: ScriptPlan | None = None,
    account: str = "def-PLACEHOLDER",
    time_limit: str | None = None,
    cpus_per_task: int = 4,
    mem: str | None = None,
    venv_path: str = "$HOME/venv/bin/activate",
) -> str:
    """Generate a daemon-less AllianceCan Fir ``sbatch`` launcher script.

    Emits ``torchrun`` when ``cfg.a.tp_plan`` is set (multi-GPU tensor parallel)
    and ``python`` when single-GPU. Strictly daemon-less for Fir HPC compliance.
    """
    from app.codegen.planner import build_script_filename

    base_model_id = cfg.a.model_id or cfg.model_id
    target_script = script_filename or (
        plan.script_filename if plan is not None else build_script_filename(cfg)
    )
    id8 = _id8_for(cfg.config_id)
    job_name = f"llm-{cfg.task_type.replace('_', '-')}-{id8}"

    try:
        meta = get_model(base_model_id)
        min_vram_gb = meta.min_gpu_memory_bf16_gb
    except ValueError:
        min_vram_gb = 80

    uses_tp = bool(cfg.a.tp_plan and str(cfg.a.tp_plan).strip())
    gpus_per_node = 2 if uses_tp else 1
    resolved_mem = mem or ("96G" if min_vram_gb >= 80 else "64G")
    resolved_time = time_limit or (
        "06:00:00" if cfg.task_type == "fine_tune" else "02:00:00"
    )

    offline_exports = ""
    if cfg.a.local_files_only:
        offline_exports = (
            "export HF_HUB_OFFLINE=1\n"
            "export TRANSFORMERS_OFFLINE=1\n"
        )

    if uses_tp:
        launch_block = (
            f': "${{SLURM_GPUS_ON_NODE:={gpus_per_node}}}"\n'
            f"torchrun --nproc_per_node=$SLURM_GPUS_ON_NODE {target_script}\n"
        )
    else:
        launch_block = f"python {target_script}\n"

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --account={account}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks-per-node=1",
        f"#SBATCH --gpus-per-node={gpus_per_node}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --mem={resolved_mem}",
        f"#SBATCH --time={resolved_time}",
        "#SBATCH --output=%x-%j.out",
        "#SBATCH --error=%x-%j.err",
        "",
        f"# AllianceCan Fir HPC daemon-less batch script for {cfg.task_type}",
        f"# Model: {base_model_id} (min VRAM bf16: ~{min_vram_gb} GB)",
        "# Replace --account=def-PLACEHOLDER with your CCDB allocation before submitting.",
        "",
        "set -euo pipefail",
        "",
        "module load StdEnv/2023 python/3.11 cuda/12.2",
        f'if [ -f "{venv_path}" ]; then',
        f'    source "{venv_path}"',
        "fi",
        "",
        offline_exports + "export TOKENIZERS_PARALLELISM=false",
        "",
        launch_block.rstrip("\n"),
    ]
    return "\n".join(lines) + "\n"


def package_bundle_zip(bundle: Mapping[str, Any]) -> bytes:
    """Package a ``GenerationResult`` bundle into an in-memory ``.zip`` archive.

    Always includes the generated ``.py`` script, ``requirements.txt``, and
    ``config.json``. Includes ``run_<task>_<id8>.sh`` when ``slurm_script`` is
    present and non-empty; omits it otherwise.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(bundle["script_filename"], bundle["script_code"])
        zf.writestr("requirements.txt", bundle["requirements_txt"])
        zf.writestr("config.json", bundle["config_json"])
        slurm_script = bundle.get("slurm_script")
        if isinstance(slurm_script, str) and slurm_script.strip():
            slurm_filename = build_slurm_filename(
                str(bundle["task_type"]),
                str(bundle["config_id"]),
            )
            zf.writestr(slurm_filename, slurm_script)
    return buf.getvalue()


__all__ = [
    "build_slurm_filename",
    "generate_slurm_script",
    "package_bundle_zip",
]
