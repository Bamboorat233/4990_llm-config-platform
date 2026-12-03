# User Guide & Technical Documentation (v3.0)

> **LLM Fact-Checking Configuration Platform** · COMP-4990 · University of Windsor

This guide is both the end-user manual and the technical design reference for the **v3.0** release of the LLM Fact-Checking Configuration Platform. It covers environment setup, system architecture, the SQLite database schema, script generation and AST verification internals, the AllianceCan Fir daemon-less push-pull workflow, step-by-step UI operation, and troubleshooting.

---

## Table of Contents

1. [Environment Setup](#1-environment-setup)
2. [System Architecture & Module Overview](#2-system-architecture--module-overview)
3. [SQLite Schema & Persistence](#3-sqlite-schema--persistence)
4. [Code Generation & Verification Logic](#4-code-generation--verification-logic)
5. [Fir Daemon-Less Push-Pull Workflow](#5-fir-daemon-less-push-pull-workflow)
6. [End-to-End User Manual](#6-end-to-end-user-manual)
7. [Troubleshooting Validation Errors & Log Anomalies](#7-troubleshooting-validation-errors--log-anomalies)

---

## 1. Environment Setup

### Prerequisites

- **Python 3.11+** (includes `sqlite3` and `ast` in the standard library; no external database server is needed)
- **Git**
- A modern web browser (Chrome, Edge, Firefox, or Safari)

> **Two separate `requirements.txt` files:** The repository root [`requirements.txt`](../requirements.txt) installs only the local NiceGUI workbench (`nicegui>=2.0`, `pydantic>=2.10`). Heavy ML dependencies (`torch`, `transformers`, `trl`, `peft`, `bitsandbytes`, `mistral-common`) are emitted per experiment by **Script Export** (`app/codegen/deps_gen.py`) for installation on the GPU cluster.

### Fresh Virtual Environment & Launch

#### Windows (PowerShell)

```powershell
git clone https://github.com/Bamboorat233/4990_llm-config-platform.git
cd 4990_llm-config-platform
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.main
```

#### macOS / Linux

```bash
git clone https://github.com/Bamboorat233/4990_llm-config-platform.git
cd 4990_llm-config-platform
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.main
```

Once started, open `http://localhost:8080` in your browser.

### Verification Commands (Tests & Language Policy)

Install `pytest` if not already present in the virtual environment, then run the automated test suite and the repository English-only policy check:

```bash
python -m pip install pytest
python -m pytest -v
python .github/scripts/check_no_cjk.py
```

Expected results:
- `python -m pytest -v` executes the full suite (900+ tests covering M1.0, M2.0, M2.5, and M3.0; 12 slow/optional tests skip automatically unless `LOGS_DIR` points to raw full-size cluster logs).
- `python .github/scripts/check_no_cjk.py` prints `OK: no CJK characters in tracked files.` and exits with status `0`.

### Optional Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_CONFIG_DB_PATH` | `data/platform.db` | Overrides the SQLite database path used by `app/store.py`. |
| `LOGS_DIR` | *(unset)* | Points slow fixture tests to a local directory containing un-trimmed raw cluster logs. |

---

## 2. System Architecture & Module Overview

### Architectural Invariants

1. **Pure-Python Domain Core:** `app/registry.py`, `app/schemas.py`, `app/validation.py`, `app/store.py`, `app/scoring.py`, `app/compare.py`, `app/codegen/*`, and `app/parsing/*` never import `nicegui`. Every UI module in `app/ui/` imports `nicegui` lazily inside its panel class or builder, allowing headless unit testing of frozen snapshot view-models without starting a web server.
2. **Typed Cross-Module Contracts:** All cross-layer payloads conform to the seven typed contracts in [`specs/interfaces.md`](../specs/interfaces.md) (§1 Field paths, §2 `defaults_for`, §3 `ValidationIssue`, §4 `ParseResult`, §5 `ScoreReport`, §6 `GenerationResult`, §7 `ComparisonReport`).
3. **Non-Blocking UI Execution:** Long-running log parsing and verdict extraction run off the UI event loop via NiceGUI's `run.io_bound`.
4. **Deterministic Deduplication & Traceability:** Configurations are fingerprinted with SHA-256 (`config_fingerprint()`), logs are hashed by byte content (`source_sha256`), and generated scripts are hashed (`script_sha256`) and persisted in `artifacts`.

### End-to-End Architecture Diagram

```mermaid
flowchart TD
    Researcher["Researcher (Local Browser)"] --> MainUI["app/main.py (NiceGUI Workbench)"]
    Registry["app/registry.py (ModelMeta & defaults_for)"] --> MainUI

    subgraph ConfigLayer["1. Configure & Validate"]
        MainUI --> Schemas["app/schemas.py (ConfigRecord & config_fingerprint)"]
        Schemas --> Validation["app/validation.py (Rules 1-10, kwargs, pair check)"]
        Validation --> Console["app/ui/console.py & prompt_preview.py"]
    end

    subgraph StorageLayer["Local Persistence"]
        Store["app/store.py (init_db & CRUD)"] <--> DB[("data/platform.db")]
    end

    Schemas <--> Store

    subgraph ExportLayer["2. Script Export & Verification"]
        Schemas --> Planner["app/codegen/planner.py (Pre-flight gate & ScriptPlan)"]
        Planner --> Generators["fine_tune_gen.py / inference_gen.py / deps_gen.py / slurm_gen.py"]
        Generators --> Verifier["app/codegen/verify.py (Syntax, Parity, Pitfalls, Markers)"]
        Verifier --> ExportUI["app/ui/generator.py (.py, .txt, .json, .sh, .zip, Save Artifact)"]
    end

    ExportUI -->|Save GenerationResult| Store
    ExportUI -->|Manual transfer: scp / rsync| Fir["AllianceCan Fir HPC (sbatch)"]

    subgraph ResultsLayer["3. Run Results & Scoring"]
        Fir -->|Download stdout .out/.log| ResultsUI["app/ui/results.py"]
        ResultsUI --> Parser["app/parsing/ (detect, errors, training_log, inference_log, verdicts)"]
        Parser --> Scoring["app/scoring.py (Exact & Inclusive ScoreReport)"]
        Scoring --> ResultsUI
    end

    ResultsUI <-->|Persist runs & scores| Store

    subgraph CompareLayer["4. Experiment Comparison"]
        Store --> Compare["app/compare.py (diff_configs, compare_experiments, check_comparable)"]
        Compare --> CompareUI["app/ui/compare.py (Side-by-side diffs, deltas, .md export)"]
    end
```

### Module & Class Relationship Diagram

```mermaid
classDiagram
    class schemas {
        +ConfigRecord
        +ModelSection
        +TokenizerSection
        +DataSection
        +OptimizerSection
        +EncodingSection
        +GenerationSection
        +DecodingSection
        +PromptSection
        +config_fingerprint(cfg)
    }

    class registry {
        +ModelMeta
        +MODELS
        +get_model(model_id)
        +defaults_for(model_id, task_type)
    }

    class validation {
        +KWARGS_WHITELISTS
        +validate_cross_fields(cfg)
        +validate_kwargs_section(h)
        +validate_pair_consistency(ft_cfg, inf_cfg)
    }

    class store {
        +init_db(db_path)
        +insert_config(cfg, parent_config_id)
        +set_parent_config(cid, parent_id)
        +insert_run(result, config_id)
        +upsert_score(run_id, report)
        +insert_artifact(result)
    }

    class codegen {
        +ScriptPlan
        +GenerationResult
        +generate_bundle(cfg, include_slurm, parent_cfg)
        +generate_slurm_script(cfg)
        +package_bundle_zip(result)
    }

    class verify {
        +check_syntax(code)
        +check_parameter_parity(cfg, code)
        +check_reference_parity(cfg, code)
        +check_known_pitfalls(cfg, code)
        +check_parser_compatibility(cfg, filename, code)
    }

    class parser {
        +ParseResult
        +parse_log_file(path)
        +detect(path)
        +TrainingProgress
        +InferenceProgress
    }

    class verdicts {
        +extract_verdicts_with_source(path, marker, labels)
        +verdict_source(layout)
    }

    class scoring {
        +VerdictRecord
        +ScoreReport
        +score_verdicts(verdicts, gold_labels)
        +render_report_markdown(report)
        +load_gold_labels(path)
    }

    class compare {
        +ComparisonReport
        +diff_configs(cfg_a, cfg_b)
        +compare_experiments(id_a, id_b)
        +compare_runs(run_a, run_b)
        +check_comparable(report)
        +render_comparison_markdown(report)
    }

    class ui {
        +PlatformUI
        +ValidationConsole
        +GeneratorPanel
        +ResultsPanel
        +ComparePanel
    }

    registry --> schemas : supplies defaults
    schemas --> validation : validated by
    schemas --> store : serialized to
    validation --> codegen : pre-flight gate
    codegen --> verify : verifies output
    codegen --> store : persists artifacts
    parser --> verdicts : feeds output_format
    verdicts --> scoring : produces VerdictRecord
    scoring --> store : persists ScoreReport
    store --> compare : supplies configs, runs, scores
    scoring --> compare : supplies ScoreReport
    ui --> schemas
    ui --> validation
    ui --> store
    ui --> codegen
    ui --> parser
    ui --> verdicts
    ui --> scoring
    ui --> compare
```

### Module Responsibility Summary

| Package / Module | Responsibility | Pure Python? |
| --- | --- | --- |
| `app/registry.py` | Static `ModelMeta` facts for Mistral-24B and DeepSeek-32B plus `defaults_for()` | Yes |
| `app/schemas.py` | Strict Pydantic v2 `ConfigRecord` (`extra="forbid"`) and `config_fingerprint()` | Yes |
| `app/validation.py` | 10 cross-field rules, `KWARGS_WHITELISTS`, `validate_pair_consistency()` | Yes |
| `app/store.py` | SQLite schema creation/migration and CRUD for `configs`, `runs`, `scores`, `artifacts` | Yes |
| `app/codegen/` | `planner.py`, `fine_tune_gen.py`, `inference_gen.py`, `deps_gen.py`, `slurm_gen.py`, `verify.py` | Yes |
| `app/parsing/` | `errors.py`, `detect.py`, `training_log.py`, `inference_log.py`, `verdicts.py` | Yes |
| `app/scoring.py` | Index-aligned Exact & Inclusive scoring, confusion matrix, Markdown renderer | Yes |
| `app/compare.py` | Dotted-path config diff, run/experiment comparison, `check_comparable`, Markdown export | Yes |
| `app/ui/` | Lazy NiceGUI panels (`console.py`, `prompt_preview.py`, `kwargs_panel.py`, `generator.py`, `results.py`, `compare.py`) | Lazy NiceGUI |
| `app/main.py` | NiceGUI workbench shell, form state binding, left drawer, right `side_tabs` | NiceGUI UI |

---

## 3. SQLite Schema & Persistence

All persistence lives in [`app/store.py`](../app/store.py), targeting `data/platform.db` by default (overridable via `LLM_CONFIG_DB_PATH` or the `db_path` parameter on every public function). Calling `init_db()` creates missing tables and runs safe `ALTER TABLE` migrations (`configs.name`, `configs.parent_config_id`) without altering existing rows.

### Entity-Relationship Diagram

```mermaid
erDiagram
    configs ||--o{ configs : "parent_config_id (fine_tune -> inference)"
    configs ||--o{ runs : "config_id"
    configs ||--o{ artifacts : "config_id"
    runs ||--o| scores : "run_id"

    configs {
        TEXT config_id PK
        TEXT config_hash UK "sha256 of functional payload"
        TEXT model_id
        TEXT task_type "fine_tune | inference"
        TEXT run_status "default pending"
        TEXT created_at "UTC ISO-8601 Z"
        TEXT created_by "nullable"
        TEXT notes "nullable"
        TEXT payload_json "full ConfigRecord JSON"
        TEXT name "nullable unique display label e.g. C1"
        TEXT parent_config_id FK "nullable -> configs.config_id"
    }

    runs {
        TEXT run_id PK
        TEXT config_id FK "nullable -> configs.config_id"
        TEXT source_path
        TEXT source_sha256 "SHA-256 of raw log bytes"
        TEXT family "fine_tune | inference | checkpoint_export | unknown"
        TEXT status "success | error | terminated | unknown"
        TEXT created_at "UTC ISO-8601 Z"
        TEXT payload_json "full ParseResult JSON"
    }

    scores {
        TEXT run_id PK,FK "-> runs.run_id"
        TEXT created_at "UTC ISO-8601 Z"
        TEXT payload_json "full ScoreReport JSON"
    }

    artifacts {
        TEXT artifact_id PK
        TEXT config_id FK "-> configs.config_id"
        TEXT script_filename
        TEXT script_sha256 "SHA-256 of script_code"
        TEXT task_type "fine_tune | inference"
        TEXT created_at "UTC ISO-8601 Z"
        TEXT payload_json "full GenerationResult JSON"
    }
```

### Table Semantics & Deduplication Rules

1. **`configs`**:
   - **`config_hash` (`UNIQUE NOT NULL`)**: Computed by `config_fingerprint(cfg)` over functional fields (`model_id`, `task_type`, `a`-`h`, `p`), excluding bookkeeping keys (`config_id`, `config_hash`, `run_status`, `created_at`, `created_by`, `notes`). Blank/whitespace `a.adapter_path` values are omitted before hashing so M1/M2 hashes remain invariant. Attempting to save an identical config raises `ValueError` referencing the existing `config_id`.
   - **`name`**: Optional case-insensitive unique display name (e.g., `C1`) stored outside `payload_json`, so renaming never changes `config_hash`.
   - **`parent_config_id`**: Nullable foreign key referencing a saved `fine_tune` config (`_validate_parent_link` rejects self-links, missing IDs, or parents whose `task_type != "fine_tune"`). Deleting a parent config sets `parent_config_id = NULL` on children (`delete_config`).
2. **`runs`**:
   - **`UNIQUE (config_id, source_sha256)`**: Linking the exact same log bytes to the same `config_id` reuses the existing `run_id`. Unlinked logs (`config_id IS NULL`) also deduplicate by `source_sha256` inside `insert_run()`.
3. **`scores`**:
   - **`run_id PRIMARY KEY REFERENCES runs(run_id)`**: Stores at most one `ScoreReport` per run. `upsert_score()` uses `ON CONFLICT (run_id) DO UPDATE` so re-scoring with corrected gold labels updates the row cleanly.
4. **`artifacts`**:
   - **`UNIQUE (config_id, script_sha256)`**: Persisted when the user clicks **Save Artifact**, **Download .py**, or **Download Bundle (.zip)** on a saved config. Downloading the same script again reuses the existing `artifact_id`. Deleting a config cascade-deletes its `artifacts` rows (`delete_config`). `find_artifact_by_sha(script_sha256)` traces any script file back to its saved config.

---

## 4. Code Generation & Verification Logic

The codegen pipeline lives in `app/codegen/` with single public entry point `generate_bundle(cfg, *, include_slurm=False, parent_cfg=None) -> GenerationResult`.

### Step 1: Pre-Flight Validation Gate & `ScriptPlan` (`app/codegen/planner.py`)

Before emitting code, `build_script_plan()` runs:
1. `validate_cross_fields(cfg)` (10 compatibility rules)
2. `validate_kwargs_section(cfg.h)` (stage whitelists for `load_model`, `load_tokenizer`, `encode`, `generate`)
3. `validate_pair_consistency(parent_cfg, cfg)` (when `parent_cfg` is provided)

Any `level == "error"` issue raises `ConfigValidationError(issues)` and blocks generation. Issues with `level == "warning"` (such as DeepSeek non-empty `p.system_prompt` or optional prompt-drift warnings) never block and are returned in `GenerationResult["warnings"]`.

Valid configs produce a frozen `ScriptPlan` with canonical script filename:
- `fineTune_<ModelTag>_<id8>.py` (where `<ModelTag>` is `Mistral24B` or `DeepSeek32B` and `<id8>` is the first 8 alphanumeric characters of `config_id`)
- `inference_<ModelTag>_<id8>.py`

This guarantees `family_for_script(script_filename) == cfg.task_type` in `app/parsing/errors.py`.

### Step 2: Deterministic Template & Injection Generators

- **No ad-hoc parameter concatenation:** Both `fine_tune_gen.py` and `inference_gen.py` inject a deterministic top-level `CONFIG = {...}` literal dictionary plus an `argparse` CLI override layer (`--modelId`, `--trainDataFile`, `--evalDataFile`, `--testDataFile`, `--outputDir`, `--saveModelDir`, `--temperature`).
- **`a.adapter_path` & `PeftModel`:**
  - When `a.adapter_path` is unset (`None` or whitespace), `config_fingerprint()` excludes it so M1/M2 hashes stay identical, and inference loads only the base `AutoModelForCausalLM`.
  - When `a.adapter_path` is set on an inference config, `inference_gen.py` imports `from peft import PeftModel`, calls `PeftModel.from_pretrained(model, CONFIG["adapter_path"], local_files_only=...)`, and `deps_gen.py` adds `peft>=0.13.0`.
- **Fine-Tune (`fine_tune_gen.py`):** Emits conditional `BitsAndBytesConfig`, `AutoModelForCausalLM.from_pretrained`, `AutoTokenizer.from_pretrained`, `LoraConfig`, `model.add_adapter(lora_config)`, shared `build_messages()` + `build_dataset()` helpers, `SFTConfig`, `SFTTrainer`, `trainer.train()`, `trainer.evaluate()`, and `trainer.save_model(save_model_dir)` (default `<output_dir>/final_model`).
- **Inference (`inference_gen.py`):** Implements all 7 `c.evidence_config` modes inside `select_evidence_items()` + `format_evidence_items()` (`with_evidence`, `without_evidence`, `random_evidence`, `question_only`, `answer_only`, `all_questions_last_answer`, `all_questions_all_but_last_answer`), applies chat template with optional `p.chat_template_override` and `f.forced_prefix`, forwards `attention_mask` for both `batch_size == 1` and `batch_size > 1`, extracts verdicts with `rfind(verdict_parse_marker)`, and prints parser-compatible banners (`*****INPUTS*****`, `*****OUTPUT*****`, `*****VERDICTS*****`) and `idx | verdict` table rows.
- **Dependencies (`deps_gen.py`):** Always emits core libraries (`torch`, `transformers`, `accelerate`, `datasets`, `numpy`, `scikit-learn`, `safetensors`, `sentencepiece`, `protobuf`), plus conditionally:
  - `trl>=0.12.0` and `peft>=0.13.0` for `fine_tune` (and `peft>=0.13.0` for inference with `a.adapter_path`)
  - `bitsandbytes>=0.44.0` when `a.quantization in ("4bit", "8bit")` or `"8bit" in d.sft.optim`
  - `mistral-common>=1.5.2` when `model_id == MISTRAL_ID`
  - `flash-attn>=2.6.0` when `a.attn_implementation == "flash_attention_2"`

### Step 3: AST Verification & 6/6 Pitfall Guards (`app/codegen/verify.py`)

Every generated script runs through five automated checks before being returned:

1. **`check_syntax`**: Runs `ast.parse()` and `compile(..., "exec")`.
2. **`check_parameter_parity`**: Walks the AST to verify every key in the embedded `CONFIG` literal AND every library call-site keyword argument (`AutoModelForCausalLM.from_pretrained`, `AutoTokenizer.from_pretrained`, `BitsAndBytesConfig`, `LoraConfig`, `SFTConfig`, `SFTTrainer`, `PeftModel.from_pretrained`, `tokenizer.apply_chat_template`, `tokenizer()`, `model.generate`, `tokenizer.decode`).
3. **`check_reference_parity`**: Checks every required helper and call-site keyword against `tests/fixtures/reference_sections.json`.
4. **`check_known_pitfalls`**: Verifies all 6 reference-script defects are eliminated and `init_process_group` never hard-codes `rank=0`:
   - *Defect 1*: `format_evidence_items()` exists and no unparenthesized `### Question:` ternary drops questions when `top_k_doc` is empty.
   - *Defect 2*: `<myPadToken>` never appears; `tokenizer.pad_token` uses the validated model token.
   - *Defect 3*: No post-load `tokenizer.fix_mistral_regex =`; passed into `AutoTokenizer.from_pretrained()` for Mistral only.
   - *Defect 4*: Shared `build_messages()` / `build_dataset()` helpers keep `p.assistant_prompt` identical across train/eval/inference (no `NOTE TO SELF` or drifting `"### Response:"`).
   - *Defect 5*: Top-level `CONFIG` + `parse_args()` CLI overrides; no hardcoded paths or `model.generation_config.temperature = 0.1` overwrite.
   - *Defect 6*: `set_reproducibility_seed()` is defined and called, and `SFTConfig(seed=...)` is present for fine-tuning.
5. **`check_parser_compatibility`**: Confirms `family_for_script(script_filename) == cfg.task_type` and verifies all required phase timestamp strings and banners expected by `app/parsing/detect.py` and `app/parsing/verdicts.py` are present.

### Step 4: Fir SLURM Launcher & ZIP Bundle (`app/codegen/slurm_gen.py`)

When `include_slurm=True` (default in the Script Export UI), `generate_slurm_script()` creates `run_<task_type>_<id8>.sh`:
- Sizes `#SBATCH --gpus-per-node` (`2` when `a.tp_plan` is set, `1` for single-GPU) and `#SBATCH --mem` (`96G` when `ModelMeta.min_gpu_memory_bf16_gb >= 80`, else `64G`) and `--time` (`06:00:00` for `fine_tune`, `02:00:00` for `inference`).
- Emits `export HF_HUB_OFFLINE=1` and `export TRANSFORMERS_OFFLINE=1` when `a.local_files_only` is `True`.
- Launches with `torchrun --nproc_per_node=$SLURM_GPUS_ON_NODE <script>` when `a.tp_plan` is truthy, or `python <script>` for single-GPU configs.
- Remains strictly daemon-less (no `wandb`, `mlflow`, `tensorboard`, `nohup`, `nicegui`, or `uvicorn`).
- `package_bundle_zip(result)` packages `<script_filename>`, `requirements.txt`, `config.json`, and `run_<task_type>_<id8>.sh` into an in-memory `.zip` archive.

---

## 5. Fir Daemon-Less Push-Pull Workflow

Because AllianceCan **Fir** allocation rules prohibit persistent background daemons, web UIs, or long-lived services on login/compute nodes, execution is strictly batch and asynchronous:

```text
[Local Workbench] --(1) Download .zip bundle--> [scp/rsync to Fir]
                                                       |
                                              (2) sbatch run_<task>_<id8>.sh
                                                       |
[Local Workbench] <--(3) Pull *.out / *.log------------+
       |
  (4) Run Results: parse_log_file -> extract_verdicts_with_source -> score_verdicts -> SQLite
       |
  (5) Compare: diff_configs + compare_experiments -> Markdown report
```

### Step-by-Step Push-Pull Guide

1. **Configure & Save Locally:** Build and validate your `fine_tune` or `inference` configuration in the local workbench, save it to `data/platform.db`, and link `parent_config_id` / `a.adapter_path` for fine-tuned inference runs.
2. **Export Verified Bundle:** In **Script Export**, verify all 4 badges are green and click **Download Bundle (.zip)** (which also saves an `artifacts` record).
3. **Transfer & Submit on Fir:**
   - Copy the `.zip` (or individual files) to your Fir project/scratch directory (`scp` / `rsync`).
   - Edit `#SBATCH --account=def-PLACEHOLDER` in `run_<task>_<id8>.sh` to your CCDB allocation and confirm `venv_path` / local Hugging Face model paths (or pass `--modelId` / `--trainDataFile` / `--testDataFile` / `--outputDir` CLI overrides).
   - Install any missing dependencies from the bundle's `requirements.txt` in your Fir virtualenv (using `--no-index` / AllianceCan wheels as appropriate).
   - Submit the batch job: `sbatch run_<task>_<id8>.sh`.
4. **Pull Log & Import in Run Results:** Copy the SLURM stdout file (`%x-%j.out` or `.log`) back to your local machine, open **Run Results**, upload the log, and link the saved `config_id`.
5. **Parse & Score (Exact vs. Inclusive & Option B):**
   - `parse_log_file()` classifies `family`, `status`, `scenario`, phase outcomes (`succeeded`, `failed`, `terminated`, `not_reached`), `output_format` (`banner`, `think`, or `table_only`), and `progress`.
   - `extract_verdicts_with_source()` extracts per-record verdicts using `p.verdict_parse_marker` (for `banner`), `### Response:` + `Verdict: ` (for `think`), or the cross-checked script tables (for `table_only`).
   - **Option B fallback failure policy:** In `think` and `table_only` layouts, if the model failed to output `Verdict: <verdict>` and the script's second table filled in a fallback label, that record stays a failure (`empty` or `unparsed`, `parsed=None`) rather than `recovered`.
   - **Dual denominators:**
     - **Exact Match (`exact_metrics`, mirrored at top level):** Accuracy, Macro-F1, Micro-F1, Weighted-F1, and per-class P/R/F1 are computed strictly over `kind == "exact"` records (denominator = `exact`), while `recovered`, `empty`, `out_of_set`, `unparsed`, and `unfinished` go into `__INVALID__` in the 3x4 confusion matrix.
     - **Inclusive (`inclusive_metrics`):** Computed over `kind in ("exact", "recovered")` records (denominator = `exact + recovered`), allowing researchers to quantify formatting-only losses (`False</s>`, `Conflicting.`).
     - **`empty_rate` and `invalid_rate`:** Always use the full gold set size `records` as denominator (`empty / records` and `(empty + out_of_set + unparsed + unfinished) / records`). Any `unfinished > 0` sets `complete = False` and displays the **Incomplete Run** banner.
6. **Compare Runs:** Switch to **Compare** to inspect parameter differences and `B - A` metric deltas across saved configs and runs.

> **Verification Basis in v3.0:** Because Fir execution stays offline, M3.0 verification uses the real **Successful** output logs from the team SharePoint (`s02`, `s03`, `s04`, `s07`, `s12`, `s13`), the errant/terminated cluster fixtures in `tests/fixtures/logs/`, and synthetic end-to-end fixtures matching generated script markers.

---

## 6. End-to-End User Manual

### 6.1 Left Drawer: Saved Configurations

Click the top-left menu icon to open **Saved Configurations**:
- **Load (`file_open`):** Loads a saved config into the form and sets it as `Active`.
- **Rename (`edit`):** Assigns a short citation label such as `C1` (unique, case-insensitive; does not alter `config_hash`).
- **Duplicate (`content_copy`):** Clones settings into a new unsaved draft with a fresh `config_id` and timestamp so you can tweak one parameter and save a new experiment.
- **Delete (`delete_outline`):** Permanently removes the config, clears `parent_config_id` links pointing to it, and deletes its `artifacts`.

### 6.2 Tab 1 & 2: Configure & Validate (`Validation & JSON` + `Prompt Preview`)

1. **Experiment & Target Model:** Select `Mistral-Small-24B` or `DeepSeek-R1-Distill-32B`, toggle **Fine-Tune** or **Inference**, and optionally enter **Researcher / Author** and **Experiment Notes**.
2. **Prompts:** Edit `p.system_prompt`, `p.user_prompt_template`, `p.assistant_prompt` (for `fine_tune`), and `p.verdict_parse_marker` (auto-synced with `assistant_prompt`). Press `Space` in an empty prompt input to populate the model's default text.
3. **Pipeline Parameters (`a`-`h`):**
   - **`a · Model`:** Set `dtype`, `tp_plan` / `device_map`, `attn_implementation`, `quantization`, `local_files_only`, `trust_remote_code`. For `inference`, you may also set `a.adapter_path` (e.g., `fineTuningOutput/final_model`) and choose a **Linked Fine-Tune Config** (`parent_config_id`).
   - **`b · Tokenizer`:** Configure `padding_side`, `pad_token`, `fix_mistral_regex`, `use_fast`, `model_max_length`, `truncation_side`.
   - **`c · Data`:** Set `train_data_file`/`eval_data_file` (fine-tune) or `test_data_file`/`evidence_config` (inference), `label_values`, `missing_answer_placeholder`, `evidence_answers_used`, `max_seq_length`.
   - **`d · Optimizer`:** Read-only fixed research preset (`r=64`, `lora_alpha=16`, `learning_rate=2e-4`, `seed=42`, etc.) shown during `fine_tune`.
   - **`e · Encoding` / `f · Generation` / `g · Decoding`:** Tokenization, sampling (`temperature`, `top_p`, `top_k`, `do_sample`, `batch_size`, `forced_prefix`), and decoding flags.
   - **`h · Extra kwargs`:** Add stage-specific optional keyword arguments (`load_model`, `load_tokenizer`, `encode`, `generate`) validated against `KWARGS_WHITELISTS`.
4. **Validation & JSON / Prompt Preview:**
   - Red validation errors highlight the offending widget (click an issue to jump directly to its tab/field) and disable **Save to DB**. Yellow warnings (e.g., DeepSeek system prompt) never block saving.
   - Switch to **Prompt Preview** to inspect the exact rendered chat-template text offline.

### 6.3 Tab 3: Script Export (`app/ui/generator.py`)

1. Select **Active Form** or any saved configuration from **Configuration Source**.
2. Click **Generate** (or let selection trigger generation automatically).
3. Confirm there is no red **Generation Blocked** banner and all four verification badges are green:
   - **Syntax OK**
   - **Parameter Parity (0 diffs)**
   - **6/6 Pitfalls Fixed**
   - **Parser-Compatible**
4. Review the four tabs in the code viewer: **Python Script (.py)**, **requirements.txt**, **config.json**, and **SLURM Launcher (.sh)**.
5. Click **Copy**, **Download .py**, **Download Bundle (.zip)**, or **Save Artifact**. If you export from a saved config, the `GenerationResult` is recorded in SQLite `artifacts` and shown in the artifact history strip.

### 6.4 Tab 4: Run Results (`app/ui/results.py`)

1. Select a preset log (`s01`-`s15`, with Up/Down navigation) or upload one or more `.log` / `.out` / `.txt` files.
2. Select the linked **Saved Configuration** (`config_id`) so the parser uses its `p.verdict_parse_marker`, `c.label_values`, and `c.test_data_file`.
3. Inspect the **Parse Summary** card (family, status, duration, progress, phase timeline with line-number evidence, and first error/warning callout).
4. For inference runs, confirm gold labels (auto-loaded from `cfg.c.test_data_file` if local, or supplied via local path / `.json` upload).
5. Review the **Metrics Dashboard** (toggle **Include recovered** to compare Exact Match vs. Inclusive), the **Per-Class P / R / F1** table, the **3x4 Confusion Matrix**, and the **Verdict Review** table (toggle **Anomalies only** to inspect non-exact or misclassified records).
6. Click **Save Run & Score** to persist to `runs` and `scores`, or **Export Markdown** to download the report.

### 6.5 Tab 5: Compare (`app/ui/compare.py`)

1. Open the **Compare** tab (auto-refreshes when selected or when clicking **Refresh**).
2. Choose **Config A (Baseline)** and **Config B (Candidate)**; if either config has multiple stored runs, optionally pick specific **Run A** / **Run B** entries (defaults to the latest scored run).
3. Inspect any **Comparability Warnings** banner (different test sizes, label sets, markers, output sources, or incomplete runs).
4. Compare **Accuracy**, **Macro-F1**, **Empty Rate**, and **Invalid Rate** side by side with signed `B - A` deltas, toggling **Exact** vs. **Inclusive**.
5. Review **Parameter Differences** (toggle **Show all fields** to see unchanged fields too).
6. Click **Copy .md** or **Export Markdown** (`compare_<id8_a>_vs_<id8_b>.md`).

---

## 7. Troubleshooting Validation Errors & Log Anomalies

### Common Validation Errors (Blocked Save / Blocked Generation)

| Rule / Check | Field Reported | Cause & Fix |
| --- | --- | --- |
| Rule 1 (Length) | `f.max_new_tokens` | `(e.max_length or 0) + f.max_new_tokens` exceeds `effective_max_seq_len` (32,768). Reduce `e.max_length` or `f.max_new_tokens`. |
| Rule 2 (Batch Padding) | `b.padding_side` | `f.batch_size > 1` on inference requires `b.padding_side == "left"`. |
| Rule 3 (Pad Token) | `b.pad_token` | Invalid token (e.g. `<myPadToken>`). Use `<pad>` or `</s>` for Mistral; `<｜end▁of▁sentence｜>` for DeepSeek. |
| Rule 4 (Mistral Regex) | `b.fix_mistral_regex` | Must be `true` for Mistral so `AutoTokenizer.from_pretrained()` applies the Tekken regex fix. |
| Rule 5 (Temperature) | `f.do_sample` | `temperature == 0` requires `do_sample == false`; `temperature > 0` requires `do_sample == true`. |
| Rule 6 (Best Model) | `d.sft.eval_strategy` / `c.eval_data_file` | `load_best_model_at_end=true` requires matching `eval_strategy == save_strategy` and a non-empty `eval_data_file`. |
| Rule 7 (Prompt Marker) | `p.verdict_parse_marker` | `verdict_parse_marker` must appear in `p.assistant_prompt` (single config) and match the linked parent's `p.assistant_prompt` (`validate_pair_consistency`). |
| Rule 8 (TP vs Device Map) | `a.device_map` | `a.tp_plan` and `a.device_map` cannot both be set; clear one of them. |
| Rule 9 (Mistral System) | `p.system_prompt` | Mistral requires a non-empty system prompt; otherwise its chat template injects today's date (`strftime_now`). |
| `**kwargs` Whitelist | `h.<stage>.<key>` | Unknown argument for `load_model`, `load_tokenizer`, `encode`, or `generate`. Remove or replace with a supported key. |

### Common Log Anomalies in Run Results

| Symptom / Fixture | Meaning | Recommended Action |
| --- | --- | --- |
| `TypeError` on `fix_mistral_regex` (Log 01) | Legacy script assigned `fix_mistral_regex` post-load or used an outdated `transformers` version. | Re-export using **Script Export** (passes `fix_mistral_regex=True` inside `from_pretrained`) and use `transformers>=4.57.0`. |
| Exact Accuracy `0%`, Inclusive `100%` (Log 02) | Model emitted trailing EOS (`False</s>`) or punctuation (`Conflicting.`) around the verdict. | Normal for `recovered` verdicts; inspect **Include recovered** vs. strict **Exact Match** and check `skip_special_tokens=True` in Component `g`. |
| `bitsandbytes` CUDA binary not found (Logs 08, 11) | Cluster CUDA module version did not match `bitsandbytes` wheel. | Verify `module load cuda/...` on Fir matches the installed `bitsandbytes` wheel, or switch optimizer/quantization. |
| Yellow warning on `model_saving` (Log 12) | Core `fine_tuning` and `checkpoint_creation` succeeded (`status == "success"`), only final model export failed. | Export weights from the saved checkpoint directory (`checkpoint-9936`) rather than re-running training. |
| **Incomplete Run** banner (`complete == False`, Log 15) | SLURM cancelled the job due to `--time` limit before all gold records finished. | Increase `#SBATCH --time` in `run_<task>_<id8>.sh` (or increase `f.batch_size`) and avoid comparing incomplete runs directly against complete runs without noting `unfinished`. |
| Empty verdicts with `table_only_single_table` warning | A `table_only` log terminated after printing only the first-pass table and never wrote the final table. | Check SLURM exit reason / memory limits and re-run to completion. |
