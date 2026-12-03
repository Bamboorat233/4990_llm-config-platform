# LLM Fact-Checking Configuration Platform

<p align="center">
  <img src="./img/fyr.png" alt="LLM Fact-Checking Configuration Platform Logo" width="160">
</p>

> COMP-4990 · University of Windsor · Release `v3.0`

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NiceGUI](https://img.shields.io/badge/NiceGUI-UI-5898D4?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Local%20DB-003B57?logo=sqlite&logoColor=white)
![Pytest](https://img.shields.io/badge/pytest-automated%20tests-0A9EDC?logo=pytest&logoColor=white)

A Python-based platform for configuring, validating, storing, generating, parsing, scoring, and comparing reproducible fact-checking experiments using large language models (LLMs).

> **Full Technical & User Documentation:** See **[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)** for environment setup, system architecture, SQLite ER schema, code-generation and AST verification internals, the AllianceCan Fir daemon-less push-pull workflow, and a complete end-to-end user manual.

---

![Platform Demo](./img/demo.gif)

## 1. Overview

The platform connects four end-to-end research workflows:

1. **Configure & Validate (M0.5 - M1.0):** Organizes settings for model loading (`a`), tokenization (`b`), datasets (`c`), LoRA/SFT optimization (`d`), encoding (`e`), generation (`f`), decoding (`g`), stage `**kwargs` (`h`), and prompts (`p`) with Pydantic schemas, ten live cross-field validation rules, pair-consistency checks across linked fine-tune/inference configs, and deduplicated SQLite persistence.
2. **Script Export (M2.5 - M3.0):** Converts a validated configuration into a self-contained fine-tuning or inference Python script (`.py`), a config-driven `requirements.txt`, `config.json`, and an AllianceCan Fir SLURM launcher (`.sh`), verifies the script across syntax, parameter parity, reference baseline, known pitfalls, and parser compatibility, and exports individual files, `.zip` bundles, or persisted SQLite `artifacts` records.
3. **Run Results (M1.5 - M2.0):** Parses SLURM and Python execution logs from HPC cluster runs, classifies run family/status/phase outcomes, extracts and normalizes inference verdicts, scores predictions against gold labels with dual Exact Match and Inclusive reporting, persists runs and scores to SQLite, and renders interactive diagnostics.
4. **Compare (M3.0):** Compares two saved experiments side by side (`app/compare.py` and `app/ui/compare.py`), highlighting dotted-path parameter differences, computing signed `B - A` metric deltas across Exact and Inclusive views, surfacing comparability warnings, and exporting Markdown reports.

An experiment goes through these steps:

```text
configure -> validate -> save -> export bundle (.py/.sh/.zip) -> run on Fir (SLURM) -> upload log -> parse -> score -> compare
```

### Cluster execution on Fir

Cluster execution stays batch and offline on Fir (Digital Research Alliance of Canada). Fir's allocation rules forbid persistent daemons or web services, so the platform runs locally and never connects to or executes jobs on the cluster directly. Files are transferred manually instead:

1. Export the verified bundle (`.py`, `requirements.txt`, `config.json`, and `run_<task>_<id8>.sh`) from **Script Export** (or download the `.zip` archive) and copy it to Fir (for example with `scp` or `rsync`).
2. Submit the batch job on Fir with `sbatch run_<task>_<id8>.sh`.
3. Copy the resulting SLURM output log back to your machine, upload or select it in **Run Results**, link it to the saved configuration, score it, and compare it in **Compare**.

Deployment on Fir requires supervisor authorisation.

Since cluster execution stays offline on Fir, M3.0 verification uses the real **Successful** output logs from the team SharePoint alongside the existing errant/terminated logs in `tests/fixtures/logs/` and synthetic end-to-end fixtures.

### Supported models

| Model                        | Model identifier                            | Script tag    |
| ---------------------------- | ------------------------------------------- | ------------- |
| Mistral Small 24B Instruct   | `mistralai/Mistral-Small-24B-Instruct-2501` | `Mistral24B`  |
| DeepSeek R1 Distill Qwen 32B | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`  | `DeepSeek32B` |

**Supported tasks:** `fine_tune` and `inference`.

## 2. Installation and Usage

**Requirements:** Git, Python 3.11 or newer, and the packages listed in `requirements.txt` (`nicegui>=2.0`, `pydantic>=2.10`). SQLite is included with Python and does not require a separate server.

### Windows (PowerShell)

```powershell
git clone https://github.com/Bamboorat233/4990_llm-config-platform.git
cd 4990_llm-config-platform
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.main
```

### macOS / Linux

```bash
git clone https://github.com/Bamboorat233/4990_llm-config-platform.git
cd 4990_llm-config-platform
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m app.main
```

Open `http://localhost:8080` in a browser.

> The platform's own `requirements.txt` only covers the local web workbench. The libraries needed to run a generated script on Fir (PyTorch, Transformers, TRL, PEFT, BitsAndBytes, ...) are listed in the per-script `requirements.txt` produced by **Script Export**.

### Typical workflow

1. **Configure & Validate:** Pick a model and task type, enter the prompts and components `a`-`h` (optionally setting `a.adapter_path` and linking a parent `fine_tune` config for inference), check live validation and **Prompt Preview**, and save to SQLite from **Validation & JSON**.
2. **Script Export:** Open **Script Export**, choose `Active Form` or a saved config, inspect the four green verification badges, review `.py` / `requirements.txt` / `config.json` / `.sh`, and click **Download .py**, **Download Bundle (.zip)**, or **Save Artifact**.
3. **Run on Fir:** Transfer the bundle to Fir and submit it with `sbatch`.
4. **Run Results:** Upload the SLURM log in **Run Results**, link the saved config, provide gold labels for inference runs, inspect Exact vs. Inclusive metrics and anomalies, and click **Save Run & Score** or **Export Markdown**.
5. **Compare:** Open **Compare**, select **Config A (Baseline)** and **Config B (Candidate)** (and optionally specific runs), review parameter diffs, metric deltas (`B - A`), and comparability warnings, and export Markdown.

## 3. Architecture

All core domain modules (`schemas`, `registry`, `validation`, `store`, `codegen`, `parsing`, `scoring`, `compare`) are pure Python with zero top-level NiceGUI imports; UI panels import `nicegui` lazily, render immutable snapshot view-models, and offload log parsing/scoring via `run.io_bound`.

```mermaid
flowchart TD
    User[Researcher] --> ConfigUI[1. Configure & Validate: Form, Validation & JSON, Prompt Preview]
    Registry[app/registry.py] -->|Model & task defaults| ConfigUI
    ConfigUI --> Schema[app/schemas.py: ConfigRecord & SHA-256 fingerprint]
    Schema --> Rules[app/validation.py: 10 Rules, kwargs Whitelist, Pair Consistency]
    Rules -->|Errors & warnings| ConfigUI
    Schema <--> Store[(app/store.py -> data/platform.db: configs, runs, scores, artifacts)]

    Schema --> Codegen[app/codegen/: Planner, Fine-Tune/Inference, Deps, SLURM, Verify]
    Codegen --> ExportUI[2. Script Export Tab: .py, requirements.txt, config.json, .sh, .zip, Save Artifact]
    ExportUI -->|Save artifact| Store
    ExportUI -->|Push verified bundle| Fir[AllianceCan Fir HPC via sbatch]

    Fir -->|Pull stdout log| ResultsUI[3. Run Results Tab]
    ResultsUI --> Parser[app/parsing/: Detect, Family Parsers, Verdicts]
    Parser --> Scoring[app/scoring.py: Dual Exact/Inclusive ScoreReport]
    Scoring --> ResultsUI
    ResultsUI <-->|Persist runs & scores| Store

    Store --> CompareEngine[app/compare.py: diff_configs, compare_experiments, check_comparable]
    CompareEngine --> CompareUI[4. Compare Tab: Side-by-Side Diffs, Metric Deltas & .md Export]
```

## 4. Core Components

### Configuration Pipeline (M1.0)

- **Model registry (`app/registry.py`):** Supported LLM metadata, EOS/PAD tokens, VRAM guidance, and default parameters per model and task.
- **Configuration schemas (`app/schemas.py`):** Pydantic `ConfigRecord` (`a`-`h`, `p`, plus optional `a.adapter_path`) and SHA-256 `config_fingerprint()` for functional deduplication (blank `a.adapter_path` preserves all M1/M2 hashes).
- **Cross-field validation (`app/validation.py`):** Ten live compatibility checks, unified `KWARGS_WHITELISTS` (`validate_kwargs_section`), and `validate_pair_consistency()` for linked fine-tune/inference pairs.
- **Application interface (`app/main.py`) & Validation console (`app/ui/console.py`):** NiceGUI workbench with live field highlighting, JSON preview, prompt preview (`app/ui/prompt_preview.py`), saved config CRUD, and mounted **Script Export**, **Run Results**, and **Compare** tabs.

### Log Parsing, Scoring & Persistence (M1.5 - M2.0)

- **Detector and pattern table (`app/parsing/errors.py`, `app/parsing/detect.py`):** Single streaming pass with `[rankN]: ` prefix stripping, family classification, phase outcomes (`succeeded`, `failed`, `terminated`, `not_reached`), overall status, and line-level evidence.
- **Family parsers (`app/parsing/training_log.py`, `app/parsing/inference_log.py`):** Extracts training steps, train/eval losses, checkpoint creation, and inference progress across `banner`, `think`, and `table_only` output layouts.
- **Verdict extraction (`app/parsing/verdicts.py`):** Extracts per-record verdicts and classifies each into `exact`, `recovered`, `empty`, `out_of_set`, or `unparsed`. Outputs starting with `Verdict: <verdict>`, `Empty Response`, or `No response` map to `empty`, and missing-verdict records filled only by script fallback (`think` and `table_only`) stay failures (`empty` / `unparsed`, `parsed=None`) under Option B rather than `recovered`.
- **Scoring engine (`app/scoring.py`):** Index-aligns extracted verdicts against the `label` field of `cfg.c.test_data_file`. Missing records in terminated runs are tracked as `unfinished` over the full gold denominator (`records`). Produces dual `exact_metrics` (mirrored at top level) and `inclusive_metrics`, `empty_rate`, `invalid_rate`, per-class P/R/F1, a 3x4 confusion matrix with `__INVALID__`, and `render_report_markdown()`.

### Script Generation, SLURM Bundle & Verification (M2.5 - M3.0)

All of `app/codegen/` is pure Python and never imports NiceGUI. The single entry point is `generate_bundle(cfg, *, include_slurm=False, parent_cfg=None)` returning a `GenerationResult` (contract §6 in [`specs/interfaces.md`](specs/interfaces.md)).

- **Pre-flight gate and planner (`app/codegen/planner.py`):** Runs `validate_cross_fields`, `validate_kwargs_section`, and optional `validate_pair_consistency(parent_cfg, cfg)`. Any `error` raises `ConfigValidationError`; warnings never block. Builds an immutable `ScriptPlan` with filename `fineTune_<ModelTag>_<id8>.py` or `inference_<ModelTag>_<id8>.py`.
- **Fine-tune & inference generators (`app/codegen/fine_tune_gen.py`, `app/codegen/inference_gen.py`):** Deterministic literal `CONFIG` dict + `argparse` CLI overrides, conditional `BitsAndBytesConfig` and `PeftModel.from_pretrained`, conditional `torch.distributed.init_process_group()` (never `rank=0`), `set_reproducibility_seed()`, all 7 `evidence_config` modes, and parser-compatible phase markers/verdict tables.
- **Dependency & SLURM generators (`app/codegen/deps_gen.py`, `app/codegen/slurm_gen.py`):** Generates config-driven `requirements.txt` and daemon-less AllianceCan Fir `run_<task>_<id8>.sh` (`torchrun --nproc_per_node=$SLURM_GPUS_ON_NODE` when `tp_plan` is set, `python` for single-GPU), plus `package_bundle_zip()` for in-memory `.zip` archives.
- **Verifier (`app/codegen/verify.py`):**
  | Check                        | What it confirms                                                                                 |
  | ---------------------------- | ------------------------------------------------------------------------------------------------ |
  | `check_syntax`               | The script parses with `ast.parse` and compiles.                                                 |
  | `check_parameter_parity`     | The embedded `CONFIG` and library call-site kwargs match the saved config exactly.               |
  | `check_reference_parity`     | Each section matches the reference scripts' baseline (`tests/fixtures/reference_sections.json`). |
  | `check_known_pitfalls`       | None of the six reference-script defects (section 8) or `rank=0` reappear.                       |
  | `check_parser_compatibility` | The filename maps to the right family and every phase marker the log parser needs is printed.    |

### Experiment Comparison Engine (M3.0)

- **Comparison engine (`app/compare.py`):** Pure Python module implementing contract §7 (`ComparisonReport`). Provides `diff_configs()` over contract §1 dotted paths, `compare_experiments()` (latest run/score per config), `compare_runs()` (user-chosen runs), `check_comparable()` warnings (record count, label set, verdict marker, source, or incomplete run mismatches), and `render_comparison_markdown()`.

### Storage (`app/store.py`)

SQLite database at `data/platform.db` (overridable via `LLM_CONFIG_DB_PATH` or `db_path`). `init_db()` migrates missing tables and columns (`name`, `parent_config_id`) without touching existing rows.

| Table       | Contents                                                                                                                                                                                                    |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `configs`   | Full `ConfigRecord` JSON plus model, task type, status, optional display `name` (e.g. `C1`), and nullable `parent_config_id` lineage link. Identical functional settings share `config_hash` and deduplicate. |
| `runs`      | Parsed logs. Linking the same log bytes (`source_sha256`) to the same config reuses one `run_id`.                                                                                                           |
| `scores`    | One `ScoreReport` per run (`run_id` primary key); re-scoring upserts a single row.                                                                                                                          |
| `artifacts` | Saved script bundles (`script_filename`, `script_sha256`, `task_type`, `payload_json`), deduplicated per `(config_id, script_sha256)` and cascade-deleted when the parent config is deleted.                |

## 5. User Interface

The right-hand workbench panel provides six tabs covering all four core workflows plus prompt inspection:

| Tab                   | Purpose                                                                                |
| --------------------- | -------------------------------------------------------------------------------------- |
| **Validation & JSON** | Live validation issues (click to jump to the field), full config JSON, save and reset. |
| **Prompt Preview**    | The rendered chat prompt as the model will see it.                                     |
| **Script Export**     | Generate, verify, preview (`.py`, `requirements.txt`, `config.json`, `.sh`), and export bundles (M2.5 - M3.0). |
| **Run Results**       | Log parsing, scoring dashboard, and persistence (M1.5 - M2.0).                         |
| **Compare**           | Side-by-side experiment diff, metric deltas, comparability checks, and Markdown export (M3.0). |
| **HPC Terminal**      | Placeholder only; cluster execution stays batch/offline on Fir.                        |

[![Prompt Preview](./img/image2.png)](./img/image2.png)

### Script Export Walkthrough (`app/ui/generator.py`)

1. **Choose Source:** Select `Active Form` or any saved configuration from SQLite (if an inference config is linked to a parent fine-tune config, `validate_pair_consistency` runs automatically).
2. **Inspect Pre-Flight Gate:** Blocking `error` issues appear in a red **Generation Blocked** banner; non-blocking `warning` issues appear in an amber **Pre-Flight Warnings** banner.
3. **Check Verification Badges:** Confirm all four badges are green: **Syntax OK**, **Parameter Parity (0 diffs)**, **6/6 Pitfalls Fixed**, and **Parser-Compatible**, alongside the script's `sha256` prefix and saved-artifact history.
4. **Inspect Generated Files:** Switch across the **Python Script (.py)**, **requirements.txt**, **config.json**, and **SLURM Launcher (.sh)** (`run_<task>_<id8>.sh`) tabs and click **Copy** for the active viewer.
5. **Export or Record:** Click **Download .py** for the Python script alone, **Download Bundle (.zip)** for the complete archive (`<stem>_bundle.zip` containing `.py`, `requirements.txt`, `config.json`, and `.sh`), or **Save Artifact** to persist the `GenerationResult` into SQLite `artifacts` (downloads also auto-record when the config is saved).

[![Script Export Panel](./img/image3.png)](./img/image3.png)

### Run Results Walkthrough (`app/ui/results.py`)

1. **Log Source & Config Binding:** Choose a preset fixture (`s01` - `s15` with Up/Down cycling) or upload `.log` / `.out` / `.txt` files, and link a saved configuration (`config_id`) from SQLite.
2. **Parse Summary Card (M1.5):** Displays family and status badges, duration and progress metrics, one row per pipeline phase with line-number evidence, and the first error/warning callout (Log 12 renders as a yellow post-core warning rather than a red error).
3. **Gold Labels & Scoring Context (M2.0):** Automatically resolves `cfg.c.test_data_file` when present locally, or allows entering a local path / uploading a `.json` gold-labels file when the config references an HPC cluster path.
4. **Metrics Dashboard (M2.0):** Headline metric cards for **Accuracy**, **Macro-F1**, **Empty Rate**, and **Invalid Rate** (defaulting to strict **Exact Match** metrics), with an **Include recovered** switch to compare Exact Match vs. Inclusive (Exact + Recovered), an **Incomplete Run** banner when `unfinished > 0`, **Per-Class P / R / F1**, a **3x4 Confusion Matrix** with `__INVALID__`, and **Out-of-Set Verdict Counts**.
5. **Verdict Review & Export:** Paginated verdict table (`Index`, `Gold`, `Raw`, `Parsed`, `Kind`) with an **Anomalies only** filter, **Save Run & Score** to SQLite, and **Export Markdown**.

[![Run Results Summary](./img/image4.png)](./img/image4.png)

### Compare Walkthrough (`app/ui/compare.py`)

1. **Select Baseline & Candidate:** Open the **Compare** tab (refreshes automatically on tab switch) and choose **Config A (Baseline)** and **Config B (Candidate)**, plus optional **Run A** / **Run B** overrides (defaults to the latest scored run for each config).
2. **Check Comparability Warnings:** If the two scored runs differ in gold record count, label set, verdict marker, or verdict source (`parsed` vs `script_table`), or if either run is incomplete, an amber **Comparability Warnings** banner explains why deltas should be interpreted carefully.
3. **Inspect Side-by-Side Metrics:** View **Accuracy**, **Macro-F1**, **Empty Rate**, and **Invalid Rate** with signed `B - A` deltas (green for improvements, red for regressions), and toggle between **Exact** and **Inclusive** modes.
4. **Review Parameter Differences:** Inspect changed dotted-path settings (`Field Path`, `Config A`, `Config B`) or toggle **Show all fields** to view the complete flattened configuration side by side.
5. **Export Report:** Click **Copy .md** or **Export Markdown** (`compare_<id8_a>_vs_<id8_b>.md`) to save the Markdown report generated by `render_comparison_markdown()`.

## 6. Sample Log Catalogue

Trimmed CRLF-preserved excerpts (< 200 KB each) of the 15 confirmed cluster logs plus 1 synthetic terminated fine-tune log are stored in `tests/fixtures/logs/` alongside the test oracle `tests/fixtures/logs/expected.json`. Full raw logs are never committed to the repository.

| Log       | Fixture File                         | Family              | Status       | First Failed Phase | Notes                                                           |
| --------- | ------------------------------------ | ------------------- | ------------ | ------------------ | --------------------------------------------------------------- |
| 01        | `s01_inference_error.log`            | `inference`         | `error`      | `setup`            | `TypeError` on `fix_mistral_regex`                              |
| 02        | `s02_inference_success.log`          | `inference`         | `success`    | -                  | Special tokens intact (`False</s>`, recovered)                  |
| 03        | `s03_inference_success.log`          | `inference`         | `success`    | -                  | Clean `banner` output, exact verdicts                           |
| 04        | `s04_inference_success.log`          | `inference`         | `success`    | -                  | DeepSeek `<think>` layout + dual script tables                  |
| 05        | `s05_inference_error.log`            | `inference`         | `error`      | `generation`       | `IndexError` during generation                                  |
| 06        | `s06_inference_error.log`            | `inference`         | `error`      | `generation`       | `torch.OutOfMemoryError`                                        |
| 07        | `s07_inference_success.log`          | `inference`         | `success`    | -                  | Zero-shot `table_only` layout (final table)                     |
| 08        | `s08_fine_tune_error.log`            | `fine_tune`         | `error`      | `setup`            | `bitsandbytes` CUDA binary not found                            |
| 09        | `s09_fine_tune_error.log`            | `fine_tune`         | `error`      | `setup`            | `ModuleNotFoundError`, `srun: error`                            |
| 10        | `s10_fine_tune_error.log`            | `fine_tune`         | `error`      | `fine_tuning`      | Fine-tuning OOM (step 62 / 9,936)                               |
| 11        | `s11_fine_tune_error.log`            | `fine_tune`         | `error`      | `setup`            | `bitsandbytes` CUDA binary not found                            |
| 12        | `s12_fine_tune_success_warning.log`  | `fine_tune`         | `success`    | `model_saving`     | Core fine-tuning + checkpoints succeeded; warning on final save |
| 13        | `s13_checkpoint_export_success.log`  | `checkpoint_export` | `success`    | -                  | Model export from checkpoint                                    |
| 14        | `s14_inference_error.log`            | `inference`         | `error`      | `data_preparation` | Syntax mistake before generation                                |
| 15        | `s15_inference_terminated.log`       | `inference`         | `terminated` | `generation`       | SLURM time limit (~2,480 / 2,495 records)                       |
| 16        | *(excluded)*                         | `ignored`           | -            | -                  | Abandoned `Supports` / `Refutes` experiment                     |
| Synthetic | `synthetic_fine_tune_terminated.log` | `fine_tune`         | `terminated` | `fine_tuning`      | Covers mid-training SLURM time-limit termination                |

## 7. Testing and Project Layout

Run the full automated test suite and the repository language-policy check from the repository root:

```bash
python -m pip install pytest
python -m pytest -v
python .github/scripts/check_no_cjk.py
```

Key acceptance and module test suites (900+ automated tests in CI; slow full-log tests run when `LOGS_DIR` is set):
- `tests/test_m1_checklist.py` — M1.0 configuration, validation, and storage acceptance tests.
- `tests/test_m2_checklist.py` — M2.0 parsing, verdict normalisation, scoring, SQLite persistence, and Results dashboard acceptance tests.
- `tests/test_m3_checklist.py` — M2.5 & M3.0 acceptance tests: all model/task codegen parity, all 7 `evidence_config` modes, all 6 pitfall & planted-bug checks, `parent_config_id` & `artifacts` CRUD, `validate_pair_consistency`, `a.adapter_path`, SLURM `.sh` & `.zip` bundles, closed-loop E2E (`save -> link -> generate -> parse -> score -> compare -> Markdown`), and documentation checks.
- `tests/test_codegen_*.py`, `tests/test_pair_consistency_and_slurm.py`, `tests/test_compare.py`, `tests/test_compare_ui.py`, `tests/test_generator_ui.py` — unit and UI tests for M2.5/M3.0 modules.

```text
4990B/
├── app/
│   ├── main.py                  # NiceGUI workbench entry point
│   ├── registry.py              # Model metadata & defaults_for()
│   ├── schemas.py               # Pydantic ConfigRecord (a-h, p, a.adapter_path) & config_fingerprint()
│   ├── validation.py            # 10 cross-field rules, KWARGS_WHITELISTS, validate_pair_consistency()
│   ├── store.py                 # SQLite persistence (configs, runs, scores, artifacts)
│   ├── scoring.py               # Dual Exact/Inclusive ScoreReport & Markdown renderer
│   ├── compare.py               # Multi-config diff, metric deltas, comparability & Markdown renderer
│   ├── codegen/
│   │   ├── __init__.py          # generate_bundle() & GenerationResult contract
│   │   ├── planner.py           # Pre-flight validation gate & ScriptPlan
│   │   ├── fine_tune_gen.py     # LoRA + SFT fine-tuning script generator
│   │   ├── inference_gen.py     # Batched inference & 7 evidence_config generator
│   │   ├── deps_gen.py          # Config-driven requirements.txt generator
│   │   ├── slurm_gen.py         # AllianceCan Fir sbatch launcher & ZIP bundle packager
│   │   └── verify.py            # AST syntax, parameter parity, reference parity, pitfalls & markers
│   ├── parsing/                 # Detector, error patterns, training/inference parsers, verdicts
│   └── ui/                      # Lazy-NiceGUI panels: console, prompt_preview, kwargs_panel, generator, results, compare
├── docs/
│   └── USER_GUIDE.md            # Comprehensive technical & end-to-end user documentation
├── specs/                       # interfaces.md, parameters.md, model-reference.md
├── planning/TaskList.md         # Milestone tracking
└── tests/                       # Unit, UI, fixture, and M1/M2/M3 acceptance suites
```

## 8. Original Script Defects and Corrections

The project specifications identify six issues in the original reference scripts. Generated scripts fix all six, and `check_known_pitfalls()` re-checks every script before export (the **6/6 Pitfalls Fixed** badge).

| #   | Identified issue                                                                             | Correction in generated scripts                                                                                                        | Status |
| --- | -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 1   | Conditional-expression precedence can omit part of a question when no evidence is available. | `format_evidence_items()` branches explicitly and `c.missing_answer_placeholder` replaces only missing answers, keeping the question.   | Fixed  |
| 2   | The Mistral inference script uses an invalid padding token (`<myPadToken>`).                 | Validated real tokens only: Mistral `<pad>` (id 11) or `</s>`; DeepSeek keeps `<｜end▁of▁sentence｜>`.                                 | Fixed  |
| 3   | `fix_mistral_regex` is assigned after tokenizer creation.                                    | Passed directly into `AutoTokenizer.from_pretrained(..., fix_mistral_regex=True)` for Mistral (backed by Log 01); never post-assigned. | Fixed  |
| 4   | Training and evaluation scripts use inconsistent assistant/verdict prefixes.                 | Shared `build_messages()` / `build_dataset()` helpers emit the exact same `p.assistant_prompt` across train, eval, and inference.      | Fixed  |
| 5   | Dataset and output paths are hard-coded; `--temperature` is overwritten by `0.1`.            | Top-level `CONFIG` literal populated from `ConfigRecord`, paired with clean `argparse` CLI overrides (`--modelId`, data/output paths).  | Fixed  |
| 6   | The training script does not explicitly set a random seed.                                   | `d.sft.seed` (default `42`) is passed to `SFTConfig(seed=...)` and `set_reproducibility_seed()` across Python, NumPy, PyTorch, and HF. | Fixed  |

## 9. Interface Contracts

The modules communicate through the seven typed contracts in [`specs/interfaces.md`](specs/interfaces.md):

| §   | Contract                            | Producer           | Status |
| --- | ----------------------------------- | ------------------ | ------ |
| 1   | Field paths (`a.dtype`, ...)        | shared             | Done   |
| 2   | `defaults_for(model_id, task_type)` | `app/registry.py`  | Done   |
| 3   | `ValidationIssue`                   | `app/validation.py`| Done   |
| 4   | `ParseResult`                       | `app/parsing/`     | Done   |
| 5   | `ScoreReport`                       | `app/scoring.py`   | Done   |
| 6   | `GenerationResult`                  | `app/codegen/`     | Done   |
| 7   | `ComparisonReport`                  | `app/compare.py`   | Done   |

## 10. Release v3.0 Status

| Item                                                         | Status                                                                                          |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| Config -> generated script -> download, with artifact record | Done                                                                                            |
| Uploaded log -> parser -> score -> UI, linked to its config  | Done                                                                                            |
| SLURM launcher generation (`include_slurm`, `slurm_script`) & `.zip` bundle | Done (`app/codegen/slurm_gen.py`)                                                |
| Multi-config comparison (`app/compare.py`, `app/ui/compare.py`) | Done (contract §7 + Compare tab)                                                              |
| M3.0 closed-loop acceptance tests                            | Done (`tests/test_m3_checklist.py`)                                                             |
| Technical documentation & user manual                        | Done (`README.md`, `docs/USER_GUIDE.md`)                                                        |
| Remote execution from the UI (HPC Terminal tab)              | Placeholder only; execution stays batch/offline on Fir (see section 1).                         |

## 11. Project Documentation

- **[User Guide & Technical Documentation](docs/USER_GUIDE.md)** — environment setup, architecture, SQLite ER schema, codegen/verification logic, Fir workflow, and UI manual
- [Interface contracts](specs/interfaces.md)
- [Parameter specification](specs/parameters.md)
- [Model and reference-script analysis](specs/model-reference.md)
- [Milestone tasks](planning/TaskList.md)
- [GitHub Issues](https://github.com/Bamboorat233/4990_llm-config-platform/issues)
