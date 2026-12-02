# LLM Fact-Checking Configuration Platform

<p align="center">
  <img src="./img/fyr.png" alt="LLM Fact-Checking Configuration Platform Logo" width="160">
</p>

> COMP-4990 · University of Windsor

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NiceGUI](https://img.shields.io/badge/NiceGUI-UI-5898D4?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Local%20DB-003B57?logo=sqlite&logoColor=white)
![Pytest](https://img.shields.io/badge/pytest-automated%20tests-0A9EDC?logo=pytest&logoColor=white)

A Python-based platform for configuring, validating, storing, generating, parsing, and scoring reproducible fact-checking experiments using large language models (LLMs).

---

<video src="./img/demo.mp4" controls width="100%">
  <a href="./img/demo.mp4">Watch Platform Demo (demo.mp4)</a>
</video>

## 1. Overview

The platform covers three connected workflows:

1. **Experiment Configuration (M0.5 - M1.0):** Organizes settings for model loading, tokenization, datasets, prompts, fine-tuning, and inference with Pydantic schemas, ten live cross-field validation rules, and deduplicated SQLite persistence.
2. **Log Parsing and Evaluation (M1.5 - M2.0):** Parses SLURM and Python execution logs from HPC cluster runs, classifies run family/status/phase outcomes, extracts and normalizes inference verdicts, scores predictions against gold labels with dual exact/inclusive metrics, persists runs and scores to SQLite, and displays them in the Results dashboard.
3. **Script Generation (M2.5 - M3.0):** Turns a validated configuration into a self-contained fine-tuning or inference Python script plus a matching `requirements.txt`, then verifies the script (syntax, parameter parity, reference-script parity, known pitfalls, log-parser compatibility) before it is downloaded.

An experiment goes through these steps:

```text
configure -> validate -> save -> generate script -> run on the HPC cluster (SLURM) -> upload log -> parse -> score -> compare
```

The platform does not execute cluster jobs directly. Users download the generated script from the **Script Export** tab, run it via SLURM on the HPC cluster, then upload or select the resulting log in the **Run Results** tab and link it to the saved configuration.

### Cluster execution on Fir

Cluster execution stays offline on Fir (Digital Research Alliance of Canada). Fir's allocation rules do not allow persistent daemons or web services, so the platform does not run on the cluster or connect to it. Files are moved by hand instead:

1. Copy the generated script and its `requirements.txt` to Fir (for example with `scp` or `rsync`).
2. Submit the job on Fir with `sbatch`.
3. Copy the output log back to your machine and upload it in **Run Results**.

Deployment on Fir requires supervisor authorisation.

Since the platform does not run jobs itself, M3.0 is verified with existing logs: the real successful output logs from the team SharePoint, the existing errant logs in `tests/fixtures/logs/`, and synthetic end-to-end fixtures.

### Supported models

| Model                        | Model identifier                            | Script tag    |
| ---------------------------- | ------------------------------------------- | ------------- |
| Mistral Small 24B Instruct   | `mistralai/Mistral-Small-24B-Instruct-2501` | `Mistral24B`  |
| DeepSeek R1 Distill Qwen 32B | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`  | `DeepSeek32B` |

**Supported tasks:** `fine_tune` and `inference`.

## 2. Installation and Usage

**Requirements:** Git, Python 3.11 or newer, and the packages listed in `requirements.txt` (NiceGUI and Pydantic). SQLite is included with Python and does not require a separate server.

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

Open http://localhost:8080 in a browser.

> The platform's own `requirements.txt` only covers the web app. The libraries needed to run a generated script (PyTorch, Transformers, TRL, PEFT, ...) are listed in the per-script `requirements.txt` produced by the Script Export tab and are installed on the cluster, not locally.

### Typical workflow

1. Pick a model and task type, enter the system / user / assistant prompts, and fill in components a-h. Validation errors are highlighted on the offending field as you type.
2. Save the configuration to SQLite from the **Validation & JSON** tab. Saved configs can be renamed (for example `C1`, for citing in reports) and duplicated to change one parameter and run again.
3. Open **Script Export**, choose the active form or a saved config, and click **Generate**. If all four verification badges are green, click **Download .py** and copy `requirements.txt` from its tab.
4. Copy the script to the cluster, install its requirements, and submit it with SLURM.
5. Upload the job's log in **Run Results**, link it to the saved config, provide gold labels for inference runs, then **Save Run & Score** or **Export Markdown**.

## 3. Architecture

Parsing, verdict extraction, scoring, code generation, verification, and SQLite storage are pure Python modules with no top-level NiceGUI imports; the UI renders frozen state snapshots and offloads log parsing and scoring via `run.io_bound`.

```mermaid
flowchart TD
    User[Researcher] --> UI[NiceGUI Configuration Form & Console]
    Registry[Model Registry] -->|Model & task defaults| State[Configuration State]
    UI <--> State
    State --> Schema[Pydantic ConfigRecord]
    Schema --> Rules[10 Cross-Field Validation Rules]
    Rules -->|Errors & warnings| UI
    Schema --> Store[SQLite Store: configs, runs, scores, artifacts]
    Store <--> DB[(data/platform.db)]
    Schema --> Planner[Pre-Flight Gate & ScriptPlan]
    Planner --> Gen[Fine-Tune / Inference Generators + requirements.txt]
    Gen --> Verify[Syntax, Parity, Pitfall & Marker Checks]
    Verify --> ExportUI[Script Export Panel]
    ExportUI -->|Download .py| HPC[HPC Cluster via SLURM]
    ExportUI -->|Artifact record| Store
    HPC --> Log[SLURM / stdout Log File]
    Log --> Detect[Detector & Family Parsers]
    Detect --> Verdicts[Verdict Extraction & Normalisation]
    Verdicts --> Scoring[Scoring Engine + Gold Labels]
    Detect --> ResultsUI[Run Results Panel & M2.0 Dashboard]
    Scoring --> ResultsUI
    ResultsUI <--> Store
```

## 4. Core Components

### Configuration Pipeline (M1.0)

- **Model registry (`app/registry.py`):** Supported LLM metadata, EOS tokens, and default parameters per model and task.
- **Configuration schemas (`app/schemas.py`):** Pydantic `ConfigRecord` and SHA-256 `config_fingerprint` for functional deduplication.
- **Cross-field validation (`app/validation.py`):** Ten live compatibility checks (token lengths, `pad_token`, `fix_mistral_regex`, sampling settings, eval/save strategies, prompt consistency, and Mistral required system prompt), plus `**kwargs` whitelist validation per component.
- **Application interface (`app/main.py`) & Validation console (`app/ui/console.py`):** NiceGUI form with live validation highlighting, JSON preview, prompt preview, saved config CRUD (save, load, rename, duplicate, delete), and the mounted **Script Export** and **Run Results** tabs.

### Log Parsing, Scoring & Persistence (M1.5 - M2.0)

- **Detector and pattern table (`app/parsing/errors.py`, `app/parsing/detect.py`):** Single streaming pass with `[rankN]: ` prefix stripping, family classification (script name -> phase timestamps -> content), phase outcomes (`succeeded`, `failed`, `terminated`, `not_reached`), overall status, and line-level evidence.
- **Family parsers (`app/parsing/training_log.py`, `app/parsing/inference_log.py`):** Extracts training steps, train/eval losses, checkpoint creation, and inference progress across `banner`, `think`, and `table_only` output layouts.
- **Verdict extraction (`app/parsing/verdicts.py`):** Extracts per-record verdicts and classifies each into one of five kinds: `exact`, `recovered`, `empty`, `out_of_set`, or `unparsed`. Outputs starting with `Verdict: <verdict>`, `Empty Response`, or `No response` map to `empty` and count as false predictions; missing-verdict records filled only by script fallback (`think` and `table_only`) also count as failures (`empty` / `unparsed`, `parsed=None`) rather than `recovered`.
- **Scoring engine (`app/scoring.py`):** Index-aligns extracted verdicts against the `label` field of `cfg.c.test_data_file` (JSON or JSONL). Missing records in terminated runs are counted as `unfinished` over the full gold denominator (never rescored on a shorter denominator). Produces dual `exact_metrics` (mirrored at the top level as headline metrics) and `inclusive_metrics`, `empty_rate`, `invalid_rate`, per-class P/R/F1, a 3x4 confusion matrix with an `__INVALID__` column, and `render_report_markdown()`.

### Script Generation & Verification (M2.5)

All of `app/codegen/` is pure Python and never imports NiceGUI. The single entry point is `generate_bundle(cfg)`, which returns a `GenerationResult` (contract §6 in [`specs/interfaces.md`](specs/interfaces.md)).

- **Pre-flight gate and planner (`app/codegen/planner.py`):** Re-runs the cross-field and `**kwargs` validation before anything is generated. Any `error`-level issue raises `ConfigValidationError` and blocks generation; warnings are returned but never block. A valid config becomes an immutable `ScriptPlan` (model tag, tokenizer, prompts, evidence mode, label set, kwargs, required log markers).
- **Script filenames:** `fineTune_<ModelTag>_<id8>.py` or `inference_<ModelTag>_<id8>.py`, where `<id8>` comes from the `config_id`. The log detector uses this prefix to classify the run family, so logs from generated scripts go to the right parser.
- **Fine-tune generator (`app/codegen/fine_tune_gen.py`):** LoRA + SFT training script with model/tokenizer loading, data loading, the selected `evidence_config` prompt construction, seeding, checkpointing, and final adapter save.
- **Inference generator (`app/codegen/inference_gen.py`):** Generation script with batched decoding and verdict extraction for both the Mistral output and DeepSeek's `<think>` layout.
- **Template style:** each script embeds the full configuration as a top-level `CONFIG = {...}` literal (no string concatenation of parameters) and exposes a small set of `argparse` overrides for cluster paths, for example `--modelId`, `--trainDataFile` / `--evalDataFile` / `--testDataFile`, `--outputDir`, `--saveModelDir` (fine-tune) and `--temperature` (inference). Component h `**kwargs` are passed through to the matching library call.
- **Dependency generator (`app/codegen/deps_gen.py`):** Builds a `requirements.txt` for the script. Core libraries are always included; `trl` + `peft` are added for fine-tuning (and `peft` for inference with an adapter), `bitsandbytes` only for 4/8-bit quantisation or an 8-bit optimiser, `mistral-common` only for Mistral, and `flash-attn` only when `flash_attention_2` is selected.
- **Verifier (`app/codegen/verify.py`):** Every generated script goes through five checks:
  | Check                        | What it confirms                                                                                 |
  | ---------------------------- | ------------------------------------------------------------------------------------------------ |
  | `check_syntax`               | The script parses with `ast.parse` and compiles.                                                 |
  | `check_parameter_parity`     | The embedded `CONFIG` and library call-site kwargs match the saved config exactly.               |
  | `check_reference_parity`     | Each section matches the reference scripts' baseline (`tests/fixtures/reference_sections.json`). |
  | `check_known_pitfalls`       | None of the six reference-script defects (section 8) reappear.                                   |
  | `check_parser_compatibility` | The filename maps to the right family and every phase marker the log parser needs is printed.    |

### Storage (`app/store.py`)

SQLite database at `data/platform.db` (overridable via `LLM_CONFIG_DB_PATH` or `db_path`). `init_db()` creates missing tables and columns without touching existing rows, so older databases upgrade automatically.

| Table       | Contents                                                                                                                                                                                                        |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `configs`   | Full `ConfigRecord` JSON plus model, task type, status, and an optional display name. Identical functional settings share a fingerprint and are rejected as duplicates; renaming never changes the fingerprint. |
| `runs`      | Parsed logs. Linking the same log bytes (SHA-256) to the same config reuses one `run_id`.                                                                                                                       |
| `scores`    | One score report per run; re-scoring upserts a single row.                                                                                                                                                      |
| `artifacts` | Generated bundles (script, `requirements.txt`, `config.json`, check results), recorded when the user clicks **Download .py**. Downloading an identical script again keeps a single row.                         |

The tables link score -> run -> artifact -> config, so a result can be traced back to the script and settings that produced it. `find_artifact_by_sha()` identifies which config produced a given script file by hashing its contents. Deleting a config also deletes its artifacts.

## 5. User Interface

The side panel has five tabs:

| Tab                   | Purpose                                                                                |
| --------------------- | -------------------------------------------------------------------------------------- |
| **Validation & JSON** | Live validation issues (click to jump to the field), full config JSON, save and reset. |
| **Prompt Preview**    | The rendered chat prompt as the model will see it.                                     |
| **Script Export**     | Generate, verify, copy, and download scripts (M2.5).                                   |
| **Run Results**       | Log parsing, scoring dashboard, and persistence (M1.5 - M2.0).                         |
| **HPC Terminal**      | Placeholder for remote execution; not yet functional (see section 10).                 |

[![Prompt Preview](./img/image2.png)](./img/image2.png)

### Script Export Panel (M2.5)

The **Script Export** tab (`app/ui/generator.py`):

1. **Configuration Source:** generate from the active (unsaved) form or from any saved config.
2. **Pre-flight banners:** a red "Generation Blocked" banner lists every blocking validation error by field; an amber banner lists non-blocking warnings.
3. **Verification badges:** Syntax OK, Parameter Parity (0 diffs), 6/6 Pitfalls Fixed, and Parser-Compatible. Failure details appear under any red badge. The script's SHA-256 is shown next to them.
4. **Code viewer:** tabs for the Python script, `requirements.txt`, and `config.json`; **Copy** copies the active tab.
5. **Download .py:** downloads the script and records the bundle in the `artifacts` table. Generating from an unsaved form still downloads, but the platform asks you to save the config so the script can be traced.

[![Script Export Panel](./img/image3.png)](./img/image3.png)

### Run Results Panel (M1.5 & M2.0 Dashboard)

The **Run Results** tab (`app/ui/results.py`) provides end-to-end log inspection and inference evaluation:

1. **Log Source & Config Binding:** Choose a preset fixture (`s01` - `s15` with Up/Down cycling) or upload `.log` / `.out` / `.txt` files, and link a saved configuration (`config_id`) from SQLite.
2. **Parse Summary Card (M1.5):** Displays family and status badges, duration and progress metrics, one row per pipeline phase with line-number evidence, and the first error/warning callout (Log 12 renders as a yellow post-core warning rather than a red error).
3. **Gold Labels & Scoring Context (M2.0):** Automatically resolves `cfg.c.test_data_file` when present locally, or allows entering a local path / uploading a `.json` or `.jsonl` gold-labels file when the config references an HPC cluster path.
4. **Metrics Dashboard (M2.0):**
   - Headline metric cards for **Accuracy**, **Macro-F1**, **Empty Rate**, and **Invalid Rate** (defaulting to strict **Exact Match** metrics), with an **Include recovered** switch to compare Exact Match vs. Inclusive (Exact + Recovered) scoring.
   - **Incomplete Run** amber banner whenever `report["complete"]` is `False` (for example, Log 15), reporting how many records are unfinished out of the full gold denominator.
   - **Per-Class P / R / F1** breakdown, **3x4 Confusion Matrix** with an **Invalid (`__INVALID__`)** column, and **Out-of-Set Verdict Counts**.
5. **Verdict Review Table (M2.0):** Paginated table (`Index`, `Gold`, `Raw`, `Parsed`, `Kind`) with an **Anomalies only** toggle to isolate non-exact or mismatched predictions.
6. **Persistence & Export:** **Save Run & Score** writes the parsed run and score report to SQLite (`runs` + `scores`), and **Export Markdown** opens/downloads the report from `render_report_markdown()`.

[![Run Results Summary](./img/image4.png)](./img/image4.png)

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

## 7. Testing

Run the full automated test suite (including the M1.0, M2.0, and M2.5 acceptance checklists) and the repository language-policy check from the repository root:

```bash
python -m pip install pytest
python -m pytest -v
python .github/scripts/check_no_cjk.py
```

Key acceptance suites:
- `tests/test_m1_checklist.py` — M1.0 configuration, validation, and storage acceptance tests.
- `tests/test_m2_checklist.py` — M2.0 parsing, verdict normalisation, scoring, SQLite persistence, and Results dashboard acceptance tests.
- `tests/test_m3_checklist.py` — M2.5 generator acceptance tests. Every M2.5 item in `planning/TaskList.md` maps to a test: both scripts for every model/task pair compile with zero parity diffs, all seven `evidence_config` modes, all six pitfalls (each also planted in a copy of the script to check that the verifier catches it), unknown `**kwargs` rejection, and conditional `requirements.txt` entries. A guard test fails if a new M2.5 checklist item is added without a matching test.
- `tests/test_codegen_*.py` — unit tests for the planner, both generators, and the verifier.
- Full-log slow tests (e.g., 2,495-record checks on full cluster logs) run automatically when the `LOGS_DIR` environment variable points to a local directory containing the raw logs.

## 8. Original Script Defects and Corrections

The project specifications identify six issues in the original experiment scripts. Generated scripts fix all six, and `check_known_pitfalls()` re-checks every script before download (the "6/6 Pitfalls Fixed" badge).

| #   | Identified issue                                                                             | Correction in generated scripts                                                                                                        | Status |
| --- | -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 1   | Conditional-expression precedence can omit part of a question when no evidence is available. | Prompt expressions are grouped explicitly and an empty `top_k_doc` falls back to the missing-answer placeholder, keeping the question. | Fixed  |
| 2   | The Mistral inference script uses an invalid padding token (`<myPadToken>`).                 | Real tokens only: Mistral `<pad>` or `</s>`; DeepSeek keeps its EOS token.                                                             | Fixed  |
| 3   | `fix_mistral_regex` is assigned after tokenizer creation.                                    | Passed to `from_pretrained()` for Mistral (backed by Log 01).                                                                          | Fixed  |
| 4   | Training and evaluation scripts use inconsistent assistant/verdict prefixes.                 | The same stored assistant prompt and verdict marker are used for train and eval.                                                       | Fixed  |
| 5   | Dataset and output paths are hard-coded.                                                     | All paths come from `CONFIG`, with CLI overrides for cluster paths.                                                                    | Fixed  |
| 6   | The training script does not explicitly set a random seed.                                   | `d.sft.seed` (default `42`) seeds Python, NumPy, PyTorch, and Transformers.                                                            | Fixed  |

## 9. Interface Contracts

The modules talk to each other through the typed contracts in [`specs/interfaces.md`](specs/interfaces.md):

| §   | Contract                                   | Producer                             |
| --- | ------------------------------------------ | ------------------------------------ |
| 1   | Field paths (`a.dtype`, `d.sft.seed`, ...) | shared                               |
| 2   | `defaults_for(model_id, task_type)`        | `app/registry.py`                    |
| 3   | `ValidationIssue`                          | `app/validation.py`                  |
| 4   | `ParseResult`                              | `app/parsing/`                       |
| 5   | `ScoreReport`                              | `app/scoring.py`                     |
| 6   | `GenerationResult`                         | `app/codegen/`                       |
| 7   | `ComparisonReport`                         | `app/compare.py` (M3.0, in progress) |

## 10. M3.0 Status and Remaining Work

M3.0 is due Dec 5, 2026. Current state:

| Item                                                         | Status                                                                                          |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| Config -> generated script -> download, with artifact record | Done                                                                                            |
| Uploaded log -> parser -> score -> UI, linked to its config  | Done                                                                                            |
| SLURM launcher generation (`include_slurm`, `slurm_script`)  | Planned (issue #63); currently always `None`                                                    |
| Multi-config comparison (`app/compare.py`, contract §7)      | Contract defined; implementation in progress                                                    |
| Remote execution from the UI (HPC Terminal tab)              | Placeholder only. Execution stays offline on Fir (see "Cluster execution on Fir" in section 1). |
| M3.0 closed-loop acceptance tests                            | Second half of `tests/test_m3_checklist.py`, to follow the comparison module                    |

## 11. Project Documentation

- [Interface contracts](specs/interfaces.md)
- [Parameter specification](specs/parameters.md)
- [Model and reference-script analysis](specs/model-reference.md)
- [Design spec and roadmap](design/Spec_and_roadmap.md)
- [Milestone tasks](planning/TaskList.md)
- [GitHub Issues](https://github.com/Bamboorat233/4990_llm-config-platform/issues)