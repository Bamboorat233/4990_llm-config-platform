# System Design Document — LLM Fact-Checking Experiment Platform (v3.0)

**Project:** Integration of LLMs into Autonomous Fact-Checking Pipelines (COMP-4990B)  
**Team:** Kerui Li, Daniel Laurin, Simbarashe Mamvura, Tiziana Nikundana  
**Supervisors:** Dr. Aznam Yacoub (University of Windsor), Gagandeep Kaur (Aix Marseille Univ, CNRS, LIS)  
**Repository:** https://github.com/Bamboorat233/4990_llm-config-platform  
**Release Tag:** `v3.0`

---

## 1. Architectural Overview & Design Principles

The **LLM Fact-Checking Experiment Platform** is a local-first workbench for configuring, validating, generating, executing, evaluating, and comparing large-scale LLM fact-checking experiments on AllianceCan **Fir** HPC clusters.

### Core Architectural Principles

1. **Pure-Python Core, Lazy UI Layer:** All business logic (`schemas`, `registry`, `validation`, `store`, `codegen`, `parsing`, `scoring`, `compare`) is pure Python with zero NiceGUI dependencies. Every UI panel (`app/ui/*.py`) imports NiceGUI lazily inside builder functions and exposes pure-Python view-model helpers so all 921+ tests execute deterministically without starting a web server.
2. **Daemon-Less HPC Compliance:** The platform never runs background tracking servers (no W&B/MLflow daemons) on compute nodes. Instead, it compiles validated configurations into self-contained, AST-verified `.py` + `requirements.txt` + `config.json` + SLURM `.sh` bundles (`.zip`) for offline/batch `sbatch` submission on Fir, and imports raw SLURM logs back locally.
3. **Deterministic Reproducibility:** Every saved configuration carries a canonical SHA-256 `config_hash` (`config_fingerprint`), optional `parent_config_id` lineage linking inference runs to their parent fine-tune configuration, and immutable `artifacts` records in SQLite.
4. **Transparent Dual Evaluation:** Inference logs are streamed line-by-line in constant memory across three output formats (`banner`, `think`, `table_only`) and scored with separate **Exact** (`exact` denominator) and **Inclusive** (`exact + recovered` denominator) metrics, while treating script-fallback outputs as failures.

---

## 2. High-Level System Architecture

```mermaid
flowchart LR
    subgraph UI["Presentation Layer (NiceGUI - Lazy Imported)"]
        MAIN["app/main.py\nPlatformUI"]
        CON["app/ui/console.py\nValidationConsole"]
        GEN["app/ui/generator.py\nGeneratorPanel"]
        RES["app/ui/results.py\nResultsPanel"]
        CMP["app/ui/compare.py\nComparePanel"]
    end

    subgraph CORE["Pure-Python Core Services"]
        SCH["app/schemas.py\nPydantic Models + SHA-256"]
        REG["app/registry.py\nModelMeta Catalog"]
        VAL["app/validation.py\n10 Cross-Field + Pair Rules"]
        CG["app/codegen/\nPlanner + Gen + Verify + SLURM"]
        PRS["app/parsing/\nDetect + Stream + Verdicts"]
        SCR["app/scoring.py\nDual Exact / Inclusive Scorer"]
        CMPE["app/compare.py\nConfig Diff + Metric Deltas"]
    end

    subgraph DATA["Local Persistence"]
        DB[("SQLite DB\nconfigs / runs / scores / artifacts")]
        GOLD[("QuanTemp Gold Labels\n2,495 Claims JSON")]
    end

    subgraph HPC["AllianceCan Fir HPC Cluster (Daemon-Less Batch)"]
        SLURM["sbatch Execution\nSingle-GPU python / Multi-GPU torchrun"]
        LOGS["Raw SLURM Logs\n(up to 20+ MB)"]
    end

    MAIN --> CON & GEN & RES & CMP
    MAIN --> SCH & REG & VAL
    GEN --> CG
    RES --> PRS & SCR
    CMP --> CMPE

    SCH & VAL & CG & PRS & SCR & CMPE --> DB
    SCR --> GOLD

    CG -- "Verified .zip Bundle\n(.py, reqs, config.json, .sh)" --> SLURM
    SLURM --> LOGS
    LOGS -- "Log Upload / Import" --> RES
```

---

## 3. Class Diagrams

### 3.1 Configuration Schema & Registry Domain Model

```mermaid
classDiagram
    class ConfigRecord {
        +str config_id
        +str name
        +str task_type
        +str config_hash
        +str parent_config_id
        +ModelSection a
        +TokenizerSection b
        +DataSection c
        +LoraSection d
        +SftSection e
        +GenerationSection g
        +PromptSection p
        +InfraSection f
        +config_fingerprint() str
    }

    class ModelSection {
        +str model_id
        +str dtype
        +bool local_files_only
        +str tp_plan
        +str device_map
        +str attn_implementation
        +str quantization
        +str adapter_path
        +bool trust_remote_code
    }

    class TokenizerSection {
        +str tokenizer_id
        +str padding_side
        +str pad_token
        +int pad_token_id
        +bool fix_mistral_regex
        +bool use_fast
        +int model_max_length
        +str truncation_side
    }

    class DataSection {
        +str train_data_file
        +str eval_data_file
        +str test_data_file
        +str data_format
        +list~str~ label_values
        +int evidence_answers_used
        +str missing_answer_placeholder
        +int max_seq_length
    }

    class LoraSection {
        +int r
        +int lora_alpha
        +float lora_dropout
        +str bias
        +list~str~ target_modules
        +bool use_dora
        +bool init_lora_weights
    }

    class SftSection {
        +float learning_rate
        +float weight_decay
        +int num_train_epochs
        +int per_device_train_batch_size
        +int gradient_accumulation_steps
        +str lr_scheduler_type
        +float warmup_ratio
        +bool bf16
    }

    class GenerationSection {
        +int max_new_tokens
        +bool do_sample
        +float temperature
        +float top_p
        +int num_beams
    }

    class PromptSection {
        +str system_prompt
        +str user_prompt_template
        +str assistant_prompt
        +str verdict_parse_marker
    }

    class InfraSection {
        +int seed
        +str output_dir
        +str slurm_account
        +str slurm_time
        +int slurm_gpus
        +str slurm_mem
    }

    class ModelMeta {
        +str model_id
        +str display_name
        +str architectures
        +str num_parameters
        +int num_hidden_layers
        +int num_attention_heads
        +int num_key_value_heads
        +int hidden_size
        +int effective_max_seq_len
        +int min_gpu_memory_bf16_gb
    }

    class ValidationIssue {
        +str severity
        +str rule_id
        +str field
        +str message
    }

    ConfigRecord *-- ModelSection : a
    ConfigRecord *-- TokenizerSection : b
    ConfigRecord *-- DataSection : c
    ConfigRecord *-- LoraSection : d
    ConfigRecord *-- SftSection : e
    ConfigRecord *-- GenerationSection : g
    ConfigRecord *-- PromptSection : p
    ConfigRecord *-- InfraSection : f
    ModelSection ..> ModelMeta : references via model_id
    ConfigRecord ..> ValidationIssue : validated into
```

### 3.2 Code Generation, Parsing, Scoring & Comparison Contracts

```mermaid
classDiagram
    class ScriptPlan {
        +str config_id
        +str config_hash
        +str task_type
        +str model_id
        +str model_tag
        +str script_filename
        +str parent_config_id
        +str tokenizer_id
    }

    class GenerationResult {
        +str config_id
        +str config_hash
        +str task_type
        +str model_id
        +str script_filename
        +str script_code
        +str requirements_txt
        +str config_json
        +str slurm_filename
        +str slurm_script
        +dict verification
    }

    class ParseResult {
        +str source_path
        +str script
        +str model_id
        +str family
        +str status
        +str scenario
        +list~dict~ phases
        +str failed_phase
    }

    class InferenceProgress {
        +feed(line) void
        +result() dict
    }

    class TrainingProgress {
        +feed(line) void
        +result() dict
    }

    class ScoreReport {
        +int records
        +bool incomplete
        +int exact
        +int recovered
        +int empty
        +int invalid
        +dict exact_metrics
        +dict inclusive_metrics
        +dict confusion
    }

    class ComparisonReport {
        +str config_a_id
        +str config_b_id
        +bool same_model
        +bool same_task_type
        +list~dict~ param_diffs
        +dict run_a
        +dict run_b
        +ScoreReport score_a
        +ScoreReport score_b
    }

    ScriptPlan --> GenerationResult : compiled by codegen
    ParseResult o-- InferenceProgress : aggregates
    ParseResult o-- TrainingProgress : aggregates
    ParseResult --> ScoreReport : scored by scoring.py
    ComparisonReport o-- ScoreReport : compares A vs B
```

### 3.3 UI Presentation Layer & View-Model Separation

```mermaid
classDiagram
    class PlatformUI {
        +str current_model_id
        +str current_task_type
        +str active_config_id
        +dict field_widgets
        +navigate_to_field(field) void
        +refresh_console() void
        +get_selected_parent_config() dict
        +validate_current_config() list
        +refresh_saved_configs_list() void
    }

    class ValidationConsole {
        +refresh(state) void
    }

    class ConsoleState {
        +tuple errors
        +tuple warnings
        +bool save_enabled
        +dict payload
        +str json_text
    }

    class KwargsSubPanel {
        +build_ui() void
        +add_row() void
        +clear() void
    }

    class GeneratorPanel {
        +current_result() GenerationResult
        +refresh_config_options() void
        +select_source(src) void
        +generate() void
        +download_script() void
        +download_bundle_zip() void
        +save_artifact() void
    }

    class GeneratorStateView {
        +bool blocked
        +GenerationResult result
        +list~VerificationBadgeView~ badges
        +list errors
        +list warnings
    }

    class ResultsPanel {
        +current_score_report() ScoreReport
        +refresh_config_options() void
        +select_config(id) void
        +set_gold_labels_path(path) void
        +parse_async() void
    }

    class ResultSummaryView {
        +str family
        +str status
        +str scenario
        +str script
        +str model_id
    }

    class ComparePanel {
        +refresh_config_options() void
        +refresh() void
        +select_configs(a, b) void
        +set_metric_mode(mode) void
        +set_show_all_fields(flag) void
        +compare() void
        +export_markdown() void
    }

    class CompareStateView {
        +bool ready
        +str config_id_a
        +str config_id_b
        +str run_id_a
        +str run_id_b
        +ComparisonReport report
    }

    PlatformUI *-- ValidationConsole
    PlatformUI *-- KwargsSubPanel
    PlatformUI *-- GeneratorPanel
    PlatformUI *-- ResultsPanel
    PlatformUI *-- ComparePanel

    ValidationConsole ..> ConsoleState : renders
    GeneratorPanel ..> GeneratorStateView : renders
    ResultsPanel ..> ResultSummaryView : renders
    ComparePanel ..> CompareStateView : renders
```

---

## 4. Database Schema (SQLite ER Diagram)

All local experiment state is stored in a single SQLite database managed by `app/store.py` with automatic backward-compatible migrations in `init_db()`.

```mermaid
erDiagram
    CONFIGS {
        TEXT id PK
        TEXT name
        TEXT task_type
        TEXT model_id
        TEXT config_hash UK
        TEXT parent_config_id FK
        TEXT config_json
        TEXT created_at
        TEXT updated_at
    }

    RUNS {
        TEXT id PK
        TEXT config_id FK
        TEXT source_path
        TEXT family
        TEXT status
        TEXT scenario
        TEXT parse_json
        TEXT created_at
    }

    SCORES {
        TEXT id PK
        TEXT run_id FK
        TEXT gold_path
        INTEGER records
        REAL exact_accuracy
        REAL exact_macro_f1
        REAL inclusive_accuracy
        REAL inclusive_macro_f1
        TEXT score_json
        TEXT created_at
    }

    ARTIFACTS {
        TEXT id PK
        TEXT config_id FK
        TEXT kind
        TEXT filename
        TEXT content_sha256
        TEXT content_text
        TEXT created_at
    }

    CONFIGS ||--o{ CONFIGS : "parent_config_id (fine-tune -> inference)"
    CONFIGS ||--o{ RUNS : "executes"
    RUNS ||--o| SCORES : "evaluated by"
    CONFIGS ||--o{ ARTIFACTS : "exports"
```

---

## 5. End-to-End Experiment Lifecycle Sequence

```mermaid
sequenceDiagram
    actor Researcher
    participant UI as PlatformUI / NiceGUI
    participant VAL as validation.py
    participant DB as SQLite (store.py)
    participant CG as codegen + verify
    participant FIR as Fir HPC (SLURM)
    participant EVAL as parsing + scoring + compare

    Researcher->>UI: Configure model, prompts, LoRA/SFT or adapter_path
    UI->>VAL: validate_cross_fields() + validate_pair_consistency()
    VAL-->>UI: Live errors & warnings (Save blocked if errors > 0)
    Researcher->>UI: Save Configuration
    UI->>DB: insert_config() with SHA-256 config_hash & parent_config_id

    Researcher->>UI: Open Script Export -> Generate
    UI->>CG: generate_bundle(cfg, include_slurm=True)
    CG->>CG: AST Syntax + Parameter Parity + 6/6 Pitfall Guards + Parser Check
    CG-->>UI: Verified .py, requirements.txt, config.json, .sh
    Researcher->>UI: Save Artifact & Download Bundle (.zip)
    UI->>DB: insert_artifact()

    Researcher->>FIR: Upload .zip & run sbatch (.sh)
    FIR-->>Researcher: Raw SLURM execution log (.txt / .out)

    Researcher->>UI: Upload log in Run Results
    UI->>EVAL: parse_log_file() -> extract_verdicts_with_source() -> score_verdicts()
    EVAL->>DB: insert_run() & upsert_score()
    EVAL-->>UI: Exact & Inclusive metrics, P/R/F1, 3x4 confusion matrix, anomalies

    Researcher->>UI: Select Config A & Config B in Compare Tab
    UI->>EVAL: compare_experiments() + check_comparable()
    EVAL-->>UI: Highlighted param diffs, B - A metric deltas, Markdown export
```

---

## 6. Module Inventory & Responsibility Matrix

| Module | Primary Responsibility | Key Contracts / Outputs |
| :--- | :--- | :--- |
| `app/schemas.py` | Typed Pydantic v2 schemas for all 8 config sections (`a`–`g`, `p`) and canonical SHA-256 `config_fingerprint()` | `ConfigRecord`, backward-compatible `adapter_path` hashing |
| `app/registry.py` | Hardware and architecture catalog for target LLMs (`Mistral-Small-24B-Instruct-2501`, `DeepSeek-R1-Distill-Qwen-32B`) | `ModelMeta`, `get_model()`, `defaults_for()` |
| `app/validation.py` | 10 live cross-field validation rules, kwargs type parsing, and cross-config pair consistency | `validate_cross_fields()`, `validate_pair_consistency()` |
| `app/store.py` | SQLite persistence, schema migrations, SHA-256 deduplication, parent lineage, runs, scores, artifacts | `init_db()`, `insert_config()`, `set_parent_config()`, `insert_artifact()` |
| `app/codegen/planner.py` | Deterministic script/SLURM filename and `ScriptPlan` construction | `build_script_plan()`, `build_script_filename()` |
| `app/codegen/fine_tune_gen.py` | Deterministic fine-tuning script synthesis (LoRA/SFT, `pad_token_id` fix, `fix_mistral_regex`, `bf16`) | `generate_fine_tune_script()` |
| `app/codegen/inference_gen.py` | Deterministic inference script synthesis (optional `PeftModel.from_pretrained`, banner/verdict format) | `generate_inference_script()` |
| `app/codegen/deps_gen.py` | Pinned `requirements.txt` generation per task/model | `generate_requirements_txt()` |
| `app/codegen/slurm_gen.py` | Daemon-less Fir `sbatch` script synthesis (`torchrun` for `tp_plan="auto"`, `python` for single-GPU) & ZIP packaging | `generate_slurm_script()`, `package_bundle_zip()` |
| `app/codegen/verify.py` | 4-gate pre-export verification: AST syntax, parameter parity, 6/6 historical pitfall guards, parser compatibility | `check_syntax()`, `check_parameter_parity()`, `check_known_pitfalls()` |
| `app/parsing/` | Single-pass streaming log detector, training/inference phase trackers, and multi-format verdict extractor | `parse_log_file()`, `extract_verdicts_with_source()` |
| `app/scoring.py` | Dual Exact vs. Inclusive QuanTemp evaluator (`exact` vs. `exact+recovered` denominators, Option B fallback failure) | `score_verdicts()`, `render_report_markdown()` |
| `app/compare.py` | Multi-config diffing, comparability checks, signed metric deltas, and Markdown comparison report generator | `diff_configs()`, `compare_experiments()`, `render_comparison_markdown()` |
| `app/ui/*.py` & `app/main.py` | NiceGUI developer workbench with lazy imports and testable pure-Python view models | `PlatformUI`, `ValidationConsole`, `GeneratorPanel`, `ResultsPanel`, `ComparePanel` |

---

## 7. Verification & Quality Gates

- **Automated Test Suite:** `921 passed, 12 skipped, 0 failed` (`pytest -v`), including dedicated end-to-end acceptance suites (`tests/test_m1_checklist.py`, `tests/test_m2_checklist.py`, `tests/test_m3_checklist.py`).
- **Codegen Verification Gate:** 4/4 model-task combinations pass syntax, parameter parity (0 diffs), 6/6 pitfall guards, and parser round-trip checks; **82 / 82** mutation tests caught.
- **Real Fir Log Validation:** 16/16 real Fir execution logs classified across `banner`, `think`, and `table_only` formats and scored against 2,495 QuanTemp gold labels.
- **Repository Hygiene CI:** `python .github/scripts/check_no_cjk.py` enforces zero non-ASCII CJK characters in tracked repository files.
