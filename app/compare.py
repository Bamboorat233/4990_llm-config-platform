"""Issue #64: compare two saved experiments side by side.

The comparison has three parts, all defined by ``specs/interfaces.md``
section 7 (``ComparisonReport``):

1. ``diff_configs`` lists the settings that differ between two configs,
   using the dotted field paths of contract section 1.
2. ``compare_experiments`` loads each config's latest run and its score
   from SQLite and computes the metric changes as ``B - A``;
   ``compare_runs`` does the same for two runs the caller picks.
   ``check_comparable`` warns when those changes are not like for like.
3. ``render_comparison_markdown`` turns a report into a Markdown block for
   export, in the same style as ``render_report_markdown``.

This module is pure Python: it never imports NiceGUI, so the UI
(``app/ui/compare.py``, issue #65) only renders what it returns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from app.schemas import ConfigRecord
from app.scoring import ScoreReport
from app.store import get_config, get_run, get_score, list_runs

# Bookkeeping fields: they identify or describe a saved record but are not
# experiment settings. They are the same fields config_fingerprint() leaves
# out, so two configs with the same fingerprint have no param_diffs.
_BOOKKEEPING_KEYS = frozenset(
    {"config_id", "config_hash", "run_status", "created_at", "created_by", "notes"}
)

# Metrics compared in exact_deltas and inclusive_deltas (contract rule 5).
DELTA_KEYS = ("accuracy", "macro_f1", "empty_rate", "invalid_rate")
# These two come from each metric block; the two rates exist only at the
# top level of a ScoreReport and are shared by both views.
_BLOCK_KEYS = ("accuracy", "macro_f1")
_TOP_LEVEL_KEYS = ("empty_rate", "invalid_rate")


class ComparisonReport(TypedDict):
    """Two experiments compared (``specs/interfaces.md`` section 7)."""

    config_a_id: str
    config_b_id: str
    same_model: bool
    same_task_type: bool
    param_diffs: list[dict]
    run_a: dict | None
    run_b: dict | None
    score_a: ScoreReport | None
    score_b: ScoreReport | None
    exact_deltas: dict[str, float] | None
    inclusive_deltas: dict[str, float] | None


def _flatten(payload: dict[str, Any]) -> dict[str, Any]:
    """Map every field path (contract section 1) to its value.

    Nested sections keep their intermediate keys (``d.lora.r``), lists are
    leaves (rule 6), and component ``h`` stops at ``h.<stage>.<argument>``
    (rule 4) even when an argument's value is itself a dict.
    """
    flat: dict[str, Any] = {}

    def walk(value: Any, path: str, depth: int) -> None:
        is_h_argument = path.startswith("h.") and depth == 3
        if isinstance(value, dict) and not is_h_argument:
            for key, child in value.items():
                walk(child, f"{path}.{key}" if path else key, depth + 1)
        else:
            flat[path] = value

    walk(payload, "", 0)
    return flat


def diff_configs(cfg_a: ConfigRecord, cfg_b: ConfigRecord) -> list[dict]:
    """Return the settings that differ, sorted by field path (rule 2).

    Each item is ``{"field": str, "value_a": Any, "value_b": Any}``.
    Bookkeeping fields such as ``config_id`` and ``created_at`` always differ
    between two saved configs, so they are left out. An optional argument in
    component ``h`` that only one config sets shows ``None`` for the other.
    An empty ``h`` stage (``{}``) has no arguments, so it adds no paths.
    """
    flat_a = _flatten(_settings(cfg_a))
    flat_b = _flatten(_settings(cfg_b))
    diffs = [
        {"field": field, "value_a": flat_a.get(field), "value_b": flat_b.get(field)}
        for field in flat_a.keys() | flat_b.keys()
        if flat_a.get(field) != flat_b.get(field) or (field in flat_a) != (field in flat_b)
    ]
    return sorted(diffs, key=lambda item: item["field"])


def _settings(cfg: ConfigRecord) -> dict[str, Any]:
    """The JSON payload without bookkeeping fields."""
    payload = cfg.model_dump(mode="json")
    return {key: value for key, value in payload.items() if key not in _BOOKKEEPING_KEYS}


def _latest_run(config_id: str, db_path: str | Path | None) -> dict | None:
    """Newest stored run for a config (rule 3), without the raw JSON column."""
    runs = list_runs(config_id, db_path)
    if not runs:
        return None
    run = dict(runs[0])
    run.pop("payload_json", None)  # already decoded under "payload"
    return run


def _deltas(
    score_a: ScoreReport, score_b: ScoreReport, block: str
) -> dict[str, float]:
    """``B - A`` for the four compared metrics, rounded like ScoreReport."""
    deltas: dict[str, float] = {}
    for key in _BLOCK_KEYS:
        deltas[key] = round(score_b[block][key] - score_a[block][key], 4)
    for key in _TOP_LEVEL_KEYS:
        deltas[key] = round(score_b[key] - score_a[key], 4)
    return {key: deltas[key] for key in DELTA_KEYS}


def _load_configs(
    config_id_a: str, config_id_b: str, db_path: str | Path | None
) -> tuple[ConfigRecord, ConfigRecord]:
    """Both saved configs, or ``KeyError`` naming every missing ID."""
    cfg_a = get_config(config_id_a, db_path)
    cfg_b = get_config(config_id_b, db_path)
    missing = [cid for cid, cfg in ((config_id_a, cfg_a), (config_id_b, cfg_b)) if cfg is None]
    if missing:
        raise KeyError(f"No saved config with ID: {', '.join(missing)}")
    assert cfg_a is not None and cfg_b is not None  # narrowed for type checkers
    return cfg_a, cfg_b


def _build_report(
    cfg_a: ConfigRecord,
    cfg_b: ConfigRecord,
    run_a: dict | None,
    run_b: dict | None,
    db_path: str | Path | None,
) -> ComparisonReport:
    """Assemble the eleven contract keys for two configs and chosen runs."""
    score_a = get_score(run_a["run_id"], db_path) if run_a else None
    score_b = get_score(run_b["run_id"], db_path) if run_b else None
    both_scored = score_a is not None and score_b is not None
    return {
        "config_a_id": cfg_a.config_id,
        "config_b_id": cfg_b.config_id,
        "same_model": cfg_a.model_id == cfg_b.model_id,
        "same_task_type": cfg_a.task_type == cfg_b.task_type,
        "param_diffs": diff_configs(cfg_a, cfg_b),
        "run_a": run_a,
        "run_b": run_b,
        "score_a": score_a,
        "score_b": score_b,
        "exact_deltas": _deltas(score_a, score_b, "exact_metrics") if both_scored else None,
        "inclusive_deltas": (
            _deltas(score_a, score_b, "inclusive_metrics") if both_scored else None
        ),
    }


def compare_experiments(
    config_id_a: str,
    config_id_b: str,
    *,
    db_path: str | Path | None = None,
) -> ComparisonReport:
    """Compare two saved configs and their latest scored runs.

    Raises ``KeyError`` when either config ID is not in the database, since
    there is nothing to compare. A config with no run, or a latest run that
    is not scored yet, is not an error: its run or score is ``None`` and the
    deltas are ``None`` (rules 1, 4 and 5).
    """
    cfg_a, cfg_b = _load_configs(config_id_a, config_id_b, db_path)
    return _build_report(
        cfg_a,
        cfg_b,
        _latest_run(config_id_a, db_path),
        _latest_run(config_id_b, db_path),
        db_path,
    )


def compare_runs(
    run_id_a: str,
    run_id_b: str,
    *,
    db_path: str | Path | None = None,
) -> ComparisonReport:
    """Compare two specific stored runs instead of each config's latest run.

    A config can have several runs (re-runs, re-scored logs); this lets the
    caller pick which ones. The report has the same eleven keys as
    ``compare_experiments``, with the configs the runs are linked to.
    Raises ``KeyError`` for an unknown run ID and ``ValueError`` for a run
    that was saved without a linked config, since there are no settings to
    compare.
    """
    runs = {run_id: get_run(run_id, db_path) for run_id in (run_id_a, run_id_b)}
    missing = [run_id for run_id, run in runs.items() if run is None]
    if missing:
        raise KeyError(f"No stored run with ID: {', '.join(missing)}")
    unlinked = [run_id for run_id, run in runs.items() if run["config_id"] is None]
    if unlinked:
        raise ValueError(
            f"Run not linked to a saved config: {', '.join(unlinked)}"
        )
    run_a = {k: v for k, v in runs[run_id_a].items() if k != "payload_json"}
    run_b = {k: v for k, v in runs[run_id_b].items() if k != "payload_json"}
    cfg_a, cfg_b = _load_configs(run_a["config_id"], run_b["config_id"], db_path)
    return _build_report(cfg_a, cfg_b, run_a, run_b, db_path)


def check_comparable(report: ComparisonReport) -> list[str]:
    """Warnings when the metric deltas are not a like-for-like comparison.

    Returns an empty list when both runs are scored the same way, and also
    when there are no deltas to judge. Each warning is one English sentence
    the UI can show as is. The report itself is not changed.
    """
    score_a, score_b = report["score_a"], report["score_b"]
    if score_a is None or score_b is None:
        return []
    warnings: list[str] = []
    if score_a["records"] != score_b["records"]:
        warnings.append(
            f"A was scored on {score_a['records']} gold records and B on "
            f"{score_b['records']}, so they may not use the same test set."
        )
    if score_a["labels"] != score_b["labels"]:
        warnings.append(
            f"A and B use different label sets ({', '.join(score_a['labels'])} "
            f"vs {', '.join(score_b['labels'])})."
        )
    if score_a["marker"] != score_b["marker"]:
        warnings.append("A and B searched for different verdict markers.")
    if score_a["source"] != score_b["source"]:
        warnings.append(
            f"A's verdicts come from {score_a['source']} output and B's from "
            f"{score_b['source']} output."
        )
    for label, score in (("A", score_a), ("B", score_b)):
        if not score["complete"]:
            warnings.append(
                f"Run {label} did not finish: {score['unfinished']} of "
                f"{score['records']} records count as invalid."
            )
    return warnings


def _format_value(value: Any) -> str:
    """One table cell: short, pipe-safe, and readable for None."""
    if value is None:
        text = "(not set)"
    elif isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    text = text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    return text if len(text) <= 80 else text[:77] + "..."


def _run_line(label: str, config_id: str, run: dict | None, score: dict | None) -> str:
    """One status line per experiment."""
    if run is None:
        return f"- **{label}** `{config_id}`: no run yet"
    scored = "scored" if score is not None else "not scored"
    return (
        f"- **{label}** `{config_id}`: run `{run['run_id']}`, "
        f"{run['family']} / {run['status']}, {scored}"
    )


def _metric_rows(report: ComparisonReport, block: str, deltas_key: str) -> list[str]:
    """Rows of A, B and B - A for one metric view."""
    score_a, score_b = report["score_a"], report["score_b"]
    deltas = report[deltas_key]
    assert score_a is not None and score_b is not None and deltas is not None
    rows = []
    for key in DELTA_KEYS:
        source_a = score_a[block] if key in _BLOCK_KEYS else score_a
        source_b = score_b[block] if key in _BLOCK_KEYS else score_b
        rows.append(
            f"| {key} | {source_a[key]:.4f} | {source_b[key]:.4f} | {deltas[key]:+.4f} |"
        )
    return rows


def render_comparison_markdown(report: ComparisonReport) -> str:
    """Render a ComparisonReport as Markdown ending with a newline.

    The block has a summary of both experiments, the parameter differences,
    and, when both runs are scored, the Exact Match and Inclusive metric
    tables with the change ``B - A``, followed by any ``check_comparable``
    warnings. Lines carry no trailing whitespace.
    """
    lines = [
        "## Experiment comparison",
        "",
        _run_line("A", report["config_a_id"], report["run_a"], report["score_a"]),
        _run_line("B", report["config_b_id"], report["run_b"], report["score_b"]),
        "",
        f"Same model: {'yes' if report['same_model'] else 'no'}; "
        f"same task type: {'yes' if report['same_task_type'] else 'no'}.",
        "",
        "### Parameter differences",
        "",
    ]
    if report["param_diffs"]:
        lines += ["| Field | A | B |", "| --- | --- | --- |"]
        lines += [
            f"| `{item['field']}` | {_format_value(item['value_a'])} | "
            f"{_format_value(item['value_b'])} |"
            for item in report["param_diffs"]
        ]
    else:
        lines.append("No settings differ.")

    lines += ["", "### Metrics", ""]
    if report["exact_deltas"] is None:
        lines.append("Metrics need a scored run for both A and B.")
    else:
        header = ["| Metric | A | B | B - A |", "| --- | --- | --- | --- |"]
        lines += ["**Exact Match**", ""] + header
        lines += _metric_rows(report, "exact_metrics", "exact_deltas")
        lines += ["", "**Inclusive (Exact + Recovered)**", ""] + header
        lines += _metric_rows(report, "inclusive_metrics", "inclusive_deltas")
        warnings = check_comparable(report)
        if warnings:
            lines += ["", "**Check before reading the deltas:**", ""]
            lines += [f"- {warning}" for warning in warnings]

    return "\n".join(line.rstrip() for line in lines) + "\n"


__all__ = [
    "ComparisonReport",
    "DELTA_KEYS",
    "check_comparable",
    "compare_experiments",
    "compare_runs",
    "diff_configs",
    "render_comparison_markdown",
]