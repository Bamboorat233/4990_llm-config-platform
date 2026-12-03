"""Milestone 3.0 Experiment Comparison UI panel (Issue #65).

Provides pure frozen comparison view-model helpers and the lazy NiceGUI
:class:`ComparePanel` mounted as the **Compare** tab in ``app/main.py``.

NiceGUI is imported lazily inside :class:`ComparePanel` so this module can be
imported and unit-tested without starting or loading NiceGUI.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.compare import (
    DELTA_KEYS,
    ComparisonReport,
    check_comparable,
    compare_experiments,
    compare_runs,
    diff_configs,
    render_comparison_markdown,
)
from app.schemas import ConfigRecord
from app.store import get_config, get_run, get_score, list_configs, list_runs

_BOOKKEEPING_KEYS = frozenset(
    {"config_id", "config_hash", "run_status", "created_at", "created_by", "notes"}
)

_METRIC_SPECS: tuple[tuple[str, str, bool, bool], ...] = (
    # (key, label, higher_is_better, is_percentage)
    ("accuracy", "Accuracy", True, True),
    ("macro_f1", "Macro-F1", True, False),
    ("empty_rate", "Empty Rate", False, True),
    ("invalid_rate", "Invalid Rate", False, True),
)

_BLOCK_METRIC_KEYS = frozenset({"accuracy", "macro_f1"})


@dataclass(frozen=True)
class CompareParamRow:
    """One row in the parameter comparison table."""

    field: str
    value_a: Any
    value_b: Any
    display_a: str
    display_b: str
    changed: bool


@dataclass(frozen=True)
class CompareMetricCardView:
    """Presentation model for one side-by-side metric comparison card."""

    key: str
    label: str
    value_a: float
    value_b: float
    value_a_text: str
    value_b_text: str
    delta: float
    delta_text: str
    delta_raw_text: str
    delta_tone: str  # "success" | "error" | "neutral"


@dataclass(frozen=True)
class CompareStateView:
    """Pure presentation snapshot for a comparison of two saved experiments."""

    ready: bool
    config_id_a: str | None = None
    config_id_b: str | None = None
    config_a: ConfigRecord | None = None
    config_b: ConfigRecord | None = None
    run_id_a: str | None = None
    run_id_b: str | None = None
    report: ComparisonReport | None = None
    warnings: list[str] = field(default_factory=list)
    param_rows_diff: list[CompareParamRow] = field(default_factory=list)
    param_rows_all: list[CompareParamRow] = field(default_factory=list)
    exact_cards: list[CompareMetricCardView] = field(default_factory=list)
    inclusive_cards: list[CompareMetricCardView] = field(default_factory=list)
    markdown: str = ""
    error_message: str | None = None


def _id8(value: str | None) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]", "", value or "")
    return cleaned[:8] or "00000000"


def format_param_value(value: Any) -> str:
    """Format a config setting value for display in the diff table."""
    if value is None:
        return "(not set)"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=True)
    return str(value)


def _flatten_config_settings(cfg: ConfigRecord) -> dict[str, Any]:
    """Flatten ``cfg`` functional settings using the same rules as ``app.compare``."""
    payload = cfg.model_dump(mode="json")
    settings = {k: v for k, v in payload.items() if k not in _BOOKKEEPING_KEYS}
    flat: dict[str, Any] = {}

    def walk(value: Any, path: str, depth: int) -> None:
        is_h_argument = path.startswith("h.") and depth == 3
        if isinstance(value, dict) and not is_h_argument:
            for key, child in value.items():
                walk(child, f"{path}.{key}" if path else key, depth + 1)
        else:
            flat[path] = value

    walk(settings, "", 0)
    return flat


def build_param_rows(
    cfg_a: ConfigRecord,
    cfg_b: ConfigRecord,
    *,
    diffs_only: bool = True,
) -> list[CompareParamRow]:
    """Build sorted parameter comparison rows for ``cfg_a`` and ``cfg_b``.

    When ``diffs_only`` is ``True`` (default), returns only differing fields
    from :func:`app.compare.diff_configs`. When ``False``, returns all flattened
    functional fields with ``changed`` indicating differences.
    """
    diffs = diff_configs(cfg_a, cfg_b)
    if diffs_only:
        return [
            CompareParamRow(
                field=item["field"],
                value_a=item["value_a"],
                value_b=item["value_b"],
                display_a=format_param_value(item["value_a"]),
                display_b=format_param_value(item["value_b"]),
                changed=True,
            )
            for item in diffs
        ]

    changed_fields = {item["field"] for item in diffs}
    flat_a = _flatten_config_settings(cfg_a)
    flat_b = _flatten_config_settings(cfg_b)
    rows: list[CompareParamRow] = []
    for field_path in sorted(flat_a.keys() | flat_b.keys()):
        val_a = flat_a.get(field_path)
        val_b = flat_b.get(field_path)
        rows.append(
            CompareParamRow(
                field=field_path,
                value_a=val_a,
                value_b=val_b,
                display_a=format_param_value(val_a),
                display_b=format_param_value(val_b),
                changed=field_path in changed_fields,
            )
        )
    return rows


def build_metric_cards(
    report: ComparisonReport,
    *,
    mode: Literal["exact", "inclusive"] = "exact",
) -> list[CompareMetricCardView]:
    """Build the four side-by-side metric cards for Exact or Inclusive mode."""
    score_a = report.get("score_a")
    score_b = report.get("score_b")
    block_name = "exact_metrics" if mode == "exact" else "inclusive_metrics"
    deltas_key = "exact_deltas" if mode == "exact" else "inclusive_deltas"
    deltas = report.get(deltas_key)

    if score_a is None or score_b is None or deltas is None:
        return []

    block_a = score_a[block_name]
    block_b = score_b[block_name]
    cards: list[CompareMetricCardView] = []

    for key, label, higher_is_better, is_pct in _METRIC_SPECS:
        if key not in DELTA_KEYS:
            continue
        val_a = float(block_a[key] if key in _BLOCK_METRIC_KEYS else score_a[key])
        val_b = float(block_b[key] if key in _BLOCK_METRIC_KEYS else score_b[key])
        delta = float(deltas[key])

        if is_pct:
            val_a_text = f"{val_a * 100:.2f}%"
            val_b_text = f"{val_b * 100:.2f}%"
            delta_text = f"{delta * 100:+.2f} pp"
        else:
            val_a_text = f"{val_a:.4f}"
            val_b_text = f"{val_b:.4f}"
            delta_text = f"{delta:+.4f}"

        delta_raw_text = f"{delta:+.4f}"
        if abs(delta) < 1e-9:
            tone = "neutral"
        elif (delta > 0) == higher_is_better:
            tone = "success"
        else:
            tone = "error"

        cards.append(
            CompareMetricCardView(
                key=key,
                label=label,
                value_a=val_a,
                value_b=val_b,
                value_a_text=val_a_text,
                value_b_text=val_b_text,
                delta=delta,
                delta_text=delta_text,
                delta_raw_text=delta_raw_text,
                delta_tone=tone,
            )
        )

    return cards


def build_config_option_label(row: Mapping[str, Any]) -> str:
    """Format a saved-config selector label matching the other workbench tabs."""
    cid = str(row.get("config_id") or "")
    model_short = str(row.get("model_id") or "").split("/")[-1]
    task = str(row.get("task_type") or "")
    name = str(row.get("name") or "").strip()
    prefix = f"{name} · {cid[:8]}" if name else cid[:8]
    return f"{prefix} · {model_short} ({task})"


def build_run_options(
    config_id: str | None,
    *,
    db_path: str | Path | None = None,
) -> tuple[dict[str, str], str | None]:
    """Return ``(run_id -> label, default_run_id)`` for ``config_id``.

    Defaults to the latest scored run when available, otherwise the latest
    stored run, or ``None`` if the config has no stored runs.
    """
    if not config_id:
        return {}, None

    runs = list_runs(config_id, db_path)
    if not runs:
        return {}, None

    options: dict[str, str] = {}
    first_scored_id: str | None = None
    for run in runs:
        run_id = str(run["run_id"])
        score = get_score(run_id, db_path)
        ts = str(run.get("created_at") or "")[:16].replace("T", " ")
        status = str(run.get("status") or "unknown")
        if score is not None:
            if first_scored_id is None:
                first_scored_id = run_id
            acc = float(score["exact_metrics"]["accuracy"]) * 100.0
            suffix = f"scored · {acc:.1f}%"
        else:
            suffix = "unscored"
        options[run_id] = f"{run_id[:8]} · {ts} · {status} ({suffix})"

    default_run_id = first_scored_id or str(runs[0]["run_id"])
    return options, default_run_id


def _attach_selected_run(
    report: ComparisonReport,
    side: Literal["a", "b"],
    run_id: str | None,
    db_path: str | Path | None,
) -> None:
    """Ensure a single-sided selected run (when the other side has none) is reflected."""
    if not run_id:
        return
    run = get_run(run_id, db_path)
    if run is None:
        return
    clean_run = {k: v for k, v in run.items() if k != "payload_json"}
    report[f"run_{side}"] = clean_run  # type: ignore[literal-required]
    report[f"score_{side}"] = get_score(run_id, db_path)  # type: ignore[literal-required]


def evaluate_comparison(
    config_id_a: str | None,
    config_id_b: str | None,
    *,
    run_id_a: str | None = None,
    run_id_b: str | None = None,
    db_path: str | Path | None = None,
) -> CompareStateView:
    """Compute a complete :class:`CompareStateView` from SQLite configs/runs/scores."""
    if not config_id_a or not config_id_b:
        return CompareStateView(
            ready=False,
            config_id_a=config_id_a,
            config_id_b=config_id_b,
            error_message=None,
        )

    try:
        cfg_a = get_config(config_id_a, db_path)
        cfg_b = get_config(config_id_b, db_path)
        if cfg_a is None or cfg_b is None:
            missing = [
                cid
                for cid, cfg in ((config_id_a, cfg_a), (config_id_b, cfg_b))
                if cfg is None
            ]
            raise KeyError(f"No saved config with ID: {', '.join(missing)}")

        _, default_run_a = build_run_options(config_id_a, db_path=db_path)
        _, default_run_b = build_run_options(config_id_b, db_path=db_path)
        resolved_run_a = run_id_a if run_id_a is not None else default_run_a
        resolved_run_b = run_id_b if run_id_b is not None else default_run_b

        if resolved_run_a and resolved_run_b:
            report = compare_runs(resolved_run_a, resolved_run_b, db_path=db_path)
        else:
            report = compare_experiments(config_id_a, config_id_b, db_path=db_path)
            if resolved_run_a:
                _attach_selected_run(report, "a", resolved_run_a, db_path)
            if resolved_run_b:
                _attach_selected_run(report, "b", resolved_run_b, db_path)

        warnings = check_comparable(report)
        param_rows_diff = build_param_rows(cfg_a, cfg_b, diffs_only=True)
        param_rows_all = build_param_rows(cfg_a, cfg_b, diffs_only=False)
        exact_cards = build_metric_cards(report, mode="exact")
        inclusive_cards = build_metric_cards(report, mode="inclusive")
        markdown = render_comparison_markdown(report)
    except Exception as exc:
        return CompareStateView(
            ready=False,
            config_id_a=config_id_a,
            config_id_b=config_id_b,
            error_message=str(exc),
        )

    return CompareStateView(
        ready=True,
        config_id_a=config_id_a,
        config_id_b=config_id_b,
        config_a=cfg_a,
        config_b=cfg_b,
        run_id_a=resolved_run_a,
        run_id_b=resolved_run_b,
        report=report,
        warnings=warnings,
        param_rows_diff=param_rows_diff,
        param_rows_all=param_rows_all,
        exact_cards=exact_cards,
        inclusive_cards=inclusive_cards,
        markdown=markdown,
        error_message=None,
    )


class ComparePanel:
    """NiceGUI Compare tab controller: config/run selectors, diff table, metrics & Markdown export."""

    def __init__(
        self,
        container: Any,
        *,
        list_configs_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        from nicegui import ui

        self._ui = ui
        self.container = container
        self._db_path = db_path
        if list_configs_fn is not None:
            self._list_configs_fn = list_configs_fn
        else:
            self._list_configs_fn = lambda: list_configs(db_path)

        self.selected_config_a: str | None = None
        self.selected_config_b: str | None = None
        self.selected_run_a: str | None = None
        self.selected_run_b: str | None = None
        self.metric_mode: Literal["exact", "inclusive"] = "exact"
        self.show_all_fields: bool = False
        self._suppress_change: bool = False
        self.current_state: CompareStateView | None = None

        options = self._build_config_options()
        ids = list(options.keys())
        if len(ids) >= 2:
            self.selected_config_a = ids[1]
            self.selected_config_b = ids[0]
        elif len(ids) == 1:
            self.selected_config_a = ids[0]
            self.selected_config_b = None

        run_opts_a, default_run_a = build_run_options(
            self.selected_config_a, db_path=self._db_path
        )
        run_opts_b, default_run_b = build_run_options(
            self.selected_config_b, db_path=self._db_path
        )
        self.selected_run_a = default_run_a
        self.selected_run_b = default_run_b

        with self.container:
            with ui.column().classes("w-full gap-3"):
                # 1. Config & Run Selectors + Export Actions
                with ui.column().classes(
                    "w-full p-4 gap-3 rounded-md border-token surface-card"
                ):
                    with ui.row().classes(
                        "w-full items-center justify-between gap-2 flex-wrap"
                    ):
                        ui.label("Compare Experiments").classes(
                            "text-base font-bold tracking-tight"
                        )
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            self.refresh_button = (
                                ui.button(
                                    "Refresh",
                                    icon="refresh",
                                    on_click=self.refresh,
                                )
                                .props("outlined dense no-caps size=sm color=primary")
                                .classes("px-2.5 text-xs font-medium")
                            )
                            self.copy_md_button = (
                                ui.button(
                                    "Copy .md",
                                    icon="content_copy",
                                    on_click=self.copy_markdown,
                                )
                                .props("outlined dense no-caps size=sm color=primary")
                                .classes("px-2.5 text-xs font-medium")
                            )
                            self.export_md_button = (
                                ui.button(
                                    "Export Markdown",
                                    icon="download",
                                    on_click=self.export_markdown,
                                )
                                .props("unelevated dense no-caps size=sm color=primary")
                                .classes("px-3 text-xs font-medium")
                            )

                    with ui.grid(columns=2).classes("w-full gap-3"):
                        # Config A column
                        with ui.column().classes("w-full gap-1.5 min-w-0"):
                            ui.label("Config A (Baseline)").classes(
                                "text-xs font-semibold text-secondary-token select-none"
                            )
                            self.config_a_select = (
                                ui.select(
                                    options=options,
                                    value=self.selected_config_a,
                                    on_change=self._on_config_a_changed,
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )
                            self.badges_a_row = ui.row().classes(
                                "w-full items-center gap-2 flex-wrap"
                            )
                            self.run_a_select = (
                                ui.select(
                                    options=run_opts_a,
                                    value=self.selected_run_a,
                                    label="Run A",
                                    on_change=self._on_run_a_changed,
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )
                            self.run_a_empty_label = ui.label(
                                "No stored runs for Config A"
                            ).classes("text-[11px] text-secondary-token")

                        # Config B column
                        with ui.column().classes("w-full gap-1.5 min-w-0"):
                            ui.label("Config B (Candidate)").classes(
                                "text-xs font-semibold text-secondary-token select-none"
                            )
                            self.config_b_select = (
                                ui.select(
                                    options=options,
                                    value=self.selected_config_b,
                                    on_change=self._on_config_b_changed,
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )
                            self.badges_b_row = ui.row().classes(
                                "w-full items-center gap-2 flex-wrap"
                            )
                            self.run_b_select = (
                                ui.select(
                                    options=run_opts_b,
                                    value=self.selected_run_b,
                                    label="Run B",
                                    on_change=self._on_run_b_changed,
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )
                            self.run_b_empty_label = ui.label(
                                "No stored runs for Config B"
                            ).classes("text-[11px] text-secondary-token")

                # 2. Empty / Error state card
                self.empty_state_card = ui.column().classes(
                    "w-full p-5 items-center gap-1 rounded-md border-token surface-card text-center"
                )
                with self.empty_state_card:
                    ui.icon("compare_arrows").classes(
                        "text-3xl text-secondary-token opacity-60"
                    )
                    self.empty_state_label = ui.label(
                        "Select two saved configurations above to compare their settings and scores."
                    ).classes("text-xs text-secondary-token")
                self.empty_state_card.set_visibility(False)

                # 3. Comparability warning banner (check_comparable)
                self.warning_banner = ui.column().classes(
                    "w-full p-3.5 gap-1.5 diagnostic-box diagnostic-box-warning"
                )
                with self.warning_banner:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.icon("warning_amber", color="warning").classes(
                            "text-base shrink-0"
                        )
                        ui.label("Comparability Warnings").classes(
                            "text-xs font-bold tracking-tight text-amber-600 dark:text-amber-400"
                        )
                    self.warning_list_container = ui.column().classes("w-full gap-1")
                self.warning_banner.set_visibility(False)

                # 4. Side-by-side Metrics Comparison Card
                self.metrics_card = ui.column().classes(
                    "w-full p-4 gap-3 rounded-md border-token surface-card"
                )
                with self.metrics_card:
                    with ui.row().classes(
                        "w-full items-center justify-between gap-2 flex-wrap"
                    ):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label("Metrics Comparison").classes(
                                "text-sm font-bold tracking-tight"
                            )
                            self.incomplete_badges_row = ui.row().classes(
                                "items-center gap-2 flex-wrap"
                            )
                        self.metric_mode_toggle = (
                            ui.toggle(
                                {"exact": "Exact", "inclusive": "Inclusive"},
                                value="exact",
                                on_change=lambda e: self.set_metric_mode(
                                    "inclusive" if e.value == "inclusive" else "exact"
                                ),
                            )
                            .props("dense no-caps size=sm toggle-color=primary")
                            .classes("text-xs font-medium")
                        )

                    self.metrics_grid = ui.grid(columns=2).classes("w-full gap-2.5")
                    self.metrics_unavailable_label = ui.label("").classes(
                        "text-xs text-secondary-token"
                    )
                self.metrics_card.set_visibility(False)

                # 5. Parameter Differences Card
                self.diffs_card = ui.column().classes(
                    "w-full p-4 gap-3 rounded-md border-token surface-card"
                )
                with self.diffs_card:
                    with ui.row().classes(
                        "w-full items-center justify-between gap-2 flex-wrap"
                    ):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label("Parameter Differences").classes(
                                "text-sm font-bold tracking-tight"
                            )
                            self.diff_count_label = ui.label("").classes(
                                "info-tag tag-info text-xs"
                            )
                        self.show_all_switch = (
                            ui.switch(
                                "Show all fields",
                                value=False,
                                on_change=lambda e: self.set_show_all_fields(
                                    bool(e.value)
                                ),
                            )
                            .props("dense color=primary")
                            .classes("text-xs font-medium")
                        )
                    self.diff_table_container = ui.column().classes(
                        "w-full overflow-x-auto"
                    )
                self.diffs_card.set_visibility(False)

        self._sync_run_visibility(run_opts_a, run_opts_b)
        self.compare()

    def _safe_notify(self, message: str, *, type: str = "info") -> None:
        try:
            self._ui.notify(message, type=type, position="top")
        except RuntimeError:
            pass

    def _build_config_options(self) -> dict[str, str]:
        try:
            rows = self._list_configs_fn()
        except Exception:
            rows = []
        options: dict[str, str] = {}
        for row in rows:
            cid = str(row.get("config_id") or "")
            if cid:
                options[cid] = build_config_option_label(row)
        return options

    def _sync_run_visibility(
        self, run_opts_a: dict[str, str], run_opts_b: dict[str, str]
    ) -> None:
        has_a = bool(run_opts_a)
        has_b = bool(run_opts_b)
        self.run_a_select.set_visibility(has_a)
        self.run_a_empty_label.set_visibility(not has_a and bool(self.selected_config_a))
        self.run_b_select.set_visibility(has_b)
        self.run_b_empty_label.set_visibility(not has_b and bool(self.selected_config_b))

    def _reload_run_selector(self, side: Literal["a", "b"], *, keep_current: bool) -> None:
        config_id = self.selected_config_a if side == "a" else self.selected_config_b
        select = self.run_a_select if side == "a" else self.run_b_select
        current_run = self.selected_run_a if side == "a" else self.selected_run_b

        opts, default_run = build_run_options(config_id, db_path=self._db_path)
        chosen = current_run if (keep_current and current_run in opts) else default_run

        if side == "a":
            self.selected_run_a = chosen
        else:
            self.selected_run_b = chosen

        self._suppress_change = True
        try:
            select.options = opts
            select.value = chosen
            select.update()
        finally:
            self._suppress_change = False

    def refresh_config_options(self) -> None:
        """Refresh saved config options and run lists from SQLite."""
        options = self._build_config_options()
        ids = list(options.keys())

        if self.selected_config_a not in options:
            if len(ids) >= 2:
                self.selected_config_a = ids[1]
            elif ids:
                self.selected_config_a = ids[0]
            else:
                self.selected_config_a = None

        if self.selected_config_b not in options:
            if len(ids) >= 2:
                self.selected_config_b = (
                    ids[0] if ids[0] != self.selected_config_a else ids[1]
                )
            else:
                self.selected_config_b = None

        self._suppress_change = True
        try:
            self.config_a_select.options = options
            self.config_a_select.value = self.selected_config_a
            self.config_a_select.update()

            self.config_b_select.options = options
            self.config_b_select.value = self.selected_config_b
            self.config_b_select.update()
        finally:
            self._suppress_change = False

        self._reload_run_selector("a", keep_current=True)
        self._reload_run_selector("b", keep_current=True)
        self._sync_run_visibility(
            dict(self.run_a_select.options or {}),
            dict(self.run_b_select.options or {}),
        )

    def refresh(self) -> CompareStateView | None:
        """Reload configs and runs from SQLite and re-render the comparison."""
        self.refresh_config_options()
        return self.compare()

    def _on_config_a_changed(self, e: Any) -> None:
        if self._suppress_change:
            return
        val = e.value if hasattr(e, "value") else self.config_a_select.value
        self.selected_config_a = str(val) if val else None
        self._reload_run_selector("a", keep_current=False)
        self._sync_run_visibility(
            dict(self.run_a_select.options or {}),
            dict(self.run_b_select.options or {}),
        )
        self.compare()

    def _on_config_b_changed(self, e: Any) -> None:
        if self._suppress_change:
            return
        val = e.value if hasattr(e, "value") else self.config_b_select.value
        self.selected_config_b = str(val) if val else None
        self._reload_run_selector("b", keep_current=False)
        self._sync_run_visibility(
            dict(self.run_a_select.options or {}),
            dict(self.run_b_select.options or {}),
        )
        self.compare()

    def _on_run_a_changed(self, e: Any) -> None:
        if self._suppress_change:
            return
        val = e.value if hasattr(e, "value") else self.run_a_select.value
        self.selected_run_a = str(val) if val else None
        self.compare()

    def _on_run_b_changed(self, e: Any) -> None:
        if self._suppress_change:
            return
        val = e.value if hasattr(e, "value") else self.run_b_select.value
        self.selected_run_b = str(val) if val else None
        self.compare()

    def select_configs(
        self,
        config_id_a: str | None,
        config_id_b: str | None,
        *,
        run_id_a: str | None = None,
        run_id_b: str | None = None,
    ) -> CompareStateView:
        """Programmatically select Config A, Config B, and optional runs."""
        self.refresh_config_options()
        self.selected_config_a = config_id_a
        self.selected_config_b = config_id_b

        self._suppress_change = True
        try:
            self.config_a_select.value = config_id_a
            self.config_a_select.update()
            self.config_b_select.value = config_id_b
            self.config_b_select.update()
        finally:
            self._suppress_change = False

        self._reload_run_selector("a", keep_current=False)
        self._reload_run_selector("b", keep_current=False)

        if run_id_a is not None:
            self.selected_run_a = run_id_a
            self._suppress_change = True
            try:
                self.run_a_select.value = run_id_a
                self.run_a_select.update()
            finally:
                self._suppress_change = False

        if run_id_b is not None:
            self.selected_run_b = run_id_b
            self._suppress_change = True
            try:
                self.run_b_select.value = run_id_b
                self.run_b_select.update()
            finally:
                self._suppress_change = False

        self._sync_run_visibility(
            dict(self.run_a_select.options or {}),
            dict(self.run_b_select.options or {}),
        )
        return self.compare()

    def set_metric_mode(self, mode: Literal["exact", "inclusive"]) -> None:
        """Switch metrics comparison between ``exact`` and ``inclusive``."""
        self.metric_mode = "inclusive" if mode == "inclusive" else "exact"
        self._suppress_change = True
        try:
            self.metric_mode_toggle.value = self.metric_mode
        finally:
            self._suppress_change = False
        if self.current_state is not None and self.current_state.ready:
            self._render_metrics(self.current_state)

    def set_show_all_fields(self, show_all: bool) -> None:
        """Toggle between differing fields only (False) and all fields (True)."""
        self.show_all_fields = bool(show_all)
        self._suppress_change = True
        try:
            self.show_all_switch.value = self.show_all_fields
        finally:
            self._suppress_change = False
        if self.current_state is not None and self.current_state.ready:
            self._render_param_diffs(self.current_state)

    def compare(self) -> CompareStateView:
        """Run comparison for the selected configs/runs and update the UI."""
        state = evaluate_comparison(
            self.selected_config_a,
            self.selected_config_b,
            run_id_a=self.selected_run_a,
            run_id_b=self.selected_run_b,
            db_path=self._db_path,
        )
        self.current_state = state
        self._render_state(state)
        return state

    def _render_side_badges(
        self,
        container: Any,
        cfg: ConfigRecord | None,
        score: Mapping[str, Any] | None,
        run: Mapping[str, Any] | None,
    ) -> None:
        ui = self._ui
        container.clear()
        if cfg is None:
            return
        model_short = cfg.model_id.split("/")[-1]
        task_label = "Fine-Tune" if cfg.task_type == "fine_tune" else "Inference"
        task_cls = (
            "info-tag tag-success" if cfg.task_type == "fine_tune" else "info-tag tag-info"
        )
        with container:
            ui.label(model_short).classes("text-[11px] font-medium text-secondary-token")
            ui.label(task_label).classes(f"{task_cls} text-[11px]")
            if score is not None:
                if not score.get("complete", True):
                    ui.label("Incomplete").classes("info-tag tag-warning text-[11px]")
                else:
                    ui.label("Scored").classes("info-tag tag-success text-[11px]")
            elif run is not None:
                ui.label("Unscored").classes("info-tag tag-neutral text-[11px]")

    def _set_export_enabled(self, enabled: bool) -> None:
        for btn in (self.export_md_button, self.copy_md_button):
            if enabled:
                btn.enable()
            else:
                btn.disable()

    def _render_state(self, state: CompareStateView) -> None:
        ui = self._ui
        report = state.report

        self._render_side_badges(
            self.badges_a_row,
            state.config_a,
            report["score_a"] if report else None,
            report["run_a"] if report else None,
        )
        self._render_side_badges(
            self.badges_b_row,
            state.config_b,
            report["score_b"] if report else None,
            report["run_b"] if report else None,
        )

        if not state.ready or report is None:
            self.empty_state_label.text = (
                state.error_message
                or "Select two saved configurations above to compare their settings and scores."
            )
            self.empty_state_card.set_visibility(True)
            self.warning_banner.set_visibility(False)
            self.metrics_card.set_visibility(False)
            self.diffs_card.set_visibility(False)
            self._set_export_enabled(False)
            return

        self.empty_state_card.set_visibility(False)
        self._set_export_enabled(True)

        # Comparability warnings
        self.warning_list_container.clear()
        if state.warnings:
            with self.warning_list_container:
                for warn in state.warnings:
                    ui.label(warn).classes(
                        "text-xs text-amber-600 dark:text-amber-400 font-medium break-words"
                    )
            self.warning_banner.set_visibility(True)
        else:
            self.warning_banner.set_visibility(False)

        self._render_metrics(state)
        self._render_param_diffs(state)

    def _render_metrics(self, state: CompareStateView) -> None:
        ui = self._ui
        report = state.report
        if report is None:
            self.metrics_card.set_visibility(False)
            return

        self.metrics_card.set_visibility(True)
        self.incomplete_badges_row.clear()
        score_a = report.get("score_a")
        score_b = report.get("score_b")
        with self.incomplete_badges_row:
            if score_a is not None and not score_a.get("complete", True):
                ui.label(
                    f"Incomplete A ({score_a['unfinished']}/{score_a['records']})"
                ).classes("info-tag tag-warning text-[11px]")
            if score_b is not None and not score_b.get("complete", True):
                ui.label(
                    f"Incomplete B ({score_b['unfinished']}/{score_b['records']})"
                ).classes("info-tag tag-warning text-[11px]")

        cards = (
            state.inclusive_cards
            if self.metric_mode == "inclusive"
            else state.exact_cards
        )
        self.metrics_grid.clear()
        if not cards:
            self.metrics_grid.set_visibility(False)
            parts: list[str] = []
            for label, run_key, score_key in (
                ("Config A", "run_a", "score_a"),
                ("Config B", "run_b", "score_b"),
            ):
                run = report.get(run_key)
                score = report.get(score_key)
                if run is None:
                    parts.append(f"{label}: no run yet")
                elif score is None:
                    parts.append(f"{label}: run {run['run_id'][:8]} is not scored yet")
                else:
                    parts.append(f"{label}: run {run['run_id'][:8]} scored")
            self.metrics_unavailable_label.text = (
                "Both Config A and Config B need a scored run to compare metrics ("
                + "; ".join(parts)
                + ")."
            )
            self.metrics_unavailable_label.set_visibility(True)
            return

        self.metrics_unavailable_label.set_visibility(False)
        self.metrics_grid.set_visibility(True)
        tone_class_map = {
            "success": "info-tag tag-success",
            "error": "info-tag tag-error",
            "neutral": "info-tag tag-neutral",
        }
        with self.metrics_grid:
            for card in cards:
                delta_cls = tone_class_map.get(card.delta_tone, "info-tag tag-neutral")
                with ui.column().classes(
                    "p-3 gap-1 rounded-md surface-subtle border-token"
                ):
                    with ui.row().classes(
                        "w-full items-center justify-between gap-2 no-wrap"
                    ):
                        ui.label(card.label).classes(
                            "text-[11px] font-semibold uppercase tracking-wider text-secondary-token"
                        )
                        ui.label(card.delta_text).classes(
                            f"{delta_cls} mono text-xs font-bold"
                        )
                    with ui.row().classes(
                        "w-full items-baseline justify-between gap-2 no-wrap"
                    ):
                        ui.label(f"A: {card.value_a_text}").classes(
                            "mono text-xs text-secondary-token"
                        )
                        ui.label(f"B: {card.value_b_text}").classes(
                            "mono text-sm font-bold"
                        )
                    ui.label(f"Delta (B - A): {card.delta_raw_text}").classes(
                        "mono text-[11px] text-secondary-token"
                    )

    def _render_param_diffs(self, state: CompareStateView) -> None:
        ui = self._ui
        self.diffs_card.set_visibility(True)

        diff_count = len(state.param_rows_diff)
        if diff_count == 0:
            self.diff_count_label.text = "No differences"
            self.diff_count_label.classes(replace="info-tag tag-neutral text-xs")
        else:
            noun = "difference" if diff_count == 1 else "differences"
            self.diff_count_label.text = f"{diff_count} {noun}"
            self.diff_count_label.classes(replace="info-tag tag-info text-xs")

        rows = (
            state.param_rows_all if self.show_all_fields else state.param_rows_diff
        )
        self.diff_table_container.clear()
        with self.diff_table_container:
            if not rows:
                ui.label(
                    "No functional settings differ between Config A and Config B."
                ).classes("text-xs text-secondary-token py-2")
                return

            with ui.column().classes(
                "w-full min-w-[400px] gap-0 rounded-md border-token overflow-hidden"
            ):
                with ui.row().classes(
                    "w-full items-center px-3 py-1.5 surface-subtle divider-b text-[11px] font-semibold text-secondary-token no-wrap"
                ):
                    ui.label("Field Path").classes("w-2/5 min-w-[140px]")
                    ui.label("Config A").classes("w-[30%] min-w-[100px]")
                    ui.label("Config B").classes("w-[30%] min-w-[100px]")

                for row in rows:
                    row_cls = (
                        "w-full items-start px-3 py-2 divider-b phase-row text-xs no-wrap "
                        "bg-amber-500/5 border-l-2 border-amber-500"
                        if row.changed
                        else "w-full items-start px-3 py-2 divider-b phase-row text-xs no-wrap opacity-75"
                    )
                    field_cls = (
                        "w-2/5 min-w-[140px] mono font-semibold break-all"
                        if row.changed
                        else "w-2/5 min-w-[140px] mono text-secondary-token break-all"
                    )
                    val_cls = (
                        "w-[30%] min-w-[100px] mono break-words font-medium"
                        if row.changed
                        else "w-[30%] min-w-[100px] mono text-secondary-token break-words"
                    )
                    with ui.row().classes(row_cls):
                        ui.label(row.field).classes(field_cls)
                        ui.label(row.display_a).classes(val_cls)
                        ui.label(row.display_b).classes(val_cls)

    def get_markdown(self) -> str:
        """Return the rendered Markdown comparison report, or empty string."""
        if self.current_state is None or not self.current_state.ready:
            return ""
        return self.current_state.markdown

    def export_markdown(self) -> bool:
        """Trigger browser download of the Markdown comparison report."""
        md = self.get_markdown()
        if not md or self.current_state is None:
            self._safe_notify("Select two configs to export a comparison.", type="warning")
            return False
        id_a = _id8(self.current_state.config_id_a)
        id_b = _id8(self.current_state.config_id_b)
        filename = f"compare_{id_a}_vs_{id_b}.md"
        self._ui.download(md.encode("utf-8"), filename)
        self._safe_notify(f"Exported {filename}.", type="positive")
        return True

    def copy_markdown(self) -> str:
        """Copy the Markdown comparison report to the clipboard and return it."""
        md = self.get_markdown()
        if not md:
            self._safe_notify("Select two configs to copy a comparison.", type="warning")
            return ""
        ui = self._ui
        if getattr(ui.context.client, "has_socket_connection", False):
            ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(md)})")
        self._safe_notify("Copied Markdown comparison to clipboard.", type="positive")
        return md


def build_compare_panel(
    container: Any,
    *,
    list_configs_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
    db_path: str | Path | None = None,
) -> ComparePanel:
    """Mount the Compare panel inside ``container``."""
    return ComparePanel(
        container=container,
        list_configs_fn=list_configs_fn,
        db_path=db_path,
    )


__all__ = [
    "CompareMetricCardView",
    "CompareParamRow",
    "ComparePanel",
    "CompareStateView",
    "build_compare_panel",
    "build_config_option_label",
    "build_metric_cards",
    "build_param_rows",
    "build_run_options",
    "evaluate_comparison",
    "format_param_value",
]
