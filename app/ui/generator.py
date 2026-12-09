"""Milestone 2.5 Script Export UI panel (Issue #60).

Provides pure frozen verification/generation snapshot helpers and the lazy
NiceGUI :class:`GeneratorPanel` mounted as the **Script Export** tab in
``app/main.py``.

NiceGUI is imported lazily inside :class:`GeneratorPanel` so this module can be
imported and unit-tested without starting or loading NiceGUI.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.codegen import (
    ConfigValidationError,
    GenerationResult,
    generate_bundle,
    package_bundle_zip,
)
from app.codegen.slurm_gen import build_slurm_filename
from app.schemas import ConfigRecord, ValidationIssue
from app.store import (
    find_by_hash,
    get_config,
    get_parent_config_id,
    insert_artifact,
    list_artifacts,
    list_configs,
)

ACTIVE_FORM_SOURCE = "__active__"


@dataclass(frozen=True)
class VerificationBadgeView:
    """Presentation model for one verification pill badge."""

    key: str
    label: str
    passed: bool
    tone: str  # "success" | "error"
    detail: str | None = None


@dataclass(frozen=True)
class GeneratorStateView:
    """Pure presentation snapshot for a single script-generation attempt."""

    blocked: bool
    result: GenerationResult | None = None
    badges: list[VerificationBadgeView] = field(default_factory=list)
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_label: str = ""
    config_id: str | None = None
    error_message: str | None = None


def build_verification_badges(
    result: GenerationResult,
) -> list[VerificationBadgeView]:
    """Build the four verification badges from a :class:`GenerationResult`."""
    syntax_ok = bool(result.get("syntax_ok"))
    syntax_error = result.get("syntax_error")
    syntax_badge = VerificationBadgeView(
        key="syntax",
        label="Syntax OK" if syntax_ok else "Syntax Error",
        passed=syntax_ok,
        tone="success" if syntax_ok else "error",
        detail=None if syntax_ok else str(syntax_error or "Syntax check failed."),
    )

    parity_diffs = list(result.get("parity_diffs") or [])
    parity_ok = bool(result.get("parity_ok")) and len(parity_diffs) == 0
    diff_count = len(parity_diffs)
    diff_noun = "diff" if diff_count == 1 else "diffs"
    parity_detail = (
        None
        if parity_ok
        else "; ".join(
            f"{d.get('field', '?')}: {d.get('reason', 'mismatch')}"
            for d in parity_diffs
        )
    )
    parity_badge = VerificationBadgeView(
        key="parity",
        label=(
            "Parameter Parity (0 diffs)"
            if parity_ok
            else f"Parameter Parity ({diff_count} {diff_noun})"
        ),
        passed=parity_ok,
        tone="success" if parity_ok else "error",
        detail=parity_detail,
    )

    pitfall_issues = list(result.get("pitfall_issues") or [])
    pitfalls_ok = len(pitfall_issues) == 0
    pitfall_count = len(pitfall_issues)
    pitfall_noun = "issue" if pitfall_count == 1 else "issues"
    pitfall_badge = VerificationBadgeView(
        key="pitfalls",
        label=(
            "6/6 Pitfalls Fixed"
            if pitfalls_ok
            else f"Pitfalls ({pitfall_count} {pitfall_noun})"
        ),
        passed=pitfalls_ok,
        tone="success" if pitfalls_ok else "error",
        detail=None if pitfalls_ok else "; ".join(str(item) for item in pitfall_issues),
    )

    marker_issues = list(result.get("marker_issues") or [])
    markers_ok = len(marker_issues) == 0
    marker_count = len(marker_issues)
    marker_noun = "marker issue" if marker_count == 1 else "marker issues"
    marker_badge = VerificationBadgeView(
        key="markers",
        label=(
            "Parser-Compatible"
            if markers_ok
            else f"Parser-Compatible ({marker_count} {marker_noun})"
        ),
        passed=markers_ok,
        tone="success" if markers_ok else "error",
        detail=None if markers_ok else "; ".join(str(item) for item in marker_issues),
    )

    return [syntax_badge, parity_badge, pitfall_badge, marker_badge]


def evaluate_generation(
    cfg: ConfigRecord,
    *,
    include_slurm: bool = True,
    parent_cfg: ConfigRecord | None = None,
    source_label: str = "",
) -> GeneratorStateView:
    """Run ``generate_bundle(cfg)`` and return an immutable :class:`GeneratorStateView`.

    Pre-flight :class:`ConfigValidationError` issues are captured into ``errors``
    with ``blocked=True`` so the UI can display an explicit error banner.
    Non-blocking warnings are preserved in ``warnings``.
    """
    try:
        result = generate_bundle(
            cfg, include_slurm=include_slurm, parent_cfg=parent_cfg
        )
    except ConfigValidationError as exc:
        return GeneratorStateView(
            blocked=True,
            result=None,
            badges=[],
            errors=list(exc.issues),
            warnings=[],
            source_label=source_label,
            config_id=cfg.config_id,
            error_message=str(exc),
        )

    return GeneratorStateView(
        blocked=False,
        result=result,
        badges=build_verification_badges(result),
        errors=[],
        warnings=[str(w) for w in (result.get("warnings") or [])],
        source_label=source_label,
        config_id=result.get("config_id"),
        error_message=None,
    )


class GeneratorPanel:
    """NiceGUI Script Export tab controller: pre-flight gate, badges, code preview, and export."""

    def __init__(
        self,
        container: Any,
        *,
        active_config_fn: Callable[[], ConfigRecord] | None = None,
        parent_config_fn: Callable[[], ConfigRecord | None] | None = None,
        list_configs_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
        get_config_fn: Callable[[str], ConfigRecord | None] | None = None,
        get_parent_config_id_fn: Callable[[str], str | None] | None = None,
        insert_artifact_fn: Callable[[dict[str, Any]], str] | None = None,
        list_artifacts_fn: Callable[[str], list[dict[str, Any]]] | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        from nicegui import ui

        self._ui = ui
        self.container = container
        self._db_path = db_path
        self._active_config_fn = active_config_fn
        self._parent_config_fn = parent_config_fn

        if list_configs_fn is not None:
            self._list_configs_fn = list_configs_fn
        else:
            self._list_configs_fn = lambda: list_configs(db_path)

        if get_config_fn is not None:
            self._get_config_fn = get_config_fn
        else:
            self._get_config_fn = lambda cid: get_config(cid, db_path)

        if get_parent_config_id_fn is not None:
            self._get_parent_config_id_fn = get_parent_config_id_fn
        else:
            self._get_parent_config_id_fn = lambda cid: get_parent_config_id(cid, db_path)

        if insert_artifact_fn is not None:
            self._insert_artifact_fn = insert_artifact_fn
        else:
            self._insert_artifact_fn = lambda res: insert_artifact(res, db_path)

        if list_artifacts_fn is not None:
            self._list_artifacts_fn = list_artifacts_fn
        else:
            self._list_artifacts_fn = lambda cid: list_artifacts(cid, db_path)

        self.selected_source: str = (
            ACTIVE_FORM_SOURCE if self._active_config_fn is not None else ""
        )
        self._suppress_source_change: bool = False
        self.current_state: GeneratorStateView | None = None
        self.badge_widgets: list[Any] = []

        options = self._build_source_options()
        if not self.selected_source and options:
            self.selected_source = next(iter(options.keys()))

        with self.container:
            with ui.column().classes("w-full gap-3"):
                # 1. Config Source Selector & Action Toolbar
                with ui.column().classes(
                    "w-full p-4 gap-3 rounded-md border-token surface-card"
                ):
                    with ui.row().classes(
                        "w-full items-center justify-between gap-2 flex-wrap"
                    ):
                        ui.label("Script Export").classes(
                            "text-base font-bold tracking-tight"
                        )
                        self.filename_label = ui.label("").classes(
                            "mono text-xs font-medium text-secondary-token"
                        )

                    with ui.row().classes("w-full items-end gap-2 flex-wrap"):
                        with ui.column().classes("flex-grow min-w-[200px] gap-1"):
                            ui.label("Configuration Source").classes(
                                "text-xs font-medium text-secondary-token select-none"
                            )
                            self.source_select = (
                                ui.select(
                                    options=options,
                                    value=self.selected_source or None,
                                    on_change=self._on_source_changed,
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )

                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            self.generate_button = (
                                ui.button(
                                    "Generate",
                                    icon="play_arrow",
                                    on_click=self.generate,
                                )
                                .props("unelevated dense no-caps size=sm color=primary")
                                .classes("px-3 text-xs font-medium")
                            )
                            self.copy_button = (
                                ui.button(
                                    "Copy",
                                    icon="content_copy",
                                    on_click=self.copy_active_code,
                                )
                                .props("outlined dense no-caps size=sm color=primary")
                                .classes("px-2.5 text-xs font-medium")
                            )
                            self.download_button = (
                                ui.button(
                                    "Download .py",
                                    icon="download",
                                    on_click=self.download_script,
                                )
                                .props("outlined dense no-caps size=sm color=primary")
                                .classes("px-2.5 text-xs font-medium")
                            )
                            self.download_zip_button = (
                                ui.button(
                                    "Download Bundle (.zip)",
                                    icon="archive",
                                    on_click=self.download_bundle_zip,
                                )
                                .props("outlined dense no-caps size=sm color=primary")
                                .classes("px-2.5 text-xs font-medium")
                            )
                            self.save_artifact_button = (
                                ui.button(
                                    "Save Artifact",
                                    icon="bookmark_add",
                                    on_click=self.save_artifact,
                                )
                                .props("outlined dense no-caps size=sm color=primary")
                                .classes("px-2.5 text-xs font-medium")
                            )

                # 2. Pre-Flight Status Banners (errors block generation; warnings do not)
                self.error_banner = ui.column().classes(
                    "w-full p-3.5 gap-1.5 diagnostic-box diagnostic-box-error"
                )
                with self.error_banner:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.icon("error_outline", color="negative").classes(
                            "text-base shrink-0"
                        )
                        ui.label("Generation Blocked — Pre-Flight Validation Failed").classes(
                            "text-xs font-bold tracking-tight text-red-600 dark:text-red-400"
                        )
                    self.error_list_container = ui.column().classes("w-full gap-1")
                self.error_banner.set_visibility(False)

                self.warning_banner = ui.column().classes(
                    "w-full p-3.5 gap-1.5 diagnostic-box diagnostic-box-warning"
                )
                with self.warning_banner:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.icon("warning_amber", color="warning").classes(
                            "text-base shrink-0"
                        )
                        ui.label("Pre-Flight Warnings").classes(
                            "text-xs font-bold tracking-tight text-amber-600 dark:text-amber-400"
                        )
                    self.warning_list_container = ui.column().classes("w-full gap-1")
                self.warning_banner.set_visibility(False)

                # 3. Verification Badges & Code Viewer Card
                self.result_section = ui.column().classes("w-full gap-3")
                with self.result_section:
                    # 3a. Verification Badge Strip
                    with ui.column().classes(
                        "w-full p-3.5 gap-2 rounded-md border-token surface-card"
                    ):
                        with ui.row().classes(
                            "w-full items-center justify-between gap-2 flex-wrap"
                        ):
                            ui.label("Verification Checks").classes(
                                "text-xs font-semibold uppercase tracking-wider text-secondary-token"
                            )
                            self.sha_label = ui.label("").classes(
                                "mono text-[11px] text-secondary-token"
                            )
                        self.badges_container = ui.row().classes(
                            "w-full items-center gap-2 flex-wrap"
                        )
                        self.badge_details_container = ui.column().classes(
                            "w-full gap-1"
                        )
                        self.badge_details_container.set_visibility(False)
                        with ui.row().classes(
                            "w-full items-center justify-between gap-2 pt-2 divider-t flex-wrap"
                        ):
                            self.artifact_badge_label = ui.label(
                                "No saved artifacts yet"
                            ).classes("info-tag tag-neutral text-xs")
                            self.artifact_status_label = ui.label("").classes(
                                "mono text-[11px] text-secondary-token"
                            )
                        self.artifact_history_container = ui.column().classes(
                            "w-full gap-1"
                        )
                        self.artifact_history_container.set_visibility(False)

                    # 3b. Code Viewer Tabs
                    with ui.column().classes(
                        "w-full gap-0 rounded-md border-token overflow-hidden surface-card"
                    ):
                        with (
                            ui.tabs(value="script")
                            .props(
                                "dense no-caps align=left active-color=primary indicator-color=primary"
                            )
                            .classes(
                                "w-full px-2 pt-1 surface-subtle border-b border-token"
                            ) as self.code_tabs
                        ):
                            ui.tab(
                                "script", label="Python Script (.py)", icon="code"
                            ).classes("text-xs font-medium")
                            ui.tab(
                                "requirements",
                                label="requirements.txt",
                                icon="list_alt",
                            ).classes("text-xs font-medium")
                            ui.tab(
                                "config", label="config.json", icon="data_object"
                            ).classes("text-xs font-medium")
                            ui.tab(
                                "slurm",
                                label="SLURM Launcher (.sh)",
                                icon="terminal",
                            ).classes("text-xs font-medium")

                        with (
                            ui.tab_panels(self.code_tabs, value="script")
                            .props("animated")
                            .classes("w-full bg-transparent")
                        ):
                            with ui.tab_panel("script").classes("p-3"):
                                self.script_code_view = ui.code(
                                    "", language="python"
                                ).classes(
                                    "w-full text-xs rounded-md border-token max-h-[520px] overflow-y-auto overflow-x-auto"
                                )
                            with ui.tab_panel("requirements").classes("p-3"):
                                self.requirements_code_view = ui.code(
                                    "", language="plaintext"
                                ).classes(
                                    "w-full text-xs rounded-md border-token max-h-[520px] overflow-y-auto overflow-x-auto"
                                )
                            with ui.tab_panel("config").classes("p-3"):
                                self.config_json_view = ui.code(
                                    "", language="json"
                                ).classes(
                                    "json-viewer w-full text-xs rounded-md border-token max-h-[520px] overflow-y-auto overflow-x-auto"
                                )
                            with ui.tab_panel("slurm").classes("p-3 gap-2"):
                                self.slurm_filename_label = ui.label("").classes(
                                    "mono text-[11px] text-secondary-token"
                                )
                                self.slurm_code_view = ui.code(
                                    "", language="bash"
                                ).classes(
                                    "w-full text-xs rounded-md border-token max-h-[520px] overflow-y-auto overflow-x-auto"
                                )

                self.result_section.set_visibility(False)

        if self.selected_source:
            self.generate()
        else:
            self._set_action_buttons_enabled(False)

    @property
    def current_result(self) -> GenerationResult | None:
        """Return the latest :class:`GenerationResult`, or ``None`` if blocked."""
        return self.current_state.result if self.current_state is not None else None

    def _safe_notify(self, message: str, *, type: str = "info") -> None:
        try:
            self._ui.notify(message, type=type, position="top")
        except RuntimeError:
            pass

    def _build_source_options(self) -> dict[str, str]:
        options: dict[str, str] = {}
        if self._active_config_fn is not None:
            options[ACTIVE_FORM_SOURCE] = "Active Form"
        try:
            rows = self._list_configs_fn()
        except Exception:
            rows = []
        for row in rows:
            cid = str(row.get("config_id") or "")
            if not cid:
                continue
            model_short = str(row.get("model_id") or "").split("/")[-1]
            task = str(row.get("task_type") or "")
            name = str(row.get("name") or "").strip()
            prefix = f"{name} · {cid[:8]}" if name else cid[:8]
            options[cid] = f"{prefix} · {model_short} ({task})"
        return options

    def refresh_config_options(self) -> None:
        """Refresh the config source selector options from SQLite."""
        options = self._build_source_options()
        self.source_select.options = options
        if self.selected_source not in options:
            if ACTIVE_FORM_SOURCE in options:
                self.selected_source = ACTIVE_FORM_SOURCE
            elif options:
                self.selected_source = next(iter(options.keys()))
            else:
                self.selected_source = ""
            self._suppress_source_change = True
            try:
                self.source_select.value = self.selected_source or None
            finally:
                self._suppress_source_change = False
        self.source_select.update()

    def _on_source_changed(self, e: Any) -> None:
        if self._suppress_source_change:
            return
        val = e.value if hasattr(e, "value") else self.source_select.value
        self.selected_source = str(val or "")
        self.generate()

    def select_source(self, source_id: str) -> GeneratorStateView:
        """Select a config source (``ACTIVE_FORM_SOURCE`` or saved ``config_id``) and generate."""
        self.selected_source = source_id
        self._suppress_source_change = True
        try:
            self.source_select.value = source_id or None
        finally:
            self._suppress_source_change = False
        return self.generate()

    def _set_action_buttons_enabled(self, enabled: bool) -> None:
        for btn in (
            self.copy_button,
            self.download_button,
            self.download_zip_button,
            self.save_artifact_button,
        ):
            if enabled:
                btn.enable()
            else:
                btn.disable()

    def _resolve_selected_config(self) -> tuple[ConfigRecord, str]:
        if self.selected_source == ACTIVE_FORM_SOURCE:
            if self._active_config_fn is None:
                raise ValueError("Active form config provider is not configured.")
            return self._active_config_fn(), "Active Form"

        if not self.selected_source:
            raise ValueError("No configuration source selected.")

        cfg = self._get_config_fn(self.selected_source)
        if cfg is None:
            raise ValueError(
                f"Saved configuration '{self.selected_source}' was not found."
            )
        return cfg, f"Saved Config ({self.selected_source[:8]})"

    def _resolve_parent_config(self, cfg: ConfigRecord) -> ConfigRecord | None:
        if cfg.task_type != "inference":
            return None
        if self.selected_source == ACTIVE_FORM_SOURCE:
            return self._parent_config_fn() if self._parent_config_fn is not None else None
        parent_id = self._get_parent_config_id_fn(cfg.config_id)
        if not parent_id:
            return None
        return self._get_config_fn(parent_id)

    def generate(self) -> GeneratorStateView:
        """Evaluate the selected config and update banners, badges, and code viewers."""
        try:
            cfg, source_label = self._resolve_selected_config()
            parent_cfg = self._resolve_parent_config(cfg)
            state = evaluate_generation(
                cfg, parent_cfg=parent_cfg, source_label=source_label
            )
        except Exception as exc:
            state = GeneratorStateView(
                blocked=True,
                result=None,
                badges=[],
                errors=[{"field": "config", "level": "error", "msg": str(exc)}],
                warnings=[],
                source_label=self.selected_source or "",
                config_id=None,
                error_message=str(exc),
            )

        self.current_state = state
        self._render_state(state)
        return state

    def _render_state(self, state: GeneratorStateView) -> None:
        ui = self._ui

        # 1. Error Banner
        self.error_list_container.clear()
        if state.errors:
            with self.error_list_container:
                for issue in state.errors:
                    field_name = issue.get("field", "config")
                    msg = issue.get("msg", "Invalid configuration.")
                    ui.label(f"{field_name}: {msg}").classes(
                        "text-xs text-red-600 dark:text-red-400 font-mono break-words"
                    )
            self.error_banner.set_visibility(True)
        else:
            self.error_banner.set_visibility(False)

        # 2. Warning Banner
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

        # 3. Result Section (Badges + Code Tabs)
        self.badges_container.clear()
        self.badge_details_container.clear()
        self.badge_widgets = []

        if state.blocked or state.result is None:
            self.filename_label.text = "Generation blocked"
            self.sha_label.text = ""
            self.script_code_view.content = ""
            self.requirements_code_view.content = ""
            self.config_json_view.content = ""
            self.slurm_filename_label.text = ""
            self.slurm_code_view.content = ""
            self.artifact_badge_label.text = "No saved artifacts"
            self.artifact_badge_label.classes(replace="info-tag tag-neutral text-xs")
            self.artifact_status_label.text = ""
            self.artifact_history_container.clear()
            self.artifact_history_container.set_visibility(False)
            self.result_section.set_visibility(False)
            self._set_action_buttons_enabled(False)
            return

        result = state.result
        self.filename_label.text = result["script_filename"]
        self.sha_label.text = f"sha256:{result['script_sha256'][:12]}"

        failed_details: list[str] = []
        with self.badges_container:
            for badge in state.badges:
                dot_cls = (
                    "status-dot dot-success"
                    if badge.passed
                    else "status-dot dot-error"
                )
                tag_cls = (
                    "info-tag tag-success" if badge.passed else "info-tag tag-error"
                )
                with ui.row().classes(
                    "items-center gap-1.5 px-2.5 py-1 rounded-full surface-subtle border-token no-wrap"
                ) as pill:
                    ui.element("span").classes(dot_cls)
                    lbl = ui.label(badge.label).classes(tag_cls)
                    if badge.detail:
                        pill.tooltip(badge.detail)
                        failed_details.append(f"{badge.label}: {badge.detail}")
                    self.badge_widgets.append(lbl)

        if failed_details:
            with self.badge_details_container:
                for detail in failed_details:
                    ui.label(detail).classes(
                        "text-xs text-red-600 dark:text-red-400 font-mono break-words"
                    )
            self.badge_details_container.set_visibility(True)
        else:
            self.badge_details_container.set_visibility(False)

        self.script_code_view.content = result["script_code"]
        self.requirements_code_view.content = result["requirements_txt"]
        self.config_json_view.content = result["config_json"]
        self.slurm_filename_label.text = build_slurm_filename(
            result["task_type"], result["config_id"]
        )
        self.slurm_code_view.content = result.get("slurm_script") or ""
        self._refresh_artifact_history(result["config_id"])
        self.result_section.set_visibility(True)
        self._set_action_buttons_enabled(True)

    def _refresh_artifact_history(self, config_id: str | None) -> None:
        """Render the saved-artifact badge and history rows for ``config_id``."""
        ui = self._ui
        self.artifact_history_container.clear()
        if not config_id:
            self.artifact_badge_label.text = "No saved artifacts yet"
            self.artifact_badge_label.classes(replace="info-tag tag-neutral text-xs")
            self.artifact_status_label.text = ""
            self.artifact_history_container.set_visibility(False)
            return
        try:
            artifacts = self._list_artifacts_fn(config_id)
        except Exception:
            artifacts = []

        if not artifacts:
            self.artifact_badge_label.text = "Not saved to artifacts yet"
            self.artifact_badge_label.classes(replace="info-tag tag-neutral text-xs")
            self.artifact_status_label.text = ""
            self.artifact_history_container.set_visibility(False)
            return

        count = len(artifacts)
        noun = "artifact" if count == 1 else "artifacts"
        latest = artifacts[0]
        self.artifact_badge_label.text = f"Saved ({count} {noun})"
        self.artifact_badge_label.classes(replace="info-tag tag-success text-xs")
        self.artifact_status_label.text = (
            f"latest:{latest['artifact_id'][:8]} · "
            f"sha:{latest['script_sha256'][:10]}"
        )
        with self.artifact_history_container:
            for item in artifacts[:5]:
                ts = str(item.get("created_at") or "")[:16].replace("T", " ")
                with ui.row().classes(
                    "w-full items-center justify-between gap-2 px-2.5 py-1 rounded surface-subtle border-token text-[11px] no-wrap"
                ):
                    ui.label(str(item.get("script_filename") or "")).classes(
                        "mono font-medium truncate"
                    )
                    ui.label(
                        f"{str(item.get('artifact_id') or '')[:8]} · {ts}"
                    ).classes("mono text-secondary-token shrink-0")
        self.artifact_history_container.set_visibility(True)

    def get_active_tab_text(self) -> str:
        """Return the text displayed in the currently active code viewer tab."""
        result = self.current_result
        if result is None:
            return ""
        active = str(getattr(self.code_tabs, "value", "script") or "script")
        if active == "requirements":
            return result["requirements_txt"]
        if active == "config":
            return result["config_json"]
        if active == "slurm":
            return result.get("slurm_script") or ""
        return result["script_code"]

    def copy_active_code(self) -> str:
        """Copy the active code tab's text to the browser clipboard and return it."""
        text = self.get_active_tab_text()
        if not text:
            self._safe_notify("Nothing to copy.", type="warning")
            return ""
        ui = self._ui
        if getattr(ui.context.client, "has_socket_connection", False):
            ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(text)})")
        active = str(getattr(self.code_tabs, "value", "script") or "script")
        self._safe_notify(f"Copied {active} content to clipboard.", type="positive")
        return text

    def download_script(self) -> bool:
        """Trigger browser download of the generated Python script."""
        result = self.current_result
        if result is None:
            self._safe_notify("Generate a valid script first.", type="warning")
            return False
        self._ui.download(
            result["script_code"].encode("utf-8"),
            result["script_filename"],
        )
        self.save_downloaded_artifact(result)
        return True

    def download_bundle_zip(self) -> bool:
        """Trigger browser download of a ZIP archive containing script, deps, config, and SLURM launcher."""
        result = self.current_result
        if result is None:
            self._safe_notify("Generate a valid script first.", type="warning")
            return False
        zip_bytes = package_bundle_zip(result)
        zip_filename = f"{Path(result['script_filename']).stem}_bundle.zip"
        self._ui.download(zip_bytes, zip_filename)
        self.save_downloaded_artifact(result)
        return True

    def save_artifact(self) -> str | None:
        """Explicitly persist the current generated bundle into SQLite ``artifacts``."""
        result = self.current_result
        if result is None:
            self._safe_notify("Generate a valid script first.", type="warning")
            return None
        payload = dict(result)
        try:
            artifact_id = self._insert_artifact_fn(payload)
        except ValueError:
            saved_id = None
            cfg_hash = payload.get("config_hash")
            if isinstance(cfg_hash, str) and cfg_hash:
                try:
                    saved_id = find_by_hash(cfg_hash, self._db_path)
                except Exception:
                    saved_id = None
            if saved_id is not None:
                payload["config_id"] = saved_id
                result["config_id"] = saved_id
                try:
                    artifact_id = self._insert_artifact_fn(payload)
                except Exception as exc:
                    self._safe_notify(f"Could not save artifact: {exc}", type="warning")
                    return None
            else:
                self.artifact_badge_label.text = "Config not saved yet"
                self.artifact_badge_label.classes(replace="info-tag tag-warning text-xs")
                self.artifact_status_label.text = (
                    "Save configuration first to store artifacts."
                )
                self._safe_notify(
                    "Save the configuration first before saving its script artifact.",
                    type="warning",
                )
                return None
        except Exception as exc:
            self._safe_notify(f"Could not save artifact: {exc}", type="warning")
            return None

        self._refresh_artifact_history(result["config_id"])
        self._safe_notify(
            f"Artifact saved ({artifact_id[:8]}).",
            type="positive",
        )
        return artifact_id

    def save_downloaded_artifact(self, result: GenerationResult) -> str | None:
        """Record a downloaded bundle in SQLite; never blocks the download itself.

        Only downloads are stored (not every Generate click), so the artifacts
        table holds just the scripts that were actually taken to run.
        """
        try:
            artifact_id = self._insert_artifact_fn(dict(result))
        except ValueError:
            self._safe_notify(
                "Script downloaded. Save this config to keep a record of the script.",
                type="info",
            )
            return None
        except Exception as exc:  # storage must not break the download
            self._safe_notify(
                f"Script downloaded, but not recorded: {exc}", type="warning"
            )
            return None
        self._refresh_artifact_history(result["config_id"])
        self._safe_notify(
            f"Bundle downloaded and recorded (artifact {artifact_id[:8]}).",
            type="positive",
        )
        return artifact_id


def build_generator_panel(
    container: Any,
    *,
    active_config_fn: Callable[[], ConfigRecord] | None = None,
    parent_config_fn: Callable[[], ConfigRecord | None] | None = None,
    list_configs_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
    get_config_fn: Callable[[str], ConfigRecord | None] | None = None,
    get_parent_config_id_fn: Callable[[str], str | None] | None = None,
    insert_artifact_fn: Callable[[dict[str, Any]], str] | None = None,
    list_artifacts_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    db_path: str | Path | None = None,
) -> GeneratorPanel:
    """Mount the Script Export panel inside ``container``."""
    return GeneratorPanel(
        container=container,
        active_config_fn=active_config_fn,
        parent_config_fn=parent_config_fn,
        list_configs_fn=list_configs_fn,
        get_config_fn=get_config_fn,
        get_parent_config_id_fn=get_parent_config_id_fn,
        insert_artifact_fn=insert_artifact_fn,
        list_artifacts_fn=list_artifacts_fn,
        db_path=db_path,
    )


__all__ = [
    "ACTIVE_FORM_SOURCE",
    "GeneratorPanel",
    "GeneratorStateView",
    "VerificationBadgeView",
    "build_generator_panel",
    "build_verification_badges",
    "evaluate_generation",
]