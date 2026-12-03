"""Unit and UI tests for Milestone 3.0 Compare panel (Issue #65).

Covers:
1. Subprocess lazy-import check: importing ``app.ui.compare`` does NOT import ``nicegui``.
2. Pure helpers: ``build_param_rows`` (diffs-only vs all fields),
   ``build_metric_cards`` (Exact & Inclusive deltas + polarity coloring),
   ``build_run_options`` (latest scored run default), and ``evaluate_comparison``.
3. NiceGUI ``Client`` mount test for ``build_compare_panel``:
   - Selecting two saved configs shows only differing fields by default.
   - Toggling "Show all fields" displays all settings with changes highlighted.
   - Exact vs. Inclusive toggle updates metric cards and signed deltas ``B - A``.
   - Comparability warning banner and Incomplete badges appear for mismatched/incomplete runs.
   - Run selector supports switching across multiple stored runs.
   - Export Markdown & Copy Markdown produce valid ``render_comparison_markdown`` output.
4. ``app/main.py`` integration: Compare tab mounted on ``side_tabs`` and refreshes
   automatically when navigating to ``"compare"``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.compare import render_comparison_markdown  # noqa: E402
from app.registry import DEEPSEEK_ID, MISTRAL_ID, defaults_for  # noqa: E402
from app.schemas import ConfigRecord  # noqa: E402
from app.scoring import score_verdicts  # noqa: E402
from app.store import insert_config, insert_run, upsert_score  # noqa: E402
from app.ui.compare import (  # noqa: E402
    build_compare_panel,
    build_metric_cards,
    build_param_rows,
    build_run_options,
    evaluate_comparison,
)

LABELS = ["True", "False", "Conflicting"]
MARKER = "### Response: Verdict: "
GOLD = ["True", "False", "Conflicting", "True"]


def _collect_ui_texts(element: object) -> list[str]:
    texts: list[str] = []
    txt = getattr(element, "text", None)
    if isinstance(txt, str) and txt:
        texts.append(txt)
    slot = getattr(element, "default_slot", None)
    for child in slot.children if slot is not None else []:
        texts.extend(_collect_ui_texts(child))
    return texts


def _make_run(tmp_path: Path, name: str, status: str = "success") -> dict:
    log = tmp_path / name
    log.write_bytes(f"log for {name}\n".encode("utf-8"))
    return {
        "source_path": str(log),
        "script": "inferenceMistral.py",
        "model_id": None,
        "family": "inference",
        "status": status,
        "scenario": "inference_success",
        "phases": [],
        "failed_phase": None,
        "output_format": "banner",
        "started_at": None,
        "finished_at": None,
        "duration_seconds": None,
        "progress": {"records_done": 4, "records_expected": 4},
        "errors": [],
        "warnings": [],
        "evidence": [],
        "notes": [],
    }


def _verdict(index: int, kind: str, parsed: str | None) -> dict:
    return {"index": index, "raw": parsed or "", "parsed": parsed, "kind": kind}


def _score_a() -> dict:
    """Exact: 1/1 = 100% acc? Let's make exact != inclusive clearly.

    Record 0: exact True (correct)
    Record 1: exact Conflicting (wrong! gold=False) -> Exact acc = 1/2 = 0.50
    Record 2: recovered Conflicting (correct) -> Inclusive acc = 2/3 = 0.6667
    Record 3: empty None -> empty_rate = 0.25, invalid_rate = 0.25
    """
    return score_verdicts(
        [
            _verdict(0, "exact", "True"),
            _verdict(1, "exact", "Conflicting"),
            _verdict(2, "recovered", "Conflicting"),
            _verdict(3, "empty", None),
        ],
        GOLD,
        marker=MARKER,
        labels=LABELS,
        source="parsed",
    )


def _score_b() -> dict:
    """All 4 exact and correct: acc=1.0, macro_f1=1.0, empty=0.0, invalid=0.0."""
    return score_verdicts(
        [_verdict(i, "exact", label) for i, label in enumerate(GOLD)],
        GOLD,
        marker=MARKER,
        labels=LABELS,
        source="parsed",
    )


def _score_incomplete() -> dict:
    """Only 2 of 4 verdicts present -> complete=False, unfinished=2."""
    return score_verdicts(
        [_verdict(0, "exact", "True"), _verdict(1, "exact", "False")],
        GOLD,
        marker=MARKER,
        labels=LABELS,
        source="parsed",
    )


def test_lazy_nicegui_import() -> None:
    """Importing ``app.ui.compare`` must not import ``nicegui`` at module load time."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                "import app.ui.compare; assert 'nicegui' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_build_param_rows_diffs_only_and_all_fields() -> None:
    """diffs_only returns only changed fields; diffs_only=False marks changed vs unchanged."""
    cfg_a = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b.f.temperature = 0.7
    cfg_b.f.max_new_tokens = 256

    diff_rows = build_param_rows(cfg_a, cfg_b, diffs_only=True)
    assert [row.field for row in diff_rows] == ["f.max_new_tokens", "f.temperature"]
    assert all(row.changed for row in diff_rows)
    assert diff_rows[0].display_b == "256"
    assert diff_rows[1].display_b == "0.7"

    all_rows = build_param_rows(cfg_a, cfg_b, diffs_only=False)
    assert len(all_rows) > len(diff_rows)
    changed_in_all = [row.field for row in all_rows if row.changed]
    assert changed_in_all == ["f.max_new_tokens", "f.temperature"]
    assert any(not row.changed and row.field == "model_id" for row in all_rows)


def test_evaluate_comparison_and_metric_cards(tmp_path: Path) -> None:
    """evaluate_comparison computes diffs, Exact/Inclusive cards, delta tones, and Markdown."""
    db_path = tmp_path / "compare_ui.db"
    cfg_a = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b.f.temperature = 0.7
    cfg_b.f.max_new_tokens = 256
    insert_config(cfg_a, db_path)
    insert_config(cfg_b, db_path)

    run_a_id = insert_run(_make_run(tmp_path, "run_a.log"), cfg_a.config_id, db_path)
    run_b_id = insert_run(_make_run(tmp_path, "run_b.log"), cfg_b.config_id, db_path)
    upsert_score(run_a_id, _score_a(), db_path)
    upsert_score(run_b_id, _score_b(), db_path)

    state = evaluate_comparison(cfg_a.config_id, cfg_b.config_id, db_path=db_path)
    assert state.ready is True
    assert state.report is not None
    assert [row.field for row in state.param_rows_diff] == [
        "f.max_new_tokens",
        "f.temperature",
    ]
    assert state.warnings == []
    assert state.markdown == render_comparison_markdown(state.report)

    # Exact mode: A accuracy = 0.50, B accuracy = 1.00 -> delta +0.50 (+50.00 pp), tone success
    exact_by_key = {c.key: c for c in state.exact_cards}
    assert exact_by_key["accuracy"].delta == pytest.approx(0.5)
    assert exact_by_key["accuracy"].delta_tone == "success"
    assert exact_by_key["accuracy"].value_a_text == "50.00%"
    assert exact_by_key["accuracy"].value_b_text == "100.00%"

    # Lower empty_rate & invalid_rate on B is an improvement -> tone success
    assert exact_by_key["empty_rate"].delta == pytest.approx(-0.25)
    assert exact_by_key["empty_rate"].delta_tone == "success"
    assert exact_by_key["invalid_rate"].delta == pytest.approx(-0.25)
    assert exact_by_key["invalid_rate"].delta_tone == "success"

    # Inclusive mode: A accuracy = 2/3 = 0.6667, B = 1.00 -> delta +0.3333
    inc_by_key = {c.key: c for c in state.inclusive_cards}
    assert inc_by_key["accuracy"].delta == pytest.approx(1.0 - 0.6667, abs=1e-4)
    assert inc_by_key["accuracy"].delta_tone == "success"

    # Reverse polarity check (B worse than A -> tone error)
    rev_cards = {
        c.key: c
        for c in build_metric_cards(
            evaluate_comparison(
                cfg_b.config_id, cfg_a.config_id, db_path=db_path
            ).report,  # type: ignore[arg-type]
            mode="exact",
        )
    }
    assert rev_cards["accuracy"].delta_tone == "error"
    assert rev_cards["empty_rate"].delta_tone == "error"


def test_build_run_options_prefers_latest_scored_run(tmp_path: Path) -> None:
    """When an unscored run is newer than a scored run, default selects the scored run."""
    db_path = tmp_path / "run_opts.db"
    cfg = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    insert_config(cfg, db_path)

    scored_id = insert_run(_make_run(tmp_path, "scored.log"), cfg.config_id, db_path)
    upsert_score(scored_id, _score_a(), db_path)
    unscored_id = insert_run(
        _make_run(tmp_path, "unscored.log"), cfg.config_id, db_path
    )

    options, default_id = build_run_options(cfg.config_id, db_path=db_path)
    assert set(options.keys()) == {scored_id, unscored_id}
    assert default_id == scored_id
    assert "scored" in options[scored_id]
    assert "unscored" in options[unscored_id]


def test_nicegui_compare_panel_mount_and_interactions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ComparePanel renders diffs, toggles Exact/Inclusive & Show all, warns, and exports .md."""
    nicegui = pytest.importorskip("nicegui")
    from nicegui import Client, context, ui
    from nicegui.page import page

    _ = context.slot_stack

    db_path = tmp_path / "compare_panel.db"
    cfg_a = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b.f.temperature = 0.7
    cfg_c = ConfigRecord(**defaults_for(DEEPSEEK_ID, "inference"))
    insert_config(cfg_a, db_path)
    insert_config(cfg_b, db_path)
    insert_config(cfg_c, db_path)

    run_a_complete = insert_run(
        _make_run(tmp_path, "a_complete.log"), cfg_a.config_id, db_path
    )
    upsert_score(run_a_complete, _score_a(), db_path)

    run_a_incomplete = insert_run(
        _make_run(tmp_path, "a_inc.log", status="terminated"),
        cfg_a.config_id,
        db_path,
    )
    upsert_score(run_a_incomplete, _score_incomplete(), db_path)

    run_b = insert_run(_make_run(tmp_path, "b.log"), cfg_b.config_id, db_path)
    upsert_score(run_b, _score_b(), db_path)

    downloaded: list[tuple[bytes, str | None]] = []
    monkeypatch.setattr(
        nicegui.ui,
        "download",
        lambda src, filename=None, media_type="": downloaded.append((src, filename)),
    )

    with Client(page("/test-compare-ui")) as client:
        with client.content:
            container = ui.column()
            panel = build_compare_panel(container, db_path=db_path)

        # Select A (complete scored run) and B (scored run)
        state = panel.select_configs(
            cfg_a.config_id,
            cfg_b.config_id,
            run_id_a=run_a_complete,
            run_id_b=run_b,
        )
        assert state.ready is True
        assert panel.warning_banner.visible is False
        assert panel.metrics_card.visible is True
        assert panel.diffs_card.visible is True
        assert panel.diff_count_label.text == "1 difference"

        diff_texts = _collect_ui_texts(panel.diff_table_container)
        assert "f.temperature" in diff_texts
        assert "model_id" not in diff_texts

        # Toggle Show all fields -> all fields rendered
        panel.set_show_all_fields(True)
        all_texts = _collect_ui_texts(panel.diff_table_container)
        assert "f.temperature" in all_texts
        assert "model_id" in all_texts
        panel.set_show_all_fields(False)

        # Exact mode metrics shown by default
        exact_texts = _collect_ui_texts(panel.metrics_grid)
        assert "A: 50.00%" in exact_texts
        assert "+50.00 pp" in exact_texts

        # Toggle to Inclusive mode -> metrics update
        panel.set_metric_mode("inclusive")
        inc_texts = _collect_ui_texts(panel.metrics_grid)
        assert "A: 66.67%" in inc_texts
        assert "+33.33 pp" in inc_texts

        # Switch Run A to the incomplete run -> comparability warning + incomplete badge
        panel.select_configs(
            cfg_a.config_id,
            cfg_b.config_id,
            run_id_a=run_a_incomplete,
            run_id_b=run_b,
        )
        assert panel.warning_banner.visible is True
        warning_texts = _collect_ui_texts(panel.warning_list_container)
        assert any("did not finish" in t for t in warning_texts)
        incomplete_texts = _collect_ui_texts(panel.incomplete_badges_row)
        assert any("Incomplete A" in t for t in incomplete_texts)

        # Export Markdown + Copy Markdown
        assert panel.export_markdown() is True
        md_bytes, md_name = downloaded[-1]
        assert md_name is not None and md_name.endswith(".md")
        assert md_bytes.decode("utf-8") == panel.get_markdown()
        assert panel.copy_markdown() == panel.get_markdown()

        # Selecting an unscored config C still renders parameter diffs cleanly
        state_unscored = panel.select_configs(cfg_a.config_id, cfg_c.config_id)
        assert state_unscored.ready is True
        assert panel.metrics_grid.visible is False
        assert panel.metrics_unavailable_label.visible is True
        assert panel.diffs_card.visible is True


def test_compare_tab_mounted_and_refreshes_in_main_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #65: Compare tab is mounted in app/main.py and refreshes on tab navigation."""
    pytest.importorskip("nicegui")
    db_path = tmp_path / "main_compare.db"
    monkeypatch.setenv("LLM_CONFIG_DB_PATH", str(db_path))

    from app.main import create_app

    platform = create_app()
    assert platform.compare_panel is not None

    # Save two configs via PlatformUI
    cfg_a = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b = ConfigRecord(**defaults_for(MISTRAL_ID, "inference"))
    cfg_b.f.temperature = 0.5
    insert_config(cfg_a, db_path)
    insert_config(cfg_b, db_path)

    # Insert scored runs directly into SQLite (simulating Run Results save)
    run_a = insert_run(_make_run(tmp_path, "main_a.log"), cfg_a.config_id, db_path)
    run_b = insert_run(_make_run(tmp_path, "main_b.log"), cfg_b.config_id, db_path)
    upsert_score(run_a, _score_a(), db_path)
    upsert_score(run_b, _score_b(), db_path)

    # Navigating to the Compare tab triggers the refresh hook so new configs/runs appear
    platform.side_tabs.value = "compare"
    assert cfg_a.config_id in platform.compare_panel.config_a_select.options
    assert cfg_b.config_id in platform.compare_panel.config_b_select.options
    assert platform.compare_panel.current_state is not None
    assert platform.compare_panel.current_state.ready is True
    assert platform.compare_panel.current_state.exact_cards != []
