"""Gap tests for app/parsing: detector edge cases, progress collectors, errors table.

Complements tests/test_detect.py, test_training_log.py, test_inference_log.py
and test_fixtures.py. Every log here is either a shipped fixture or a tiny
synthetic file written under tmp_path.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.parsing import parse_log_file
from app.parsing.detect import detect
from app.parsing.errors import (
    PATTERNS,
    PHASE_ORDER,
    SCRIPT_FAMILY_PATTERNS,
    family_for_script,
)
from app.parsing.inference_log import InferenceProgress
from app.parsing.training_log import TrainingProgress

FIXTURES = Path(__file__).parent / "fixtures" / "logs"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
NAMES = sorted(EXPECTED)

CONTRACT_KEYS = {
    "source_path", "script", "model_id", "family", "status", "scenario",
    "phases", "failed_phase", "output_format", "started_at", "finished_at",
    "duration_seconds", "progress", "errors", "warnings", "evidence", "notes",
}
PROGRESS_KEYS = {
    "fine_tune": {"step", "total_steps", "epoch", "last_loss", "eval_losses"},
    "inference": {"records_done", "records_expected"},
    "checkpoint_export": set(),
    "unknown": set(),
}


def write_log(tmp_path: Path, text: str, name: str = "run.log") -> Path:
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


# --------------------------------------------------------------- fixtures


@pytest.mark.parametrize("name", NAMES)
def test_fixture_contract_invariants(name):
    result = parse_log_file(FIXTURES / name)
    family = result["family"]
    assert set(result) == CONTRACT_KEYS
    assert result["scenario"] == f"{family}_{result['status']}"
    assert [p["name"] for p in result["phases"]] == list(PHASE_ORDER[family])
    assert set(result["progress"]) == PROGRESS_KEYS[family]
    total = line_count(FIXTURES / name)
    for phase in result["phases"]:
        assert phase["outcome"] in {"succeeded", "failed", "terminated", "not_reached"}
        if phase["outcome"] == "not_reached":
            assert phase["evidence_line"] is None
        elif phase["evidence_line"] is not None:
            assert 1 <= phase["evidence_line"] <= total
    for item in result["errors"] + result["warnings"]:
        assert set(item) == {"kind", "message", "line", "rank"}
        assert item["kind"] == item["kind"].lower()
        assert item["line"] is None or 1 <= item["line"] <= total
    for ev in result["evidence"]:
        assert set(ev) == {"rule", "line", "text"}
        assert not re.match(r"^\[rank\d+\]", ev["text"])
    # failed_phase is the first failed/terminated phase, or None.
    bad = [p["name"] for p in result["phases"] if p["outcome"] in ("failed", "terminated")]
    assert result["failed_phase"] == (bad[0] if bad else None)


@pytest.mark.parametrize("name", NAMES)
def test_fixture_matches_oracle_status_and_phases(name):
    exp = EXPECTED[name]
    result = parse_log_file(FIXTURES / name)
    assert result["family"] == exp["family"]
    assert result["status"] == exp["status"]
    assert result["failed_phase"] == exp["failed_phase"]
    assert result["output_format"] == exp["output_format"]
    assert len(result["warnings"]) == exp["warnings"]
    assert [(p["name"], p["outcome"]) for p in result["phases"]] == [
        (p["name"], p["outcome"]) for p in exp["phases"]
    ]


@pytest.mark.parametrize("name", NAMES)
def test_fixture_parse_is_idempotent_and_json_serialisable(name):
    first = parse_log_file(FIXTURES / name)
    second = parse_log_file(str(FIXTURES / name))
    assert first == second
    json.dumps(first)


@pytest.mark.parametrize("name", NAMES)
def test_fixture_with_lf_line_endings_gives_same_classification(tmp_path, name):
    raw = (FIXTURES / name).read_bytes().replace(b"\r\n", b"\n")
    lf_copy = tmp_path / name
    lf_copy.write_bytes(raw)
    a = parse_log_file(FIXTURES / name)
    b = parse_log_file(lf_copy)
    for key in ("family", "status", "failed_phase", "output_format", "phases", "progress"):
        assert a[key] == b[key]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
def test_truncated_fixture_never_raises_and_stays_valid(tmp_path, name, fraction):
    lines = (FIXTURES / name).read_bytes().split(b"\r\n")
    cut = tmp_path / "cut.log"
    cut.write_bytes(b"\r\n".join(lines[: max(1, int(len(lines) * fraction))]))
    result = parse_log_file(cut)
    assert set(result) == CONTRACT_KEYS
    assert result["status"] in {"success", "error", "terminated", "unknown"}
    assert result["scenario"] == f"{result['family']}_{result['status']}"
    assert [p["name"] for p in result["phases"]] == list(PHASE_ORDER.get(result["family"], ()))


def test_fixture_with_invalid_utf8_bytes_is_tolerated(tmp_path):
    raw = (FIXTURES / "s12_fine_tune_success_warning.log").read_bytes()
    broken = tmp_path / "broken.log"
    broken.write_bytes(raw[:2000] + b"\xff\xfe\xc3\x28 garbage\r\n" + raw[2000:])
    result = parse_log_file(broken)
    assert result["family"] == "fine_tune"
    assert result["status"] == "success"
    assert result["failed_phase"] == "model_saving"


def test_s12_progress_values_match_the_contract_example():
    result = parse_log_file(FIXTURES / "s12_fine_tune_success_warning.log")
    progress = result["progress"]
    assert progress["step"] == 9936
    assert progress["total_steps"] == 9936
    assert progress["epoch"] == 2.0
    assert progress["last_loss"] == pytest.approx(0.491)
    assert progress["eval_losses"] == [pytest.approx(0.6387), pytest.approx(0.6405)]
    assert result["errors"][0]["kind"] == "file_not_found"
    assert result["warnings"][0]["kind"] == "phase_failed_after_core"
    assert result["script"] == "fineTuneMistral.py"


def test_s15_is_terminated_with_time_limit_error():
    result = parse_log_file(FIXTURES / "s15_inference_terminated.log")
    assert result["status"] == "terminated"
    assert result["errors"][0]["kind"] == "slurm_time_limit"
    assert result["failed_phase"] == "generation"


def test_synthetic_terminated_fixture_has_progress_but_no_final_step():
    result = parse_log_file(FIXTURES / "synthetic_fine_tune_terminated.log")
    assert result["status"] == "terminated"
    assert result["family"] == "fine_tune"
    assert result["errors"][0]["kind"] == "slurm_time_limit"
    assert result["progress"]["step"] is not None
    assert result["progress"]["step"] < result["progress"]["total_steps"]


def test_s13_checkpoint_export_has_empty_progress_and_no_format():
    result = parse_log_file(FIXTURES / "s13_checkpoint_export_success.log")
    assert result["family"] == "checkpoint_export"
    assert result["progress"] == {}
    assert result["output_format"] is None
    assert [p["outcome"] for p in result["phases"]] == ["succeeded", "succeeded"]


# ----------------------------------------------------- path / file errors


def test_missing_path_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        parse_log_file(tmp_path / "nope.log")


def test_directory_path_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        parse_log_file(tmp_path)


def test_whitespace_only_file_is_unknown_with_a_note(tmp_path):
    result = parse_log_file(write_log(tmp_path, "\n   \n\t\n"))
    assert result["family"] == "unknown"
    assert result["status"] == "unknown"
    assert result["scenario"] == "unknown_unknown"
    assert result["phases"] == []
    assert result["notes"]
    assert result["evidence"][0]["rule"] == "family_none"


def test_binary_garbage_is_unknown_not_an_exception(tmp_path):
    path = tmp_path / "junk.log"
    path.write_bytes(bytes(range(256)) * 50)
    result = parse_log_file(path)
    assert result["status"] == "unknown"
    assert set(result) == CONTRACT_KEYS


def test_very_long_single_line_is_handled(tmp_path):
    result = parse_log_file(write_log(tmp_path, "x" * 2_000_000 + "\n"))
    assert result["status"] == "unknown"


def test_evidence_text_is_capped(tmp_path):
    long_line = 'File "/p/fineTuneX.py", line 1, in <module>' + " " * 5 + "y" * 500
    result = parse_log_file(write_log(tmp_path, long_line + "\n"))
    assert all(len(ev["text"]) <= 160 for ev in result["evidence"])


# -------------------------------------------------- family classification

FT_TB = '  File "/project/0000000/user/fineTuneMistral.py", line 214, in <module>\n'
INF_TB = '  File "/project/0000000/user/inferenceMistral.py", line 9, in <module>\n'


@pytest.mark.parametrize(
    "script, family",
    [
        ("fineTuneMistral.py", "fine_tune"),
        ("fineTune_Mistral24B_ab12cd34.py", "fine_tune"),
        ("inferenceMistral.py", "inference"),
        ("inference_DeepSeek32B_ab12cd34.py", "inference"),
        ("distZeroShot.py", "inference"),
        ("saveMistralCheckpoint.py", "checkpoint_export"),
        ("saveDeepSeekCheckpoint.py", "checkpoint_export"),
        ("/abs/path/fineTuneX.py", "fine_tune"),
        ("C:\\win\\path\\inferenceX.py", "inference"),
        ("FineTuneMistral.py", "unknown"),
        ("myfineTune.py", "unknown"),
        ("train.py", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_family_for_script_table(script, family):
    assert family_for_script(script) == family


def test_script_family_patterns_are_anchored_and_ordered():
    assert [fam for _, fam in SCRIPT_FAMILY_PATTERNS][:2] == ["fine_tune", "inference"]
    assert all(pattern.pattern.startswith("^") for pattern, _ in SCRIPT_FAMILY_PATTERNS)


def test_script_name_pattern_extracts_name_from_traceback_line():
    m = PATTERNS["script_name"].search(FT_TB.strip())
    assert m and m.group("script") == "fineTuneMistral.py"
    assert PATTERNS["script_name"].search('File "x.py", line 1, in <module>') is None


def test_family_from_phase_timestamp_hint(tmp_path):
    log = "Done Loading the Train Data :  2026-01-01 10:00:00.000001\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "fine_tune"
    assert result["evidence"][0]["rule"] == "family_phase_timestamp"
    assert result["started_at"] == "2026-01-01 10:00:00.000001"


def test_family_from_inference_phase_timestamp_hint(tmp_path):
    log = "Tokenizing Inputs :  2026-01-01 10:00:00.000001\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "inference"
    assert result["evidence"][0]["rule"] == "family_phase_timestamp"


def test_family_from_loss_dict_content(tmp_path):
    log = "{'loss': '0.5', 'epoch': '0.1'}\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "fine_tune"
    assert result["evidence"][0]["rule"] == "family_content"
    assert result["progress"]["last_loss"] == pytest.approx(0.5)
    assert result["progress"]["epoch"] == pytest.approx(0.1)


def test_family_from_shard_writing_content(tmp_path):
    log = "Writing model shards: 100%|##########| 1/1 [00:01<00:00,  1.17s/it]\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "checkpoint_export"
    assert result["evidence"][0]["rule"] == "family_content"


def test_family_from_inference_banner_content(tmp_path):
    log = "*****INPUTS*****\nhello\n*****OUTPUT*****\n### Response: Verdict: True\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "inference"
    assert result["output_format"] == "banner"


def test_script_name_beats_content_hint(tmp_path):
    log = "{'loss': '0.5', 'epoch': '0.1'}\n" + INF_TB
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "inference"
    assert result["evidence"][0]["rule"] == "family_script"


def test_model_id_detected_only_from_full_registry_id(tmp_path):
    from app.registry import DEEPSEEK_ID, MISTRAL_ID

    short = write_log(tmp_path, "model Mistral-Small-24B-Instruct-2501\n" + FT_TB, "a.log")
    full = write_log(tmp_path, f"loading {MISTRAL_ID} now\n" + FT_TB, "b.log")
    ds = write_log(tmp_path, f"loading {DEEPSEEK_ID} now\n" + FT_TB, "c.log")
    assert parse_log_file(short)["model_id"] is None
    assert parse_log_file(full)["model_id"] == MISTRAL_ID
    assert parse_log_file(ds)["model_id"] == DEEPSEEK_ID


# ------------------------------------------------------ error kind mapping


@pytest.mark.parametrize(
    "line, kind",
    [
        ("FileNotFoundError: [Errno 2] No such file", "file_not_found"),
        ("IndexError: list index out of range", "index_error"),
        ("TypeError: bad operand", "type_error"),
        ("RuntimeError: something broke", "runtime_error"),
        ("ValueError: bad value", "value_error"),
        ("ImportError: cannot import name x", "import_error"),
        ("KeyError: 'x'", "exception"),
        ("AssertionError: nope", "exception"),
        ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB", "oom"),
        ("RuntimeError: CUDA error: out of memory", "oom"),
        ("ModuleNotFoundError: No module named 'pandas'", "missing_library"),
        ("RuntimeError: Configured CUDA binary not found at /x", "missing_library"),
        ("  exitcode  : -11 (pid: 257015)", "exit_code"),
        ("srun: error: fc00000: tasks 0-3: Exited with exit code 1", "srun_error"),
    ],
)
def test_error_kind_for_each_fatal_line(tmp_path, line, kind):
    log = FT_TB + line + "\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "fine_tune"
    assert result["status"] == "error"
    assert result["errors"][0]["kind"] == kind
    assert result["errors"][0]["line"] == 2
    assert result["errors"][0]["message"] == line.strip()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BUG: the real line 'torch...ChildFailedError: ' (trailing space) matches the "
        "generic exception_line pattern first, so kind is 'exception' and the "
        "child_failed branch in detect.py is unreachable for this line."
    ),
)
def test_child_failed_line_is_classified_as_child_failed(tmp_path):
    line = "torch.distributed.elastic.multiprocessing.errors.ChildFailedError: "
    result = parse_log_file(write_log(tmp_path, FT_TB + line + "\n"))
    assert result["errors"][0]["kind"] == "child_failed"


def test_missing_library_forces_setup_failure_even_after_progress(tmp_path):
    log = (
        "Done Loading the Eval Data :  2026-01-01 10:00:00.000001\n"
        + FT_TB
        + "ModuleNotFoundError: No module named 'trl'\n"
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["status"] == "error"
    assert result["failed_phase"] == "setup"


def test_first_fatal_line_wins(tmp_path):
    log = FT_TB + "ValueError: first\nTypeError: second\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["errors"][0]["kind"] == "value_error"
    assert len(result["errors"]) == 1


def test_traceback_header_without_exception_line_is_a_traceback_error(tmp_path):
    log = "Traceback (most recent call last):\n" + FT_TB
    result = parse_log_file(write_log(tmp_path, log))
    assert result["errors"][0]["kind"] == "traceback"
    assert result["status"] == "error"


def test_rank_prefix_is_stripped_and_reported(tmp_path):
    log = FT_TB + "[rank3]: ValueError: boom\n"
    result = parse_log_file(write_log(tmp_path, log))
    err = result["errors"][0]
    assert err["rank"] == 3
    assert err["message"] == "ValueError: boom"
    assert all(not e["text"].startswith("[rank") for e in result["evidence"])


def test_line_without_rank_prefix_reports_rank_none(tmp_path):
    result = parse_log_file(write_log(tmp_path, FT_TB + "ValueError: boom\n"))
    assert result["errors"][0]["rank"] is None


# ------------------------------------------------------- status transitions

FT_FULL = (
    "Done Loading the Train Data :  2026-01-01 10:00:00.000000\n"
    "Done Loading the Eval Data :  2026-01-01 10:00:10.000000\n"
    "{'loss': '0.9', 'epoch': '1.0'}\n"
    " 100%|##########| 10/10 [00:10<00:00, 1.00s/it]\n"
    "{'eval_loss': '0.7', 'epoch': '1.0'}\n"
    "Writing model shards: 100%|##########| 1/1 [00:01<00:00,  1.17s/it]\n"
)
TIME_LIMIT = (
    "slurmstepd: error: *** JOB 123 ON fc00000 CANCELLED AT 2026-01-01T10:30:00 "
    "DUE TO TIME LIMIT ***\n"
)


def test_all_phases_succeeded_is_plain_success(tmp_path):
    result = parse_log_file(write_log(tmp_path, FT_FULL))
    assert result["status"] == "success"
    assert result["failed_phase"] is None
    assert result["warnings"] == []
    assert all(p["outcome"] == "succeeded" for p in result["phases"])
    assert result["progress"]["step"] == 10 and result["progress"]["total_steps"] == 10


def test_fine_tune_time_limit_after_shards_terminates_model_saving_with_warning(tmp_path):
    # model_saving has no literal completion marker, so a time limit after the
    # shard line leaves it terminated (a post-core warning, not an error).
    result = parse_log_file(write_log(tmp_path, FT_FULL + TIME_LIMIT))
    assert result["status"] == "success"
    assert result["failed_phase"] == "model_saving"
    assert result["warnings"][0]["kind"] == "phase_terminated_after_core"
    assert result["errors"][0]["kind"] == "slurm_time_limit"


def test_inference_time_limit_after_verdicts_is_success_with_ended_after_core(tmp_path):
    log = banner_log(2, "*****VERDICTS*****\n") + TIME_LIMIT
    result = parse_log_file(write_log(tmp_path, log))
    assert result["status"] == "success"
    assert result["failed_phase"] is None
    assert [w["kind"] for w in result["warnings"]] == ["ended_after_core"]
    assert result["errors"][0]["kind"] == "slurm_time_limit"
    assert any("stopped early" in n for n in result["notes"])


def test_time_limit_before_checkpoint_after_core_is_success_with_warning(tmp_path):
    body = FT_FULL.rsplit("Writing model shards", 1)[0]
    result = parse_log_file(write_log(tmp_path, body + TIME_LIMIT))
    assert result["status"] == "success"
    assert result["failed_phase"] == "checkpoint_creation"
    assert result["warnings"][0]["kind"] == "phase_terminated_after_core"


def test_time_limit_during_training_is_terminated(tmp_path):
    log = (
        FT_TB.replace("fineTuneMistral", "fineTuneMistral")
        + "Done Loading the Eval Data :  2026-01-01 10:00:10.000000\n"
        "{'loss': '0.9', 'epoch': '0.2'}\n"
        " 20%|##        | 2/10 [00:10<00:40, 5.00s/it]\n"
        + TIME_LIMIT
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["status"] == "terminated"
    assert result["failed_phase"] == "fine_tuning"
    assert result["errors"][0]["kind"] == "slurm_time_limit"
    assert result["progress"]["step"] == 2


def test_truncated_log_without_terminal_event_reports_truncated_error(tmp_path):
    log = "Done Loading the Train Data :  2026-01-01 10:00:00.000000\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["status"] == "terminated"
    assert result["errors"][0]["kind"] == "truncated"
    assert result["failed_phase"] == "setup"


def test_started_at_comes_from_first_phase_timestamp(tmp_path):
    log = (
        "Done Loading the Eval Data :  2026-01-01 10:00:00.000000\n"
        + FT_TB
        + "Done Saving the Model :  2026-01-01 10:01:30.500000\n"
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["started_at"] == "2026-01-01 10:00:00.000000"


def test_unknown_log_with_two_timestamps_has_duration(tmp_path):
    log = (
        "Some Phase :  2026-01-01 10:00:00.000000\n"
        "Other Phase :  2026-01-01 10:02:00.250000\n"
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "unknown"
    assert result["started_at"] == "2026-01-01 10:00:00.000000"
    assert result["finished_at"] == "2026-01-01 10:02:00.250000"
    assert result["duration_seconds"] == pytest.approx(120.25)


# ------------------------------------------------ inference layouts/synthetics


def banner_log(records: int, closing: str = "") -> str:
    out = ""
    for _ in range(records):
        out += (
            "*****INPUTS*****\nprompt text\n*****LENGTH*****\n12\n*****OUTPUT*****\n"
            "### Response: Verdict: True\n"
        )
    return out + closing


def test_banner_log_ending_on_response_line_is_clean_success_with_note(tmp_path):
    result = parse_log_file(write_log(tmp_path, banner_log(3)))
    assert result["family"] == "inference"
    assert result["status"] == "success"
    assert result["output_format"] == "banner"
    assert result["progress"]["records_done"] == 3
    assert result["progress"]["records_expected"] is None
    assert any("clean end of the log" in n for n in result["notes"])


def test_banner_log_cut_after_inputs_is_terminated_in_generation(tmp_path):
    log = banner_log(2) + "*****INPUTS*****\nprompt text\n"
    result = parse_log_file(write_log(tmp_path, log))
    assert result["status"] == "terminated"
    assert result["failed_phase"] == "generation"
    assert result["progress"]["records_done"] == 2


def test_banner_with_verdicts_section_has_no_clean_eof_note(tmp_path):
    result = parse_log_file(write_log(tmp_path, banner_log(2, "*****VERDICTS*****\n")))
    assert result["status"] == "success"
    assert not any("clean end of the log" in n for n in result["notes"])


def test_empty_record_closed_by_next_banner_counts_as_done(tmp_path):
    log = (
        "*****INPUTS*****\np\n*****OUTPUT*****\nno marker here\n"
        "*****INPUTS*****\np\n*****OUTPUT*****\n### Response: Verdict: False\n"
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["progress"]["records_done"] == 2


def test_think_layout_detected_from_think_marker(tmp_path):
    log = (
        "Tokenizing Inputs :  2026-01-01 10:00:00.000000\n"
        "<think>\nreasoning\n"
        "Done Decoding :  2026-01-01 10:00:01.000000\n"
        "### Response: Verdict: True\n"
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["family"] == "inference"
    assert result["output_format"] == "think"
    assert result["progress"]["records_done"] == 1


def test_table_only_layout_detected_from_table_rows(tmp_path):
    log = (
        "Tokenizing Inputs :  2026-01-01 10:00:00.000000\n"
        "Done Decoding :  2026-01-01 10:00:01.000000\n"
        "0 | Verdict: True\n1 | Verdict: False\n"
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["output_format"] == "table_only"
    assert result["status"] == "success"


def test_inference_without_any_output_has_no_layout(tmp_path):
    log = (
        "Tokenizing Inputs :  2026-01-01 10:00:00.000000\n"
        + INF_TB
        + "RuntimeError: boom\n"
    )
    result = parse_log_file(write_log(tmp_path, log))
    assert result["output_format"] is None
    assert result["status"] == "error"


# ----------------------------------------------------- progress collectors


def test_training_progress_defaults_before_any_line():
    tp = TrainingProgress()
    assert tp.result() == {
        "step": None, "total_steps": None, "epoch": None, "last_loss": None,
        "eval_losses": [],
    }


def test_training_progress_ignores_labelled_and_invalid_bars():
    tp = TrainingProgress()
    tp.feed("Loading weights: 100%|####| 10/10 [00:01<00:00, 1it/s]")
    tp.feed("Writing model shards: 100%|####| 1/1 [00:01<00:00, 1it/s]")
    tp.feed(" 50%|##|  12/10 [00:01<00:00, 1it/s]")  # done > total
    tp.feed(" 50%|##|  0/0 [00:01<00:00, 1it/s]")  # total 0
    assert tp.result()["step"] is None


def test_training_progress_keeps_largest_total_bar():
    tp = TrainingProgress()
    tp.feed(" 10%|#| 5/50 [00:01<00:09, 1it/s]")
    tp.feed(" 100%|#| 5/5 [00:01<00:00, 1it/s]")  # eval bar, smaller total
    result = tp.result()
    assert result["total_steps"] == 50 and result["step"] == 5


def test_training_progress_bad_numbers_are_skipped():
    tp = TrainingProgress()
    tp.feed("{'loss': 'nan-ish', 'epoch': 'x'}")
    tp.feed("{'eval_loss': 'abc'}")
    assert tp.result()["last_loss"] is None
    assert tp.result()["eval_losses"] == []


def test_training_progress_zero_step_bar_without_loss():
    tp = TrainingProgress()
    tp.feed("  0%|          | 0/100 [00:00<?, ?it/s]")
    assert tp.result()["step"] == 0
    assert tp.result()["last_loss"] is None


def test_training_progress_collects_eval_losses_in_order():
    tp = TrainingProgress()
    tp.feed("{'eval_loss': '0.6387', 'eval_runtime': '1'}")
    tp.feed("{'eval_loss': '0.6405', 'eval_runtime': '1'}")
    assert tp.result()["eval_losses"] == [0.6387, 0.6405]


def test_inference_progress_none_vs_zero_vs_counted():
    ip = InferenceProgress()
    assert ip.result() == {"records_done": None, "records_expected": None}
    ip.feed("*****INPUTS*****")
    assert ip.result()["records_done"] == 0
    ip.feed("*****OUTPUT*****")
    ip.feed("### Response: Verdict: True")
    ip.feed("### Response: Verdict: True")  # a duplicate must not double count
    assert ip.result()["records_done"] == 1


def test_inference_progress_counts_timestamp_records():
    ip = InferenceProgress()
    for _ in range(3):
        ip.feed("Tokenizing Inputs :  2026-01-01 10:00:00.000000")
        ip.feed("Done Decoding :  2026-01-01 10:00:01.000000")
    ip.feed("Tokenizing Inputs :  2026-01-01 10:00:02.000000")
    assert ip.result()["records_done"] == 3


def test_inference_progress_done_decoding_without_timestamp_not_counted():
    ip = InferenceProgress()
    ip.feed("Tokenizing Inputs :  2026-01-01 10:00:00.000000")
    ip.feed("Done Decoding without timestamp")
    assert ip.result()["records_done"] == 0


def test_detect_returns_same_as_parse_log_file():
    path = FIXTURES / "s05_inference_error.log"
    assert detect(path) == parse_log_file(path)
