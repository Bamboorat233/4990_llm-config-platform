"""Gap tests for app/parsing/verdicts.py: every layout, every kind, error paths.

Synthetic logs are written under tmp_path; shipped fixtures s02-s07 are used
for invariants that must hold for real data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.parsing import parse_log_file
from app.parsing.verdicts import (
    DEFAULT_LABELS,
    TABLE_ONLY_SINGLE_TABLE,
    extract_verdicts,
    extract_verdicts_with_source,
    verdict_source,
)
from app.scoring import score_verdicts

FIXTURES = Path(__file__).parent / "fixtures" / "logs"
MARKER = "### Response: Verdict: "
LABELS = ("True", "False", "Conflicting")
VALID_KINDS = {"exact", "recovered", "empty", "out_of_set", "unparsed"}
RECORD_KEYS = {"index", "raw", "parsed", "kind"}


def banner_log(values, marker=MARKER, trailer="", echo_marker=True):
    """One OUTPUT block per value; ``None`` means no marker line (No response)."""
    out = []
    for value in values:
        out.append("*****INPUTS*****")
        out.append(f"prompt echo {marker}<verdict>" if echo_marker else "prompt echo")
        out.append("*****OUTPUT*****")
        if value is None:
            out.append("### Response: nothing useful")
        else:
            out.append(f"{marker}{value}")
    return "\n".join(out) + "\n" + trailer


def run(tmp_path, text, **kwargs):
    path = tmp_path / "log.txt"
    path.write_bytes(text.encode("utf-8"))
    kwargs.setdefault("marker", MARKER)
    kwargs.setdefault("labels", LABELS)
    return extract_verdicts_with_source(path, **kwargs)


def kinds(records):
    return [r["kind"] for r in records]


# ---------------------------------------------------------------- banner


@pytest.mark.parametrize(
    "value, parsed, kind",
    [
        ("True", "True", "exact"),
        ("False", "False", "exact"),
        ("Conflicting", "Conflicting", "exact"),
        ("True ", "True", "exact"),
        ("true", "True", "recovered"),
        ("FALSE", "False", "recovered"),
        ("False</s>", "False", "recovered"),
        ("Conflicting.", "Conflicting", "recovered"),
        ("True,", "True", "recovered"),
        ("True!?", "True", "recovered"),
        ("Verdict: True", "True", "recovered"),
        ("True</s></s>", "True", "recovered"),
        ("False<｜end▁of▁sentence｜>", "False", "recovered"),
        ("Mostly True", "Mostly True", "out_of_set"),
        ("half false", "half false", "out_of_set"),
        ("Not enough evidence to say", "Not enough evidence to say", "out_of_set"),
        ("Supports the claim", "Supports the claim", "out_of_set"),
        ("mixed", "mixed", "out_of_set"),
        ("banana", None, "unparsed"),
        ("The claim seems fine", None, "unparsed"),
        ("<verdict>", None, "empty"),
        ("Empty Response", None, "empty"),
        ("No response", None, "empty"),
        ("", None, "empty"),
        ("   ", None, "empty"),
        ("</s>", None, "empty"),
    ],
)
def test_banner_value_classification(tmp_path, value, parsed, kind):
    source, records = run(tmp_path, banner_log([value]))
    assert source == "parsed"
    assert len(records) == 1
    rec = records[0]
    assert set(rec) == RECORD_KEYS
    assert rec["index"] == 0
    assert (rec["parsed"], rec["kind"]) == (parsed, kind)


def test_banner_only_first_line_of_the_value_counts(tmp_path):
    text = banner_log(["False\nTrue is also mentioned later"])
    _, records = run(tmp_path, text)
    assert records[0]["parsed"] == "False" and records[0]["kind"] == "exact"
    assert "\n" not in records[0]["raw"]


def test_banner_block_without_marker_is_empty_not_missing(tmp_path):
    _, records = run(tmp_path, banner_log(["True", None, "False"]))
    assert kinds(records) == ["exact", "empty", "exact"]
    assert [r["index"] for r in records] == [0, 1, 2]


def test_banner_last_marker_in_block_wins(tmp_path):
    text = (
        "*****INPUTS*****\np\n*****OUTPUT*****\n"
        f"echo {MARKER}<verdict>\n{MARKER}Conflicting\n"
    )
    _, records = run(tmp_path, text)
    assert records[0]["parsed"] == "Conflicting"


def test_banner_final_open_block_without_response_line_is_dropped(tmp_path):
    text = banner_log(["True"]) + "*****INPUTS*****\np\n*****OUTPUT*****\ngenerating...\n"
    _, records = run(tmp_path, text)
    assert len(records) == 1


def test_banner_final_open_block_with_response_line_is_kept(tmp_path):
    text = banner_log(["True"]) + f"*****INPUTS*****\np\n*****OUTPUT*****\n{MARKER}Fals"
    _, records = run(tmp_path, text)
    assert len(records) == 2
    assert records[1]["kind"] == "unparsed"
    assert records[1]["raw"] == "Fals"


def test_banner_verdicts_section_closes_the_last_block(tmp_path):
    text = banner_log(["True", "False"], trailer="*****VERDICTS*****\n")
    _, records = run(tmp_path, text)
    assert kinds(records) == ["exact", "exact"]


def test_banner_rank_prefixes_are_removed(tmp_path):
    text = (
        "[rank0]: *****INPUTS*****\n[rank0]: p\n[rank0]: *****OUTPUT*****\n"
        f"[rank0]: {MARKER}False\n"
    )
    _, records = run(tmp_path, text)
    assert records[0]["parsed"] == "False"


def test_banner_empty_log_gives_no_records(tmp_path):
    _, records = run(tmp_path, "", layout="banner")
    assert records == []


def test_banner_custom_marker_and_labels(tmp_path):
    text = banner_log(["Yes", "no", "Maybe"], marker="Answer: ", trailer="*****VERDICTS*****\n")
    _, records = run(tmp_path, text, marker="Answer: ", labels=("Yes", "No"))
    assert [(r["parsed"], r["kind"]) for r in records] == [
        ("Yes", "exact"), ("No", "recovered"), (None, "unparsed"),
    ]


def test_banner_label_not_in_label_set_is_not_coerced(tmp_path):
    _, records = run(tmp_path, banner_log(["Conflicting"]), labels=("True", "False"))
    assert records[0]["parsed"] is None and records[0]["kind"] == "unparsed"


def test_banner_raw_is_capped_at_500_chars(tmp_path):
    _, records = run(tmp_path, banner_log(["x" * 2000]))
    assert len(records[0]["raw"]) == 500


def test_banner_trailing_bare_list_is_not_counted_as_records(tmp_path):
    text = banner_log(["True", "False"])
    # The script prints every response again as a bare list after the last block.
    text += f"{MARKER}True\n{MARKER}False\n"
    _, records = run(tmp_path, text)
    assert [(r["parsed"], r["kind"]) for r in records] == [
        ("True", "exact"), ("False", "exact"),
    ]


def test_banner_many_records_keep_contiguous_zero_based_indices(tmp_path):
    _, records = run(tmp_path, banner_log(["True"] * 250))
    assert [r["index"] for r in records] == list(range(250))


# ---------------------------------------------------------------- think


def think_log(values, tables=None):
    lines = []
    for value in values:
        lines += [
            "Tokenizing Inputs :  2026-01-01 10:00:00.000000",
            "Decoding the Output :  2026-01-01 10:00:01.000000",
            "Done Decoding :  2026-01-01 10:00:02.000000",
            "Decoded output:  ",
            "    ### Instruction:",
            "    Give the response in the format - Verdict: <verdict>",
            "    ### Response: <think>",
            "    some reasoning",
            f"    ### Response: {value}" if value is not None else "    ### Response: ",
            "********************************************",
        ]
    for table in tables or []:
        lines += [f"{i} | {v}" for i, v in enumerate(table)]
    return "\n".join(lines) + "\n"


def test_think_value_after_last_verdict_prefix(tmp_path):
    # The decoded block starts with spaces, so a response line is indented in
    # this synthetic form; use the real unindented form for the response line.
    lines = [
        "Tokenizing Inputs :  2026-01-01 10:00:00.000000",
        "Done Decoding :  2026-01-01 10:00:02.000000",
        "Decoded output:  ",
        "Give the response in the format - Verdict: <verdict>",
        "### Response: <think>",
        "reasoning",
        "</think>",
        "Verdict: Conflicting",
        "Tokenizing Inputs :  2026-01-01 10:00:03.000000",
        "Done Decoding :  2026-01-01 10:00:04.000000",
        "Decoded output:  ",
        "### Response: Verdict: <verdict>",
        "Tokenizing Inputs :  2026-01-01 10:00:05.000000",
    ]
    source, records = run(tmp_path, "\n".join(lines) + "\n", layout="think")
    assert source == "parsed"
    assert [(r["parsed"], r["kind"]) for r in records] == [
        ("Conflicting", "exact"),
        (None, "empty"),
    ]


def test_think_record_without_done_decoding_is_missing(tmp_path):
    lines = [
        "Tokenizing Inputs :  2026-01-01 10:00:00.000000",
        "Decoded output:  ",
        "### Response: Verdict: True",
    ]
    _, records = run(tmp_path, "\n".join(lines) + "\n", layout="think")
    assert records == []


def test_think_record_without_response_line_is_missing(tmp_path):
    lines = [
        "Tokenizing Inputs :  2026-01-01 10:00:00.000000",
        "Done Decoding :  2026-01-01 10:00:02.000000",
        "Decoded output:  ",
        "still thinking",
    ]
    _, records = run(tmp_path, "\n".join(lines) + "\n", layout="think")
    assert records == []


def test_think_without_verdict_prefix_uses_first_generated_line(tmp_path):
    lines = [
        "Done Decoding :  2026-01-01 10:00:02.000000",
        "Decoded output:  ",
        "### Response: ",
        "banana",
        "Tokenizing Inputs :  2026-01-01 10:00:03.000000",
    ]
    _, records = run(tmp_path, "\n".join(lines) + "\n", layout="think")
    assert records[0]["kind"] == "unparsed"
    assert records[0]["raw"] == "banana"


# ----------------------------------------------------------- table_only


def table_text(first, final):
    rows = [f"{i} | {v}" for i, v in enumerate(first)]
    rows += [f"{i} | {v}" for i, v in enumerate(final)]
    return "\n".join(rows) + "\n"


def test_table_only_uses_second_table_and_script_table_source(tmp_path):
    text = table_text(
        ["Verdict: True", "Verdict: False", "Verdict: Conflicting"],
        ["True", "False", "Conflicting"],
    )
    source, records = run(tmp_path, text, layout="table_only")
    assert source == "script_table"
    assert [(r["parsed"], r["kind"]) for r in records] == [
        ("True", "exact"), ("False", "exact"), ("Conflicting", "exact"),
    ]


def test_table_only_placeholder_filled_by_script_fallback_is_a_failure(tmp_path):
    text = table_text(["Verdict: True", "Verdict: <verdict>"], ["True", "Conflicting"])
    _, records = run(tmp_path, text, layout="table_only")
    assert records[0]["kind"] == "exact"
    assert records[1]["parsed"] is None
    assert records[1]["kind"] == "empty"


def test_table_only_single_table_yields_no_records_and_a_warning(tmp_path):
    warnings: list[str] = []
    _, records = run(
        tmp_path, "0 | Verdict: True\n1 | Verdict: False\n",
        layout="table_only", warnings=warnings,
    )
    assert records == []
    assert warnings == [TABLE_ONLY_SINGLE_TABLE]


def test_table_only_no_table_has_no_warning(tmp_path):
    warnings: list[str] = []
    _, records = run(tmp_path, "nothing\n", layout="table_only", warnings=warnings)
    assert records == [] and warnings == []


def test_table_only_out_of_set_final_value_is_kept(tmp_path):
    text = table_text(["Verdict: Mostly True"], ["Mostly True"])
    _, records = run(tmp_path, text, layout="table_only")
    assert records[0]["kind"] == "out_of_set"


def test_table_only_recovered_format_trim(tmp_path):
    text = table_text(["Verdict: Conflicting."], ["Conflicting"])
    _, records = run(tmp_path, text, layout="table_only")
    assert records[0]["parsed"] == "Conflicting"
    assert records[0]["kind"] in {"exact", "recovered"}


# ------------------------------------------------- API errors and plumbing


def test_empty_marker_raises(tmp_path):
    with pytest.raises(ValueError, match="marker"):
        run(tmp_path, banner_log(["True"]), marker="", layout="banner")


def test_empty_labels_raises(tmp_path):
    with pytest.raises(ValueError, match="labels"):
        run(tmp_path, banner_log(["True"]), labels=(), layout="banner")


def test_unknown_layout_raises(tmp_path):
    with pytest.raises(ValueError, match="layout"):
        run(tmp_path, banner_log(["True"]), layout="grid")


def test_source_mismatch_raises(tmp_path):
    with pytest.raises(ValueError, match="source"):
        run(tmp_path, banner_log(["True"]), layout="banner", source="script_table")


def test_matching_source_is_accepted(tmp_path):
    source, _ = run(tmp_path, banner_log(["True"]), layout="banner", source="parsed")
    assert source == "parsed"


def test_layout_none_on_non_inference_log_raises(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, "{'loss': '0.5', 'epoch': '0.1'}\n")


def test_layout_none_is_resolved_by_detect(tmp_path):
    source, records = run(tmp_path, banner_log(["True", "False"]))
    assert source == "parsed"
    assert len(records) == 2


def test_missing_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        extract_verdicts(tmp_path / "missing.log", marker=MARKER, layout="banner")


@pytest.mark.parametrize(
    "layout, source",
    [("banner", "parsed"), ("think", "parsed"), ("table_only", "script_table")],
)
def test_verdict_source_mapping(layout, source):
    assert verdict_source(layout) == source


def test_verdict_source_unknown_layout_raises():
    with pytest.raises(ValueError, match="unknown output layout"):
        verdict_source("html")


def test_default_labels_constant():
    assert DEFAULT_LABELS == ("True", "False", "Conflicting")


def test_extract_verdicts_matches_with_source_variant(tmp_path):
    path = tmp_path / "x.log"
    path.write_text(banner_log(["True", "bogus"]), encoding="utf-8")
    only = extract_verdicts(path, marker=MARKER, layout="banner")
    _, both = extract_verdicts_with_source(path, marker=MARKER, layout="banner")
    assert only == both


# ------------------------------------------------------------ fixtures

FIXTURE_LAYOUTS = {
    "s02_inference_success.log": "banner",
    "s03_inference_success.log": "banner",
    "s04_inference_success.log": "think",
    "s05_inference_error.log": "banner",
    "s07_inference_success.log": "table_only",
    "s15_inference_terminated.log": "banner",
}


@pytest.mark.parametrize("name, layout", sorted(FIXTURE_LAYOUTS.items()))
def test_fixture_records_are_well_formed(name, layout):
    path = FIXTURES / name
    source, records = extract_verdicts_with_source(path, marker=MARKER, labels=LABELS)
    assert source == ("script_table" if layout == "table_only" else "parsed")
    assert records, "fixture should yield at least one record"
    indices = [r["index"] for r in records]
    assert indices == sorted(set(indices))
    for rec in records:
        assert set(rec) == RECORD_KEYS
        assert rec["kind"] in VALID_KINDS
        assert len(rec["raw"]) <= 500
        if rec["kind"] in ("exact", "recovered"):
            assert rec["parsed"] in LABELS
        if rec["kind"] in ("empty", "unparsed"):
            assert rec["parsed"] is None
        if rec["kind"] == "exact":
            assert rec["parsed"] == rec["raw"].strip() or rec["raw"].strip().endswith(rec["parsed"])


@pytest.mark.parametrize("name, layout", sorted(FIXTURE_LAYOUTS.items()))
def test_fixture_explicit_layout_equals_detected_layout(name, layout):
    path = FIXTURES / name
    assert parse_log_file(path)["output_format"] == layout
    explicit = extract_verdicts(path, marker=MARKER, labels=LABELS, layout=layout)
    implicit = extract_verdicts(path, marker=MARKER, labels=LABELS)
    assert explicit == implicit


@pytest.mark.parametrize("name", sorted(FIXTURE_LAYOUTS))
def test_fixture_records_can_be_scored_against_synthetic_gold(name):
    path = FIXTURES / name
    source, records = extract_verdicts_with_source(path, marker=MARKER, labels=LABELS)
    # Gold is only aligned by index; build one that is long enough.
    size = max(r["index"] for r in records) + 1
    gold = [LABELS[i % 3] for i in range(size)]
    report = score_verdicts(records, gold, marker=MARKER, labels=list(LABELS), source=source)
    assert report["records"] == size
    assert report["exact"] + report["recovered"] + report["empty"] + report[
        "out_of_set"] + report["unparsed"] + report["unfinished"] == size
    assert 0.0 <= report["accuracy"] <= 1.0
    assert report["complete"] == (report["unfinished"] == 0)


@pytest.mark.parametrize(
    "name",
    [
        "s01_inference_error.log",
        "s06_inference_error.log",
        "s14_inference_error.log",
    ],
)
def test_inference_logs_that_never_reached_output_cannot_resolve_a_layout(name):
    assert parse_log_file(FIXTURES / name)["output_format"] is None
    with pytest.raises(ValueError):
        extract_verdicts(FIXTURES / name, marker=MARKER, labels=LABELS)


@pytest.mark.parametrize(
    "name",
    ["s08_fine_tune_error.log", "s12_fine_tune_success_warning.log", "s13_checkpoint_export_success.log"],
)
def test_non_inference_fixture_cannot_resolve_a_layout(name):
    with pytest.raises(ValueError):
        extract_verdicts(FIXTURES / name, marker=MARKER, labels=LABELS)
