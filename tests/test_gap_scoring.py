"""Gap tests for app/scoring.py: edge cases, invariants, markdown, gold loading."""

from __future__ import annotations

import json
import math
import random

import pytest

from app.scoring import (
    INVALID_LABEL,
    KIND_ORDER,
    METRIC_KEYS,
    load_gold_labels,
    render_report_markdown,
    score_verdicts,
)

LABELS = ["True", "False", "Conflicting"]
MARKER = "### Response: Verdict: "
REPORT_KEYS = {
    "marker", "labels", "source", "records", "complete", "exact", "recovered",
    "empty", "out_of_set", "unparsed", "unfinished", "empty_rate",
    "invalid_rate", "accuracy", "macro_f1", "micro_f1", "weighted_f1",
    "precision", "recall", "f1", "confusion", "exact_metrics",
    "inclusive_metrics",
}


def rec(index, kind, parsed=None, raw=""):
    return {"index": index, "raw": raw or (parsed or ""), "parsed": parsed, "kind": kind}


def score(verdicts, gold, labels=LABELS, source="parsed"):
    return score_verdicts(verdicts, gold, marker=MARKER, labels=labels, source=source)


def assert_invariants(report):
    assert set(report) == REPORT_KEYS
    n = report["records"]
    assert (
        report["exact"] + report["recovered"] + report["empty"]
        + report["out_of_set"] + report["unparsed"] + report["unfinished"]
    ) == n
    assert report["complete"] == (report["unfinished"] == 0)
    for block_name in ("exact_metrics", "inclusive_metrics"):
        block = report[block_name]
        assert set(block) == set(METRIC_KEYS)
        for key in ("accuracy", "macro_f1", "micro_f1", "weighted_f1"):
            value = block[key]
            assert not math.isnan(value) and 0.0 <= value <= 1.0
        assert list(block["precision"]) == report["labels"]
        assert list(block["recall"]) == report["labels"]
        assert list(block["f1"]) == report["labels"]
        assert list(block["confusion"]) == report["labels"]
        for gold_label, row in block["confusion"].items():
            assert list(row) == [*report["labels"], INVALID_LABEL]
    # Top-level metrics mirror exact_metrics.
    for key in METRIC_KEYS:
        assert report[key] == report["exact_metrics"][key]
    assert report["micro_f1"] == report["accuracy"]
    if n:
        assert report["empty_rate"] == pytest.approx(report["empty"] / n, abs=1e-4)


def test_contract_example_four_records():
    gold = ["True", "False", "Conflicting", "True"]
    verdicts = [
        rec(0, "exact", "True"),
        rec(1, "recovered", "False"),
        rec(2, "empty"),
        rec(3, "out_of_set", "Mostly True"),
    ]
    r = score(verdicts, gold)
    assert_invariants(r)
    assert (r["exact"], r["recovered"], r["empty"], r["out_of_set"]) == (1, 1, 1, 1)
    assert r["empty_rate"] == 0.25 and r["invalid_rate"] == 0.5
    assert r["accuracy"] == 1.0 and r["macro_f1"] == pytest.approx(0.3333)
    assert r["inclusive_metrics"]["macro_f1"] == pytest.approx(0.6667)
    assert r["confusion"]["True"] == {"True": 1, "False": 0, "Conflicting": 0, INVALID_LABEL: 1}
    assert r["inclusive_metrics"]["confusion"]["False"]["False"] == 1


def test_empty_gold_and_no_verdicts_is_zero_not_nan():
    r = score([], [])
    assert r["records"] == 0 and r["complete"] is True
    assert r["accuracy"] == 0.0 and r["macro_f1"] == 0.0
    assert r["empty_rate"] == 0.0 and r["invalid_rate"] == 0.0
    assert set(r) == REPORT_KEYS


def test_no_verdicts_at_all_everything_unfinished():
    gold = ["True", "False", "Conflicting"]
    r = score([], gold)
    assert_invariants(r)
    assert r["unfinished"] == 3 and r["complete"] is False
    assert r["invalid_rate"] == 1.0 and r["empty_rate"] == 0.0
    assert r["accuracy"] == 0.0 and r["weighted_f1"] == 0.0
    for row in r["confusion"].values():
        assert row[INVALID_LABEL] == 1


def test_all_exact_and_correct_is_perfect():
    gold = ["True", "False", "Conflicting", "True"]
    r = score([rec(i, "exact", g) for i, g in enumerate(gold)], gold)
    assert_invariants(r)
    assert r["accuracy"] == r["macro_f1"] == r["weighted_f1"] == 1.0
    assert r["invalid_rate"] == 0.0 and r["complete"] is True


def test_all_wrong_is_zero_accuracy_with_valid_confusion():
    gold = ["True", "False", "Conflicting"]
    wrong = ["False", "Conflicting", "True"]
    r = score([rec(i, "exact", w) for i, w in enumerate(wrong)], gold)
    assert_invariants(r)
    assert r["accuracy"] == 0.0 and r["macro_f1"] == 0.0
    assert r["confusion"]["True"]["False"] == 1


def test_single_class_gold_set():
    gold = ["True"] * 4
    r = score([rec(i, "exact", "True") for i in range(4)], gold)
    assert_invariants(r)
    assert r["f1"]["True"] == 1.0
    assert r["f1"]["False"] == 0.0 and r["f1"]["Conflicting"] == 0.0
    assert r["macro_f1"] == pytest.approx(0.3333)
    assert r["weighted_f1"] == 1.0


def test_unfinished_tail_is_counted_invalid_but_metrics_use_scored_records():
    gold = ["True", "False", "True", "False"]
    r = score([rec(0, "exact", "True"), rec(1, "exact", "False")], gold)
    assert_invariants(r)
    assert r["unfinished"] == 2 and r["complete"] is False
    assert r["accuracy"] == 1.0
    assert r["invalid_rate"] == 0.5
    assert r["confusion"]["True"][INVALID_LABEL] == 1
    assert r["confusion"]["False"][INVALID_LABEL] == 1


def test_verdicts_may_arrive_out_of_order():
    gold = ["True", "False", "Conflicting"]
    shuffled = [rec(2, "exact", "Conflicting"), rec(0, "exact", "True"), rec(1, "exact", "False")]
    assert score(shuffled, gold) == score(sorted(shuffled, key=lambda v: v["index"]), gold)


def test_gap_in_indices_counts_missing_as_unfinished():
    gold = ["True", "False", "True"]
    r = score([rec(0, "exact", "True"), rec(2, "exact", "True")], gold)
    assert r["unfinished"] == 1
    assert r["confusion"]["False"][INVALID_LABEL] == 1


@pytest.mark.parametrize(
    "verdicts, gold, message",
    [
        ([rec(0, "exact", "True"), rec(1, "exact", "True")], ["True"], "verdicts were supplied"),
        ([rec(5, "exact", "True")], ["True"], "out of range"),
        ([rec(-1, "exact", "True")], ["True"], "out of range"),
        ([rec(0, "exact", "True"), rec(0, "exact", "True")], ["True", "True"], "duplicate"),
        ([rec(0, "weird", "True")], ["True"], "unknown kind"),
        ([rec(0, "unfinished", None)], ["True"], "unknown kind"),
        ([rec(0, "exact", "Maybe")], ["True"], "not one of the configured labels"),
        ([rec(0, "recovered", None)], ["True"], "not one of the configured labels"),
        ([rec(0, "exact", "True")], ["Bogus"], "gold label at index 0"),
        ([rec(0, "exact", "True")], [None], "gold label at index 0"),
        (["not a dict"], ["True"], "not a mapping"),
        ([{"index": "0", "raw": "", "parsed": "True", "kind": "exact"}], ["True"], "non-integer index"),
        ([{"index": True, "raw": "", "parsed": "True", "kind": "exact"}], ["True"], "non-integer index"),
        ([{"raw": "", "parsed": "True", "kind": "exact"}], ["True"], "non-integer index"),
    ],
)
def test_invalid_inputs_raise_value_error(verdicts, gold, message):
    with pytest.raises(ValueError, match=message):
        score(verdicts, gold)


def test_failed_scoring_does_not_mutate_inputs():
    verdicts = [rec(0, "exact", "True")]
    gold = ["True", "False"]
    before = (json.dumps(verdicts), list(gold))
    score(verdicts, gold)
    assert (json.dumps(verdicts), gold) == (before[0], before[1])


def test_report_blocks_do_not_alias_each_other():
    gold = ["True", "False"]
    r = score([rec(0, "exact", "True"), rec(1, "exact", "False")], gold)
    r["precision"]["True"] = -1.0
    r["confusion"]["True"]["True"] = 99
    assert r["exact_metrics"]["precision"]["True"] != -1.0
    assert r["exact_metrics"]["confusion"]["True"]["True"] != 99


def test_source_and_marker_and_labels_are_passed_through():
    r = score_verdicts(
        [rec(0, "exact", "Yes")], ["Yes"], marker="X: ", labels=["Yes", "No"], source="script_table"
    )
    assert r["source"] == "script_table"
    assert r["marker"] == "X: "
    assert r["labels"] == ["Yes", "No"]
    assert list(r["precision"]) == ["Yes", "No"]


def test_two_label_set_confusion_shape():
    r = score_verdicts(
        [rec(0, "exact", "No"), rec(1, "exact", "Yes")], ["Yes", "Yes"],
        marker="m", labels=["Yes", "No"], source="parsed",
    )
    assert list(r["confusion"]["Yes"]) == ["Yes", "No", INVALID_LABEL]
    assert r["confusion"]["Yes"]["No"] == 1 and r["confusion"]["Yes"]["Yes"] == 1


def test_recovered_counts_only_in_inclusive_metrics():
    gold = ["True", "False"]
    r = score([rec(0, "exact", "True"), rec(1, "recovered", "False")], gold)
    assert r["exact_metrics"]["accuracy"] == 1.0  # one exact, correct
    assert r["inclusive_metrics"]["accuracy"] == 1.0
    assert r["exact_metrics"]["confusion"]["False"][INVALID_LABEL] == 1
    assert r["inclusive_metrics"]["confusion"]["False"]["False"] == 1


def test_weighted_f1_uses_scored_support():
    gold = ["True", "True", "True", "False"]
    verdicts = [
        rec(0, "exact", "True"), rec(1, "exact", "True"), rec(2, "exact", "False"),
        rec(3, "exact", "False"),
    ]
    r = score(verdicts, gold)
    # True: tp 2 fp 0 fn 1 -> f1 .8; False: tp 1 fp 1 fn 0 -> f1 .6667; support 3 / 1
    assert r["f1"]["True"] == pytest.approx(0.8)
    assert r["f1"]["False"] == pytest.approx(0.6667)
    assert r["weighted_f1"] == pytest.approx((0.8 * 3 + 0.6667 * 1) / 4, abs=1e-3)
    assert r["accuracy"] == 0.75


@pytest.mark.parametrize("seed", range(25))
def test_random_inputs_keep_invariants_and_match_reference(seed):
    rng = random.Random(seed)
    n = rng.randint(0, 40)
    gold = [rng.choice(LABELS) for _ in range(n)]
    present = sorted(rng.sample(range(n), rng.randint(0, n))) if n else []
    verdicts = []
    for i in present:
        kind = rng.choice(KIND_ORDER)
        if kind in ("exact", "recovered"):
            verdicts.append(rec(i, kind, rng.choice(LABELS)))
        elif kind == "out_of_set":
            verdicts.append(rec(i, kind, "Mostly True"))
        else:
            verdicts.append(rec(i, kind, None))
    r = score(verdicts, gold)
    assert_invariants(r)
    # Independent reference for the headline accuracy.
    by_index = {v["index"]: v for v in verdicts}
    exact = [(gold[i], v["parsed"]) for i, v in by_index.items() if v["kind"] == "exact"]
    expected = round(sum(g == p for g, p in exact) / len(exact), 4) if exact else 0.0
    assert r["accuracy"] == expected
    for row_label, row in r["confusion"].items():
        assert sum(row.values()) == sum(1 for g in gold if g == row_label)


# -------------------------------------------------------------- markdown


def test_markdown_structure_and_trailing_whitespace():
    gold = ["True", "False", "Conflicting", "True"]
    verdicts = [
        rec(0, "exact", "True"), rec(1, "recovered", "False"),
        rec(2, "empty"), rec(3, "out_of_set", "Mostly True"),
    ]
    md = render_report_markdown(score(verdicts, gold))
    assert md.endswith("\n") and not md.endswith("\n\n")
    assert all(line == line.rstrip() for line in md.split("\n"))
    assert "**Summary (Exact Match):** records=4, scored=1, complete=yes" in md
    assert "**Inclusive Comparison (Exact + Recovered):** scored=2" in md
    assert "**Counts:** exact=1, recovered=1, empty=1, out_of_set=1, unparsed=0, unfinished=0" in md
    assert "| Class | Precision | Recall | F1 | Support |" in md
    assert "| Gold | True | False | Conflicting | __INVALID__ |" in md
    assert md.count("| True |") >= 2


def test_markdown_incomplete_run_says_so():
    md = render_report_markdown(score([rec(0, "exact", "True")], ["True", "False"]))
    assert "complete=no" in md and "unfinished=1" in md


def test_markdown_for_empty_report_does_not_crash():
    md = render_report_markdown(score([], []))
    assert "records=0" in md


# ------------------------------------------------------------ gold files


def test_load_gold_labels_roundtrip(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps([{"label": "True", "claim": "x"}, {"label": "False"}]), encoding="utf-8")
    assert load_gold_labels(path) == ["True", "False"]


def test_load_gold_labels_empty_list(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text("[]", encoding="utf-8")
    assert load_gold_labels(path) == []


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"label": "True"}, "must be a JSON list"),
        ("text", "must be a JSON list"),
        ([1, 2], "no 'label' field"),
        ([{"claim": "x"}], "no 'label' field"),
        ([{"label": 3}], "not a string"),
        ([{"label": None}], "not a string"),
    ],
)
def test_load_gold_labels_rejects_bad_shapes(tmp_path, payload, message):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_gold_labels(path)


def test_load_gold_labels_invalid_json_raises_json_error(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_gold_labels(path)


def test_load_gold_labels_missing_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        load_gold_labels(tmp_path / "missing.json")


def test_load_gold_labels_keeps_unicode(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps([{"label": "Verdad"}], ensure_ascii=False), encoding="utf-8")
    assert load_gold_labels(path) == ["Verdad"]
