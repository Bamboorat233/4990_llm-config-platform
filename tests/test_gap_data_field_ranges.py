"""Known validation gaps for the c-section (data) numeric and label fields.

Found during the browser walkthrough: the form reports "Configuration is valid"
for an empty or duplicated label set and for zero or negative sample/length
limits, and the code generator happily emits scripts for them. These tests
state the expected behaviour (an error-level issue or a schema rejection) and
are marked strict xfail so they flip to failures once the app is fixed.
"""

from __future__ import annotations

import pytest

from app.registry import MISTRAL_ID, defaults_for
from app.schemas import ConfigRecord
from app.validation import validate_cross_fields

TASKS = ("fine_tune", "inference")

BAD_VALUES = [
    ("label_values", []),
    ("label_values", ["True", "True"]),
    ("max_seq_length", 0),
    ("max_seq_length", -5),
    ("max_samples", 0),
    ("max_samples", -3),
    ("evidence_answers_used", 0),
    ("evidence_answers_used", -1),
]


def _is_rejected(task: str, field: str, value) -> bool:
    payload = defaults_for(MISTRAL_ID, task)
    payload["c"][field] = value
    try:
        cfg = ConfigRecord(**payload)
    except ValueError:
        return True
    return any(issue.level == "error" for issue in validate_cross_fields(cfg))


@pytest.mark.xfail(
    strict=True,
    reason="BUG: c.label_values / c.max_seq_length / c.max_samples / "
    "c.evidence_answers_used accept empty, duplicate or non-positive values "
    "with no schema error and no validation issue",
)
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("field, value", BAD_VALUES)
def test_out_of_range_data_fields_are_rejected(task, field, value):
    assert _is_rejected(task, field, value)


@pytest.mark.parametrize("task", TASKS)
def test_default_data_fields_are_accepted(task):
    assert not _is_rejected(task, "max_seq_length", 4096)
