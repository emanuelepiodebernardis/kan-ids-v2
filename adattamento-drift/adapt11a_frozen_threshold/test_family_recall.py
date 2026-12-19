import numpy as np
import pytest
from family_recall import family_rows


def test_family_support_and_absence_reconcile_to_the_original_confusion():
    trace = np.array(
        [(0, 0), (0, 0), (1, 1), (1, 1), (1, 2)],
        dtype=[("label", "u1"), ("family", "i2")],
    )
    prediction = np.array([True, False, True, False, True])
    confusion = {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    rows = family_rows(
        trace, prediction, ["normal", "first", "second", "absent"], confusion
    )
    assert [(r["attacks"], r["tp"], r["fn"], r["recall"]) for r in rows] == [
        (2, 1, 1, 0.5),
        (1, 1, 0, 1.0),
        (0, 0, 0, None),
    ]
    assert rows[-1]["status"] == "family_absent"
    with pytest.raises(ValueError, match="does not reproduce"):
        family_rows(
            trace, prediction, ["normal", "first", "second"], confusion | {"fp": 0}
        )
    trace[-1]["family"] = 0
    with pytest.raises(ValueError, match="unrecognized family"):
        family_rows(trace, prediction, ["normal", "first", "second"], confusion)
