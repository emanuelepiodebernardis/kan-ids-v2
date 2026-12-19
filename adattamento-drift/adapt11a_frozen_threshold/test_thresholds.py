from fractions import Fraction

import numpy as np
from thresholds import CAPS, best_index, cap_count, causal_thresholds, counts, roc_steps


def test_tied_positives_cannot_be_separated_from_disallowed_negative():
    score = np.array([3.0, 3.0, 2.0, 1.0])
    y = np.array([True, False, True, False])
    tp, fp, thresholds = roc_steps(score, y)
    at_zero = best_index(tp, fp, 2, Fraction(0))
    at_half = best_index(tp, fp, 2, Fraction(1, 2))
    assert (tp[at_zero], fp[at_zero], thresholds[at_zero]) == (0, 0, 3)
    assert (tp[at_half], fp[at_half], thresholds[at_half]) == (2, 1, 1)


def test_discrete_optima_match_brute_force_with_ties():
    rng = np.random.default_rng(42)
    for _ in range(12):
        score = rng.integers(0, 80, 320).astype(float)
        y = rng.random(320) < 0.35
        normals = int((~y).sum())
        tp, fp, thresholds = roc_steps(score, y)
        for cap in CAPS:
            index = best_index(tp, fp, normals, cap)
            choices = [counts(y, score > t) for t in thresholds]
            expected = max(
                ((a, -b) for a, b, _, _ in choices if b <= cap_count(normals, cap)),
            )
            assert (tp[index], -fp[index]) == expected


def test_delay_insufficient_support_ties_and_window_expiry():
    control = [(25, np.empty(0)) for _ in range(25)]
    for block in (0, 1, 2, 3):
        control[block] = (25, np.full(25, float(block + 1)))
    states = list(causal_thresholds(control, 9.0))
    assert states[4]["status"] == "retain_b"
    assert states[4]["usable_normals"] == 75
    assert (states[5]["status"], states[5]["usable_normals"]) == ("calibrated", 100)
    assert (states[5]["threshold"], states[5]["calibration_fp"]) == (4.0, 0)
    assert (states[21]["first_source_block"], states[21]["last_source_block"]) == (
        0,
        19,
    )
    assert (states[22]["status"], states[22]["threshold"]) == ("retain_last", 4.0)
    altered = list(control)
    altered[4] = (25, np.full(25, 100.0))
    new = list(causal_thresholds(altered, 9.0))
    assert new[:6] == states[:6]
    assert new[6]["threshold"] == 100.0


def test_normal_order_statistic_at_the_exact_one_percent_boundary():
    scores = np.arange(100, dtype=float)
    states = list(
        causal_thresholds(
            [(25, s) for s in np.split(scores, 4)] + [(0, np.empty(0))] * 2, 999.0
        )
    )
    assert states[-1]["calibration_fp"] == 1
    assert states[-1]["threshold"] == 98.0
    assert cap_count(99, CAPS[2]) == 0
    assert cap_count(100, CAPS[2]) == 1


def test_missing_class_keeps_operating_counts_and_leaves_roc_indeterminate():
    from run import comparison_row

    confusion = (3, 0, 1, 0)
    baseline = dict.fromkeys(("Frozen/B", "Fixed", "Live"), confusion)
    actual = comparison_row(42, "segment", "Soglia causale", confusion, baseline)
    assert (actual["tp"], actual["fn"], actual["attacks"], actual["benign"]) == (
        3,
        1,
        4,
        0,
    )
    assert actual["recall"] == 0.75
    assert actual["fpr"] is None
    unavailable = comparison_row(
        42, "segment", "ROC retrospettiva", None, baseline, cap=1
    )
    assert unavailable["status"] == "class_absent"
    assert (unavailable["attacks"], unavailable["benign"]) == (4, 0)
    assert "tp" not in unavailable
