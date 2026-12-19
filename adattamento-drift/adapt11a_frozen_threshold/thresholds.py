"""Deterministic low-FPR diagnostics and delayed threshold maintenance."""

from collections import deque
from fractions import Fraction

import numpy as np

FIRST = 20
WINDOW = 20
MIN_NORMAL = 100
CAPS = tuple(map(Fraction, ("0.001", "0.005", "0.01", "0.05")))
PRIMARY = CAPS[2]
SEGMENTS = {
    "intero": (20, 354),
    "57–269": (57, 269),
    "62–272": (62, 272),
    "270–275": (270, 275),
    "273–354": (273, 354),
}


def cap_count(normals, cap):
    return normals * cap.numerator // cap.denominator


def counts(y, alarm):
    tp = int(np.count_nonzero(y & alarm))
    fp = int(np.count_nonzero(~y & alarm))
    attacks = int(np.count_nonzero(y))
    return tp, fp, attacks - tp, len(y) - attacks - fp


def roc_steps(scores, labels):
    """All deterministic score-group boundaries, ordered by thresholds."""
    order = np.argsort(scores)[::-1]
    scores, labels = scores[order], labels[order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True]) + 1
    tp = np.r_[0, np.cumsum(labels, dtype=np.int64)[ends - 1]]
    fp = np.r_[0, ends] - tp
    # Threshold at the next excluded score, with a sentinel below the minimum.
    thresholds = np.r_[scores[np.r_[0, ends[:-1]]], np.nextafter(scores[-1], -np.inf)]
    return tp, fp, thresholds


def best_index(tp, fp, normals, cap):
    last = np.searchsorted(fp, cap_count(normals, cap), side="right") - 1
    return int(np.searchsorted(tp, tp[last], side="left"))


def low_frontier(tp, fp, normals):
    """Maximum achieved TP at each distinct FP through 5%, without interpolation."""
    cutoff = np.searchsorted(fp, cap_count(normals, CAPS[-1]), side="right")
    fp, tp = fp[:cutoff], tp[:cutoff]
    final = np.r_[fp[1:] != fp[:-1], True]
    # Keep the no-alarm point even when other thresholds have FPR zero.
    return zip(np.r_[0, fp[final]], np.r_[0, tp[final]], strict=True)


def causal_thresholds(control, threshold_b):
    """Each control entry is (number of queries, confirmed benign scores)."""
    history = deque(maxlen=WINDOW)
    threshold = threshold_b
    calibrated = False
    for block in range(len(control)):
        if block >= 2:
            history.append(control[block - 2])
        normals = sum(len(scores) for _, scores in history)
        previous = threshold
        if normals >= MIN_NORMAL:
            scores = np.concatenate([scores for _, scores in history])
            allowed = cap_count(normals, PRIMARY)
            threshold = float(
                np.partition(scores, normals - 1 - allowed)[normals - 1 - allowed]
            )
            fp = int(np.count_nonzero(scores > threshold))
            if fp > allowed:
                raise ValueError(f"calibration FPR cap exceeded at {block}")
            calibrated = True
            status = "calibrated"
        else:
            fp = None
            status = "retain_last" if calibrated else "retain_b"
        yield {
            "block": block,
            "first_source_block": max(0, block - 21) if history else None,
            "last_source_block": block - 2 if history else None,
            "usable_control": sum(n for n, _ in history),
            "usable_normals": normals,
            "calibration_fp": fp,
            "status": status,
            "threshold": threshold,
            "threshold_changed": threshold != previous,
        }
