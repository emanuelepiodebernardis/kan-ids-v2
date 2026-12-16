import numpy as np
from diagnose_checkpoint import CAUSES, History, classify, outcome_counts
from reconcile import canonical_keys


def test_obstacles_are_exclusive_and_conflicts_are_also_counted_as_factors():
    keys = np.arange(8)
    history = History(8)
    arrived = History(8)
    history.add(
        np.array([1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]),
        np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1]),
        0,
    )
    history.add(np.array([3, 4, 5, 6, 7]), np.array([1, 1, 1, 0, 1]), 1)
    arrived.add(
        np.array([1, 1, 4, 4, 5, 5, 6, 6, 7, 7]),
        np.array([1, 1, 1, 1, 0, 1, 0, 0, 1, 1]),
        0,
    )
    arrived.add(np.array([4, 5, 6, 7]), np.array([1, 1, 0, 1]), 1)
    resident = (
        np.array([0, 0, 0, 0, 0, 1, 3, 0]),
        np.array([0, 0, 0, 0, 0, 2, 0, 3]),
        np.array([0, 0, 0, 0, 0, 2, 2, 2]),
    )
    cause, old, factors = classify(
        keys,
        np.ones(8, dtype=np.uint8),
        history,
        arrived,
        np.array([1]),
        {1: 1},
        resident,
        np.array([0, 0, 0, 0, 0, 0, 0, 1]),
        np.zeros(8),
    )
    assert tuple(CAUSES[i] for i in cause) == CAUSES[:-1]
    outcome = outcome_counts(np.ones(8, dtype=bool), cause, old, factors)
    assert outcome["errors"] == 8
    assert outcome["factor_opportunity"] == 5
    assert outcome["factor_pending_closes_support_gap"] == 1
    assert outcome["factor_past_label_conflict"] == 1
    assert outcome["factor_resident_label_conflict"] == 1
    assert outcome["historical_resident_conflict"] == 1
    assert outcome["historical_resident_insufficient"] == 0
    assert outcome["opportunity_cause_conflict"] == 1
    assert outcome["opportunity_cause_delay"] == 0
    assert (
        sum(
            value
            for key, value in outcome.items()
            if key.startswith("opportunity_cause_")
        )
        == 5
    )
    assert outcome["factor_observed_live_corrects"] == 1
    assert outcome["cause_indeterminate"] == 0


def test_three_preceding_ids_in_one_block_still_lack_support():
    earlier = History(1)
    earlier.add(np.array([0, 0, 0]), np.array([0, 0, 1]), 0)
    assert not earlier.support(np.array([0]))[0]
    assert earlier.conflict(np.array([0]))[0]
    assert earlier.minimum_errors == 1
    earlier.add(np.array([0]), np.array([1]), 1)
    assert earlier.support(np.array([0]))[0]
    assert earlier.minimum_errors == 2


def test_finite_input_keys_join_signed_zero_and_distinguish_nonzero():
    x = np.zeros((3, 8), dtype=np.float32)
    x[1, 0] = -0.0
    x[2, 0] = 0.125
    keys = canonical_keys(x)
    assert keys[0] == keys[1]
    assert keys[1] != keys[2]
