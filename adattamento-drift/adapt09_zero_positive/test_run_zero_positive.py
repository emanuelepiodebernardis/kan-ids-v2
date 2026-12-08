"""Verify grouping changes and same-observation attribution before replay."""

import numpy as np
import pytest
import run_zero_positive as pilot


@pytest.mark.parametrize("column", [1, 2, 3, 6, 7])
def test_zero_and_positive_differ_only_in_targeted_coordinate(column):
    edges, zero_cols = pilot.load_edges(pilot.REFERENCE / "QUARTILES.json")
    features = np.zeros((2, 8), dtype=np.float32)
    features[1, column] = np.nextafter(np.float32(0), np.float32(1))
    original, modified = pilot.paired_keys(features, edges, zero_cols)
    assert original[0] == original[1]
    assert [i for i in range(8) if modified[0][i] != modified[1][i]] == [column]
    assert (modified[0][column], modified[1][column]) == (0, 1)


def test_unmodified_columns_keep_boundaries_and_original_encoding():
    edges, zero_cols = pilot.load_edges(pilot.REFERENCE / "QUARTILES.json")
    features = np.zeros((4, 8), dtype=np.float32)
    for column in (0, 4, 5):
        edge = np.float32(edges[column][0])
        features[:, column] = (0, np.nextafter(edge, np.float32(0)), edge, edge * 100)
    original, modified = pilot.paired_keys(features, edges, zero_cols)
    assert original == pilot.legacy.band_keys(features, edges)
    assert (
        np.asarray(original)[:, [0, 4, 5]].tolist()
        == np.asarray(modified)[:, [0, 4, 5]].tolist()
    )


def test_attribution_counts_retention_and_changes_elsewhere_by_the_same_flows():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    base = np.array([0, 0, 0, 1, 0, 0, 0, 1], dtype=bool)
    original = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=bool)
    current = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
    assert pilot.attribution(labels, base, original, current) == {
        "original_attacks_recovered": 2,
        "original_recoveries_retained": 1,
        "original_recoveries_dropped": 1,
        "original_false_alarms_added": 2,
        "original_false_alarms_retained": 1,
        "original_false_alarms_removed": 1,
        "elsewhere_attacks_recovered": 1,
        "elsewhere_attacks_lost": 1,
        "elsewhere_false_alarms_corrected": 1,
        "elsewhere_false_alarms_added": 1,
        "elsewhere_changed_rows": 4,
    }


def test_attribution_refuses_unexpected_original_alert_removal():
    with pytest.raises(ValueError, match="removes Frozen/B alerts"):
        pilot.attribution(
            np.array([1]), np.array([True]), np.array([False]), np.array([True])
        )
