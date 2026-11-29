"""Test causal availability and the interpretation of an unchanged prediction."""

from types import SimpleNamespace

import diagnose
import numpy as np
import pytest
from adapt06_prospective_gate.core import MemoryEntry
from diagnose import COUNTS, diagnose_capture, error_evidence, restore_predictor

primary = diagnose.primary


@pytest.mark.parametrize(
    ("arrived", "observations", "live", "fixed", "state"),
    [
        (set(), [], None, None, "no_fit_arrived"),
        ({1}, [], None, 0, "arrived_not_resident"),
        ({0, 1}, [(0, 0), (0, 0), (0, 0)], None, None, "resident_insufficient"),
        ({0, 1}, [(0, 0), (0, 1), (1, 1)], None, None, "resident_conflict"),
        ({0, 1}, [(0, 0), (0, 0), (0, 1)], 0, None, "live_confirms"),
        ({1}, [(1, 0), (1, 1), (1, 1)], 1, 1, "live_corrects"),
    ],
)
def test_distinguishes_residence_support_conflict_and_actual_confirmation(
    arrived, observations, live, fixed, state
):
    entries = [
        MemoryEntry(np.array([1.0]), label, block, i, "fit")
        for i, (label, block) in enumerate(observations)
    ]
    counts = error_evidence(arrived, entries, live, fixed, truth=1)
    assert counts[state] == 1
    assert all(type(counts[field]) is int for field in COUNTS)
    assert counts["fit_arrived"] == bool(arrived)
    assert counts["fit_resident"] == bool(entries)
    assert counts["fit_eligible"] == (live is not None)
    assert counts["fixed_confirms"] == (fixed == 0)


def test_label_arrival_respects_prediction_order_and_excludes_control(monkeypatch):
    def schedule(*_):
        return np.array([0]), np.array([1, 2, 3])

    monkeypatch.setattr(primary, "BLOCK_SIZE", 4)
    monkeypatch.setattr(primary, "WARMUP", 2)
    monkeypatch.setattr(primary, "schedule", schedule)
    features = np.array(
        [[4, 1, 1, 2], [4, 1, 1, 2], [1, 2, 2, 2], [1, 2, 2, 2], [4, 2, 2, 2]]
    )
    labels = np.array(
        [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
    )
    data = SimpleNamespace(
        features=np.repeat(features.reshape(-1, 1), 8, axis=1),
        labels=labels.ravel(),
        types=labels.ravel(),
        row_ids=np.arange(20),
        names=("normal", "attack"),
        cuts=(0, 0),
    )

    def predict(x):
        return np.zeros(len(x), dtype=bool)

    summary, blocks, _, _, feedback, types = primary.replay_capture(
        "35-1", data, predict
    )

    def fields(row):
        return {key: "" if value is None else str(value) for key, value in row.items()}

    saved_blocks = {row["block"]: fields({**row, **row["metrics"]}) for row in blocks}
    saved_feedback = {row["block"]: fields(row) for row in feedback}
    saved_types = {row["type"]: fields(row) for row in types}
    rows = diagnose_capture(
        "35-1", data, predict, saved_blocks, saved_feedback, saved_types, summary
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["errors"] == 3
    assert row["no_fit_arrived"] == 1  # Key 4 had CONTROL labels only.
    assert (
        row["resident_insufficient"] == 1
    )  # Only the labels from block 0 are usable in block 2.
    assert (
        row["live_confirms"] == 1
    )  # The concordant labels from block 1 can first act in block 3.
    assert row["fixed_confirms"] == 0
    saved_feedback[3]["fit_ids_after_arrival_sha256"] = "altered"
    with pytest.raises(ValueError, match="fit_ids_after_arrival_sha256 differs"):
        diagnose_capture(
            "35-1", data, predict, saved_blocks, saved_feedback, saved_types, summary
        )


def test_restore_saved_head_preserves_predictions_and_threshold(tmp_path):
    transform = primary.Trasformazione(np.array([[0.0], [1.0], [2.0], [4.0]]))
    features = np.array([[0.0], [1.0], [2.0], [4.0]])
    model = primary.ModelloKAN(transform(features), np.array([0, 0, 1, 1]), 42)
    scores = model.punteggio(transform(features))
    threshold = float(scores[1])
    path = tmp_path / "ab.npz"
    np.savez_compressed(
        path,
        mean=transform.media,
        scale=transform.scala,
        lo=model.lo,
        hi=model.hi,
        knots=model.nodi,
        theta=model.theta,
        head=model.parametri(),
        threshold=threshold,
    )
    np.testing.assert_array_equal(
        restore_predictor(path, threshold)(features), scores > threshold
    )
    with pytest.raises(ValueError, match="archived threshold differs"):
        restore_predictor(path, threshold + 1)
