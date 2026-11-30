"""Check quartile boundaries, causal memory and the paired pilot gate."""

import numpy as np
import pytest
import run_pilot as pilot
from adapt06_prospective_gate.core import MemoryEntry

primary = pilot.primary


def test_linear_quartiles_collapse_equal_edges_and_assign_boundary_up():
    a = np.full((4, 8), 10, dtype=np.float32)
    a[:, 0] = (0, 0, 0, 8)
    edges = pilot.estimate_edges(a)
    np.testing.assert_array_equal(edges[0], [0.0, 2.0])
    for edge in edges[1:]:
        np.testing.assert_array_equal(edge, [10.0])
    values = np.array([[0.0, *([9] * 7)], [2.0, *([10] * 7)], [100.0, *([11] * 7)]])
    assert pilot.band_keys(values, edges) == (
        (1, *([0] * 7)),
        (2, *([1] * 7)),
        (2, *([1] * 7)),
    )
    assert all(edge.dtype == np.float64 for edge in edges)


def entry(index, block, label, source="fit"):
    return MemoryEntry(np.zeros(8), label, block, index, source)


def test_lookup_needs_three_distinct_ids_two_blocks_and_unanimity():
    entries = [
        entry(1, 0, 1),
        entry(2, 0, 1),
        entry(3, 1, 1),
        entry(4, 0, 0),
        entry(5, 1, 1),
        entry(6, 0, 1),
        entry(7, 0, 1),
        entry(8, 0, 1),
    ]
    keys = (
        "eligible",
        "eligible",
        "eligible",
        "conflict",
        "conflict",
        "one_block",
        "one_block",
        "one_block",
    )
    result = pilot.build_lookup(entries, keys, 3)
    assert result.labels == {"eligible": 1}
    assert result.conflicts == {"conflict"}


@pytest.mark.parametrize(
    "bad", [entry(1, 0, 1), entry(2, 2, 1), entry(3, 0, 1, "control")]
)
def test_lookup_rejects_duplicate_future_and_control(bad):
    with pytest.raises(ValueError, match="duplicate, non-FIT or unarrived"):
        pilot.build_lookup([entry(1, 0, 1), bad], ("same", "same"), 3)


def test_exact_lookup_uses_the_legacy_rule():
    entries = [entry(1, 0, 1), entry(2, 1, 1), entry(3, 1, 1)]
    keys = [pilot.vector_digest(item.features) for item in entries]
    assert pilot.build_lookup(entries, keys, 3).labels == primary.admissible(entries, 3)


def test_common_schedule_and_fixed_warmup_keep_delay_and_partial_block(monkeypatch):
    monkeypatch.setattr(primary, "BLOCK_SIZE", 400)
    monkeypatch.setattr(primary, "WARMUP", 2)
    size = 1699
    x = np.zeros((size, 8), dtype=np.float32)
    x[:, 0] = np.arange(size)
    y = np.ones(size, dtype=np.uint8)
    for block in (0, 1):
        control, _ = primary.schedule(400, 60, block)
        y[block * 400 + control] = 0
    data = primary.Capture(
        x,
        y,
        np.arange(size, dtype=np.int64),
        np.zeros(size, dtype=np.int16),
        ("Malicious:example",),
        (0, 0),
    )
    edges = tuple(np.array([10_000.0]) for _ in range(8))

    def predict(rows):
        return np.zeros(len(rows), dtype=bool)

    blocks, feedback, totals, seen, digest = pilot.replay(data, "60-1", predict, edges)
    old_summary, old_blocks, _, _, old_feedback, _ = primary.replay_capture(
        "60-1", data, predict
    )
    assert [row["rows"] for row in blocks] == [400, 400, 99]
    assert [row["bands_live_tp"] for row in blocks] == [0, 400, 99]
    assert [row["bands_fixed_tp"] for row in blocks] == [0, 0, 0]
    assert [row["exact_live_tp"] for row in blocks] == [
        row["metrics"]["live_tp"] for row in old_blocks
    ]
    assert feedback[-1]["fit_requests"] == feedback[-1]["control_requests"] == 0
    assert digest == old_summary["requested_id_role_sequence_sha256"]
    for current, old in zip(feedback, old_feedback, strict=True):
        assert current == {key: old[key] for key in current}
    policies, pairs = pilot.summarize(totals, seen)
    assert all(row["fpr"] is None and row["attacks"] == 899 for row in policies)
    assert all(
        row["delta_tp"] == 499 and row["delta_fp"] == 0 and row["favorable"]
        for row in pairs
    )


def test_pair_counts_separate_corrections_and_new_errors():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    new = np.array([1, 1, 0, 0, 0, 1, 1], dtype=bool)
    old = np.array([0, 0, 1, 1, 1, 0, 1], dtype=bool)
    assert pilot.compare(y, new, old) == {
        "attacks_recovered": 2,
        "attacks_lost": 1,
        "false_alarms_corrected": 2,
        "false_alarms_added": 1,
        "delta_tp": 1,
        "delta_fp": -1,
        "changed_rows": 6,
    }


@pytest.mark.parametrize(
    ("primary_result", "expected_calls"),
    [("PASS", ["60-1"]), ("BLOCKED", ["60-1", "9-1"])],
)
def test_preflight_only_consults_the_reserve_after_structural_block(
    tmp_path, monkeypatch, primary_result, expected_calls
):
    pilot.log_path(tmp_path, "9-1").touch()
    calls = []

    def inspect(path):
        scenario = path.stem.removeprefix("iot23-")
        calls.append(scenario)
        return {"status": primary_result if scenario == "60-1" else "PASS"}

    monkeypatch.setattr(pilot, "inspect", inspect)
    assert pilot.preflight(tmp_path, tmp_path / "preflight.json", "synthetic", {}) == 0
    assert calls == expected_calls


def test_incomplete_transport_does_not_trigger_the_reserve(tmp_path):
    pilot.log_path(tmp_path, "60-1").write_bytes(b"#fields broken\n")
    pilot.log_path(tmp_path, "9-1").touch()
    out = tmp_path / "preflight.json"
    with pytest.raises(ValueError, match="transport completeness"):
        pilot.preflight(tmp_path, out, "synthetic", {})
    assert not out.exists()
