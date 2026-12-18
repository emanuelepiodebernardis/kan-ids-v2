import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from compare_extension import main as compare_extension
from diagnose_checkpoint import (
    CAUSES,
    History,
    checked_boundaries,
    classify,
    keyed_rates,
    load_reconciliation,
    outcome_counts,
)
from reconcile import TRACE_FIELDS, canonical_keys, checked_file, pilot, trace_directory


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


@pytest.fixture
def boundary_trace(monkeypatch):
    monkeypatch.setattr(pilot, "BLOCK_SIZE", 2)
    trace = np.zeros(43, dtype=TRACE_FIELDS)
    trace["row_id"] = np.arange(100, 143)
    trace["block"] = np.arange(43) // 2
    trace["score"][:3] = [np.nextafter(1.0, -np.inf), 1.0, np.nextafter(1.0, np.inf)]
    trace["base"][2] = 1
    trace["fixed"][:40] = -1
    trace["live"][:40] = -1
    trace["fit_requested"][[36, 38]] = True
    fit = {"offsets": np.array([0] * 21 + [1, 1]), "row_ids": np.array([136])}
    stream = {
        "rows": 43,
        "blocks": 22,
        "evaluated_blocks": 2,
        "threshold": 1.0,
        "provenance": {"threshold_b": 1.0},
        "names": ["normal"],
    }
    return trace, fit, stream


def test_accepts_exact_threshold_and_first_usable_fit_and_final_partial_block(
    boundary_trace,
):
    trace, fit, stream = boundary_trace
    bounds, offsets, positions = checked_boundaries(trace, fit, stream)
    assert tuple(bounds[-3:]) == (40, 42, 43)
    assert positions.tolist() == [36]
    assert offsets[20:23].tolist() == [0, 1, 1]


@pytest.mark.parametrize(
    ("field", "index", "value", "message"),
    [
        ("base", 1, 1, "strict score threshold"),
        ("live", 39, 0, "warm-up frontier"),
        ("live", 40, 1, "warm-up frontier"),
        ("fit_requested", 36, False, "without a FIT request"),
        ("block", 42, 22, "block coverage"),
    ],
)
def test_rejects_bad_trace_frontiers(boundary_trace, field, index, value, message):
    trace, fit, stream = boundary_trace
    trace[field][index] = value
    with pytest.raises(ValueError, match=message):
        checked_boundaries(trace, fit, stream)


def test_rejects_fit_from_k_minus_1_even_with_a_fit_request(boundary_trace):
    trace, fit, stream = boundary_trace
    fit["row_ids"][0] = 138
    with pytest.raises(ValueError, match="before arrival"):
        checked_boundaries(trace, fit, stream)


def test_flow_and_equal_key_rates_use_distinct_denominators():
    trace = np.zeros(4, dtype=TRACE_FIELDS)
    trace["block"] = 20
    trace["base"] = [1, 1, 1, 0]
    trace["live"] = [0, 0, 0, 1]
    keys = np.array([0, 0, 0, 1])
    results = keyed_rates(trace, keys, None, include_all=True)
    cells = {(r["label"], r["policy"]): r for r in results}
    assert cells[0, "base"]["error_rate_by_row"] == 0.75
    assert cells[0, "live"]["error_rate_by_row"] == 0.25
    for arm in ("base", "live"):
        assert cells[0, arm]["mean_error_rate_by_key"] == 0.5
        assert cells[0, arm]["keys"] == 2
        assert cells[1, arm]["mean_error_rate_by_key"] is None


def test_reconciliation_checks_every_policy_for_the_requested_seed(tmp_path):
    table = tmp_path / "RECONCILIATION.csv"
    payload = b"dataset,seed,policy,status\nton,43,base,MATCH\nton,43,fixed,MATCH\nton,43,live,MATCH\n"
    table.write_bytes(payload)
    manifest = tmp_path / "RECONCILIATION_MANIFEST.json"
    metadata = {
        "status": "PASS",
        "streams": [{"dataset": "ton", "seed": 43}],
        "table_sha256": hashlib.sha256(payload).hexdigest(),
    }
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    _, streams, rows = load_reconciliation(tmp_path, (("ton", 43),))
    assert len(rows) == 3
    assert trace_directory(streams[0]["dataset"], streams[0]["seed"]) == "ton-seed43"
    assert trace_directory("ton", 42) == "ton"
    altered = payload.replace(b"fixed,MATCH", b"fixed,FAIL")
    table.write_bytes(altered)
    metadata["table_sha256"] = hashlib.sha256(altered).hexdigest()
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks an agreed case or policy"):
        load_reconciliation(tmp_path, (("ton", 43),))


def test_published_comparisons_reproduce_from_linked_manifests(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parent
    delivery = root / "estensione"
    recon_file = delivery / "RECONCILIATION_MANIFEST.json"
    diagnostic_file = delivery / "DIAGNOSTIC_MANIFEST.json"
    reconciliation = json.loads(recon_file.read_bytes())
    diagnostic = json.loads(diagnostic_file.read_bytes())
    published = json.loads((delivery / "COMPARISON_MANIFEST.json").read_bytes())

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert sha(delivery / "RECONCILIATION.csv") == reconciliation["table_sha256"]
    assert sha(recon_file) == diagnostic["reconciliation_manifest_sha256"]
    checkpoint = root / "risultati" / recon_file.name
    assert sha(checkpoint) == diagnostic["checkpoint_reconciliation_manifest_sha256"]
    assert sha(diagnostic_file) == published["diagnostic_manifest_sha256"]
    for name, metadata in diagnostic["files"].items():
        checked_file(delivery / name, metadata)

    out = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_extension.py", "--diagnostic", str(delivery), "--out", str(out)],
    )
    compare_extension()
    assert set(published["files"]) == {
        "CONFRONTO_PER_FLUSSO.csv",
        "CONFRONTO_PER_CHIAVE.csv",
    }
    for name, metadata in published["files"].items():
        checked_file(delivery / name, metadata)
        checked_file(out / name, metadata)
