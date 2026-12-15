"""Verify the committed pilot products without loading the capture."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

DELIVERY = Path(__file__).resolve().with_name("delivery")
DRIFT = DELIVERY.parents[1]
REFERENCE = DRIFT / "adapt08_quartile_memory" / "delivery_52_1"
CONTROLS = ("frozen", "original_live", "zero_fixed")
POLICIES = (*CONTROLS, "zero_live")
CONFUSION = ("tp", "fp", "fn", "tn")
EVENTS = (
    "attacks_recovered",
    "attacks_lost",
    "false_alarms_corrected",
    "false_alarms_added",
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_file(path, expected):
    payload = path.read_bytes()
    assert len(payload) == expected["bytes"], path
    assert hashlib.sha256(payload).hexdigest() == expected["sha256"], path


def test_manifest_matches_products_and_adapt08_reference():
    manifest = json.loads((DELIVERY / "MANIFEST.json").read_text(encoding="utf-8"))
    reference = json.loads((REFERENCE / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS"
    assert (manifest["scenario"], manifest["seed"]) == ("52-1", 42)
    assert manifest["reference_files"] == reference["files"]
    assert manifest["state_sha256"] == reference["base_initialization"]["state_sha256"]
    assert manifest["threshold"] == reference["base_initialization"]["threshold"]
    assert manifest["verified_fit_snapshots"] == reference["full_stream_blocks"] == 792
    assert manifest["evaluated_blocks"] == reference["evaluated_blocks"] == 772
    for field in ("requested_id_role_sequence_sha256", "requests"):
        assert manifest[field] == reference[field]
    assert set(manifest["files"]) == {
        "RESULTS.csv",
        "PAIRS.csv",
        "ATTRIBUTION.csv",
        "BLOCKS.csv",
    }
    for root, inventory in (
        (DELIVERY, manifest["files"]),
        (REFERENCE, reference["files"]),
    ):
        for name, expected in inventory.items():
            check_file(root / name, expected)
    for name, expected in manifest["source_hashes"].items():
        assert (
            hashlib.sha256((DRIFT.parent / name).read_bytes()).hexdigest() == expected
        ), name


@pytest.fixture(scope="module")
def blocks():
    return [
        {key: int(value) for key, value in row.items()}
        for row in read_csv(DELIVERY / "BLOCKS.csv")
    ]


def test_results_reconcile_with_blocks_and_published_baselines(blocks):
    reference = read_csv(REFERENCE / "BLOCKS.csv")
    assert [row["block"] for row in blocks] == list(range(20, 792))
    for block, old in zip(blocks, reference, strict=True):
        for field in ("block", "rows", "attacks", "benign"):
            assert block[field] == int(old[field]), (block["block"], field)
        assert block["rows"] == block["attacks"] + block["benign"]
        for policy, old_policy in (
            ("frozen", "frozen"),
            ("original_live", "bands_live"),
        ):
            for field in CONFUSION:
                assert block[f"{policy}_{field}"] == int(old[f"{old_policy}_{field}"])
        for policy in POLICIES:
            tp, fp, fn, tn = (block[f"{policy}_{field}"] for field in CONFUSION)
            assert min(tp, fp, fn, tn) >= 0
            assert tp + fn == block["attacks"]
            assert fp + tn == block["benign"]

    attacks = sum(block["attacks"] for block in blocks)
    benign = sum(block["benign"] for block in blocks)
    assert (attacks, benign) == (7_711_820, 730)
    results = read_csv(DELIVERY / "RESULTS.csv")
    assert [row["policy"] for row in results] == list(POLICIES)
    for row in results:
        assert (int(row["attacks"]), int(row["benign"])) == (attacks, benign)
        for field in CONFUSION:
            assert int(row[field]) == sum(
                block[f"{row['policy']}_{field}"] for block in blocks
            )
        assert float(row["recall"]) == pytest.approx(int(row["tp"]) / attacks)
        assert float(row["fpr"]) == pytest.approx(int(row["fp"]) / benign)


def test_pairwise_transitions_and_same_flow_attribution_close(blocks):
    pairs = read_csv(DELIVERY / "PAIRS.csv")
    assert [pair["control"] for pair in pairs] == list(CONTROLS)
    for pair in pairs:
        control = pair["control"]
        assert pair["candidate"] == "zero_live"
        for block in blocks:
            comparison = {
                key: block[f"vs_{control}_{key}"]
                for key in (*EVENTS, "delta_tp", "delta_fp", "changed_rows")
            }
            recovered, lost, corrected, added = (comparison[event] for event in EVENTS)
            assert min(recovered, lost, corrected, added) >= 0
            assert (
                comparison["delta_tp"]
                == recovered - lost
                == block["zero_live_tp"] - block[f"{control}_tp"]
            )
            assert (
                comparison["delta_fp"]
                == added - corrected
                == block["zero_live_fp"] - block[f"{control}_fp"]
            )
            assert comparison["changed_rows"] == recovered + lost + corrected + added
        for field in (*EVENTS, "delta_tp", "delta_fp", "changed_rows"):
            assert int(pair[field]) == sum(
                block[f"vs_{control}_{field}"] for block in blocks
            )
        favorable = int(pair["delta_tp"]) > 0 and int(pair["delta_fp"]) <= 0
        assert pair["favorable"] == str(favorable)

    for block, old in zip(blocks, read_csv(REFERENCE / "BLOCKS.csv"), strict=True):
        assert block["original_attacks_recovered"] == int(
            old["vs_frozen_attacks_recovered"]
        )
        assert block["original_false_alarms_added"] == int(
            old["vs_frozen_false_alarms_added"]
        )
        assert (
            block["original_recoveries_retained"] + block["original_recoveries_dropped"]
            == block["original_attacks_recovered"]
        )
        assert (
            block["original_false_alarms_retained"]
            + block["original_false_alarms_removed"]
            == block["original_false_alarms_added"]
        )
        assert block["elsewhere_changed_rows"] == sum(
            block[f"elsewhere_{event}"] for event in EVENTS
        )
        assert block["vs_original_live_changed_rows"] == (
            block["original_recoveries_dropped"]
            + block["original_false_alarms_removed"]
            + block["elsewhere_changed_rows"]
        )
        assert (
            block["vs_frozen_attacks_recovered"]
            == block["original_recoveries_retained"]
            + block["elsewhere_attacks_recovered"]
        )
        assert (
            block["vs_frozen_false_alarms_added"]
            == block["original_false_alarms_retained"]
            + block["elsewhere_false_alarms_added"]
        )
        for event in ("attacks_lost", "false_alarms_corrected"):
            assert block[f"vs_frozen_{event}"] == block[f"elsewhere_{event}"]

    (attribution,) = read_csv(DELIVERY / "ATTRIBUTION.csv")
    fields = {
        key
        for key in blocks[0]
        if key.startswith(
            (
                "original_attacks_",
                "original_recoveries_",
                "original_false_alarms_",
                "elsewhere_",
            )
        )
    }
    assert {key: int(value) for key, value in attribution.items()} == {
        key: sum(block[key] for block in blocks) for key in fields
    }
