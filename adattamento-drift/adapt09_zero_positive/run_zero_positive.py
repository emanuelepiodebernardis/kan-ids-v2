"""Compare zero/positive memory to ADAPT-08 on the same saved 52-1 state."""

import argparse
import hashlib
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
ADAPT08 = HERE.parent / "adapt08_quartile_memory"
sys.path[:0] = [str(ADAPT08), str(HERE.parent / "adapt07_error_diagnosis")]

import run_pilot as legacy
from diagnose import check_row, read_csv, restore_predictor

primary = legacy.primary
BASE = "6eb0c92423f218a518e183f620dd24cc96d13d14"
PROTOCOL = "3035b7fab92c2fa9a81415644d68e24d3f02fb90"
REFERENCE = ADAPT08 / "delivery_52_1"
PREFLIGHT = HERE.parent / "adapt08_capture_screening/delivery/PREFLIGHT.json"
ARMS = ("frozen", "original_live", "zero_fixed", "zero_live")
EVENTS = (
    "attacks_recovered",
    "attacks_lost",
    "false_alarms_corrected",
    "false_alarms_added",
)
PAIR_METRICS = (*EVENTS, "delta_tp", "delta_fp", "changed_rows")
ZERO_FIELDS = ("orig_bytes", "resp_bytes", "missed_bytes", "resp_pkts", "resp_ip_bytes")
ATTRIBUTION_FIELDS = (
    "original_attacks_recovered",
    "original_recoveries_retained",
    "original_recoveries_dropped",
    "original_false_alarms_added",
    "original_false_alarms_retained",
    "original_false_alarms_removed",
    *(f"elsewhere_{field}" for field in (*EVENTS, "changed_rows")),
)


def checked_sources():
    commit, sources = legacy.check_commit()
    git = primary.git
    if (
        git("merge-base", BASE, PROTOCOL) != BASE
        or git("merge-base", PROTOCOL, commit) != PROTOCOL
    ):
        raise ValueError("approved merge and protocol must precede the execution")
    for path, ref in (
        (Path(__file__), commit),
        (HERE / "PROTOCOL.md", PROTOCOL),
        (ADAPT08 / "run_pilot.py", BASE),
        (REFERENCE / "MANIFEST.json", BASE),
        (PREFLIGHT, BASE),
        (HERE.parent / "adapt07_error_diagnosis/diagnose.py", BASE),
    ):
        rel = path.relative_to(primary.REPO).as_posix()
        if git("hash-object", rel) != git("rev-parse", f"{ref}:{rel}"):
            raise ValueError(f"source differs from committed file: {rel}")
        sources[rel] = legacy.source.sha256(path)
    return commit, sources


def checked_reference(root):
    manifest = json.loads((REFERENCE / "MANIFEST.json").read_bytes())
    if (
        manifest["status"] != "PASS"
        or manifest["scenario"] != "52-1"
        or manifest["seed"] != 42
    ):
        raise ValueError("wrong archived reference")
    for name in (
        "AB.npz",
        "QUARTILES.json",
        "BLOCKS.csv",
        "FEEDBACK.csv",
        "RESULTS.csv",
        "PAIRS.csv",
    ):
        path = REFERENCE / name
        archived = manifest["files"][name]
        if (
            path.stat().st_size != archived["bytes"]
            or legacy.source.sha256(path) != archived["sha256"]
        ):
            raise ValueError(f"archived product differs: {name}")
    scenario, record, log = legacy.checked_input(root, PREFLIGHT)
    if scenario != "52-1" or any(
        record[key] != manifest["input"][key] for key in ("file", "bytes", "sha256")
    ):
        raise ValueError("input differs from ADAPT-08")
    if legacy.source.sha256(PREFLIGHT) != manifest["preflight_sha256"]:
        raise ValueError("preflight differs from ADAPT-08")
    return manifest, record, log


def load_edges(path):
    quartiles = json.loads(path.read_bytes())
    names = tuple(field.decode("ascii") for field in legacy.source.FEATURES)
    if tuple(quartiles) != names:
        raise ValueError("archived quartile order differs")
    edges = tuple(
        np.asarray(quartiles[name]["edges"], dtype=np.float64) for name in names
    )
    zero_columns = tuple(
        i for i, boundaries in enumerate(edges) if boundaries.tolist() == [0.0]
    )
    if tuple(names[i] for i in zero_columns) != ZERO_FIELDS:
        raise ValueError("unexpected collapsed columns in the archived quartiles")
    return edges, zero_columns


def paired_keys(features, edges, zero_columns):
    original = np.column_stack(
        [
            np.searchsorted(boundaries, features[:, i], side="right")
            for i, boundaries in enumerate(edges)
        ]
    )
    modified = original.copy()
    modified[:, zero_columns] = features[:, zero_columns] > 0
    return tuple(map(tuple, original.tolist())), tuple(map(tuple, modified.tolist()))


def attribution(labels, frozen, original, candidate):
    original_add = original & ~frozen
    if np.any(frozen & ~original):
        raise ValueError(
            "archived original policy unexpectedly removes Frozen/B alerts"
        )
    attack = labels == 1
    retained = original_add & candidate
    result = {
        "original_attacks_recovered": int((original_add & attack).sum()),
        "original_recoveries_retained": int((retained & attack).sum()),
        "original_false_alarms_added": int((original_add & ~attack).sum()),
        "original_false_alarms_retained": int((retained & ~attack).sum()),
    }
    result["original_recoveries_dropped"] = (
        result["original_attacks_recovered"] - result["original_recoveries_retained"]
    )
    result["original_false_alarms_removed"] = (
        result["original_false_alarms_added"] - result["original_false_alarms_retained"]
    )
    elsewhere = ~original_add
    comparison = legacy.compare(
        labels[elsewhere], candidate[elsewhere], frozen[elsewhere]
    )
    result.update(
        {f"elsewhere_{event}": comparison[event] for event in (*EVENTS, "changed_rows")}
    )
    if int(np.count_nonzero(candidate != original)) != (
        result["original_recoveries_dropped"]
        + result["original_false_alarms_removed"]
        + result["elsewhere_changed_rows"]
    ):
        raise AssertionError("same-flow attribution does not close")
    return result


def measure(block, labels, predictions, archived):
    metrics = {
        "rows": len(labels),
        "attacks": int(labels.sum()),
        "benign": int((labels == 0).sum()),
    }
    metrics.update(
        {
            f"{arm}_{name}": value
            for arm in ARMS
            for name, value in primary.confusion(labels, predictions[arm]).items()
        }
    )
    before = {name: metrics[name] for name in ("rows", "attacks", "benign")}
    for name in ("tp", "fp", "fn", "tn"):
        before[f"frozen_{name}"] = metrics[f"frozen_{name}"]
        before[f"bands_live_{name}"] = metrics[f"original_live_{name}"]
    archived_pair = legacy.compare(
        labels, predictions["original_live"], predictions["frozen"]
    )
    before.update({f"vs_frozen_{name}": value for name, value in archived_pair.items()})
    check_row(archived, before, f"archived predictions at block {block}")
    for control in ARMS[:-1]:
        paired = legacy.compare(labels, predictions["zero_live"], predictions[control])
        metrics.update(
            {f"vs_{control}_{name}": value for name, value in paired.items()}
        )
    metrics.update(
        attribution(
            labels,
            predictions["frozen"],
            predictions["original_live"],
            predictions["zero_live"],
        )
    )
    return metrics


def replay(data, predict, edges, zero_columns, archived_blocks, archived_feedback):
    memory = primary.ClassFifoMemory(primary.FIT_CAPACITY, primary.FIT_QUOTA)
    pending = np.empty(0, dtype=np.intp)
    requests = hashlib.sha256()
    blocks, totals = [], Counter()
    fixed = None
    starts = range(data.cuts[1], len(data.labels), primary.BLOCK_SIZE)
    if len(starts) != len(archived_feedback) or len(starts) - primary.WARMUP != len(
        archived_blocks
    ):
        raise ValueError("block counts differ from ADAPT-08")
    for block, start in enumerate(starts):
        stop = min(start + primary.BLOCK_SIZE, len(data.labels))
        entries = memory.copy_entries()
        latest = max((entry.observation_block for entry in entries), default=None)
        if latest is not None and latest > block - 2:
            raise AssertionError("future label in FIT")
        if block >= primary.WARMUP:
            vectors = np.array([entry.features for entry in entries]).reshape(
                -1, legacy.FEATURE_COUNT
            )
            old_mem, new_mem = paired_keys(vectors, edges, zero_columns)
            old = legacy.build_lookup(entries, old_mem, block)
            live = legacy.build_lookup(entries, new_mem, block)
            if block == primary.WARMUP:
                fixed = live
            features = data.features[start:stop]
            base = predict(features)
            old_keys, new_keys = paired_keys(features, edges, zero_columns)
            predictions = {"frozen": base}
            for arm, keys, lookup in (
                ("original_live", old_keys, old),
                ("zero_fixed", new_keys, fixed),
                ("zero_live", new_keys, live),
            ):
                predictions[arm], _ = legacy.apply_dictionary(base, keys, lookup.labels)
            metrics = measure(
                block, data.labels[start:stop], predictions, archived_blocks[block]
            )
            if block == primary.WARMUP and metrics["vs_zero_fixed_changed_rows"]:
                raise AssertionError("fixed and live disagree at the warm-up boundary")
            totals.update(metrics)
            blocks.append({"block": block, **metrics})

        control, fit = primary.schedule(stop - start, 52, block)
        for ids in (control, fit):
            requests.update(np.asarray([block, len(ids)], dtype="<i8").tobytes())
            requests.update(
                np.asarray(data.row_ids[start + ids], dtype="<i8").tobytes()
            )
        if block:
            memory.add_many(
                data.features[pending],
                data.labels[pending],
                block - 1,
                data.row_ids[pending],
                "fit",
                block,
            )
        pending = start + fit
        snapshot = np.asarray(sorted(memory.row_ids()), dtype="<i8")
        check_row(
            archived_feedback[block],
            {
                "rows": stop - start,
                "control_requests": len(control),
                "fit_requests": len(fit),
                "fit_size_at_start": len(entries),
                "fit_latest_observation_block_at_start": latest,
                "fit_size_at_end": len(snapshot),
                "fit_ids_after_arrival_sha256": hashlib.sha256(
                    snapshot.tobytes()
                ).hexdigest(),
            },
            f"archived feedback at block {block}",
        )
        if block and block % 200 == 0:
            print(f"52-1: verified through block {block}", flush=True)
    return blocks, totals, requests.hexdigest()


def summarize(totals, reference):
    attacks, benign = totals["attacks"], totals["benign"]
    results, paired = [], []
    for arm in ARMS:
        counts = {name: totals[f"{arm}_{name}"] for name in ("tp", "fp", "fn", "tn")}
        if (
            counts["tp"] + counts["fn"] != attacks
            or counts["fp"] + counts["tn"] != benign
        ):
            raise AssertionError("confusion counts do not match denominators")
        if arm in ("frozen", "original_live"):
            old_arm = "bands_live" if arm == "original_live" else arm
            check_row(
                reference[old_arm],
                {**counts, "attacks": attacks, "benign": benign},
                f"archived totals for {old_arm}",
            )
        results.append(
            {
                "policy": arm,
                **counts,
                "attacks": attacks,
                "benign": benign,
                "recall": counts["tp"] / attacks,
                "fpr": counts["fp"] / benign,
            }
        )
    for control in ARMS[:-1]:
        result = {field: totals[f"vs_{control}_{field}"] for field in PAIR_METRICS}
        for name in ("tp", "fp"):
            if (
                result[f"delta_{name}"]
                != totals[f"zero_live_{name}"] - totals[f"{control}_{name}"]
            ):
                raise AssertionError(f"unreconciled delta for {control}")
        paired.append(
            {
                "candidate": "zero_live",
                "control": control,
                **result,
                "favorable": result["delta_tp"] > 0 and result["delta_fp"] <= 0,
            }
        )
    same_flows = {field: totals[field] for field in ATTRIBUTION_FIELDS}
    if (
        same_flows["original_attacks_recovered"],
        same_flows["original_false_alarms_added"],
    ) != (196, 165):
        raise ValueError("original recovery and false alarm totals differ")
    return results, paired, same_flows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if any(os.environ.get(name) != "1" for name in primary.THREADS):
        raise ValueError("configure all four thread limits to 1 before running")
    commit, sources = checked_sources()
    manifest, record, log = checked_reference(args.root)
    threshold = manifest["base_initialization"]["threshold"]
    predict = restore_predictor(REFERENCE / "AB.npz", threshold)
    edges, zero_columns = load_edges(REFERENCE / "QUARTILES.json")
    archived_blocks, archived_feedback = (
        {int(row["block"]): row for row in read_csv(REFERENCE / file)}
        for file in ("BLOCKS.csv", "FEEDBACK.csv")
    )
    print("52-1: verified the saved ADAPT-08 inputs and state", flush=True)
    started = perf_counter()
    data = primary.load_capture(log, record["support"])
    load_seconds = perf_counter() - started
    started = perf_counter()
    blocks, totals, digest = replay(
        data, predict, edges, zero_columns, archived_blocks, archived_feedback
    )
    replay_seconds = perf_counter() - started
    if digest != manifest["requested_id_role_sequence_sha256"]:
        raise ValueError("request ID and role digest differs from ADAPT-08")
    reference = {row["policy"]: row for row in read_csv(REFERENCE / "RESULTS.csv")}
    results, pairs, same_flows = summarize(totals, reference)
    args.out.mkdir(parents=True)
    for name, rows in (
        ("RESULTS.csv", results),
        ("PAIRS.csv", pairs),
        ("BLOCKS.csv", blocks),
        ("ATTRIBUTION.csv", [same_flows]),
    ):
        primary.csv_write(args.out / name, tuple(rows[0]), rows)
    files = sorted(args.out.iterdir())
    primary.json_write(
        args.out / "MANIFEST.json",
        {
            "status": "PASS",
            "base_commit": BASE,
            "protocol_commit": PROTOCOL,
            "execution_commit": commit,
            "scenario": "52-1",
            "seed": manifest["seed"],
            "source_hashes": sources,
            "input": manifest["input"],
            "reference_execution_commit": manifest["execution_commit"],
            "reference_files": manifest["files"],
            "state_sha256": manifest["base_initialization"]["state_sha256"],
            "threshold": threshold,
            "zero_columns": list(ZERO_FIELDS),
            "evaluated_blocks": len(blocks),
            "verified_fit_snapshots": len(archived_feedback),
            "requested_id_role_sequence_sha256": digest,
            "requests": manifest["requests"],
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "threads": dict.fromkeys(primary.THREADS, 1),
            },
            "seconds": {"load": load_seconds, "replay": replay_seconds},
            "files": {
                path.name: {
                    "sha256": legacy.source.sha256(path),
                    "bytes": path.stat().st_size,
                }
                for path in files
            },
        },
    )
    print(
        f"PASS 52-1: {len(blocks)} paired blocks; Frozen/B and original bands reproduced",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
