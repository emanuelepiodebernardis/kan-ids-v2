"""Verify the frozen TON scores and compare retrospective and causal thresholds."""

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from thresholds import (
    CAPS,
    FIRST,
    SEGMENTS,
    best_index,
    causal_thresholds,
    counts,
    low_frontier,
    roc_steps,
)

HERE = Path(__file__).resolve().parent
DRIFT = HERE.parent
sys.path[:0] = [str(DRIFT), str(DRIFT / "adapt10_error_correctability")]

from adapt06i_recurring_feedback import pilot
from adapt06i_recurring_feedback import run as historical
from reconcile import TRACE_FIELDS, checked_file, trace_directory

PROTOCOL_SHA = "2b6e213da55943e480a0bc5d3a90783ccff715ab"
SEEDS = range(42, 47)
ARMS = {"Frozen/B": "base", "Fixed": "fixed", "Live": "live"}
METRICS = ("tp", "fp", "fn", "tn")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def admit_directory(directory, reference):
    name = "RECONCILIATION_MANIFEST.json"
    manifest = directory / name
    registered = DRIFT / "adapt10_error_correctability" / reference / name
    if manifest.read_bytes() != registered.read_bytes():
        raise ValueError(f"{reference}: ADAPT-10 manifest differs")
    data = historical.load_json(manifest)
    if data["status"] != "PASS":
        raise ValueError(f"{reference}: reconciliation lacks PASS")
    return {
        entry["seed"]: entry for entry in data["streams"] if entry["dataset"] == "ton"
    }


def reference_reports():
    root = DRIFT / "adapt06i_recurring_feedback"
    records = {}
    for folder, seeds in (("delivery", (42,)), ("ton_matrix", range(43, 47))):
        source = root / folder
        manifest = historical.load_json(source / "MANIFEST.json")
        path = source / "BLOCKS.csv"
        checked_file(path, manifest["files"][path.name])
        for row in read_csv(path):
            seed = int(row["seed"])
            if row["dataset"] == "ton" and seed in seeds:
                key = seed, int(row["block"])
                if key in records:
                    raise ValueError(f"duplicate historical block: {key}")
                records[key] = row
    if set(records) != set(itertools.product(SEEDS, range(FIRST, 355))):
        raise ValueError("06I reference block coverage differs")
    return records


def verify_case(seed, root, entry, report, reference):
    trace_path = root / trace_directory("ton", seed) / "TRACE.npy"
    trace_sha = checked_file(trace_path, entry["local_trace"]["TRACE.npy"])
    trace = np.load(trace_path, mmap_mode="r", allow_pickle=False)
    threshold = entry["threshold"]
    blocks = report["per_block"]
    if (
        trace.shape != (entry["rows"],)
        or trace.dtype != TRACE_FIELDS
        or report["dataset"] != "ton"
        or report["seed"] != seed
        or report["scope"] != "full"
        or report["rows_available"] != len(trace)
        or entry["blocks"] != len(blocks)
        or len(blocks) != 355
        or report["provenance"]["model_sha256"] != entry["provenance"]["model_sha256"]
        or report["requested_id_sequence_sha256"] != entry["requested_sequence_sha256"]
        or not np.isfinite(threshold)
    ):
        raise ValueError(f"TON/{seed}: trace or source identity differs")
    if len(np.unique(trace["row_id"])) != len(trace):
        raise ValueError(f"TON/{seed}: duplicated flow ID")

    controls, slices, budgets = [], [], []
    digest = hashlib.sha256()
    offset = 0
    for block, record in enumerate(blocks):
        here = f"TON/{seed} block {block}"
        end = min(offset + pilot.BLOCK_SIZE, len(trace))
        view = trace[offset:end]
        slices.append(slice(offset, end))
        offset = end
        score, raw = view["score"], view["label"]
        if (
            record["block"] != block
            or record["rows"] != len(view)
            or not len(view)
            or np.any(view["block"] != block)
            or np.any(raw > 1)
            or not np.isfinite(score).all()
            or record["thresholds_used"]["frozen_b"] != threshold
        ):
            raise ValueError(f"{here}: score, labels, threshold or block invalid")
        labels = raw.astype(bool)
        base = score > threshold
        if not np.array_equal(view["base"], base):
            raise ValueError(f"{here}: score and B decision differ")
        expected = record["confusion"]["frozen_b"]
        if counts(labels, base) != tuple(expected[name] for name in METRICS):
            raise ValueError(f"{here}: Frozen/B differs from 06E")
        if block >= FIRST:
            original = reference[seed, block]
            for arm in ARMS.values():
                found = view[arm]
                if not np.isin(found, (0, 1)).all() or counts(
                    labels, found.astype(bool)
                ) != tuple(int(original[f"{arm}_{name}"]) for name in METRICS):
                    raise ValueError(f"{here}: {arm} differs from 06I")
        elif np.any(view["fixed"] != -1) or np.any(view["live"] != -1):
            raise ValueError(f"{here}: warm-up markers differ")

        ids = view["row_id"]
        fit, roles = pilot.requested_fit(record, ids, digest)
        if not np.array_equal(np.sort(fit), np.flatnonzero(view["fit_requested"])):
            raise ValueError(f"{here}: FIT role differs from the verified trace")
        index = {int(row_id): i for i, row_id in enumerate(ids)}
        control = np.asarray(
            [
                index[item["observation_id"]]
                for item in record["query_audit"]
                if item["role"] == "CONTROL"
            ],
            dtype=np.intp,
        )
        controls.append((len(control), score[control[~labels[control]]]))
        budgets.append(
            {
                "requests": sum(roles.values()),
                "control": roles["CONTROL"],
                "random_fit": roles["RANDOM_FIT"],
                "verify_extra": roles["VERIFY_EXTRA"],
            }
        )
    if offset != len(trace) or digest.hexdigest() != entry["requested_sequence_sha256"]:
        raise ValueError(f"TON/{seed}: trace extent or request sequence differs")
    return trace, slices, controls, budgets, trace_sha


def comparison_row(seed, segment, method, result, baseline, threshold=None, cap=None):
    if result is None:
        return {
            "seed": seed,
            "segment": segment,
            "method": method,
            "cap_pct": cap,
            "threshold": threshold,
            "status": "class_absent",
            "attacks": baseline["Frozen/B"][0] + baseline["Frozen/B"][2],
            "benign": baseline["Frozen/B"][1] + baseline["Frozen/B"][3],
        }
    tp, fp, fn, tn = result
    row = {
        "seed": seed,
        "segment": segment,
        "method": method,
        "cap_pct": cap,
        "threshold": threshold,
        "status": "measured",
        "attacks": tp + fn,
        "benign": fp + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "fp_per_10000": fp * 10000 / (fp + tn) if fp + tn else None,
    }
    for arm, original in baseline.items():
        key = ARMS[arm]
        row[f"delta_tp_vs_{key}"] = tp - original[0]
        row[f"delta_fp_vs_{key}"] = fp - original[1]
    return row


def evaluate(seed, case, threshold_b):
    trace, slices, controls, budgets, _ = case
    predictions = np.empty(len(trace), dtype=bool)
    ledger = []
    for audit in causal_thresholds(controls, threshold_b):
        block = audit["block"]
        extent = slices[block]
        view = trace[extent]
        alarm = view["score"] > audit["threshold"]
        predictions[extent] = alarm
        result = counts(view["label"].astype(bool), alarm)
        ledger.append(
            {
                "seed": seed,
                "stage": "evaluation" if block >= FIRST else "warmup",
                **audit,
                **budgets[block],
                "control_normals_requested": len(controls[block][1]),
                **dict(zip(METRICS, result, strict=True)),
            }
        )

    comparison, points = [], []
    for name, (first, last) in SEGMENTS.items():
        extent = slice(slices[first].start, slices[last].stop)
        view = trace[extent]
        score, labels = view["score"], view["label"].astype(bool)
        base = {
            arm: counts(labels, view[field].astype(bool)) for arm, field in ARMS.items()
        }
        for arm, result in base.items():
            comparison.append(
                comparison_row(
                    seed,
                    name,
                    arm,
                    result,
                    base,
                    threshold=threshold_b if arm == "Frozen/B" else None,
                )
            )
        comparison.append(
            comparison_row(
                seed, name, "Soglia causale", counts(labels, predictions[extent]), base
            )
        )
        attacks = int(np.count_nonzero(labels))
        normals = len(labels) - attacks
        if attacks and normals:
            tp, fp, thresholds = roc_steps(score, labels)
            points += [
                {
                    "seed": seed,
                    "segment": name,
                    "attacks": attacks,
                    "benign": normals,
                    "fp": int(f),
                    "tp": int(t),
                }
                for f, t in low_frontier(tp, fp, normals)
            ]
        for cap in CAPS:
            index = best_index(tp, fp, normals, cap) if attacks and normals else None
            threshold = None if index is None else float(thresholds[index])
            result = (
                None
                if index is None
                else (
                    int(tp[index]),
                    int(fp[index]),
                    attacks - int(tp[index]),
                    normals - int(fp[index]),
                )
            )
            if result is not None and counts(labels, score > threshold) != result:
                raise ValueError(
                    f"TON/{seed} {name}: ROC threshold cannot reproduce counts"
                )
            comparison.append(
                comparison_row(
                    seed,
                    name,
                    "ROC retrospettiva",
                    result,
                    base,
                    threshold,
                    float(cap * 100),
                )
            )
    return comparison, points, ledger


def csv_rows(stream, rows):
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "extension", "archive", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    registered_protocol = subprocess.check_output(
        ["git", "show", f"{PROTOCOL_SHA}:adattamento-drift/{HERE.name}/PROTOCOLLO.md"],
        cwd=DRIFT.parent,
    )
    if registered_protocol != (HERE / "PROTOCOLLO.md").read_bytes():
        raise ValueError("protocol differs from the preregistered commit")
    phase = time.perf_counter()
    first = admit_directory(args.checkpoint, "risultati")
    later = admit_directory(args.extension, "estensione")
    sources = first | later
    if set(first) != {42} or set(later) != set(range(43, 47)):
        raise ValueError("unexpected roles in the two ADAPT-10 source manifests")
    historical_source, identity = historical.verify_source_archive(args.archive)
    original = reference_reports()
    cases, verified = {}, []
    with ZipFile(args.archive) as archive:
        for seed in SEEDS:
            member = f"ton_seed{seed}_verify50.json"
            payload = archive.read(f"evidence/reports/{member}")
            if hashlib.sha256(payload).hexdigest() != identity["reports"][member]:
                raise ValueError(f"archived report differs: {member}")
            root = args.checkpoint if seed == 42 else args.extension
            entry = sources[seed]
            case = verify_case(seed, root, entry, json.loads(payload), original)
            if seed != 42 and not all(
                np.array_equal(case[0][name], cases[42][0][name])
                for name in ("row_id", "label", "block")
            ):
                raise ValueError(f"TON/{seed}: observations differ from seed 42")
            cases[seed] = case
            verified.append(
                {
                    "seed": seed,
                    "rows": len(case[0]),
                    "blocks": len(case[1]),
                    "blocks_compared_06i": entry["evaluated_blocks"],
                    "trace_sha256": case[-1],
                    "report_sha256": identity["reports"][member],
                    "model_sha256": entry["provenance"]["model_sha256"],
                    "request_sequence_sha256": entry["requested_sequence_sha256"],
                    "threshold_b": entry["threshold"],
                    "status": "MATCH",
                }
            )
            print(f"PASS TON/{seed}: score, confusion and calendar", flush=True)
    source_seconds = time.perf_counter() - phase
    phase = time.perf_counter()
    comparison, frontier, ledger = [], [], []
    for seed, case in cases.items():
        values, points, states = evaluate(seed, case, sources[seed]["threshold"])
        comparison.extend(values)
        frontier.extend(points)
        ledger.extend(states)
        print(f"PASS TON/{seed}: retrospective ROC and causal threshold", flush=True)
    evaluation_seconds = time.perf_counter() - phase
    args.out.mkdir(parents=True)
    for name, rows in (
        ("RICONCILIAZIONE.csv", verified),
        ("CONFRONTI.csv", comparison),
        ("SOGLIA_PER_BLOCCO.csv", ledger),
    ):
        with (args.out / name).open("w", encoding="utf-8", newline="") as stream:
            csv_rows(stream, rows)
    with (
        (args.out / "ROC_BASSO_FPR.csv.gz").open("wb") as file,
        gzip.GzipFile(fileobj=file, filename="", mode="wb", mtime=0) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream,
    ):
        csv_rows(stream, frontier)
    historical.json_write(
        args.out / "MANIFEST.json",
        {
            "status": "PASS",
            "protocol_commit": PROTOCOL_SHA,
            "execution_commit": historical.git("rev-parse", "HEAD"),
            "environment": {
                "system": platform.system(),
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
            "source_archive_sha256": historical_source["sha256"],
            "checkpoint_manifest_sha256": historical.file_sha256(
                args.checkpoint / "RECONCILIATION_MANIFEST.json"
            ),
            "extension_manifest_sha256": historical.file_sha256(
                args.extension / "RECONCILIATION_MANIFEST.json"
            ),
            "seconds": {
                "verification": source_seconds,
                "evaluation": evaluation_seconds,
            },
            "files": {
                path.name: {
                    "bytes": path.stat().st_size,
                    "sha256": historical.file_sha256(path),
                }
                for path in sorted(args.out.iterdir())
            },
        },
    )


if __name__ == "__main__":
    main()
