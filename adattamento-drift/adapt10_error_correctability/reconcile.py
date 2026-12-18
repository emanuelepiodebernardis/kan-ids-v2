"""Reconcile the approved ADAPT-10 cases against their saved references."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
DRIFT = HERE.parent
REPO = DRIFT.parent
sys.path[:0] = [str(DRIFT), str(DRIFT / "adapt07_error_diagnosis")]

import diagnose as diagnosis07
from adapt06i_recurring_feedback import pilot
from adapt06i_recurring_feedback import run as ton_run

primary = diagnosis07.primary
reference06i = DRIFT / "adapt06i_recurring_feedback/delivery"
matrix06i = DRIFT / "adapt06i_recurring_feedback/ton_matrix"
reference07 = DRIFT / "adapt07_independent_captures/primary"
IOT = "iot23-48-1"
CHECKPOINT = (("ton", 42), (IOT, 42))
EXTENSION = (("ton", 43), ("ton", 44), ("ton", 45), ("ton", 46), ("iot23-35-1", 42))
TRACE_FIELDS = np.dtype(
    [
        ("row_id", "<i8"),
        ("block", "<i2"),
        ("key", "V32"),
        ("label", "u1"),
        ("family", "<i2"),
        ("score", "<f8"),
        ("base", "i1"),
        ("fixed", "i1"),
        ("live", "i1"),
        ("fit_requested", "?"),
    ]
)


def canonical_keys(features):
    """Finite float32 inputs induce the same equality as the historical key."""
    values = np.array(features, dtype="<f4", order="C", copy=True)
    if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all():
        raise ValueError("the observed features must be eight finite float32 values")
    values[values == 0] = 0
    return values.view("V32").reshape(-1)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def checked_file(path, expected):
    actual = ton_run.file_sha256(path)
    if actual != expected["sha256"] or path.stat().st_size != expected["bytes"]:
        raise ValueError(f"reference file differs: {path.name}")
    return actual


def read_json(path):
    return json.loads(path.read_bytes())


def trace_directory(dataset, seed):
    return f"{dataset}-seed{seed}" if dataset == "ton" and seed != 42 else dataset


def load_ton(args, seed):
    _, identity = ton_run.verify_source_archive(args.ton_archive)
    manifest_path = args.ton_reports / "RUN_MANIFEST.json"
    if ton_run.file_sha256(manifest_path) != identity["run_manifest"]:
        raise ValueError("TON reference manifest differs from the original archive")
    manifest = read_json(manifest_path)
    inputs = SimpleNamespace(
        reports=args.ton_reports, data_root=args.ton_data, model_root=args.models
    )
    x, y, ids, report, _, provenance = ton_run.case_inputs(
        "ton", inputs, identity, manifest, seed=seed
    )
    archive_path = args.ton_data / "ton/D.npz"
    registered = ton_run.load_json(DRIFT / "review_extension/provenance/ton/D.json")
    with np.load(archive_path, allow_pickle=False) as data:
        family, names = data["tipo"], tuple(data["tipi"].tolist())
    adapter, model, _ = ton_run.load_archived_adapter(
        args.models, "ton", "spline", seed
    )
    if ton_run.file_sha256(model) != provenance["model_sha256"]:
        raise ValueError("unexpected Frozen/B model")
    state = adapter.initial_state
    if ton_run.state_digest(state) != provenance["frozen_weights_sha256"]:
        raise ValueError("unexpected Frozen/B state")

    def score(values):
        return adapter.score(state, adapter.transform_block(values))

    directory = reference06i if seed == 42 else matrix06i
    saved = read_json(directory / "MANIFEST.json")
    expected = saved["streams"]["ton"] if seed == 42 else saved["sources"][str(seed)]
    archive_field = "source_06e_archive_sha256" if seed == 42 else "archive_06e_sha256"
    if any(expected.get(key) != value for key, value in provenance.items()):
        raise ValueError(f"TON seed {seed}: inputs differ from the 06I reference")
    for name in (
        "BLOCKS.csv",
        "DIFFERENCES.csv" if seed == 42 else "SEEDS.csv",
        "SUMMARY.json",
    ):
        checked_file(directory / name, saved["files"][name])
    archived = {
        int(row["block"]): row
        for row in diagnosis07.read_csv(directory / "BLOCKS.csv")
        if row["dataset"] == "ton" and row["seed"] == str(seed)
    }
    return SimpleNamespace(
        name="ton",
        seed=seed,
        features=x,
        labels=y,
        row_ids=ids,
        family=family,
        names=names,
        score=score,
        threshold=provenance["threshold_b"],
        blocks=archived,
        source=report["per_block"],
        digest=report["requested_id_sequence_sha256"],
        provenance={
            **provenance,
            "archive_sha256": saved[archive_field],
            "run_manifest_sha256": identity["run_manifest"],
            "reference_manifest_sha256": ton_run.file_sha256(
                directory / "MANIFEST.json"
            ),
            "registered_D_arrays": registered["array_sha256"],
        },
    )


def restore_score(path, expected_threshold):
    # This follows ADAPT-07's restore_predictor and exposes the pre-threshold score.
    transform = primary.Trasformazione.__new__(primary.Trasformazione)
    model = primary.ModelloKAN.__new__(primary.ModelloKAN)
    with np.load(path, allow_pickle=False) as state:
        transform.media, transform.scala = state["mean"], state["scale"]
        model.lo, model.hi = state["lo"], state["hi"]
        model.nodi, model.theta = state["knots"], state["theta"]
        head = state["head"]
        model.applica(head[:-1], head[-1])
        if state["threshold"].item() != expected_threshold:
            raise ValueError("IoT-23 archived threshold differs")
    return lambda x: model.punteggio(transform(x))


def load_iot(args, dataset):
    scenario = dataset.removeprefix("iot23-")
    manifest = diagnosis07.verify_source(reference07, (scenario,))
    checked_file(reference07 / "RESULTS.csv", manifest["files"]["RESULTS.csv"])
    preflight_path = DRIFT / "adapt07_independent_captures/PREFLIGHT_35_1.json"
    if ton_run.file_sha256(preflight_path) != manifest["preflight_sha256"]:
        raise ValueError("IoT-23 preflight differs")
    record = read_json(preflight_path)["captures"][scenario]
    log_sha = checked_file(args.iot_log, record)
    if log_sha != manifest["inputs_sha256"][scenario] or record["status"] != "PASS":
        raise ValueError("IoT-23 capture identity differs")
    capture = primary.load_capture(args.iot_log, record["support"])
    start = capture.cuts[1]
    state = manifest["initialization_and_cost"][scenario]
    model = reference07 / f"AB_{scenario}.npz"
    summary = next(
        item
        for item in read_json(reference07 / "SUMMARY.json")["captures"]
        if item["dataset"] == dataset
    )
    return SimpleNamespace(
        name=dataset,
        seed=42,
        scenario_number=int(scenario.split("-")[0]),
        features=capture.features[start:],
        labels=capture.labels[start:],
        row_ids=capture.row_ids[start:],
        family=capture.types[start:],
        names=capture.names,
        score=restore_score(model, state["threshold"]),
        threshold=state["threshold"],
        blocks={
            int(row["block"]): row
            for row in diagnosis07.read_csv(reference07 / "BLOCKS.csv")
            if row["dataset"] == dataset
        },
        source=[
            row
            for row in diagnosis07.read_csv(reference07 / "FEEDBACK.csv")
            if row["dataset"] == dataset
        ],
        digest=summary["requested_id_role_sequence_sha256"],
        provenance={
            "log_sha256": log_sha,
            "model_sha256": state["state_sha256"],
            "threshold_b": state["threshold"],
            "reference_manifest_sha256": diagnosis07.SOURCE_MANIFEST_SHA256,
        },
    )


def measure(case, directory):
    """Check all archived block results and keep the local decision trace."""
    directory.mkdir()
    trace = np.lib.format.open_memmap(
        directory / "TRACE.npy", mode="w+", dtype=TRACE_FIELDS, shape=case.labels.shape
    )
    if len(np.unique(case.row_ids)) != len(case.row_ids):
        raise ValueError(f"{case.name}: duplicate IDs")
    starts = range(0, len(case.labels), pilot.BLOCK_SIZE)
    if len(starts) != len(case.source) or list(case.blocks) != list(
        range(pilot.WARMUP, len(starts))
    ):
        raise ValueError(f"{case.name}: original block coverage differs")
    memory = pilot.ClassFifoMemory(pilot.FIT_CAPACITY, pilot.FIT_QUOTA)
    pending = np.empty(0, dtype=np.intp)
    request_digest = hashlib.sha256()
    fixed = None
    predictions = {}
    totals = Counter()
    group_counts = defaultdict(Counter)
    before_ids, cumulative = [], [0]
    for block, start in enumerate(starts):
        stop = min(start + pilot.BLOCK_SIZE, len(case.labels))
        window = slice(start, stop)
        x, y, ids = case.features[window], case.labels[window], case.row_ids[window]
        source = case.source[block]
        here = f"{case.name}/seed{case.seed}/{block}"
        if int(source["block"]) != block or int(source["rows"]) != len(y):
            raise ValueError(f"{here}: archived extent differs")
        entries = memory.copy_entries()
        live = pilot.admissible(entries, block)
        ready_ids = tuple(sorted(memory.row_ids()))
        before_ids.extend(ready_ids)
        cumulative.append(len(before_ids))
        score = case.score(x)
        if score.shape != y.shape or not np.isfinite(score).all():
            raise ValueError(f"{here}: invalid Frozen/B scores")
        base = score > case.threshold
        if case.name == "ton" and pilot.confusion(y, base) != {
            key: source["confusion"]["frozen_b"][key] for key in pilot.METRICS
        }:
            raise ValueError(f"{here}: Frozen/B differs from 06E")
        saved = trace[window]
        for name, value in (
            ("row_id", ids),
            ("block", block),
            ("key", canonical_keys(x)),
            ("label", y),
            ("family", case.family[window]),
            ("score", score),
            ("base", base),
            ("fixed", -1),
            ("live", -1),
        ):
            saved[name] = value
        if block >= pilot.WARMUP:
            if block == pilot.WARMUP:
                fixed = live.copy()
            predictions.clear()
            metrics, _, by_key = pilot.block_measurements(
                x, y, base, fixed, live, observe_predictions=predictions.update
            )
            for arm in ("fixed", "live"):
                saved[arm] = predictions[arm]
            totals.update(metrics)
            totals.update(
                rows=len(y), attacks=int(y.sum()), benign=int(len(y) - y.sum())
            )
            if case.name != "ton":
                primary.confusion_by_type(
                    case.family[window], y, predictions, group_counts
                )

        if case.name == "ton":
            fit, roles = pilot.requested_fit(source, ids, request_digest)
            control_count = roles["CONTROL"]
            if block and source["arrival_from_block"] != block - 1:
                raise ValueError(f"{here}: archived arrival differs")
        else:
            control, fit = primary.schedule(len(y), case.scenario_number, block)
            control_count = len(control)
            for indices in (control, fit):
                request_digest.update(
                    np.asarray([block, len(indices)], dtype="<i8").tobytes()
                )
                request_digest.update(np.asarray(ids[indices], dtype="<i8").tobytes())
        saved["fit_requested"] = False
        saved["fit_requested"][fit] = True
        if block:
            memory.add_many(
                case.features[pending],
                case.labels[pending],
                block - 1,
                case.row_ids[pending],
                "fit",
                block,
            )
        pending = start + fit
        end_ids = sorted(memory.row_ids())
        fit_sha = hashlib.sha256(np.asarray(end_ids, dtype="<i8").tobytes()).hexdigest()
        feedback = {
            "fit_size_at_start": len(ready_ids),
            "fit_latest_observation_block_at_start": max(
                (item.observation_block for item in entries), default=None
            ),
            "fit_size_at_end": len(end_ids),
            "fit_ids_after_arrival_sha256": fit_sha,
        }
        if case.name == "ton":
            if (
                source["memory_observation_ids"]["fit"] != end_ids
                or source["memory_observation_ids_sha256"]["fit"] != fit_sha
            ):
                raise ValueError(f"{here}: FIT instance differs from 06E")
        else:
            diagnosis07.check_row(
                source,
                {
                    **feedback,
                    "control_requests": control_count,
                    "fit_requests": len(fit),
                },
                f"{here} feedback",
            )
        if block >= pilot.WARMUP:
            archived = case.blocks[block]
            comparison = {**metrics, "rows": len(y), "attacks": int(y.sum())}
            if case.name == "ton":
                comparison.update(
                    normal=int(len(y) - y.sum()),
                    distinct_ids=len(y),
                    fit_latest_observation_block=feedback[
                        "fit_latest_observation_block_at_start"
                    ],
                    fit_start_size=len(ready_ids),
                    fit_end_size=len(end_ids),
                    fit_end_ids_sha256=fit_sha,
                    control_requests=control_count,
                    fit_requests=len(fit),
                    verify_requests=roles["VERIFY_EXTRA"],
                    requests=sum(roles.values()),
                    favorable=pilot.favorable(metrics),
                    qualifying_keys=sum(pilot.favorable(k) for k in by_key.values())
                    if pilot.favorable(metrics)
                    else 0,
                )
            else:
                comparison.update(benign=int(len(y) - y.sum()))
            diagnosis07.check_row(archived, comparison, f"{here} decisions")
        if block and block % 100 == 0:
            print(f"{here}: block verified", flush=True)

    if request_digest.hexdigest() != case.digest:
        raise ValueError(f"{case.name}: original request sequence differs")
    if case.name != "ton":
        expected = {
            row["type"]: row
            for row in diagnosis07.read_csv(reference07 / "TYPES.csv")
            if row["dataset"] == case.name
        }
        if {case.names[group] for group in group_counts} != expected.keys():
            raise ValueError(f"{case.name}: original groups differ")
        for group, counts in group_counts.items():
            diagnosis07.check_row(
                expected[case.names[group]], counts, case.names[group]
            )
    np.savez_compressed(
        directory / "FIT_START.npz",
        offsets=np.asarray(cumulative, dtype="<i8"),
        row_ids=np.asarray(before_ids, dtype="<i8"),
    )
    trace.flush()
    return totals, {
        "dataset": case.name,
        "seed": case.seed,
        "names": case.names,
        "threshold": case.threshold,
        "blocks": len(starts),
        "evaluated_blocks": len(case.blocks),
        "rows": len(case.labels),
        "requested_sequence_sha256": case.digest,
        "provenance": case.provenance,
        "local_trace": {
            name: {
                "bytes": (directory / name).stat().st_size,
                "sha256": ton_run.file_sha256(directory / name),
            }
            for name in ("TRACE.npy", "FIT_START.npz")
        },
    }


def output_rows(name, seed, totals):
    for arm in pilot.ARMS:
        yield {
            "dataset": name,
            "seed": seed,
            "policy": arm,
            **{metric: totals[f"{arm}_{metric}"] for metric in pilot.METRICS},
            "rows": totals["rows"],
            "attacks": totals["attacks"],
            "benign": totals["benign"],
            "status": "MATCH",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("ton-archive", "ton-reports", "ton-data", "models", "iot-log", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument(
        "--extension", action="store_true", help="use TON 43–46 and IoT-23 35-1"
    )
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(REPO):
        raise ValueError("row-level evidence requires a directory outside the checkout")
    if any(os.environ.get(name) != "1" for name in primary.THREADS):
        raise ValueError("set the four documented thread limits to 1")
    args.out.mkdir(parents=True)
    manifests, rows = [], []
    for dataset, seed in EXTENSION if args.extension else CHECKPOINT:
        case = load_ton(args, seed) if dataset == "ton" else load_iot(args, dataset)
        totals, manifest = measure(case, args.out / trace_directory(dataset, seed))
        rows.extend(output_rows(dataset, seed, totals))
        manifests.append(manifest)
        print(
            f"PASS {dataset}/seed{seed}: {manifest['evaluated_blocks']} evaluated blocks",
            flush=True,
        )
        del case
    ton_run.csv_write(args.out / "RECONCILIATION.csv", tuple(rows[0]), rows)
    ton_run.json_write(
        args.out / "RECONCILIATION_MANIFEST.json",
        {
            "status": "PASS",
            "execution_commit": git("rev-parse", "HEAD"),
            "script_sha256": ton_run.file_sha256(Path(__file__)),
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "streams": manifests,
            "table_sha256": ton_run.file_sha256(args.out / "RECONCILIATION.csv"),
        },
    )


if __name__ == "__main__":
    main()
