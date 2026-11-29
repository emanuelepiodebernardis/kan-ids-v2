"""Audit FIT evidence available before each error in the ADAPT-07 comparison."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent / "adapt07_independent_captures"
sys.path.insert(0, str(PRIMARY))

import run_primary as primary
from adapt06i_recurring_feedback.pilot import METRICS, vector_digest

SOURCE_COMMIT = "94336e7d1e74a1f377d8fcf5d72f15d549677bcb"
SOURCE_MANIFEST_SHA256 = (
    "88428e86a779fd947523bb3d42d9dd2151267fed67a2569325a4f4888aa9accd"
)
STATES = (
    "no_fit_arrived",
    "arrived_not_resident",
    "resident_insufficient",
    "resident_conflict",
    "live_confirms",
    "live_corrects",
)
COUNTS = (
    "fit_arrived",
    "fit_correct_arrived",
    "fit_resident",
    "fit_correct_resident",
    "fit_support_met",
    "fit_eligible",
    "fixed_confirms",
    "fixed_corrects",
)
SOURCE_TABLES = ("BLOCKS.csv", "FEEDBACK.csv", "TYPES.csv")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_source(path, scenarios):
    manifest_path = path / "MANIFEST.json"
    if primary.sha256(manifest_path) != SOURCE_MANIFEST_SHA256:
        raise ValueError("primary manifest differs from the approved source")
    manifest = json.loads(manifest_path.read_bytes())
    for name in (
        *SOURCE_TABLES,
        "SUMMARY.json",
        *(f"AB_{scenario}.npz" for scenario in scenarios),
    ):
        file = path / name
        record = manifest["files"][name]
        if (
            file.stat().st_size != record["bytes"]
            or primary.sha256(file) != record["sha256"]
        ):
            raise ValueError(f"primary source changed: {name}")
    return manifest


def restore_predictor(path, expected_threshold):
    """Restore the saved transform and head without calling the fit constructors."""
    transform = primary.Trasformazione.__new__(primary.Trasformazione)
    model = primary.ModelloKAN.__new__(primary.ModelloKAN)
    with np.load(path, allow_pickle=False) as state:
        transform.media, transform.scala = state["mean"], state["scale"]
        model.lo, model.hi = state["lo"], state["hi"]
        model.nodi, model.theta = state["knots"], state["theta"]
        head = state["head"]
        model.applica(head[:-1], head[-1])
        threshold = state["threshold"].item()
    if threshold != expected_threshold:
        raise ValueError(f"archived threshold differs: {path.name}")
    return lambda x: model.punteggio(transform(x)) > threshold


def error_evidence(arrived, resident, live_label, fixed_label, truth):
    """Classify an error, giving conflicting resident labels precedence over support."""
    labels = {entry.label for entry in resident}
    support = (
        len({entry.observation_id for entry in resident}) >= 3
        and len({entry.observation_block for entry in resident}) >= 2
    )
    if bool(live_label is not None) != (support and len(labels) == 1):
        raise AssertionError("resident evidence disagrees with the archived rule")
    if not labels <= arrived:
        raise AssertionError("resident label absent from the arrived FIT history")
    if not arrived:
        state = "no_fit_arrived"
    elif not resident:
        state = "arrived_not_resident"
    elif len(labels) > 1:
        state = "resident_conflict"
    elif not support:
        state = "resident_insufficient"
    else:
        state = "live_corrects" if live_label == truth else "live_confirms"
    return {
        state: 1,
        "fit_arrived": int(bool(arrived)),
        "fit_correct_arrived": int(truth in arrived),
        "fit_resident": int(bool(resident)),
        "fit_correct_resident": int(truth in labels),
        "fit_support_met": int(support),
        "fit_eligible": int(live_label is not None),
        "fixed_confirms": int(fixed_label is not None and fixed_label != truth),
        "fixed_corrects": int(fixed_label == truth),
    }


def check_row(archived, actual, location):
    for field, value in actual.items():
        if archived.get(field) != ("" if value is None else str(value)):
            raise ValueError(f"{location}: archived {field} differs")


def diagnose_capture(scenario, data, predict, blocks, feedback, types, summary):
    """Rebuild FIT at each prediction boundary and reconcile every archived block."""
    memory = primary.ClassFifoMemory(primary.FIT_CAPACITY, primary.FIT_QUOTA)
    request_digest = hashlib.sha256()
    arrived = defaultdict(set)
    counts = defaultdict(Counter)
    keys = defaultdict(Counter)
    error_blocks = defaultdict(set)
    group_confusions = defaultdict(Counter)
    pending = np.empty(0, dtype=np.intp)
    fixed = {}
    offset = data.cuts[1]
    scenario_code = int(scenario.split("-")[0])
    starts = range(offset, len(data.labels), primary.BLOCK_SIZE)
    if len(starts) != len(feedback) or len(starts) - primary.WARMUP != len(blocks):
        raise ValueError(f"{scenario}: archived block count differs")

    for block, start in enumerate(starts):
        stop = min(start + primary.BLOCK_SIZE, len(data.labels))
        entries = memory.copy_entries()
        location = f"{scenario} block {block}"
        if block >= primary.WARMUP:
            live = primary.admissible(entries, block)
            if block == primary.WARMUP:
                fixed = live.copy()
            resident = defaultdict(list)
            for entry in entries:
                resident[vector_digest(entry.features)].append(entry)
            labels = data.labels[start:stop]
            predicted = predict(data.features[start:stop])
            groups = data.types[start:stop]
            check_row(
                blocks[block],
                {
                    "rows": stop - start,
                    "attacks": int(labels.sum()),
                    "benign": len(labels) - int(labels.sum()),
                    **{
                        f"base_{key}": value
                        for key, value in primary.confusion(labels, predicted).items()
                    },
                    "fixed_vs_base_changed": 0,
                    "live_vs_base_changed": 0,
                },
                location,
            )
            for group in np.unique(groups):
                mask = groups == group
                group_confusions[data.names[group]].update(
                    primary.confusion(labels[mask], predicted[mask])
                )
            for index in np.flatnonzero(predicted != labels):
                truth = int(labels[index])
                key = vector_digest(data.features[start + index])
                bucket = (data.names[groups[index]], "FN" if truth else "FP")
                counts[bucket].update(
                    error_evidence(
                        arrived.get(key, set()),
                        resident.get(key, ()),
                        live.get(key),
                        fixed.get(key),
                        truth,
                    )
                )
                keys[bucket][key] += 1
                error_blocks[bucket].add(block)

        control, fit = primary.schedule(stop - start, scenario_code, block)
        for indices in (control, fit):
            request_digest.update(
                np.asarray([block, len(indices)], dtype="<i8").tobytes()
            )
            request_digest.update(
                np.asarray(data.row_ids[start + indices], dtype="<i8").tobytes()
            )
        latest = max((entry.observation_block for entry in entries), default=None)
        if latest is not None and latest > block - 2:
            raise AssertionError(f"{location}: unarrived FIT evidence")
        # Labels from block k-1 arrive after the predictions of block k.
        if block:
            memory.add_many(
                data.features[pending],
                data.labels[pending],
                block - 1,
                data.row_ids[pending],
                "fit",
                block,
            )
            for index in pending:
                arrived[vector_digest(data.features[index])].add(
                    int(data.labels[index])
                )
        pending = start + fit
        snapshot = np.asarray(sorted(memory.row_ids()), dtype="<i8")
        check_row(
            feedback[block],
            {
                "rows": stop - start,
                "stage": "warmup" if block < primary.WARMUP else "evaluation",
                "control_requests": len(control),
                "fit_requests": len(fit),
                "fit_size_at_start": len(entries),
                "fit_latest_observation_block_at_start": latest,
                "fit_size_at_end": len(snapshot),
                "fit_ids_after_arrival_sha256": hashlib.sha256(
                    snapshot.tobytes()
                ).hexdigest(),
            },
            location,
        )

    if request_digest.hexdigest() != summary["requested_id_role_sequence_sha256"]:
        raise ValueError(f"{scenario}: archived request digest differs")
    if group_confusions.keys() != types.keys():
        raise ValueError(f"{scenario}: archived groups differ")
    for group, confusion in group_confusions.items():
        check_row(
            types[group],
            {f"base_{metric}": confusion[metric] for metric in METRICS},
            group,
        )
    rows = []
    for (group, kind), tally in sorted(counts.items()):
        confusion = group_confusions[group]
        errors = keys[group, kind].total()
        if (
            errors != confusion[kind.lower()]
            or sum(tally[state] for state in STATES) != errors
            or tally["live_corrects"]
            or tally["fixed_corrects"]
        ):
            raise ValueError(
                f"{scenario} {group}: error audit disagrees with archived predictions"
            )
        rows.append(
            {
                "capture": scenario,
                "group": group,
                "error": kind,
                "group_support": confusion["tp"] + confusion["fn"]
                if kind == "FN"
                else confusion["tn"] + confusion["fp"],
                "errors": errors,
                **{field: tally[field] for field in (*STATES, *COUNTS)},
                "distinct_error_keys": len(keys[group, kind]),
                "errors_most_frequent_key": max(keys[group, kind].values()),
                "blocks_with_errors": len(error_blocks[group, kind]),
            }
        )
    return rows


def render_note(rows):
    def total(items, field):
        return sum(row[field] for row in items)

    type_48 = {
        row["group"]: row
        for row in rows
        if row["capture"] == "48-1" and row["error"] == "FN"
    }
    attack = type_48["Malicious:Attack"]
    heartbeat = type_48["Malicious:C&C-HeartBeat-Attack"]
    group_lines = []
    for row in rows:
        error = row["error"]
        if error == "FN":
            denominator = "attacco" if row["group_support"] == 1 else "attacchi"
        else:
            denominator = "flusso benigno" if row["group_support"] == 1 else "benigni"
        group = row["group"].removeprefix("Malicious:") if error == "FN" else "Benigno"
        support = f"{row['group_support']:,}".replace(",", ".")
        group_lines.append(
            f"| {row['capture']} | {group} | {row['errors']} {error} / "
            f"{support} {denominator} | {row['fit_arrived']} | "
            f"{row['fit_resident']} | {row['fit_eligible']} | {row['live_confirms']} |"
        )
    groups = "\n".join(group_lines)
    return f"""# ADAPT-07 — disponibilità del feedback al momento degli errori

I tre metodi del confronto primario hanno prodotto le stesse decisioni.
Abbiamo riconciliato i **{total(rows, "errors")} errori** di Frozen/B, dopo i
20 blocchi di riscaldamento, con le confusioni per blocco e per gruppo.
La diagnosi usa gli stati A/B già salvati, lo stesso 1% di richieste e
lo stesso ritardo. Un’etichetta FIT richiesta in `k` diventa utilizzabile in
`k+2`. CONTROL resta fuori dalla memoria. La chiave usa soltanto le feature
disponibili alla previsione.

| Cattura | Gruppo | Errori / flussi della classe | FIT già arrivata | Ancora in FIT192 | Supporto concorde sufficiente | Errori confermati da FIT192 |
|---|---|---:|---:|---:|---:|---:|
{groups}

Ogni colonna FIT conta i flussi errati per cui era vera la condizione al
momento della predizione, per la stessa chiave. FN indica gli attacchi mancati
e FP i falsi allarmi.

Su **48-1**, i {total(type_48.values(), "errors")} attacchi mancati sono tutti nei
gruppi `Attack` e `C&C-HeartBeat-Attack`. Fra gli errori dei due gruppi, il
CSV conta rispettivamente {attack["distinct_error_keys"]} e
{heartbeat["distinct_error_keys"]} chiavi distinte. La chiave più frequente
in ciascun gruppo ricorre rispettivamente in
{attack["errors_most_frequent_key"]} e
{heartbeat["errors_most_frequent_key"]} errori. La concentrazione nelle due
categorie di traffico comprende quindi molte chiavi esatte.

Nelle due catture, {total(rows, "no_fit_arrived")} errori precedono l’arrivo di
qualsiasi etichetta FIT per la stessa chiave. In altri
{total(rows, "arrived_not_resident")} casi era già arrivata almeno un’etichetta,
ma nessun esempio della chiave era ancora in memoria. Il numero di errori con
un’etichetta FIT già arrivata della classe effettiva, per la stessa chiave,
è {total(rows, "fit_correct_arrived")}. Le conferme errate sono
{total(rows, "live_confirms")} con FIT192 aggiornata e
{total(rows, "fixed_confirms")} con la memoria fissata a inizio blocco 20.
Il ritorno alla decisione di base per mancanza di evidenza non conta come conferma.

La [tabella per cattura e gruppo](ERRORS_BY_GROUP.csv) distingue le sei
categorie esclusive dalle misure di supporto, che si sovrappongono. Il
supporto del gruppo è il denominatore della classe pertinente all’errore.
Una chiave ammissibile richiede tre ID distinti, almeno due blocchi di
osservazione e unanimità. I conteggi descrivono il feedback effettivamente
disponibile nella traiettoria osservata. L’effetto di una diversa politica
di acquisizione o di una chiave meno restrittiva rimane da verificare.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="directory with both original logs"
    )
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if any(os.environ.get(name) != "1" for name in primary.THREADS):
        raise ValueError("configure all four thread limits to 1 before running")
    commit = primary.git("rev-parse", "HEAD")
    if primary.git("merge-base", SOURCE_COMMIT, commit) != SOURCE_COMMIT:
        raise ValueError("the approved comparison must precede this analysis")
    script = Path(__file__).relative_to(primary.REPO).as_posix()
    source = PRIMARY / "primary"
    scenarios = primary.REPLACEMENT_SCENARIOS
    manifest = verify_source(source, scenarios)
    # Verify the checked-out implementation as well as the archived products.
    paths = {
        script: commit,
        **dict.fromkeys(manifest["source_hashes"], SOURCE_COMMIT),
        "adattamento-drift/adapt05_occurrence/roles.py": SOURCE_COMMIT,
        "adattamento-drift/adapt06_prospective_gate/core.py": SOURCE_COMMIT,
        "adattamento-drift/adapt06i_recurring_feedback/run.py": SOURCE_COMMIT,
    }
    for relative, source_commit in paths.items():
        expected = primary.git("rev-parse", f"{source_commit}:{relative}")
        if primary.git("hash-object", relative) != expected:
            raise ValueError(f"unexpected source: {relative}")
    reference, inputs = primary.check_inputs(args.root)
    summaries = json.loads((source / "SUMMARY.json").read_bytes())["captures"]
    blocks, feedback, types = (read_csv(source / name) for name in SOURCE_TABLES)
    rows = []
    verified_blocks = {}
    for scenario in scenarios:
        dataset = f"iot23-{scenario}"
        by_block = {
            int(row["block"]): row for row in blocks if row["dataset"] == dataset
        }
        by_feedback = {
            int(row["block"]): row for row in feedback if row["dataset"] == dataset
        }
        by_type = {row["type"]: row for row in types if row["dataset"] == dataset}
        summary = next(row for row in summaries if row["dataset"] == dataset)
        predict = restore_predictor(
            source / f"AB_{scenario}.npz",
            manifest["initialization_and_cost"][scenario]["threshold"],
        )
        data = primary.load_capture(
            inputs[scenario], reference["captures"][scenario]["support"]
        )
        rows.extend(
            diagnose_capture(
                scenario, data, predict, by_block, by_feedback, by_type, summary
            )
        )
        verified_blocks[scenario] = {
            "prediction_blocks": len(by_block),
            "fit_snapshots": len(by_feedback),
        }
        print(
            f"PASS {scenario}: {len(by_block)} prediction blocks and {len(by_feedback)} FIT snapshots",
            flush=True,
        )
        del data
    if sum(row["errors"] for row in rows) != 954:
        raise ValueError("expected all 954 archived errors")
    args.out.mkdir(parents=True)
    primary.csv_write(args.out / "ERRORS_BY_GROUP.csv", tuple(rows[0]), rows)
    (args.out / "NOTE.md").write_text(render_note(rows), encoding="utf-8", newline="\n")
    primary.json_write(
        args.out / "MANIFEST.json",
        {
            "analysis_commit": commit,
            "primary_delivery_commit": SOURCE_COMMIT,
            "primary_execution_commit": manifest["execution_commit"],
            "primary_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "verified_blocks": verified_blocks,
            "inputs_sha256": {
                scenario: reference["captures"][scenario]["sha256"]
                for scenario in scenarios
            },
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "threads": dict.fromkeys(primary.THREADS, 1),
            },
            "scientific_files_sha256": {
                name: primary.sha256(args.out / name)
                for name in ("ERRORS_BY_GROUP.csv", "NOTE.md")
            },
        },
    )


if __name__ == "__main__":
    main()
