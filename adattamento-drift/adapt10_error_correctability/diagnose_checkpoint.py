"""Describe observed obstacles using the reconciled ADAPT-10 trace."""

import argparse
import hashlib
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
from reconcile import (
    CHECKPOINT,
    DRIFT,
    EXTENSION,
    TRACE_FIELDS,
    canonical_keys,
    checked_file,
    diagnosis07,
    git,
    pilot,
    read_json,
    ton_run,
    trace_directory,
)

CAUSES = (
    "first_occurrence",
    "delay",
    "insufficient_time",
    "selection",
    "retention",
    "conflict",
    "decision",
    "observed_live_correction",
    "indeterminate",
)


class History:
    """Track label counts and the first and last contributing block per key."""

    def __init__(self, size):
        self.negative = np.zeros(size, dtype=np.int32)
        self.positive = np.zeros(size, dtype=np.int32)
        self.first = np.full(size, -1, dtype=np.int16)
        self.last = self.first.copy()
        self.minimum_errors = 0
        self.rows = 0

    def add(self, keys, labels, block):
        keys, inverse = np.unique(keys, return_inverse=True)
        new_positive = np.bincount(inverse, weights=labels, minlength=len(keys)).astype(
            np.int32
        )
        new_negative = np.bincount(inverse, minlength=len(keys)) - new_positive
        previous = np.minimum(self.negative[keys], self.positive[keys])
        self.negative[keys] += new_negative
        self.positive[keys] += new_positive
        self.minimum_errors += int(
            (np.minimum(self.negative[keys], self.positive[keys]) - previous).sum()
        )
        self.rows += len(labels)
        self.first[keys] = np.where(self.first[keys] < 0, block, self.first[keys])
        self.last[keys] = block

    def support(self, keys):
        return (self.negative[keys] + self.positive[keys] >= 3) & (
            self.first[keys] != self.last[keys]
        )

    def conflict(self, keys):
        return (self.negative[keys] > 0) & (self.positive[keys] > 0)


def local_counts(keys, labels, blocks, query_keys):
    """Return counts and block diversity for evidence contained in one snapshot."""
    groups = {}
    for key, label, block in zip(
        keys.tolist(), labels.tolist(), blocks.tolist(), strict=True
    ):
        if key not in groups:
            groups[key] = [0, 0, set()]
        groups[key][label] += 1
        groups[key][2].add(block)
    stats = [groups.get(key, (0, 0, ())) for key in query_keys.tolist()]
    values = np.asarray([(a, b, len(c)) for a, b, c in stats], dtype=np.int32)
    return tuple(values.reshape((-1, 3)).T)


def classify(keys, labels, earlier, arrived, previous, pending, resident, live, fixed):
    """Assign one observed outcome and retain overlapping factors for each error."""
    had_opportunity = earlier.support(keys)
    arrived_support = arrived.support(keys)
    arrived_present = arrived.first[keys] >= 0
    pending_count = np.asarray([pending.get(key, 0) for key in keys], dtype=np.int32)
    pending_closes_gap = (
        (pending_count > 0)
        & arrived_present
        & ~arrived_support
        & (arrived.negative[keys] + arrived.positive[keys] + pending_count >= 3)
    )
    normal, attack, blocks = resident
    resident_present = normal + attack > 0
    resident_support = (normal + attack >= 3) & (blocks >= 2)
    resident_conflict = (normal > 0) & (attack > 0)
    eligible = resident_support & ~resident_conflict
    live_corrects = live == labels
    fixed_corrects = fixed == labels
    if np.any(eligible & (live != (attack > 0))) or np.any(live_corrects & ~eligible):
        raise ValueError("the observed live decision disagrees with resident evidence")
    if np.any((normal > arrived.negative[keys]) | (attack > arrived.positive[keys])):
        raise ValueError("resident labels exceed the arrived history")
    first_occurrence = (earlier.first[keys] < 0) & ~np.isin(keys, previous)
    conditions = (
        first_occurrence,
        pending_closes_gap,
        ~had_opportunity,
        ~arrived_support,
        ~resident_support,
        resident_conflict,
        eligible & ~live_corrects,
        live_corrects,
    )
    cause = np.select(conditions, list(range(len(conditions))), default=len(CAUSES) - 1)
    if np.any(live_corrects != (cause == CAUSES.index("observed_live_correction"))):
        raise ValueError("a reconstructed correction cannot be attributed")
    historical = np.select(
        (
            ~arrived_present,
            ~resident_present,
            resident_conflict,
            ~resident_support,
            ~live_corrects,
        ),
        [0, 1, 3, 2, 4],
        default=5,
    )
    factors = {
        "opportunity": had_opportunity,
        "past_label_conflict": earlier.conflict(keys),
        "arrived_label_conflict": arrived.conflict(keys),
        "resident_label_conflict": resident_conflict,
        "arrived": arrived_present,
        "arrived_correct_label": np.where(
            labels != 0, arrived.positive[keys], arrived.negative[keys]
        )
        > 0,
        "arrived_support": arrived_support,
        "resident": resident_present,
        "resident_correct_label": np.where(labels != 0, attack, normal) > 0,
        "resident_support": resident_support,
        "live_eligible": eligible,
        "pending_closes_support_gap": pending_closes_gap,
        "observed_live_corrects": live_corrects,
        "observed_fixed_corrects": fixed_corrects,
    }
    return cause, historical, factors


def outcome_counts(mask, cause, history, factors):
    result = {"errors": int(mask.sum())}
    for prefix, states, indexes in (
        ("cause", CAUSES, cause),
        ("historical", diagnosis07.STATES, history),
    ):
        values = np.bincount(indexes[mask], minlength=len(states))
        if int(values.sum()) != result["errors"]:
            raise AssertionError(f"{prefix} categories do not reconcile")
        result.update(
            {
                f"{prefix}_{name}": int(value)
                for name, value in zip(states, values, strict=True)
            }
        )
    result.update(
        {f"factor_{name}": int((mask & value).sum()) for name, value in factors.items()}
    )
    opportunity_mask = mask & factors["opportunity"]
    opportunity_counts = np.bincount(cause[opportunity_mask], minlength=len(CAUSES))
    result.update(
        {
            f"opportunity_cause_{name}": int(value)
            for name, value in zip(CAUSES, opportunity_counts, strict=True)
        }
    )
    return result


def past_membership(keys, ton_data):
    seen = np.zeros(len(keys), dtype=bool)
    for period in "ABC":
        source = ton_data / "ton" / f"{period}.npz"
        registration = read_json(
            DRIFT / f"review_extension/provenance/ton/{period}.json"
        )
        with np.load(source, allow_pickle=False) as archive:
            x = archive["X"]
        if (
            hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            != registration["array_sha256"]["X"]
        ):
            raise ValueError(f"{period}: ordered features differ from the registration")
        for start in range(0, len(x), 200_000):
            batch = np.unique(canonical_keys(x[start : start + 200_000]))
            positions = keys.searchsorted(batch)
            valid = positions < len(keys)
            indices = positions[valid][keys[positions[valid]] == batch[valid]]
            seen[indices] = True
        print(f"TON {period}: previous key membership verified", flush=True)
    return seen


def keyed_rates(trace, indexes, seen, *, include_all=False):
    records = []
    evaluated = trace["block"] >= pilot.WARMUP
    strata = []
    if include_all:
        strata.append(("all", evaluated))
    if seen is not None:
        strata.extend(
            (
                ("seen_in_ABC", evaluated & seen[indexes]),
                ("new_in_ABC", evaluated & ~seen[indexes]),
            )
        )
    for name, stratum in strata:
        for label in (0, 1):
            mask = stratum & (trace["label"] == label)
            group_ids, inverse = np.unique(indexes[mask], return_inverse=True)
            sizes = np.bincount(inverse)
            for arm in pilot.ARMS:
                errors = np.bincount(
                    inverse,
                    weights=trace[arm][mask] != label,
                    minlength=len(group_ids),
                )
                records.append(
                    {
                        "stratum": name,
                        "label": label,
                        "policy": arm,
                        "rows": int(sizes.sum()),
                        "keys": len(group_ids),
                        "errors": int(errors.sum()),
                        "error_rate_by_row": float(errors.sum() / sizes.sum())
                        if len(sizes)
                        else None,
                        "mean_error_rate_by_key": float(np.mean(errors / sizes))
                        if len(sizes)
                        else None,
                    }
                )
    return records


def verify_historical_groups(rows, statistics, capture):
    by_group = {}
    for row in rows:
        key = (row["family"], row["error"])
        by_group.setdefault(key, Counter()).update(
            {name: value for name, value in row.items() if isinstance(value, int)}
        )
    names = DRIFT / "adapt07_error_diagnosis/delivery"
    original = read_json(names / "MANIFEST.json")["scientific_files_sha256"]
    if (
        ton_run.file_sha256(names / "ERRORS_BY_GROUP.csv")
        != original["ERRORS_BY_GROUP.csv"]
    ):
        raise ValueError("the historical 07 error table differs")
    expected = [
        row
        for row in diagnosis07.read_csv(names / "ERRORS_BY_GROUP.csv")
        if row["capture"] == capture
    ]
    if set(by_group) != {(row["group"], row["error"]) for row in expected}:
        raise ValueError(f"{capture}: historical error groups differ")
    for archived in expected:
        key = (archived["group"], archived["error"])
        actual = by_group[key]
        lookup = {
            "fit_arrived": "arrived",
            "fit_correct_arrived": "arrived_correct_label",
            "fit_resident": "resident",
            "fit_correct_resident": "resident_correct_label",
            "fit_support_met": "resident_support",
            "fit_eligible": "live_eligible",
            "fixed_corrects": "observed_fixed_corrects",
            "fixed_confirms": "observed_fixed_confirms",
        }
        population_field = "attacks" if archived["error"] == "FN" else "benign"
        support = sum(
            row[population_field]
            for row in statistics
            if row["stage"] == "evaluation" and row["family"] == archived["group"]
        )
        diagnosis07.check_row(
            archived,
            {
                "errors": actual["errors"],
                "group_support": support,
                **{name: actual[f"historical_{name}"] for name in diagnosis07.STATES},
                **{name: actual[f"factor_{field}"] for name, field in lookup.items()},
            },
            f"{capture} {key}",
        )


def checked_boundaries(trace, fit, stream):
    """Validate prediction and feedback cutoffs even in blocks without errors."""
    if trace.ndim != 1 or trace.dtype != TRACE_FIELDS or len(trace) != stream["rows"]:
        raise ValueError("the trace shape or schema differs from reconciliation")
    threshold = stream["threshold"]
    if (
        not np.isfinite(threshold)
        or threshold != stream["provenance"]["threshold_b"]
        or not np.isfinite(trace["score"]).all()
        or not np.array_equal(trace["base"], trace["score"] > threshold)
    ):
        raise ValueError("Frozen/B differs from the saved strict score threshold")
    if np.any(trace["label"] > 1) or np.any(
        (trace["family"] < 0) | (trace["family"] >= len(stream["names"]))
    ):
        raise ValueError("unexpected class or family label in the trace")
    bounds = np.r_[0, np.flatnonzero(np.diff(trace["block"])) + 1, len(trace)]
    blocks = stream["blocks"]
    block_ids = np.arange(blocks)
    sizes = np.diff(bounds)
    if (
        blocks <= pilot.WARMUP
        or stream["evaluated_blocks"] != blocks - pilot.WARMUP
        or len(sizes) != blocks
        or not np.array_equal(trace["block"][bounds[:-1]], block_ids)
        or np.any(sizes[:-1] != pilot.BLOCK_SIZE)
        or not 1 <= sizes[-1] <= pilot.BLOCK_SIZE
    ):
        raise ValueError("trace block coverage differs from reconciliation")
    warmup = bounds[pilot.WARMUP]
    first_end = bounds[pilot.WARMUP + 1]
    if any(
        np.any(trace[arm][:warmup] != -1)
        or not np.isin(trace[arm][warmup:], (0, 1)).all()
        for arm in ("fixed", "live")
    ) or not np.array_equal(
        trace["fixed"][warmup:first_end], trace["live"][warmup:first_end]
    ):
        raise ValueError("the Fixed/Live warm-up frontier differs")

    order = np.argsort(trace["row_id"])
    sorted_ids = trace["row_id"][order]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("duplicate observation ID in the trace")
    snapshots = fit["row_ids"]
    offsets = fit["offsets"]
    if (
        offsets.shape != bounds.shape
        or offsets.dtype.kind != "i"
        or snapshots.ndim != 1
        or snapshots.dtype.kind != "i"
        or offsets[0] != 0
        or offsets[-1] != len(snapshots)
    ):
        raise ValueError("FIT offset or snapshot coverage differs")
    lengths = np.diff(offsets)
    if np.any(lengths < 0) or np.any(lengths > pilot.FIT_CAPACITY):
        raise ValueError("invalid FIT snapshot size")
    for start, stop in itertools.pairwise(offsets):
        ids = snapshots[start:stop]
        if np.any(ids[1:] <= ids[:-1]):
            raise ValueError("FIT snapshot IDs must be sorted and distinct")
    locations = sorted_ids.searchsorted(snapshots)
    if np.any(locations >= len(sorted_ids)) or not np.array_equal(
        sorted_ids[locations], snapshots
    ):
        raise ValueError("FIT observation absent from the source trace")
    positions = order[locations]
    if np.any(
        trace["block"][positions] > np.repeat(block_ids, lengths) - 2
    ) or not np.all(trace["fit_requested"][positions]):
        raise ValueError(
            "FIT contains an observation before arrival or without a FIT request"
        )
    return bounds, offsets, positions


def inspect_stream(trace, fit, stream):
    bounds, offsets, fit_positions = checked_boundaries(trace, fit, stream)
    keys, indexes = np.unique(trace["key"], return_inverse=True)
    earlier, arrived = History(len(keys)), History(len(keys))
    inquiry, statistics, conflicts = [], [], []
    fixed_positions = fit_positions[offsets[pilot.WARMUP] : offsets[pilot.WARMUP + 1]]
    for block, window in enumerate(itertools.pairwise(bounds)):
        start, stop = window
        if block >= 2:
            past = slice(bounds[block - 2], bounds[block - 1])
            earlier.add(indexes[past], trace["label"][past], block - 2)
            requested = trace["fit_requested"][past]
            arrived.add(
                indexes[past][requested], trace["label"][past][requested], block - 2
            )
        local = trace[start:stop]
        local_keys = indexes[start:stop]
        _, inv = np.unique(local_keys, return_inverse=True)
        a = np.bincount(inv[local["label"] == 1], minlength=int(inv.max()) + 1)
        b = np.bincount(inv[local["label"] == 0], minlength=len(a))
        if block >= pilot.WARMUP:
            conflicts.append(
                {
                    "dataset": stream["dataset"],
                    "block": block,
                    "block_rows": len(local),
                    "block_empirical_min_errors": int(np.minimum(a, b).sum()),
                    "past_rows_through_k_minus_2": earlier.rows,
                    "past_empirical_min_errors": earlier.minimum_errors,
                    "rows_with_past_conflict": int(earlier.conflict(local_keys).sum()),
                }
            )
        for family in np.unique(local["family"]):
            group = local[local["family"] == family]
            item = {
                "dataset": stream["dataset"],
                "block": block,
                "stage": "evaluation" if block >= pilot.WARMUP else "warmup",
                "family": stream["names"][family],
                "rows": len(group),
                "attacks": int(group["label"].sum()),
                "benign": int(np.count_nonzero(group["label"] == 0)),
            }
            for arm in pilot.ARMS:
                item.update(
                    {
                        f"{arm}_{field}": value
                        for field, value in (
                            pilot.confusion(group["label"], group[arm].astype(bool))
                            if block >= pilot.WARMUP
                            else dict.fromkeys(pilot.METRICS)
                        ).items()
                    }
                )
            statistics.append(item)
        if block < pilot.WARMUP:
            continue
        error = local["base"] != local["label"]
        if not error.any():
            continue
        positions = fit_positions[offsets[block] : offsets[block + 1]]
        error_keys, truth = local_keys[error], local["label"][error]
        evidence = local_counts(
            indexes[positions],
            trace["label"][positions],
            trace["block"][positions],
            error_keys,
        )
        previous = slice(bounds[block - 1], start)
        previous_keys = indexes[previous]
        pending = Counter(previous_keys[trace["fit_requested"][previous]].tolist())
        cause, history, factors = classify(
            error_keys,
            truth,
            earlier,
            arrived,
            previous_keys,
            pending,
            evidence,
            local["live"][error],
            local["fixed"][error],
        )
        fixed_normal, fixed_attack, fixed_blocks = local_counts(
            indexes[fixed_positions],
            trace["label"][fixed_positions],
            trace["block"][fixed_positions],
            error_keys,
        )
        fixed_eligible = (
            (fixed_normal + fixed_attack >= 3)
            & (fixed_blocks >= 2)
            & ((fixed_normal == 0) | (fixed_attack == 0))
        )
        if np.any(factors["observed_fixed_corrects"] & ~fixed_eligible):
            raise ValueError("the observed fixed correction lacks eligible evidence")
        factors["observed_fixed_confirms"] = fixed_eligible & (
            local["fixed"][error] != truth
        )
        error_families = local["family"][error]
        for family, label in itertools.product(np.unique(error_families), (0, 1)):
            mask = (error_families == family) & (truth == label)
            if mask.any():
                inquiry.append(
                    {
                        "dataset": stream["dataset"],
                        "block": block,
                        "seed": stream["seed"],
                        "family": stream["names"][family],
                        "error": "FN" if label else "FP",
                        "support": int(
                            (
                                (local["family"] == family) & (local["label"] == label)
                            ).sum()
                        ),
                        **outcome_counts(mask, cause, history, factors),
                    }
                )
    evaluated = trace["block"] >= pilot.WARMUP
    label = trace["label"][evaluated]
    ids = indexes[evaluated]
    normal = np.bincount(ids[label == 0], minlength=len(keys))
    attack = np.bincount(ids[label == 1], minlength=len(keys))
    return (
        inquiry,
        statistics,
        conflicts,
        keys,
        indexes,
        {
            "dataset": stream["dataset"],
            "rows": len(label),
            "conflicting_keys": int(((normal > 0) & (attack > 0)).sum()),
            "global_empirical_min_errors": int(np.minimum(normal, attack).sum()),
            "within_block_empirical_min_errors": sum(
                row["block_empirical_min_errors"] for row in conflicts
            ),
        },
    )


def windows(statistics):
    named = {
        "D_intero": (0, 354),
        "prima_di_62": (0, 61),
        "57–269": (57, 269),
        "62–269": (62, 269),
        "62–272": (62, 272),
        "transizione_270–275": (270, 275),
    }
    for name, (start, end) in named.items():
        section = [
            row
            for row in statistics
            if row["dataset"] == "ton" and start <= row["block"] <= end
        ]
        evaluated = [row for row in section if row["stage"] == "evaluation"]
        support = sum(row["rows"] for row in section)
        xss = sum(row["rows"] for row in section if row["family"].lower() == "xss")
        yield {
            "window": name,
            "first_block": start,
            "last_block": end,
            "role": "description_of_D" if name == "D_intero" else "exploratory",
            "rows": support,
            "xss": xss,
            "xss_share": xss / support,
            "normal": sum(row["benign"] for row in section),
            "evaluated_rows": sum(row["rows"] for row in evaluated),
            "evaluated_attacks": sum(row["attacks"] for row in evaluated),
            "evaluated_benign": sum(row["benign"] for row in evaluated),
            **{
                f"{arm}_{name}": sum(row[f"{arm}_{name}"] for row in evaluated)
                for arm in pilot.ARMS
                for name in ("fn", "fp")
            },
        }


def load_reconciliation(directory, expected):
    manifest_path = directory / "RECONCILIATION_MANIFEST.json"
    manifest = read_json(manifest_path)
    identities = [(s["dataset"], s["seed"]) for s in manifest["streams"]]
    if manifest["status"] != "PASS" or tuple(identities) != expected:
        raise ValueError(
            "the diagnostic requires a passing reconciliation of the agreed cases"
        )
    table_path = directory / "RECONCILIATION.csv"
    if ton_run.file_sha256(table_path) != manifest["table_sha256"]:
        raise ValueError("archived reconciliation table hash differs")
    rows = diagnosis07.read_csv(table_path)
    cells = [(r["dataset"], int(r["seed"]), r["policy"]) for r in rows]
    required = [
        (dataset, seed, arm) for dataset, seed in expected for arm in pilot.ARMS
    ]
    if cells != required or any(row["status"] != "MATCH" for row in rows):
        raise ValueError("the reconciliation table lacks an agreed case or policy")
    return manifest_path, manifest["streams"], rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reconciliation", "ton-data", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="reuse the two approved checkpoint traces alongside the extension",
    )
    args = parser.parse_args()
    extension = args.checkpoint is not None
    manifest_path, streams, reconciliation = load_reconciliation(
        args.reconciliation, EXTENSION if extension else CHECKPOINT
    )
    tasks = [(args.reconciliation, stream) for stream in streams]
    original_manifest = {}
    if extension:
        original, checkpoint, reference = load_reconciliation(
            args.checkpoint, CHECKPOINT
        )
        tasks = [(args.checkpoint, stream) for stream in checkpoint] + tasks
        reconciliation = reference + reconciliation
        original_manifest["checkpoint_reconciliation_manifest_sha256"] = (
            ton_run.file_sha256(original)
        )
    tasks.sort(
        key=lambda task: (
            task[1]["dataset"] != "ton",
            task[1]["dataset"],
            task[1]["seed"],
        )
    )

    causes, families, conflicts, global_conflicts, strata, all_windows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    ton_keys, seen = None, None
    for folder, stream in tasks:
        dataset, seed = stream["dataset"], stream["seed"]
        directory = folder / trace_directory(dataset, seed)
        if set(stream["local_trace"]) != {
            "TRACE.npy",
            "FIT_START.npz",
        }:
            raise ValueError("unexpected seed or local trace inventory")
        for name, record in stream["local_trace"].items():
            checked_file(directory / name, record)
        trace = np.load(directory / "TRACE.npy", mmap_mode="r", allow_pickle=False)
        with np.load(directory / "FIT_START.npz", allow_pickle=False) as fit:
            result = inspect_stream(trace, fit, stream)
        error_rows, family_rows, conflict_rows, keys, indexes, global_row = result
        if dataset == "ton":
            if ton_keys is None:
                ton_keys, seen = keys, past_membership(keys, args.ton_data)
            elif not np.array_equal(keys, ton_keys):
                raise ValueError(
                    "TON key universe differs across input-identical seeds"
                )
            window_rows = list(windows(family_rows))
            rates = keyed_rates(trace, indexes, seen, include_all=extension)
        else:
            verify_historical_groups(
                error_rows, family_rows, dataset.removeprefix("iot23-")
            )
            window_rows = []
            rates = (
                keyed_rates(trace, indexes, None, include_all=True) if extension else []
            )
        if extension:
            for rows in (family_rows, conflict_rows, [global_row], window_rows, rates):
                for row in rows:
                    row.update(dataset=dataset, seed=seed)
        causes.extend(error_rows)
        families.extend(family_rows)
        conflicts.extend(conflict_rows)
        global_conflicts.append(global_row)
        strata.extend(rates)
        all_windows.extend(window_rows)
        print(f"PASS diagnostic {dataset}/seed{seed}", flush=True)

    base_errors = {
        (row["dataset"], int(row["seed"]), row["policy"]): (
            int(row["fn"]),
            int(row["fp"]),
        )
        for row in reconciliation
    }
    for _, stream in tasks:
        name, seed = stream["dataset"], stream["seed"]
        count = Counter()
        for row in causes:
            if (row["dataset"], row["seed"]) == (name, seed):
                count[row["error"]] += row["errors"]
        if (count["FN"], count["FP"]) != base_errors[name, seed, "base"]:
            raise ValueError(
                f"{name}/seed{seed}: diagnosis does not cover the original FN and FP"
            )
    args.out.mkdir(parents=True)
    products = (
        ("OSTACOLI_PER_BLOCCO.csv", causes),
        ("METRICHE_PER_FAMIGLIA.csv", families),
        ("CONFLITTI_PER_BLOCCO.csv", conflicts),
        ("CONFLITTI_GLOBALI.csv", global_conflicts),
        ("TON_FINESTRE.csv", all_windows),
        ("TASSI_PER_CHIAVE.csv" if extension else "TON_STRATI_CHIAVI.csv", strata),
    )
    if extension:
        products = (("RICONCILIAZIONE_COMPLETA.csv", reconciliation), *products)
    for filename, rows in products:
        ton_run.csv_write(args.out / filename, tuple(rows[0]), rows)
    ton_run.json_write(
        args.out / "DIAGNOSTIC_MANIFEST.json",
        {
            "status": "PASS",
            "execution_commit": git("rev-parse", "HEAD"),
            "script_sha256": ton_run.file_sha256(Path(__file__)),
            "reconciliation_manifest_sha256": ton_run.file_sha256(manifest_path),
            **original_manifest,
            "files": {
                name: {
                    "bytes": (args.out / name).stat().st_size,
                    "sha256": ton_run.file_sha256(args.out / name),
                }
                for name, _ in products
            },
        },
    )


if __name__ == "__main__":
    main()
