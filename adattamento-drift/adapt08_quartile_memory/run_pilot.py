"""Run one preregistered, paired ADAPT-08 pilot on a new IoT-23 capture."""

import argparse
import hashlib
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
ADAPT07 = HERE.parent / "adapt07_independent_captures"
sys.path.insert(0, str(ADAPT07))

import preflight as source
import run_primary as primary
from adapt06i_recurring_feedback.pilot import (
    EVENTS,
    apply_dictionary,
    transition_masks,
    vector_digest,
)

PROTOCOL = "cadd42d3202643dc7c71ee9c46ec84854a41f140"
BASE = "7ec22ac801bc7b880c9a9b6f9911f2d9585f2cfa"
CANDIDATES = ("60-1", "9-1")
AMENDMENT = "cb1d49a8df706bbda4265d8d0ea89120448546ee"
SCREENING_DELIVERY = "bb5c8856f3ee145e78e33b9dcc70c1752f72700c"
SCREENING_ORDER = ("7-1", "52-1", "43-1")
APPROVED_PREFLIGHT_SHA256 = (
    "970475abcb17b8b27be800f973843844b519bf6b28aa51796be97c15fad25dee"
)
ARMS = ("frozen", "exact_live", "bands_fixed", "bands_live")
FEATURE_COUNT = len(source.FEATURES)


def check_commit():
    commit = primary.git("rev-parse", "HEAD")
    if primary.git("merge-base", PROTOCOL, commit) != PROTOCOL:
        raise ValueError("the protocol must precede this execution")
    dependencies = (
        ADAPT07 / "run_primary.py",
        ADAPT07 / "capture_data.py",
        ADAPT07 / "preflight.py",
        ADAPT07 / "PREFLIGHT.json",
        ADAPT07 / "PREFLIGHT_35_1.json",
        HERE.parent / "adapt06_prospective_gate/core.py",
        HERE.parent / "adapt06i_recurring_feedback/pilot.py",
        HERE.parent / "adapt05_occurrence/roles.py",
        HERE.parent / "ton_temporal/calibrazione_recente.py",
        HERE.parent / "ton_temporal/replay.py",
        HERE.parent / "ton_temporal/soglia_bilanciata.py",
    )
    sources = {}
    for file, reference in (
        (Path(__file__), commit),
        (HERE / "PROTOCOL.md", PROTOCOL),
        *((file, BASE) for file in dependencies),
    ):
        name = file.relative_to(primary.REPO).as_posix()
        if primary.git("hash-object", name) != primary.git(
            "rev-parse", f"{reference}:{name}"
        ):
            raise ValueError(f"source differs from committed version: {name}")
        sources[name] = source.sha256(file)
    return commit, sources


def log_path(root, scenario):
    return root / f"iot23-{scenario}.log"


def inspect(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        stream.seek(max(0, size - 4096))
        tail = stream.read().rstrip().splitlines()
    if not tail or not tail[-1].startswith(b"#close\t"):
        raise ValueError(f"{path.name}: verify transport completeness before admission")
    result = {"file": path.name, "bytes": size, "sha256": source.sha256(path)}
    try:
        result.update(source.inspect_log(path))
    except (ValueError, OverflowError) as exc:
        result.update(status="BLOCKED", reasons=[str(exc)])
        return result

    start = result["first_flow_start_utc"]
    end = acquisition_end(result)
    for scenario, old in previous_captures().items():
        if max(start, old["first_flow_start_utc"]) <= min(end, acquisition_end(old)):
            result["reasons"].append(
                f"acquisition period overlaps the earlier {scenario}"
            )
            result["status"] = "BLOCKED"
    return result


def acquisition_end(record):
    return max(
        record["last_flow_start_utc"],
        record["last_complete_feature_ready_proxy_utc"] or "",
    )


def previous_captures():
    captures = {}
    for filename in ("PREFLIGHT.json", "PREFLIGHT_35_1.json"):
        report = json.loads((ADAPT07 / filename).read_bytes())
        captures.update(report["captures"])
    return captures


def preflight(root, out, commit, sources):
    report = {
        "protocol_commit": PROTOCOL,
        "preflight_commit": commit,
        "source_hashes": sources,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "captures": {},
    }
    selected = None
    for scenario in CANDIDATES:
        record = inspect(log_path(root, scenario))
        report["captures"][scenario] = record
        print(f"Preflight {scenario}: {record['status']}", flush=True)
        if record["status"] == "PASS":
            selected = scenario
            break
        # Preserve a valid primary exclusion even before the reserve is downloaded.
        if scenario == CANDIDATES[0] and not log_path(root, CANDIDATES[1]).is_file():
            break
    report.update(selected=selected, status="PASS" if selected else "BLOCKED")
    primary.json_write(out, report)
    return 0 if selected else 2


def validate_support(support):
    """Enforce the structural admission even when consuming a saved report."""
    for period in ("A", "B", "D", "D_evaluated"):
        counts = support[period]
        if any(
            type(counts[name]) is not int or counts[name] < 0
            for name in ("rows", "benign", "malicious")
        ):
            raise ValueError(f"invalid class counts in {period}")
        if counts["benign"] + counts["malicious"] != counts["rows"]:
            raise ValueError(f"class counts do not sum to rows in {period}")
        if period != "D" and min(counts["benign"], counts["malicious"]) == 0:
            raise ValueError(f"missing class support in {period}")
    full, evaluated = support["D"], support["D_evaluated"]
    if (
        full["rows"] <= source.WARMUP_ROWS
        or evaluated["rows"] != full["rows"] - source.WARMUP_ROWS
        or any(evaluated[label] > full[label] for label in ("benign", "malicious"))
    ):
        raise ValueError("D support does not reconcile with the preregistered warm-up")


def checked_input(root, path):
    raw = path.read_bytes()
    report = json.loads(raw)
    scenario = report["selected"]
    captures = report["captures"]
    if "amendment_commit" in report:
        if (
            report["amendment_commit"] != AMENDMENT
            or tuple(report["candidate_order"]) != SCREENING_ORDER
            or tuple(captures) != SCREENING_ORDER[:2]
            or report["status"] != "PASS"
            or scenario != "52-1"
            or report["next_candidate"] is not None
            or captures["7-1"]["status"] != "BLOCKED"
            or captures[scenario]["status"] != "PASS"
        ):
            raise ValueError(
                "amended preflight must preserve the approved order and first PASS"
            )
        if hashlib.sha256(raw).hexdigest() != APPROVED_PREFLIGHT_SHA256:
            raise ValueError(
                "amended preflight SHA-256 differs from the approved report"
            )
    elif (
        report["protocol_commit"] != PROTOCOL
        or report["status"] != "PASS"
        or scenario not in CANDIDATES
        or tuple(captures) != CANDIDATES[: CANDIDATES.index(scenario) + 1]
        or captures[scenario]["status"] != "PASS"
        or (
            scenario == CANDIDATES[1] and captures[CANDIDATES[0]]["status"] != "BLOCKED"
        )
    ):
        raise ValueError("preflight does not admit the preregistered capture")
    record = captures[scenario]
    validate_support(record["support"])
    log = log_path(root, scenario)
    if (
        record["file"] != log.name
        or record["bytes"] != log.stat().st_size
        or record["sha256"] != source.sha256(log)
    ):
        raise ValueError("log does not match the passing preflight")
    return scenario, record, log


def estimate_edges(a):
    estimates = np.quantile(
        a.astype(np.float64), (0.25, 0.5, 0.75), axis=0, method="linear"
    )
    return tuple(np.unique(column) for column in estimates.T)


def band_keys(features, edges):
    bins = np.column_stack(
        [
            np.searchsorted(boundaries, features[:, column], side="right")
            for column, boundaries in enumerate(edges)
        ]
    )
    return tuple(map(tuple, bins.tolist()))


@dataclass(frozen=True)
class Lookup:
    labels: dict
    conflicts: frozenset


def build_lookup(entries, keys, block):
    groups = defaultdict(list)
    ids = set()
    for entry, key in zip(entries, keys, strict=True):
        if (
            entry.observation_id in ids
            or entry.source != "fit"
            or entry.observation_block + 2 > block
        ):
            raise ValueError("duplicate, non-FIT or unarrived observation in lookup")
        ids.add(entry.observation_id)
        groups[key].append(entry)
    labels = {}
    conflicts = set()
    for key, group in groups.items():
        classes = {entry.label for entry in group}
        if len(classes) > 1:
            conflicts.add(key)
        elif len(group) >= 3 and len({entry.observation_block for entry in group}) >= 2:
            labels[key] = classes.pop()
    return Lookup(labels, frozenset(conflicts))


def compare(labels, candidate, control):
    result = dict(
        zip(
            EVENTS,
            (int(mask.sum()) for mask in transition_masks(labels, candidate, control)),
            strict=True,
        )
    )
    result["delta_tp"] = result["attacks_recovered"] - result["attacks_lost"]
    result["delta_fp"] = result["false_alarms_added"] - result["false_alarms_corrected"]
    result["changed_rows"] = sum(result[event] for event in EVENTS)
    return result


def evaluate_block(features, labels, baseline, edges, lookups, seen):
    exact = tuple(vector_digest(vector) for vector in features)
    bands = band_keys(features, edges)
    predictions = {"frozen": baseline}
    metrics = {
        "rows": len(labels),
        "attacks": int(labels.sum()),
        "benign": len(labels) - int(labels.sum()),
    }
    for arm, keys in zip(ARMS[1:], (exact, bands, bands), strict=True):
        lookup = lookups[arm]
        predictions[arm], eligible = apply_dictionary(baseline, keys, lookup.labels)
        frequencies = Counter(keys)
        matched = lookup.labels.keys() & frequencies.keys()
        conflicting = lookup.conflicts & frequencies.keys()
        seen[arm]["eligible"].update(matched)
        seen[arm]["conflicting"].update(conflicting)
        seen[arm]["memory_conflicts"].update(lookup.conflicts)
        metrics.update(
            {
                f"{arm}_eligible_rows": int(eligible.sum()),
                f"{arm}_eligible_keys": len(matched),
                f"{arm}_conflict_rows": sum(frequencies[key] for key in conflicting),
                f"{arm}_conflict_keys": len(conflicting),
                f"{arm}_conflict_keys_in_memory": len(lookup.conflicts),
            }
        )
    for arm, pred in predictions.items():
        metrics.update(
            {
                f"{arm}_{name}": count
                for name, count in primary.confusion(labels, pred).items()
            }
        )
    for arm in ARMS[:-1]:
        pair = compare(labels, predictions["bands_live"], predictions[arm])
        metrics.update({f"vs_{arm}_{name}": value for name, value in pair.items()})
    return metrics


def replay(data, scenario, predict, edges):
    memory = primary.ClassFifoMemory(primary.FIT_CAPACITY, primary.FIT_QUOTA)
    requests = hashlib.sha256()
    pending = np.empty(0, dtype=np.intp)
    blocks, feedback = [], []
    totals = Counter()
    seen = {
        arm: {name: set() for name in ("eligible", "conflicting", "memory_conflicts")}
        for arm in ARMS[1:]
    }
    fixed = None
    for block, start in enumerate(
        range(data.cuts[1], len(data.labels), primary.BLOCK_SIZE)
    ):
        stop = min(start + primary.BLOCK_SIZE, len(data.labels))
        entries = memory.copy_entries()
        if block >= primary.WARMUP:
            vectors = np.array([entry.features for entry in entries]).reshape(
                -1, FEATURE_COUNT
            )
            exact = build_lookup(entries, map(vector_digest, vectors), block)
            bands = build_lookup(entries, band_keys(vectors, edges), block)
            if block == primary.WARMUP:
                fixed = bands
            features, labels = data.features[start:stop], data.labels[start:stop]
            metrics = evaluate_block(
                features,
                labels,
                predict(features),
                edges,
                dict(zip(ARMS[1:], (exact, fixed, bands), strict=True)),
                seen,
            )
            if block == primary.WARMUP and metrics["vs_bands_fixed_changed_rows"]:
                raise AssertionError(
                    "fixed and live bands differ at the warm-up boundary"
                )
            totals.update(metrics)
            blocks.append({"block": block, **metrics})

        control, fit = primary.schedule(
            stop - start, int(scenario.split("-")[0]), block
        )
        for indices in (control, fit):
            requests.update(np.asarray([block, len(indices)], dtype="<i8").tobytes())
            requests.update(
                np.asarray(data.row_ids[start + indices], dtype="<i8").tobytes()
            )
        latest = max((item.observation_block for item in entries), default=None)
        if latest is not None and latest > block - 2:
            raise AssertionError("future FIT label at prediction")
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
        feedback.append(
            {
                "block": block,
                "rows": stop - start,
                "control_requests": len(control),
                "fit_requests": len(fit),
                "fit_size_at_start": len(entries),
                "fit_latest_observation_block_at_start": latest,
                "fit_size_at_end": len(snapshot),
                "fit_ids_after_arrival_sha256": hashlib.sha256(
                    snapshot.tobytes()
                ).hexdigest(),
            }
        )
    if not blocks:
        raise ValueError("missing evaluated blocks")
    return blocks, feedback, totals, seen, requests.hexdigest()


def summarize(totals, seen):
    rows, pairs = [], []
    for arm in ARMS:
        counts = {name: totals[f"{arm}_{name}"] for name in ("tp", "fp", "fn", "tn")}
        attacks, benign = totals["attacks"], totals["benign"]
        if (
            counts["tp"] + counts["fn"] != attacks
            or counts["fp"] + counts["tn"] != benign
        ):
            raise AssertionError("class denominators differ between arms")
        rows.append(
            {
                "policy": arm,
                **counts,
                "attacks": attacks,
                "benign": benign,
                "recall": counts["tp"] / attacks if attacks else None,
                "fpr": counts["fp"] / benign if benign else None,
                "eligible_rows": totals[f"{arm}_eligible_rows"]
                if arm in seen
                else None,
                "coverage": totals[f"{arm}_eligible_rows"] / totals["rows"]
                if arm in seen
                else None,
                "eligible_key_count": len(seen[arm]["eligible"])
                if arm in seen
                else None,
                "conflict_rows": totals[f"{arm}_conflict_rows"]
                if arm in seen
                else None,
                "conflict_key_count": len(seen[arm]["conflicting"])
                if arm in seen
                else None,
                "conflict_key_count_in_memory": len(seen[arm]["memory_conflicts"])
                if arm in seen
                else None,
            }
        )
    for arm in ARMS[:-1]:
        paired = {
            key: totals[f"vs_{arm}_{key}"]
            for key in (*EVENTS, "delta_tp", "delta_fp", "changed_rows")
        }
        for metric in ("tp", "fp"):
            if (
                paired[f"delta_{metric}"]
                != totals[f"bands_live_{metric}"] - totals[f"{arm}_{metric}"]
            ):
                raise AssertionError(f"unreconciled paired delta for {arm}")
        pairs.append(
            {
                "candidate": "bands_live",
                "control": arm,
                **paired,
                "favorable": paired["delta_tp"] > 0 and paired["delta_fp"] <= 0,
            }
        )
    return rows, pairs


def run(root, report, out, commit, sources):
    if any(os.environ.get(name) != "1" for name in primary.THREADS):
        raise ValueError("configure all four thread limits to 1 before running")
    scenario, record, log = checked_input(root, report)
    preflight_sha256 = source.sha256(report)
    preflight_origin = {}
    if scenario == "52-1":
        if primary.git("merge-base", SCREENING_DELIVERY, commit) != SCREENING_DELIVERY:
            raise ValueError("the approved screening delivery must precede the pilot")
        if preflight_sha256 != APPROVED_PREFLIGHT_SHA256:
            raise ValueError("amended preflight changed after admission")
        preflight_origin = {
            "amendment_commit": AMENDMENT,
            "screening_delivery_commit": SCREENING_DELIVERY,
        }
    started = perf_counter()
    data = primary.load_capture(log, record["support"])
    load_seconds = perf_counter() - started
    started = perf_counter()
    a = data.features[: data.cuts[0]]
    edges = estimate_edges(a)
    ranges = list(zip(a.min(axis=0).tolist(), a.max(axis=0).tolist(), strict=True))
    quartile_seconds = perf_counter() - started
    out.mkdir(parents=True)
    predict, state = primary.prepare_frozen(data, out / "AB.npz")
    print(f"{scenario}: frozen A/B model and A quartiles ready", flush=True)
    started = perf_counter()
    blocks, feedback, totals, seen, digest = replay(data, scenario, predict, edges)
    replay_seconds = perf_counter() - started
    policies, pairs = summarize(totals, seen)
    for name, rows in (
        ("RESULTS.csv", policies),
        ("PAIRS.csv", pairs),
        ("BLOCKS.csv", blocks),
        ("FEEDBACK.csv", feedback),
    ):
        primary.csv_write(out / name, tuple(rows[0]), rows)
    primary.json_write(
        out / "QUARTILES.json",
        {
            name.decode("ascii"): {
                "a_min": limits[0],
                "a_max": limits[1],
                "edges": cuts.tolist(),
            }
            for name, limits, cuts in zip(source.FEATURES, ranges, edges, strict=True)
        },
    )
    products = sorted(out.iterdir())
    peak, method = primary.picco_rss()
    primary.json_write(
        out / "MANIFEST.json",
        {
            "status": "PASS",
            "protocol_commit": PROTOCOL,
            "execution_commit": commit,
            "scenario": scenario,
            "seed": primary.SEED,
            "preflight_sha256": preflight_sha256,
            **preflight_origin,
            "source_hashes": sources,
            "input": {name: record[name] for name in ("file", "sha256", "bytes")},
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "threads": dict.fromkeys(primary.THREADS, 1),
            },
            "base_initialization": state,
            "seconds": {
                "load": load_seconds,
                "quartiles": quartile_seconds,
                "replay": replay_seconds,
            },
            "peak_process_rss_mib": peak,
            "peak_process_rss_method": method,
            "evaluated_blocks": len(blocks),
            "full_stream_blocks": len(feedback),
            "requested_id_role_sequence_sha256": digest,
            "requests": {
                name: sum(row[f"{field}_requests"] for row in feedback)
                for name, field in (("CONTROL", "control"), ("RANDOM_FIT", "fit"))
            },
            "files": {
                path.name: {"sha256": source.sha256(path), "bytes": path.stat().st_size}
                for path in products
            },
        },
    )
    print(
        f"PASS {scenario}: {len(blocks)} evaluated blocks, {totals['rows']} paired observations",
        flush=True,
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("preflight")
    pilot = commands.add_parser("pilot")
    for command in (audit, pilot):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    pilot.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    commit, sources = check_commit()
    if args.command == "preflight":
        return preflight(args.root, args.out, commit, sources)
    return run(args.root, args.preflight, args.out, commit, sources)


if __name__ == "__main__":
    raise SystemExit(main())
