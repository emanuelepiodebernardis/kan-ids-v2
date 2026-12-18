"""Publish comparable flow and equal-key summaries for the approved seven cases."""

import argparse
from collections import Counter
from pathlib import Path

from reconcile import (
    CHECKPOINT,
    EXTENSION,
    checked_file,
    diagnosis07,
    git,
    read_json,
    ton_run,
)

ARMS = ("base", "fixed", "live")


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def case_id(row):
    return row["dataset"], int(row["seed"])


def flow_rows(reconciliation, obstacles):
    counts = {}
    for row in obstacles:
        key = (*case_id(row), row["error"])
        counts.setdefault(key, Counter()).update(
            {
                name: int(value)
                for name, value in row.items()
                if name == "errors"
                or name.startswith(("cause_", "factor_", "opportunity_cause_"))
            }
        )
    for dataset, seed in sorted(
        (*CHECKPOINT, *EXTENSION), key=lambda x: (x[0] != "ton", x)
    ):
        base, fixed, live = (reconciliation[dataset, seed, arm] for arm in ARMS)
        fn = counts.get((dataset, seed, "FN"), Counter())
        fp = counts.get((dataset, seed, "FP"), Counter())
        final = {"dataset": dataset, "seed": seed, "rows": int(base["rows"])}
        for field in ("attacks", "benign"):
            final[field] = int(base[field])
            if any(row[field] != base[field] for row in (fixed, live)):
                raise ValueError(f"{dataset}/{seed}: policy denominators differ")
        for kind, group, denominator in (
            ("fn", fn, final["attacks"]),
            ("fp", fp, final["benign"]),
        ):
            if group["errors"] != int(base[kind]):
                raise ValueError(f"{dataset}/{seed}: original {kind} coverage differs")
            for arm, row in zip(ARMS, (base, fixed, live), strict=True):
                final[f"{arm}_{kind}"] = int(row[kind])
                final[f"{arm}_{kind}_rate"] = rate(int(row[kind]), denominator)
            for field in (
                "factor_opportunity",
                "opportunity_cause_selection",
                "opportunity_cause_retention",
                "opportunity_cause_delay",
                "opportunity_cause_conflict",
                "opportunity_cause_decision",
                "cause_indeterminate",
                "factor_observed_live_corrects",
                "factor_observed_fixed_corrects",
            ):
                final[f"{kind}_{field}"] = group[field]
            final[f"{kind}_opportunity_share"] = rate(
                group["factor_opportunity"], group["errors"]
            )
            final[f"{kind}_selection_among_opportunities"] = rate(
                group["opportunity_cause_selection"], group["factor_opportunity"]
            )
        for control in ("base", "fixed"):
            for field, column in (("tp", "fn"), ("fp", "fp")):
                # With paired denominators, gaining a TP removes one FN.
                sign = -1 if field == "tp" else 1
                final[f"live_vs_{control}_delta_{field}"] = sign * (
                    final[f"live_{column}"] - final[f"{control}_{column}"]
                )
        yield final


def key_rows(reconciliation, source):
    if len(source) != len(
        {(*case_id(r), r["stratum"], int(r["label"]), r["policy"]) for r in source}
    ):
        raise ValueError("duplicate key-rate record")
    all_cells = {
        (*case_id(r), int(r["label"]), r["policy"]): r
        for r in source
        if r["stratum"] == "all"
    }
    expected = {
        (dataset, seed, label, arm)
        for dataset, seed in (*CHECKPOINT, *EXTENSION)
        for label in (0, 1)
        for arm in ARMS
    }
    if all_cells.keys() != expected:
        raise ValueError("unequal case coverage between flow and key evaluations")
    for cell, row in all_cells.items():
        dataset, seed, label, arm = cell
        count = reconciliation[dataset, seed, arm]
        population, error = ("attacks", "fn") if label else ("benign", "fp")
        if int(row["rows"]) != int(count[population]) or int(row["errors"]) != int(
            count[error]
        ):
            raise ValueError(
                f"{dataset}/{seed}: key and flow evaluations use different rows"
            )
    for row in source:
        yield {
            "dataset": row["dataset"],
            "seed": int(row["seed"]),
            "stratum": row["stratum"],
            "class": "attack" if row["label"] == "1" else "benign",
            "policy": row["policy"],
            "keys": int(row["keys"]),
            "mean_error_rate_by_key": row["mean_error_rate_by_key"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.diagnostic
    reference = root / "DIAGNOSTIC_MANIFEST.json"
    manifest = read_json(reference)
    if (
        manifest["status"] != "PASS"
        or "checkpoint_reconciliation_manifest_sha256" not in manifest
    ):
        raise ValueError("the final comparison requires the full reconciled diagnostic")
    names = (
        "RICONCILIAZIONE_COMPLETA.csv",
        "OSTACOLI_PER_BLOCCO.csv",
        "TASSI_PER_CHIAVE.csv",
    )
    for name in names:
        checked_file(root / name, manifest["files"][name])
    combined, obstacles, keys = (diagnosis07.read_csv(root / name) for name in names)
    reconciliation = {(*case_id(row), row["policy"]): row for row in combined}
    if len(reconciliation) != len(combined):
        raise ValueError("duplicate reconciliation record")
    products = (
        ("CONFRONTO_PER_FLUSSO.csv", list(flow_rows(reconciliation, obstacles))),
        ("CONFRONTO_PER_CHIAVE.csv", list(key_rows(reconciliation, keys))),
    )
    args.out.mkdir(parents=True)
    for name, rows in products:
        ton_run.csv_write(args.out / name, tuple(rows[0]), rows)
    ton_run.json_write(
        args.out / "COMPARISON_MANIFEST.json",
        {
            "status": "PASS",
            "execution_commit": git("rev-parse", "HEAD"),
            "script_sha256": ton_run.file_sha256(Path(__file__)),
            "diagnostic_manifest_sha256": ton_run.file_sha256(reference),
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
