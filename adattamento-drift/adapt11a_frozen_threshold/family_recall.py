"""Publish attack-family recall using the already evaluated global thresholds."""

import argparse
import csv
from pathlib import Path

import numpy as np
from run import (
    ARMS,
    METRICS,
    SEEDS,
    admit_directory,
    checked_file,
    historical,
    read_csv,
)
from thresholds import SEGMENTS, counts


def family_rows(view, alarms, names, expected):
    attacks = view["label"] == 1
    family = view["family"][attacks]
    if np.any((family <= 0) | (family >= len(names))):
        raise ValueError("unrecognized family on an attack")
    if counts(attacks, alarms) != tuple(int(expected[name]) for name in METRICS):
        raise ValueError("family analysis does not reproduce the published confusion")
    support = np.bincount(family, minlength=len(names))
    tp = np.bincount(family[alarms[attacks]], minlength=len(names))
    return [
        {
            "family": name,
            "attacks": int(n),
            "tp": int(found),
            "fn": int(n - found),
            "recall": found / n if n else None,
            "status": "measured" if n else "family_absent",
        }
        for name, n, found in zip(names[1:], support[1:], tp[1:], strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "extension", "results", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    manifest = historical.load_json(args.results / "MANIFEST.json")
    if manifest["status"] != "PASS":
        raise ValueError("the execution manifest lacks PASS")
    for name in ("CONFRONTI.csv", "SOGLIA_PER_BLOCCO.csv", "RICONCILIAZIONE.csv"):
        checked_file(args.results / name, manifest["files"][name])
    verified = {
        int(row["seed"]): row for row in read_csv(args.results / "RICONCILIAZIONE.csv")
    }
    source = admit_directory(args.checkpoint, "risultati") | admit_directory(
        args.extension, "estensione"
    )
    comparison = read_csv(args.results / "CONFRONTI.csv")
    ledger = read_csv(args.results / "SOGLIA_PER_BLOCCO.csv")

    rows = []
    for seed in SEEDS:
        entry = source[seed]
        path = (
            args.checkpoint / "ton"
            if seed == 42
            else args.extension / f"ton-seed{seed}"
        ) / "TRACE.npy"
        sha = checked_file(path, entry["local_trace"]["TRACE.npy"])
        if verified[seed]["status"] != "MATCH" or verified[seed]["trace_sha256"] != sha:
            raise ValueError(f"unreconciled trace for TON/{seed}")
        trace = np.load(path, mmap_mode="r", allow_pickle=False)
        names = entry["names"]
        if names[0] != "normal":
            raise ValueError("unexpected TON family coding")
        states = [row for row in ledger if int(row["seed"]) == seed]
        if [int(row["block"]) for row in states] != list(range(entry["blocks"])):
            raise ValueError(f"invalid threshold ledger for TON/{seed}")
        accepted = np.array([float(row["threshold"]) for row in states])
        block_index = trace["block"].copy()
        for segment, (first, last) in SEGMENTS.items():
            left, right = block_index.searchsorted([first, last + 1])
            view = trace[left:right]
            selected = [
                row
                for row in comparison
                if int(row["seed"]) == seed
                and row["segment"] == segment
                and (row["method"] != "ROC retrospettiva" or row["cap_pct"] == "1.0")
            ]
            if len(selected) != 5 or {row["method"] for row in selected} != {
                *ARMS,
                "Soglia causale",
                "ROC retrospettiva",
            }:
                raise ValueError(
                    f"unexpected family comparison for TON/{seed} {segment}"
                )
            for row in selected:
                method = row["method"]
                if method in ARMS:
                    alarms = view[ARMS[method]].astype(bool)
                elif method == "Soglia causale":
                    alarms = view["score"] > accepted[view["block"]]
                else:
                    alarms = view["score"] > float(row["threshold"])
                for record in family_rows(view, alarms, names, row):
                    rows.append(
                        {
                            "seed": seed,
                            "segment": segment,
                            "method": method,
                            "cap_pct": row["cap_pct"],
                            **record,
                            "segment_benign": int(row["benign"]),
                            "segment_fp": int(row["fp"]),
                            "segment_fpr": float(row["fpr"]),
                        }
                    )
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
