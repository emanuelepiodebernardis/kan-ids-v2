"""Verify the sole ADAPT-09 confirmation capture before fitting or scoring."""

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run_zero_positive as pilot

legacy = pilot.legacy
primary = pilot.primary
SCENARIO = "43-1"
BASE = "e0a66c378e55ccafdcccb5063589ad15614409a2"
PROTOCOL = "147847f4a914d6b10ca3a23957067423e6eb1c02"
HISTORY = (
    legacy.HERE / "delivery/PREFLIGHT.json",
    pilot.PREFLIGHT,
)
PERIODS = (
    ("A", "A"),
    ("B", "B"),
    ("D", "D"),
    ("D_warmup", None),
    ("D_evaluated", "D_evaluated"),
)
COUNT_FIELDS = ("rows", "benign", "malicious")


def provenance():
    commit, sources = pilot.checked_sources()
    git = primary.git
    if git("merge-base", PROTOCOL, commit) != PROTOCOL:
        raise ValueError("the 43-1 protocol must precede the measurement")
    for path, ref in (
        (Path(__file__), commit),
        (HERE / "PROTOCOL.md", PROTOCOL),
        (Path(pilot.__file__), BASE),
        *[(path, BASE) for path in HISTORY],
    ):
        name = path.relative_to(primary.REPO).as_posix()
        if git("hash-object", name) != git("rev-parse", f"{ref}:{name}"):
            raise ValueError(f"source differs from committed file: {name}")
        sources[name] = legacy.source.sha256(path)
    return commit, sources


def inspect(log):
    record = legacy.inspect(log)
    if "first_flow_start_utc" in record:
        start = record["first_flow_start_utc"]
        end = legacy.acquisition_end(record)
        # legacy.inspect already compares with the ADAPT-07 captures.
        for path in HISTORY:
            for scenario, prior in json.loads(path.read_bytes())["captures"].items():
                if max(start, prior["first_flow_start_utc"]) <= min(
                    end, legacy.acquisition_end(prior)
                ):
                    record["reasons"].append(f"acquisition period overlaps {scenario}")
    if record["reasons"]:
        record["status"] = "BLOCKED"
    else:
        legacy.validate_support(record["support"])
    return record


def support_rows(record):
    support = record.get("support", {})
    evaluation = support.get("D_evaluated")
    full = support.get("D")
    rows = []
    for period, key in PERIODS:
        counts = support.get(key, {})
        if key is None and full is not None and evaluation is not None:
            counts = {field: full[field] - evaluation[field] for field in COUNT_FIELDS}
        rows.append(
            {"period": period, **{field: counts.get(field) for field in COUNT_FIELDS}}
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    commit, sources = provenance()
    started = perf_counter()
    record = inspect(legacy.log_path(args.root, SCENARIO))
    args.out.mkdir(parents=True)
    support = args.out / "SUPPORT.csv"
    primary.csv_write(support, ("period", *COUNT_FIELDS), support_rows(record))
    primary.json_write(
        args.out / "PREFLIGHT.json",
        {
            "status": record["status"],
            "scenario": SCENARIO,
            "protocol_commit": PROTOCOL,
            "preflight_commit": commit,
            "source_hashes": sources,
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": legacy.np.__version__,
            },
            "seconds": perf_counter() - started,
            "support_csv_sha256": legacy.source.sha256(support),
            "capture": record,
        },
    )
    print(f"Preflight {SCENARIO}: {record['status']}", flush=True)
    return 0 if record["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
