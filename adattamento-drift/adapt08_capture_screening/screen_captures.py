"""Screen the preregistered IoT-23 captures in order using structural checks only."""

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ADAPT08 = HERE.parent / "adapt08_quartile_memory"
sys.path.insert(0, str(ADAPT08))

import run_pilot as original

AMENDMENT = "cb1d49a8df706bbda4265d8d0ea89120448546ee"
ORIGINAL_DELIVERY = "865e8bc967d3409e0a2e69fb623a5abd9ddbc8af"
CANDIDATES = ("7-1", "52-1", "43-1")
ORIGINAL_PREFLIGHT = ADAPT08 / "delivery/PREFLIGHT.json"
sha256 = original.source.sha256


def provenance():
    commit, sources = original.check_commit()
    git = original.primary.git
    if git("merge-base", AMENDMENT, commit) != AMENDMENT:
        raise ValueError("the preregistered amendment must precede the screening")
    for path, ref in (
        (HERE / "AMENDMENT.md", AMENDMENT),
        (Path(__file__), commit),
        (ORIGINAL_PREFLIGHT, ORIGINAL_DELIVERY),
    ):
        name = path.relative_to(original.primary.REPO).as_posix()
        if git("hash-object", name) != git("rev-parse", f"{ref}:{name}"):
            raise ValueError(f"source differs from its committed version: {name}")
        sources[name] = sha256(path)
    return {
        "amendment_commit": AMENDMENT,
        "execution_commit": commit,
        "source_hashes": sources,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }


def screen_capture(path):
    started = perf_counter()
    result = original.inspect(path)
    # The original inspector already checks every capture in ADAPT-07.
    if "first_flow_start_utc" in result:
        earlier = json.loads(ORIGINAL_PREFLIGHT.read_bytes())["captures"]
        for scenario, old in earlier.items():
            if max(result["first_flow_start_utc"], old["first_flow_start_utc"]) <= min(
                original.acquisition_end(result), original.acquisition_end(old)
            ):
                result["reasons"].append(
                    f"acquisition period overlaps the earlier {scenario}"
                )
                result["status"] = "BLOCKED"
    result["screening_seconds"] = round(perf_counter() - started, 3)
    return result


def previous_exclusions(path, root, metadata):
    previous = json.loads(path.read_bytes())
    records = previous["captures"]
    if (
        previous["status"] != "WAITING_FOR_INPUT"
        or previous["selected"] is not None
        or previous["amendment_commit"] != AMENDMENT
        or previous["source_hashes"] != metadata["source_hashes"]
        or not 0 < len(records) < len(CANDIDATES)
        or tuple(records) != CANDIDATES[: len(records)]
        or previous["next_candidate"] != CANDIDATES[len(records)]
    ):
        raise ValueError(
            "resume requires the same sources and the ordered, incomplete report"
        )
    for scenario, record in records.items():
        log = original.log_path(root, scenario)
        if (
            record["status"] != "BLOCKED"
            or not record["reasons"]
            or record["file"] != log.name
            or record["bytes"] != log.stat().st_size
            or record["sha256"] != sha256(log)
        ):
            raise ValueError(
                f"prior structural exclusion cannot be verified: {scenario}"
            )
    return records


def screen(root, out, metadata, previous=None):
    records = {} if previous is None else previous_exclusions(previous, root, metadata)
    status, selected, next_candidate = "BLOCKED", None, None
    for scenario in CANDIDATES[len(records) :]:
        log = original.log_path(root, scenario)
        if not log.is_file():
            status, next_candidate = "WAITING_FOR_INPUT", scenario
            break
        record = screen_capture(log)
        records[scenario] = record
        print(f"Preflight {scenario}: {record['status']}", flush=True)
        if record["status"] == "PASS":
            status, selected = "PASS", scenario
            break
    original.primary.json_write(
        out,
        {
            **metadata,
            "candidate_order": list(CANDIDATES),
            "captures": records,
            "status": status,
            "selected": selected,
            "next_candidate": next_candidate,
        },
    )
    return {"PASS": 0, "BLOCKED": 2, "WAITING_FOR_INPUT": 3}[status]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--previous", type=Path, help="resume from the prior WAITING_FOR_INPUT report"
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    return screen(args.root, args.out, provenance(), args.previous)


if __name__ == "__main__":
    raise SystemExit(main())
