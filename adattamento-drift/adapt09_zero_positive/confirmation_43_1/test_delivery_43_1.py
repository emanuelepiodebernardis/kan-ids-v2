"""Verify the committed preflight without opening the external capture."""

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

DELIVERY = Path(__file__).resolve().with_name("delivery")
REPO = DELIVERY.parents[3]
WARMUP_ROWS = 200_000
LABELS = ("benign", "malicious")


def read_report():
    return json.loads((DELIVERY / "PREFLIGHT.json").read_bytes())


def test_hashes_identify_the_table_and_the_preflight_sources():
    report = read_report()
    capture = report["capture"]
    assert (report["scenario"], capture["file"]) == ("43-1", "iot23-43-1.log")
    assert capture["bytes"] == 9_363_261_631
    assert capture["sha256"] == (
        "b2b485367edf1319a78914da346cc12fc54f4d178822efccd4e86b016599c5e7"
    )
    table = (DELIVERY / "SUPPORT.csv").read_bytes()
    assert hashlib.sha256(table).hexdigest() == report["support_csv_sha256"]
    sources = report["source_hashes"]
    confirmation = DELIVERY.parent.relative_to(REPO).as_posix()
    assert {
        f"{confirmation}/PROTOCOL.md",
        f"{confirmation}/preflight_43_1.py",
        "adattamento-drift/adapt07_independent_captures/preflight.py",
        "adattamento-drift/adapt08_quartile_memory/delivery/PREFLIGHT.json",
        "adattamento-drift/adapt08_capture_screening/delivery/PREFLIGHT.json",
    } <= sources.keys()
    for path, digest in sources.items():
        assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == digest, path


def test_counts_and_chronology_explain_why_the_pilot_did_not_start():
    report = read_report()
    capture = report["capture"]
    support = capture["support"]
    with (DELIVERY / "SUPPORT.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["period", "rows", *LABELS]
        rows = list(reader)
        assert [row["period"] for row in rows] == [
            "A",
            "B",
            "D",
            "D_warmup",
            "D_evaluated",
        ]
        table = {
            row["period"]: {field: int(row[field]) for field in ("rows", *LABELS)}
            for row in rows
        }
    for period, counts in table.items():
        assert all(value >= 0 for value in counts.values()), period
        assert counts["rows"] == sum(counts[label] for label in LABELS), period
        if period in support:
            assert counts == {field: support[period][field] for field in counts}
    for label in LABELS:
        complete = sum(table[period][label] for period in ("A", "B", "D"))
        assert complete == capture["rows_raw"][label] - capture["rows_excluded"][label]
        assert (
            table["D"][label] == table["D_warmup"][label] + table["D_evaluated"][label]
        )
        for feature in ("duration", "orig_bytes", "resp_bytes"):
            assert (
                capture["invalid_by_feature"][feature][label]
                == capture["rows_excluded"][label]
            )
    assert sum(capture["rows_raw"].values()) == capture["unique_uids"]
    for first, second in (("A", "B"), ("B", "D")):
        assert datetime.fromisoformat(
            support[first]["last_ready_proxy_utc"]
        ) < datetime.fromisoformat(support[second]["first_ready_proxy_utc"])

    assert min(table["A"][label] for label in LABELS) > 0
    assert min(table["B"][label] for label in LABELS) > 0
    assert table["D"]["rows"] < WARMUP_ROWS
    assert table["D_warmup"] == table["D"]
    assert table["D_evaluated"] == {"rows": 0, "benign": 0, "malicious": 0}
    assert support["D_evaluated"]["first_ready_proxy_utc"] is None
    assert support["D_evaluated"]["last_ready_proxy_utc"] is None
    assert report["status"] == capture["status"] == "BLOCKED"
    assert set(capture["reasons"]) == {
        "D_evaluated lacks at least one class with complete features",
        f"D has {table['D']['rows']} complete rows; needs more than {WARMUP_ROWS}",
    }
