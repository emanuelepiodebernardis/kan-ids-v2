import json

import preflight_43_1 as confirmation


def period(rows, benign):
    return {"rows": rows, "benign": benign, "malicious": rows - benign}


def test_support_table_keeps_both_d_segments_and_reports_warmup():
    rows = confirmation.support_rows(
        {
            "support": {
                "A": period(400_000, 20),
                "B": period(200_000, 10),
                "D": period(400_000, 30),
                "D_evaluated": period(200_000, 4),
            }
        }
    )
    assert [row["period"] for row in rows] == ["A", "B", "D", "D_warmup", "D_evaluated"]
    assert rows[-2] == {"period": "D_warmup", **period(200_000, 26)}
    assert rows[-1] == {"period": "D_evaluated", **period(200_000, 4)}


def test_unknown_support_is_not_rendered_as_zero():
    for row in confirmation.support_rows({"status": "BLOCKED"}):
        assert all(row[field] is None for field in confirmation.COUNT_FIELDS)


def test_prior_capture_overlap_blocks_an_otherwise_admitted_input(
    monkeypatch, tmp_path
):
    record = {
        "first_flow_start_utc": "2019-01-10T00:00:00+00:00",
        "last_flow_start_utc": "2019-01-10T23:59:00+00:00",
        "last_complete_feature_ready_proxy_utc": "2019-01-11T00:00:00+00:00",
        "status": "PASS",
        "reasons": [],
    }
    prior = dict(
        record,
        first_flow_start_utc="2019-01-11T00:00:00+00:00",
        last_flow_start_utc="2019-01-11T23:00:00+00:00",
    )
    history = tmp_path / "history.json"
    history.write_text(json.dumps({"captures": {"52-1": prior}}), encoding="utf-8")
    monkeypatch.setattr(confirmation, "HISTORY", (history,))
    monkeypatch.setattr(confirmation.legacy, "inspect", lambda _: record)
    result = confirmation.inspect(tmp_path / "iot23-43-1.log")
    assert result["status"] == "BLOCKED"
    assert result["reasons"] == ["acquisition period overlaps 52-1"]
