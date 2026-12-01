"""Exercise ordered exclusion, transport handling and early stop."""

import json

import pytest
import screen_captures as screening

METADATA = {
    "amendment_commit": screening.AMENDMENT,
    "source_hashes": {"runner": "fixed"},
}


@pytest.fixture
def fake_inspector(monkeypatch):
    calls = []

    def inspect(path):
        calls.append(path.stem.removeprefix("iot23-"))
        status = path.read_text(encoding="utf-8")
        return {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": screening.sha256(path),
            "status": status,
            "reasons": ["test exclusion"] if status == "BLOCKED" else [],
        }

    monkeypatch.setattr(screening, "screen_capture", inspect)
    return calls


def write_status(root, scenario, status):
    screening.original.log_path(root, scenario).write_text(status, encoding="utf-8")


@pytest.mark.parametrize("first_pass", [0, 1, 2, None])
def test_stops_at_first_admissible_or_after_three_exclusions(
    tmp_path, fake_inspector, first_pass
):
    for index, scenario in enumerate(screening.CANDIDATES):
        write_status(tmp_path, scenario, "PASS" if index == first_pass else "BLOCKED")
    output = tmp_path / "selected.json"
    status = 2 if first_pass is None else 0
    assert screening.screen(tmp_path, output, METADATA) == status
    report = json.loads(output.read_bytes())
    size = len(screening.CANDIDATES) if first_pass is None else first_pass + 1
    assert fake_inspector == list(screening.CANDIDATES[:size])
    assert list(report["captures"]) == fake_inspector
    assert report["selected"] == (
        screening.CANDIDATES[first_pass] if first_pass is not None else None
    )


def test_missing_first_log_does_not_skip_to_later_capture(tmp_path, fake_inspector):
    write_status(tmp_path, "52-1", "PASS")
    output = tmp_path / "waiting.json"
    assert screening.screen(tmp_path, output, METADATA) == 3
    assert fake_inspector == []
    report = json.loads(output.read_bytes())
    assert report["status"] == "WAITING_FOR_INPUT" and report["next_candidate"] == "7-1"


def test_resume_verifies_excluded_log_before_reusing_record(tmp_path, fake_inspector):
    write_status(tmp_path, "7-1", "BLOCKED")
    first = tmp_path / "first.json"
    assert screening.screen(tmp_path, first, METADATA) == 3
    write_status(tmp_path, "52-1", "PASS")
    write_status(tmp_path, "7-1", "ALTERED")
    with pytest.raises(
        ValueError, match="prior structural exclusion cannot be verified"
    ):
        screening.screen(tmp_path, tmp_path / "invalid.json", METADATA, first)
    assert fake_inspector == ["7-1"]
    write_status(tmp_path, "7-1", "BLOCKED")
    assert screening.screen(tmp_path, tmp_path / "valid.json", METADATA, first) == 0
    assert fake_inspector == ["7-1", "52-1"]


def test_missing_footer_does_not_count_as_exclusion_or_advance(tmp_path):
    write_status(tmp_path, "7-1", "truncated")
    write_status(tmp_path, "52-1", "never read")
    out = tmp_path / "out.json"
    with pytest.raises(ValueError, match="transport completeness"):
        screening.screen(tmp_path, out, METADATA)
    assert not out.exists()


def test_rejects_overlap_with_capture_already_screened_in_adapt08(
    monkeypatch, tmp_path
):
    old = json.loads(screening.ORIGINAL_PREFLIGHT.read_bytes())["captures"]["60-1"]
    record = {
        key: old[key]
        for key in (
            "first_flow_start_utc",
            "last_flow_start_utc",
            "last_complete_feature_ready_proxy_utc",
        )
    }
    record.update(status="PASS", reasons=[])
    monkeypatch.setattr(screening.original, "inspect", lambda path: record)
    audited = screening.screen_capture(tmp_path / "iot23-7-1.log")
    assert audited["status"] == "BLOCKED"
    assert audited["reasons"] == ["acquisition period overlaps the earlier 60-1"]
