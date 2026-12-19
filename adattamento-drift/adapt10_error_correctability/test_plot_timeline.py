import plot_timeline as timeline
import pytest


def test_timeline_preserves_zero_counts_and_absent_family_support():
    ends, by_block, families = timeline.load_timelines(
        timeline.HERE / "estensione",
        timeline.HERE / "risultati/RECONCILIATION_MANIFEST.json",
    )
    assert sum(end - timeline.WARMUP for end in ends.values()) == 2012
    case = ("iot23-48-1", 42)
    assert timeline.total_counts(list(by_block[case, "FN"].values())) == (864, 6, 0, 0)
    assert families[case, "FN", "Malicious:PartOfAHorizontalPortScan"][20] == (
        0,
        0,
        0,
        0,
    )
    assert 20 not in families[("iot23-35-1", 42), "FN", "Malicious:DDoS"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("METRICHE_PER_FAMIGLIA.csv", "Family support or confusion differs"),
        ("OSTACOLI_PER_BLOCCO.csv", "Invalid paired counts"),
    ],
)
def test_timeline_rejects_incomplete_support_or_infeasible_corrections(
    monkeypatch, source, expected
):
    verified_rows = timeline.verified_rows

    def alter_rows(directory, manifest, name):
        rows = verified_rows(directory, manifest, name)
        if name != source:
            return rows
        if name == "METRICHE_PER_FAMIGLIA.csv":
            # Remove a supported family with zero errors from a block still in scope.
            rows.remove(
                next(
                    row
                    for row in rows
                    if row["dataset"] == "iot23-48-1"
                    and row["block"] == "20"
                    and row["family"] == "Malicious:PartOfAHorizontalPortScan"
                )
            )
        else:
            # Live has fewer FN in this cell, so zero paired repairs are impossible.
            next(
                row
                for row in rows
                if row["dataset"] == "ton"
                and row["seed"] == "42"
                and row["block"] == "20"
                and row["family"] == "password"
                and row["error"] == "FN"
            )["factor_observed_live_corrects"] = "0"
        return rows

    monkeypatch.setattr(timeline, "verified_rows", alter_rows)
    with pytest.raises(ValueError, match=expected):
        timeline.load_timelines(
            timeline.HERE / "estensione",
            timeline.HERE / "risultati/RECONCILIATION_MANIFEST.json",
        )
