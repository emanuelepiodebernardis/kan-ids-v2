"""Render the ADAPT-10 timelines from the delivered aggregate CSVs."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
CASES = (
    *(("ton", seed) for seed in range(42, 47)),
    ("iot23-35-1", 42),
    ("iot23-48-1", 42),
)
WARMUP = 20
ARMS = ("base", "fixed", "live")
OUTCOMES = (("FN", "attacks", "tp"), ("FP", "benign", "tn"))
COUNTS = (
    "errors",
    "factor_opportunity",
    "factor_observed_fixed_corrects",
    "factor_observed_live_corrects",
)
STYLES = (
    ("Errori Frozen/B", "#263447", "-", "."),
    ("Con opportunità temporale", "#835398", "--", "^"),
    ("Corretti da Fixed", "#a35408", ":", "o"),
    ("Corretti da Live", "#057d85", "-", "s"),
)


def csv_rows(payload):
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8"), newline="")))


def verified_bytes(path, expected, size=None):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected or (
        size is not None and len(payload) != size
    ):
        raise ValueError(f"Hash or size differs: {path.name}")
    return payload


def verified_rows(directory, manifest, name):
    entry = manifest["files"][name]
    return csv_rows(verified_bytes(directory / name, entry["sha256"], entry["bytes"]))


def case_id(record):
    return record["dataset"], int(record["seed"])


def total_counts(series):
    return tuple(map(sum, zip(*series, strict=True))) if series else (0,) * len(COUNTS)


def load_timelines(delivery, checkpoint):
    comparison = json.loads((delivery / "COMPARISON_MANIFEST.json").read_bytes())
    diagnostic = json.loads(
        verified_bytes(
            delivery / "DIAGNOSTIC_MANIFEST.json",
            comparison["diagnostic_manifest_sha256"],
        )
    )
    ext = json.loads(
        verified_bytes(
            delivery / "RECONCILIATION_MANIFEST.json",
            diagnostic["reconciliation_manifest_sha256"],
        )
    )
    initial = json.loads(
        verified_bytes(
            checkpoint, diagnostic["checkpoint_reconciliation_manifest_sha256"]
        )
    )
    manifests = (comparison, diagnostic, ext, initial)
    if any(manifest["status"] != "PASS" for manifest in manifests):
        raise ValueError("A source manifest lacks PASS")
    streams = ext["streams"] + initial["streams"]
    ends = {case_id(row): int(row["blocks"]) for row in streams}
    if len(streams) != len(CASES) or ends.keys() != set(CASES):
        raise ValueError("Unexpected capture or seed coverage")
    if any(
        not 0 < int(row["evaluated_blocks"]) == ends[case_id(row)] - WARMUP
        for row in streams
    ):
        raise ValueError("Evaluated-block totals differ from the source manifests")

    obstacles = {}
    for row in verified_rows(delivery, diagnostic, "OSTACOLI_PER_BLOCCO.csv"):
        key = (*case_id(row), int(row["block"]), row["family"], row["error"])
        if key in obstacles:
            raise ValueError(f"Duplicate diagnostic cell: {key}")
        obstacles[key] = (int(row["support"]), *(int(row[name]) for name in COUNTS))

    families = defaultdict(dict)
    blocks = defaultdict(set)
    observed = defaultdict(Counter)
    seen = set()
    for row in verified_rows(delivery, diagnostic, "METRICHE_PER_FAMIGLIA.csv"):
        case, block, family = case_id(row), int(row["block"]), row["family"]
        cell = (*case, block, family)
        if cell in seen or case not in ends or not 0 <= block < ends[case]:
            raise ValueError(f"Invalid or duplicate family cell: {cell}")
        seen.add(cell)
        stage = "warmup" if block < WARMUP else "evaluation"
        if row["stage"] != stage:
            raise ValueError(f"Wrong warm-up boundary: {cell}")
        if stage == "warmup":
            continue
        blocks[case].add(block)
        rows = int(row["rows"])
        if rows <= 0 or int(row["attacks"]) + int(row["benign"]) != rows:
            raise ValueError(f"Invalid family support: {cell}")
        observed[case]["rows"] += rows
        for error, support_column, correct in OUTCOMES:
            support = int(row[support_column])
            kind = error.lower()
            policy_errors = {arm: int(row[f"{arm}_{kind}"]) for arm in ARMS}
            if any(
                not 0 <= count <= support
                or count + int(row[f"{arm}_{correct}"]) != support
                for arm, count in policy_errors.items()
            ):
                raise ValueError(f"Invalid family confusion: {cell} {error}")
            observed[case].update(
                {
                    support_column: support,
                    **{f"{arm}_{kind}": count for arm, count in policy_errors.items()},
                }
            )
            errors = policy_errors["base"]
            key = (*cell, error)
            saved = obstacles.pop(key, None)
            if bool(errors) != (saved is not None):
                raise ValueError(f"Error coverage differs: {key}")
            counts = (0,) * len(COUNTS)
            if saved is not None:
                n, base, opportunity, fixed, live = saved
                feasible_corrections = all(
                    max(0, errors - policy_errors[arm])
                    <= corrections
                    <= min(errors, support - policy_errors[arm])
                    for arm, corrections in (("fixed", fixed), ("live", live))
                )
                if (
                    (n, base) != (support, errors)
                    or not 0 <= opportunity <= errors
                    or not feasible_corrections
                ):
                    raise ValueError(f"Invalid paired counts: {key}")
                counts = base, opportunity, fixed, live
            if support:
                families[case, error, family][block] = counts
    if obstacles or any(
        blocks[case] != set(range(WARMUP, ends[case])) for case in CASES
    ):
        raise ValueError("An evaluated block or diagnostic cell is unreconciled")

    grouped = defaultdict(lambda: defaultdict(list))
    for (case, error, _), series in families.items():
        for block, counts in series.items():
            grouped[case, error][block].append(counts)
    by_block = {
        key: {block: total_counts(rows) for block, rows in groups.items()}
        for key, groups in grouped.items()
    }

    flow = verified_rows(delivery, comparison, "CONFRONTO_PER_FLUSSO.csv")
    if len(flow) != len(CASES) or {case_id(row) for row in flow} != set(CASES):
        raise ValueError("Unexpected case coverage in the published comparison")
    for row in flow:
        case = case_id(row)
        if any(value != int(row[field]) for field, value in observed[case].items()):
            raise ValueError(
                f"Family support or confusion differs from published totals: {case}"
            )
        for error, _, _ in OUTCOMES:
            kind = error.lower()
            expected = tuple(
                int(row[field])
                for field in (
                    f"base_{kind}",
                    *(f"{kind}_{name}" for name in COUNTS[1:]),
                )
            )
            actual = total_counts(list(by_block.get((case, error), {}).values()))
            if actual != expected:
                raise ValueError(
                    f"Timeline differs from the published totals: {case} {error}"
                )
    return ends, by_block, families


def draw_panel(ax, end, series, limit):
    xs = range(WARMUP, end)
    missing = (float("nan"),) * len(COUNTS)
    series_by_metric = zip(*(series.get(block, missing) for block in xs), strict=True)
    for idx, (values, (_, color, line, marker)) in enumerate(
        zip(series_by_metric, STYLES, strict=True)
    ):
        marked = [
            index
            for index, value in enumerate(values)
            if value > 0
            or (
                value == 0
                and (index == 0 or math.isnan(values[index - 1]))
                and (index == len(values) - 1 or math.isnan(values[index + 1]))
            )
        ]
        ax.plot(
            xs,
            values,
            color=color,
            linestyle=line,
            marker=marker,
            markevery=marked,
            linewidth=1 if idx else 1.15,
            markersize=(2.2, 2.7, 3.4, 1.7)[idx],
            markerfacecolor="none" if idx == 2 else color,
            markeredgewidth=0.65,
        )
    ax.set_xlim(WARMUP - 2, end + 1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(-0.2, limit * 1.13)
    ticks = [0, 1, 2, 5, 10] if limit <= 15 else [0, 1, 10, 100, 1_000, 10_000]
    ax.yaxis.set_major_locator(FixedLocator([tick for tick in ticks if tick <= limit]))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " "))
    )
    ax.tick_params(labelsize=8, length=3)
    ax.grid(axis="y", color="#dce3e9", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#aab6c1")


def layout(rows, columns, width, height, title, caption):
    fig = Figure(figsize=(width, height + 0.62), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 1, height_ratios=(0.62, height), hspace=0.01)
    header = fig.add_subplot(grid[0])
    header.set_axis_off()
    header.text(
        0.5, 0.77, title, ha="center", va="center", fontsize=15, fontweight="semibold"
    )
    axes = grid[1].subgridspec(rows, columns).subplots(squeeze=False)
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=line,
            marker=marker,
            markersize=4,
            markerfacecolor="none" if marker == "o" else color,
            label=label,
        )
        for label, color, line, marker in STYLES
    ]
    header.legend(
        handles=handles, loc="lower center", ncols=4, frameon=False, fontsize=9
    )
    fig.supxlabel(f"Blocco (indice da zero)\n{caption}", fontsize=9)
    fig.supylabel("Flussi per blocco (scala simlogaritmica)", fontsize=9)
    return fig, axes


def peak(series):
    return max(1, max((counts[0] for counts in series.values()), default=0))


def save(fig, path):
    fig.savefig(path, dpi=145, facecolor="white", metadata={"Software": "Matplotlib"})


def render(ends, by_block, families, out):
    fig, axes = layout(
        7,
        2,
        13,
        15,
        "ADAPT-10 · Errori e correzioni per blocco",
        "Gli spazi vuoti indicano blocchi senza esempi della classe. "
        "Le serie possono coincidere sulla linea dello zero.",
    )
    ton_ends = [case for case in CASES if case[0] == "ton"]
    for row, case in enumerate(CASES):
        name, seed = case
        label = "TON" if name == "ton" else f"IoT-23 {name.removeprefix('iot23-')}"
        for col, (error, description) in enumerate(
            (("FN", "falsi negativi"), ("FP", "falsi positivi"))
        ):
            ax = axes[row, col]
            series = by_block.get((case, error), {})
            limit = (
                max(peak(by_block.get((ton, error), {})) for ton in ton_ends)
                if name == "ton"
                else peak(series)
            )
            draw_panel(ax, ends[case], series, limit)
            ax.set_title(
                f"{label} · seed {seed} · {description}", loc="left", fontsize=9
            )
    save(fig, out / "ERRORI_PER_BLOCCO.png")

    ton_families = sorted(
        {name for case, error, name in families if case in ton_ends and error == "FN"}
    )
    fig, axes = layout(
        len(ton_families),
        5,
        15,
        11,
        "ADAPT-10 · Falsi negativi per famiglia su TON",
        "Per ogni famiglia la scala verticale è comune ai cinque seed. Gli spazi vuoti indicano assenza della famiglia.",
    )
    for row, family in enumerate(ton_families):
        per_seed = [families.get((case, "FN", family), {}) for case in ton_ends]
        limit = max(map(peak, per_seed))
        for col, (case, series) in enumerate(zip(ton_ends, per_seed, strict=True)):
            ax = axes[row, col]
            draw_panel(ax, ends[case], series, limit)
            ax.set_title(f"{family} · seed {case[1]}", loc="left", fontsize=9)
    save(fig, out / "FN_PER_FAMIGLIA_TON.png")

    iot = CASES[-2:]
    groups = [
        sorted(name for now, error, name in families if now == case and error == "FN")
        for case in iot
    ]
    group_heights = [(len(names) + 1) // 2 for names in groups]
    fig, axes = layout(
        sum(group_heights),
        2,
        13,
        6,
        "ADAPT-10 · Falsi negativi per famiglia su IoT-23",
        "Seed 42. Nessuna correzione osservata. Gli spazi vuoti indicano assenza della famiglia.",
    )
    first_row = 0
    for case, names, height in zip(iot, groups, group_heights, strict=True):
        per_family = [families[case, "FN", name] for name in names]
        limit = max(map(peak, per_family))
        for index, ax in enumerate(axes[first_row : first_row + height].flat):
            if index >= len(names):
                ax.set_axis_off()
                continue
            draw_panel(ax, ends[case], per_family[index], limit)
            label = names[index].removeprefix("Malicious:")
            ax.set_title(
                f"{case[0].removeprefix('iot23-')} · {label}", loc="left", fontsize=9
            )
        first_row += height
    save(fig, out / "FN_PER_FAMIGLIA_IOT23.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory for the three PNG files"
    )
    args = parser.parse_args()
    timelines = load_timelines(
        HERE / "estensione", HERE / "risultati/RECONCILIATION_MANIFEST.json"
    )
    args.out.mkdir(parents=True)
    render(*timelines, args.out)


if __name__ == "__main__":
    main()
