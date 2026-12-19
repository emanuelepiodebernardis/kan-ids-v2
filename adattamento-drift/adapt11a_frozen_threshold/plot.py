"""Draw the exact low-FPR frontiers and the full-period observed outcomes."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from thresholds import SEGMENTS

COLORS = ("#007e87", "#a05a1f", "#59409c", "#405c18", "#a32d59")
CONTROLS = {
    "Frozen/B": ("o", "#243046"),
    "Fixed": ("^", "#976039"),
    "Live": ("P", "#754b97"),
    "Soglia causale": ("s", "#007e87"),
}


def draw(results, output):
    manifest = json.loads((results / "MANIFEST.json").read_bytes())
    if manifest["status"] != "PASS":
        raise ValueError("the result manifest lacks PASS")
    for name in ("ROC_BASSO_FPR.csv.gz", "CONFRONTI.csv"):
        payload = (results / name).read_bytes()
        entry = manifest["files"][name]
        if (
            len(payload) != entry["bytes"]
            or hashlib.sha256(payload).hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"source size or SHA-256 differs: {name}")
    curves = defaultdict(list)
    with gzip.open(
        results / "ROC_BASSO_FPR.csv.gz", "rt", encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            fp, benign = int(row["fp"]), int(row["benign"])
            if fp * 100 > benign:
                continue
            curves[row["segment"], int(row["seed"])].append(
                (
                    100 * fp / benign,
                    100 * int(row["tp"]) / int(row["attacks"]),
                )
            )
    with (results / "CONFRONTI.csv").open(encoding="utf-8", newline="") as stream:
        operational = [
            row
            for row in csv.DictReader(stream)
            if row["segment"] == "intero" and row["method"] in CONTROLS
        ]
    fig = Figure(figsize=(13, 9.5), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 1, height_ratios=(0.8, 8.7))
    header = fig.add_subplot(grid[0])
    header.set_axis_off()
    header.text(
        0.5,
        0.76,
        "ADAPT-11A · Quanto recupera la sola soglia su TON?",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="semibold",
    )
    header.legend(
        handles=[
            Line2D([0], [0], color=c, lw=2, label=f"Seed {s}")
            for s, c in zip(range(42, 47), COLORS, strict=True)
        ],
        loc="lower center",
        ncols=5,
        frameon=False,
        title="Limite ROC retrospettivo",
        fontsize=9,
        title_fontsize=9,
    )
    axes = list(grid[1].subgridspec(3, 2).subplots().flat)
    decimal = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
    for ax, (segment, (first, last)) in zip(axes[:5], SEGMENTS.items(), strict=True):
        ymax = 0.0
        ax.set_title(
            f"ROC · Blocchi {first}–{last}"
            + (" · intero" if segment == "intero" else " · esplorativo"),
            loc="left",
            fontsize=11,
        )
        for seed, color in zip(range(42, 47), COLORS, strict=True):
            fpr, recall = zip(*curves[segment, seed], strict=True)
            ax.step(
                (*fpr, 1),
                (*recall, recall[-1]),
                where="post",
                linewidth=1.5,
                color=color,
            )
            ymax = max(ymax, recall[-1])
        ax.set_xlim(0, 1.015)
        ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
        ax.xaxis.set_major_formatter(decimal)
        ax.axvline(1, color="#858b92", linestyle="--", linewidth=1)
        ax.set_xlabel("Tetto FPR sul segmento (%)", fontsize=9)
        ax.set_ylim(0, max(0.001, ymax * 1.10))

    actual = axes[-1]
    actual.set_title("Politiche operative · Blocchi 20–354", loc="left", fontsize=11)
    for name, (marker, color) in CONTROLS.items():
        rows = [row for row in operational if row["method"] == name]
        actual.scatter(
            [float(row["fpr"]) * 100 for row in rows],
            [float(row["recall"]) * 100 for row in rows],
            marker=marker,
            edgecolor=color,
            facecolor="none",
            s=32,
            linewidths=1,
            label=name,
            zorder=3,
        )
    actual.axvline(1, color="#858b92", linestyle="--", linewidth=1)
    actual.set_xlim(left=0)
    all_recall = [100 * float(row["recall"]) for row in operational]
    actual.set_ylim(math.floor(min(all_recall)) - 1, math.ceil(max(all_recall)) + 1)
    actual.xaxis.set_major_formatter(decimal)
    actual.set_xlabel("FPR effettivo (%)", fontsize=9)
    actual.legend(
        loc="upper right",
        frameon=False,
        fontsize=8,
        ncols=2,
        title="Un punto per seed",
        title_fontsize=8,
    )
    for ax in axes:
        ax.set_ylabel("Recall (%)", fontsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(decimal)
        ax.grid(axis="y", color="#dce3e9", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#acb7c1")
    fig.savefig(output, dpi=155, facecolor="white", metadata={"Software": "Matplotlib"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.results, args.out)


if __name__ == "__main__":
    main()
