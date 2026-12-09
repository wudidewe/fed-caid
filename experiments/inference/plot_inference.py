"""Draw the paired inference plots from the measurement summary CSV."""

import argparse
import csv
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from PIL import Image


INK = "#223744"
BLUE = "#176795"
RUST = "#9B501C"
DATASETS = ("CIC-IoV-2024", "Car-Hacking", "CIC-IDS-2017", "CIC-UNSW-NB15")
PANELS = (
    {
        "title": "(A)  Single request latency",
        "unit": "Milliseconds (log scale)",
        "limits": (0.68, 28),
        "ticks": (1, 2, 5, 10, 20),
        "fields": ("serial_median_ms", "serial_p95_ms"),
        "labels": ("Median", "95th percentile"),
        "fmt": ".2f",
    },
    {
        "title": "(B)  Inference throughput",
        "unit": "Records per second (log scale)",
        "limits": (92, 15500),
        "ticks": (100, 300, 1000, 3000, 10000),
        "fields": ("serial_rows_s", "batch_rows_s"),
        "labels": ("Single request", "Batch of 256"),
        "fmt": ",.0f",
    },
)


def draw(summary, destination):
    with summary.open(newline="", encoding="utf-8-sig") as stream:
        records = {row["dataset"]: row for row in csv.DictReader(stream)}
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9.2, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "axes.edgecolor": INK,
        "axes.linewidth": 0.65, "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(16.2 / 2.54, 6.5 / 2.54), facecolor="white")
    bottom, height = .272, .602
    columns = ((.194, .349), (.620, .370))
    for i, dataset in enumerate(DATASETS):
        y = bottom + height * ((3 - i + .5) / 4)
        fig.text(.008, y, dataset, ha="left", va="center", fontsize=9.4)
    for spec, (left, width) in zip(PANELS, columns):
        ax = fig.add_axes([left, bottom, width, height], facecolor="white")
        values = [float(records[d][f]) for d in DATASETS for f in spec["fields"]]
        lower, upper = spec["limits"]
        limits = (min(values) / 1.22 if min(values) < lower else lower,
                  max(values) * 1.22 if max(values) > upper else upper)
        ax.set(xscale="log", xlim=limits, ylim=(-.5, 3.5), yticks=[])
        ticks = spec["ticks"]
        ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelsize=8.8, length=2.7, pad=2.5)
        ax.set_xlabel(spec["unit"], labelpad=3, fontsize=9.1)
        for spine in ("top", "left", "right"):
            ax.spines[spine].set_visible(False)
        ax.grid(axis="x", color="#DBE2E5", linewidth=.45)
        for boundary in (.5, 1.5, 2.5):
            ax.axhline(boundary, color="#DBE2E5", linewidth=.45)
        handles = []
        for field, label, marker, color, dy in zip(
            spec["fields"], spec["labels"], ("o", "D"), (BLUE, RUST), (.19, -.19)
        ):
            face = "white" if marker == "o" else color
            handles.append(Line2D([], [], marker=marker, markerfacecolor=face,
                                  markersize=4.7, markeredgewidth=1.1,
                                  markeredgecolor=color, linewidth=0, label=label))
            for i, dataset in enumerate(DATASETS):
                x = float(records[dataset][field])
                y = 3 - i + dy
                ax.plot(x, y, marker=marker, markerfacecolor=face, markeredgecolor=color,
                        markersize=4.6, markeredgewidth=1.1, zorder=3)
                to_left = x > limits[1] / (3 if field == "batch_rows_s" else 2)
                ax.annotate(format(x, spec["fmt"]), (x, y),
                            xytext=(-5 if to_left else 5, 0),
                            textcoords="offset points", ha="right" if to_left else "left",
                            va="center", color=INK, fontsize=9.0)
        ax.legend(handles=handles, bbox_to_anchor=(.50, 1.04), loc="lower center",
                  ncol=2, frameon=False, fontsize=8.75, columnspacing=1.0,
                  borderaxespad=0, borderpad=0, handletextpad=.32, handlelength=.8)
        fig.text(left + width / 2, .039, spec["title"], fontsize=10.1, fontweight="bold",
                 ha="center", va="center")
    stem = destination / "Figure_5_inference"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", metadata={
        "Title": "Single request latency and inference throughput", "Creator": "Matplotlib",
    })
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=1000, facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as rgba:
        rgba.convert("RGB").save(stem.with_suffix(".png"), dpi=(1000, 1000))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="results/summary.csv")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    draw(args.summary, args.destination)
