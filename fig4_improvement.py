from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CELLS = ("A375", "A549", "HT29", "MCF7", "PC3", "HepG2", "MCF10A", "Jurkat", "K562", "HAP1")
COLORS = ("#527caf", "#52a291", "#957ca9", "#c39a56", "#c76c72", "#305b73",
          "#8a9e52", "#ad73a2", "#cf8151", "#646d73")


def improved_drugs(data_dir):
    rows = pd.read_csv(Path(data_dir) / "fig4e" / "query_gain.csv.gz")
    rows = rows.loc[np.isfinite(rows["mean_gain"])].copy()
    rows["improved"] = rows["mean_gain"] > 0
    rows["stable"] = (rows["mean_gain"] > .01) & (rows["positive_runs"] >= 72)
    summary = rows.groupby("cell").agg(queries=("drug", "size"),
                                      improved=("improved", "sum"), stable=("stable", "sum"))
    summary = summary.loc[list(CELLS)]
    positions = np.arange(len(summary))
    fraction = summary["improved"] / summary["queries"]

    fig = plt.figure(figsize=(132 / 72, 111 / 72))
    ax = fig.add_axes([.26, .18, .568, .73])
    ax.barh(positions, 1, height=.66, color="#e5e8ea")
    ax.barh(positions, fraction, height=.66, color=COLORS)
    ax.plot(summary["stable"] / summary["queries"], positions, "|", color="#24272b", ms=4.5)
    for y, value, row in zip(positions, fraction, summary.itertuples()):
        ax.text(min(value + .025, .95), y, f"{row.improved:,}/{row.queries:,}",
                fontsize=5.0, va="center")
    ax.set(xlim=(0, 1), ylim=(9.6, -.6), xticks=np.linspace(0, 1, 6),
           yticks=positions, yticklabels=CELLS, xlabel="Fraction with mean Δr20 > 0")
    ax.set_title("Improved drugs", fontsize=6.6, loc="left", weight="bold", pad=1.8)
    ax.xaxis.label.set_size(5.9)
    ax.tick_params(axis="both", labelsize=5.3, pad=1.5, width=.5, length=2.1)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(.55)
    return fig
