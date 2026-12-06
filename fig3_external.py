"""Plot external prediction performance for Fig. 3b."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONTEXTS = ("HepG2", "MCF10A", "Jurkat", "K562", "HAP1")
METHODS = {
    "GRAFT": "#6a9d59",
    "PRnet": "#d88d56",
    "TranSiGen": "#52a291",
    "XPert": "#b79062",
    "chemCPA": "#dbb559",
    "DeepCE": "#bd6f73",
    "Morgan MLP": "#879baf",
    "CIGER": "#9c857b",
    "Source mean": "#6488b5",
    "G2CP-D0": "#aeb3bb",
}


def external_performance(data_dir):
    data = pd.read_csv(Path(data_dir) / "seed_correlations.csv")
    runs = data.set_index(["context", "method", "seed"], verify_integrity=True)["r20"]
    expected = pd.MultiIndex.from_product(
        [CONTEXTS, METHODS, (52, 229, 564)], names=runs.index.names,
    )
    if not runs.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected all three seeds for each method and external context.")
    if not np.isfinite(runs).all() or not runs.between(-1, 1).all():
        raise ValueError("Top20 Pearson correlations must be finite and within [-1, 1].")

    by_context = runs.groupby(level=["context", "method"]).agg(["mean", "std"])
    summary = by_context["mean"].groupby(level="method").agg(["mean", "std"])
    fig, axes = plt.subplots(1, 6, figsize=(7.1, 2.65), sharey=True)
    fig.subplots_adjust(left=.14, right=.985, bottom=.19, top=.80, wspace=.14)
    fig.suptitle("External prediction performance", x=.025, y=.975, ha="left", weight="bold")
    fig.text(.025, .88, "Top20 Pearson r, mean ± SD", color="black", fontsize=7.5)
    axes[0].set_yticks(range(len(METHODS)), labels=METHODS, fontsize=7)

    for ax, context in zip(axes, (*CONTEXTS, "Mean")):
        scores = (summary if context == "Mean" else by_context.loc[context]).loc[list(METHODS)]
        ax.set(xlim=(-.075, .92), ylim=(9.6, -.6), xticks=[0, .8], xticklabels=["0.0", "0.8"])
        ax.set_title(context, fontsize=8, weight="bold", pad=5)
        ax.tick_params(axis="x", labelsize=7, length=2, pad=2)
        ax.tick_params(axis="y", length=0)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("black")
        ax.spines["bottom"].set_linewidth(.55)
        ax.axhspan(-.45, .45, color="#edf2e9", lw=0)
        for y in (2, 4, 6, 8):
            ax.axhspan(y - .45, y + .45, color="#eef0f2", lw=0)

        for y, (method, color) in enumerate(METHODS.items()):
            mean, sd = scores.loc[method]
            ax.errorbar(mean, y, xerr=sd, color=color, fmt="o", markersize=3.8,
                        markeredgewidth=0, linewidth=.8, capsize=2, capthick=.75)
            if method in ("GRAFT", "Source mean"):
                ax.annotate(f"{mean:.2f}", (mean, y), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=6.3, color=color)

        relative_gain = scores.at["GRAFT", "mean"] / scores.at["Source mean", "mean"] - 1
        ax.text(.5, -.22, f"{relative_gain:+.0%}", transform=ax.transAxes,
                ha="center", va="top", color=METHODS["GRAFT"], fontsize=8, weight="bold")

    axes[0].text(-.02, -.22, "vs. source mean", transform=axes[0].transAxes,
                 ha="right", va="top", color=METHODS["Source mean"], fontsize=7)
    for tick in axes[0].get_yticklabels():
        if tick.get_text() in ("GRAFT", "Source mean"):
            tick.set_color(METHODS[tick.get_text()])
            tick.set_weight("bold")
    return fig
