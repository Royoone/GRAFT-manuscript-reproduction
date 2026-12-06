from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


CLUSTER_COLORS = (
    "#8a9d62", "#d79d72", "#6a8ca6", "#b5b3a5",
    "#c77471", "#9481ae", "#5c9f91", "#bf8ca6",
)


def atlas_programs(data_dir):
    folder = Path(data_dir)
    occupancy = pd.read_csv(folder / "moa_occupancy.csv")
    hallmarks = pd.read_csv(folder / "hallmark_scores.csv")
    clusters = [str(number) for number in range(1, 9)]
    palette = LinearSegmentedColormap.from_list("community_z", ("#3f7f93", "#fff", "#da3b46"))
    norm = Normalize(-2.5, 2.5)

    fig = plt.figure(figsize=(6.6, 3.85))
    panels = (
        (occupancy, "moa", "MoA occupancy", (.174, .10, .280, .80)),
        (hallmarks, "label", "Hallmark response", (.678, .10, .230, .80)),
    )
    for table, label, title, position in panels:
        ax = fig.add_axes(position)
        values = table[clusters].to_numpy()
        row_mean = values.mean(axis=1, keepdims=True)
        row_sd = values.std(axis=1, keepdims=True)
        z_scores = (values - row_mean) / np.where(row_sd == 0, 1, row_sd)
        ax.pcolormesh(np.arange(9) - .5, np.arange(len(values) + 1) - .5, z_scores,
                      cmap=palette, norm=norm, shading="flat")
        ax.set(xlim=(-.5, 7.5), ylim=(len(values) - .5, -.5))
        ax.set_xticks(np.arange(8), clusters)
        ax.set_yticks(np.arange(len(values)), table[label])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=7, labelsize=7.8, labelcolor="black")
        ax.tick_params(axis="y", length=0, pad=3, labelsize=7.8, labelcolor="black")
        ax.spines[:].set_visible(False)
        ax.set_xlabel(title, fontsize=9, color="black", weight="bold", labelpad=5)
        for column, color in enumerate(CLUSTER_COLORS):
            ax.add_patch(Rectangle((column - .5, 1.006), 1, .020, color=color, lw=0,
                                   transform=ax.get_xaxis_transform(), clip_on=False))

        if label == "moa":
            for row, column in enumerate(values.argmax(axis=1)):
                ax.text(column, row, f"{values[row, column]:.0%}", ha="center", va="center",
                        fontsize=6.4, color="black")
        else:
            for boundary in (5.5, 10.5, 14.5, 20.5):
                ax.axhline(boundary, color="#6e7779", lw=.35)

    color_axis = fig.add_axes((.929, .10, .012, .35))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=palette),
                       cax=color_axis, ticks=(-2, 0, 2))
    bar.ax.tick_params(labelsize=7, pad=2, length=2, labelcolor="black")
    bar.set_label("Row z-score", fontsize=7.5, labelpad=3, color="black")
    bar.outline.set_linewidth(.5)
    bar.solids.set_rasterized(False)
    return fig
