"""Plot the selected GRAFT manuscript panels."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from fig3_external import external_performance
from fig4_improvement import improved_drugs
from fig5_programs import atlas_programs


DATA = Path(__file__).resolve().parent / "data"
INTERNAL = ("A375", "A549", "HT29", "MCF7", "PC3")
EXTERNAL = ("HepG2", "MCF10A", "Jurkat", "K562", "HAP1")
CELL_COLORS = dict(zip(INTERNAL + EXTERNAL, (
    "#527caf", "#52a291", "#957ca9", "#c39a56", "#c76c72", "#305b73",
    "#8a9e52", "#ad73a2", "#cf8151", "#646d73",
)))
MOA_COLORS = {
    "MEK": "#299d8f", "PI3K": "#629bb9", "mTOR": "#8d80b4",
    "HDAC": "#d7788c", "Topoisomerase": "#df8861", "Proteasome": "#77a665",
    "CDK": "#b45e6e", "EGFR": "#62b0af", "Tubulin": "#bfa45a",
    "HSP inhibition": "#9e7657", "Glucocorticoid": "#bb9846",
    "Estrogen agonist": "#bd7db0", "Estrogen antagonist": "#766b99",
    "Retinoid": "#739d94", "Dopamine antagonist": "#7892a0",
    "Serotonin antagonist": "#baafa0",
}
PRISM_BASELINES = (
    "PRnet", "TranSiGen", "chemCPA", "MLP Morgan", "XPert", "DeepCE",
    "CIGER", "G2CP", "HyperMap", "CRISP",
)
ATLAS_CLASSES = ("MEK", "Glucocorticoid", "Proteasome", "Tubulin")
METRICS = {
    "r": "Pearson", "rho": "Spearman", "recall": "Recall",
    "pos_p": "Up P", "neg_p": "Down P", "mse": "MSE", "mae": "MAE",
}


def metric_groups(panel):
    windows = (("Top20", 20, "#3a8da8", "Blues_r"),
               ("Top50", 50, "#cf7950", "OrRd_r"),
               ("Top100", 100, "#b78433", "YlOrBr_r"))
    if panel == "fig2f":
        return [
            (title, color, palette, [(f"{key}{k}", value) for key, value in METRICS.items()])
            for title, k, color, palette in windows
        ]
    return [
        ("Top20", "#3a8da8", "Blues_r", [(key + "20", label) for key, label in METRICS.items()
          if key not in {"mse", "mae"}] + [("sign20", "Sign"), ("mse20", "MSE"), ("mae20", "MAE")]),
        ("Top50", "#cf7950", "OrRd_r", [("r50", "Pearson"), ("mae50", "MAE")]),
        ("Top100", "#b78433", "YlOrBr_r", [("r100", "Pearson")]),
        ("All", "#797792", "Purples_r", [("all_r", "Pearson")]),
    ]


def benchmark_tables(runs, metrics, average_seeds_for_points):
    by_cell = runs.groupby(["method", "cell"])[metrics].mean()
    scores = by_cell.groupby(level="method").mean()
    errors = [metric for metric in metrics if metric.startswith(("mae", "mse"))]
    ranks = scores.rank(ascending=False)
    ranks[errors] = scores[errors].rank(ascending=True)
    summary = pd.DataFrame({
        "mean_rank": ranks.mean(axis=1),
        "first_place_count": ranks.eq(1).sum(axis=1),
        "r20": scores["r20"],
    }).sort_values(["mean_rank", "r20"], ascending=[True, False])
    points = by_cell.reset_index() if average_seeds_for_points else runs
    values = points[metrics]
    spans = values.max() - values.min()
    normalized = ((values - values.min()) / spans.replace(0, np.nan)).fillna(.5)
    normalized[errors] = 1 - normalized[errors]
    normalized = normalized.assign(method=points["method"]).groupby("method")
    return ranks, summary, normalized


def benchmark(panel):
    groups = metric_groups(panel)
    metrics = [key for _, _, _, fields in groups for key, _ in fields]
    runs = pd.read_csv(DATA / panel / "run_metrics.csv")
    ranks, summary, points = benchmark_tables(runs, metrics, panel == "fig3c")
    reference = pd.read_csv(DATA / panel / "reference_ranks.csv", index_col="method")
    pd.testing.assert_frame_equal(summary.sort_index(), reference.sort_index(),
                                  check_dtype=False, atol=1e-12, rtol=0)

    fig, ax = plt.subplots(figsize=(7.2, 1.45 + .126 * len(summary)))
    fig.subplots_adjust(left=.02, right=.99, bottom=.035, top=.98)
    method_start = -5.3 if panel == "fig2f" else -3.5
    ax.set(xlim=(method_start, len(metrics) + 3.5), ylim=(len(summary) + 2, -1.7))
    ax.set_axis_off()

    def header(start, width, title, color, fontsize=7):
        ax.add_patch(Rectangle((start, -1.5), width, .76, color=color, lw=0))
        ax.text(start + width / 2, -1.12, title, color="white", ha="center", va="center",
                weight="bold", fontsize=fontsize)

    budget_x = -1.5 if panel == "fig2f" else None
    method_end = budget_x if budget_x is not None else 0
    header(method_start, method_end - method_start - .13, "Method", "#626b72")
    if budget_x is not None:
        header(budget_x, 1.37, "Target D", "#626b72", fontsize=5.4)
        ax.text(budget_x + .68, -.23, "budget", ha="center", va="center", fontsize=5.4)

    columns = []
    for title, color, palette, fields in groups:
        header(len(columns), len(fields) - .08, title, color)
        columns.extend((metric, label, palette) for metric, label in fields)
    header(len(metrics) + .03, 3.25, "Overall", "#62855a")
    ax.text(len(metrics) + .9, -.23, "Mean rank", va="center", ha="center", fontsize=6)
    ax.text(len(metrics) + 2.7, -.23, "No. 1", va="center", ha="center", fontsize=6)
    budgets = {"G2CP-adapter (20)": "20", "G2CP-adapter (10%)": "10%", "HyperMap (20)": "20"}

    for y, (method, stats) in enumerate(summary.iterrows(), start=1):
        if y % 2:
            ax.axhspan(y - .42, y + .42, color="#eef0f2", lw=0, zorder=0)
        ax.text(method_start + .12, y, method, va="center",
                weight="bold" if method == "GRAFT" else "normal", fontsize=6.1)
        if budget_x is not None:
            ax.text(budget_x + .68, y, budgets.get(method, "0"), va="center", ha="center", fontsize=6)

        for x, (metric, _, palette) in enumerate(columns):
            z = points.get_group(method)[metric].to_numpy()
            rank = ranks.loc[method, metric]
            color = mpl.colormaps[palette](.13 + .79 * (rank - 1) / (len(summary) - 1))
            start, width = x + .16, .78
            ax.add_patch(Rectangle((start, y - .26), width, .52,
                                   facecolor="white", edgecolor="#b8c0c4", lw=.3))
            ax.add_patch(Rectangle((start, y - .26), width * z.mean(), .52, color=color, lw=0))
            ax.scatter(start + width * z, y + np.linspace(-.18, .18, len(z)),
                       s=1.4, c="black", alpha=.74, linewidths=0)
            if rank <= 3:
                ax.text(x + .08, y - .31, f"{rank:g}", ha="center", va="center",
                        fontsize=4.7, color="#9e3036")
        ax.text(len(metrics) + .9, y, f"{stats.mean_rank:.2f}", ha="center", va="center")
        ax.text(len(metrics) + 2.7, y, f"{int(stats.first_place_count)}", ha="center", va="center")

    for x, (_, label, _) in enumerate(columns):
        ax.text(x + .6, len(summary) + .52, label, rotation=50, ha="right", va="top", fontsize=5.6)
    return fig, summary


def internal_gain():
    data = pd.read_csv(DATA / "fig2h/drug_gain.csv")
    fig, axes = plt.subplots(1, len(INTERNAL), figsize=(7.2, 1.9), sharex=True, sharey=True,
                             layout="constrained")
    for ax, cell in zip(axes, INTERNAL):
        rows = data.loc[data["target"].eq(cell)]
        source = rows["src_r20"]
        gain = rows["r20"] - source
        rho = spearmanr(source, gain).statistic
        ax.axhline(0, color="#8b939b", lw=.6, ls="--")
        ax.scatter(source, gain, s=2.8, color=CELL_COLORS[cell], alpha=.36, linewidths=0)
        ax.text(.53, .93, f"ρ = {rho:.2f}", transform=ax.transAxes, va="top")
        ax.set(title=cell, xlim=(-.53, 1.04), ylim=(-.40, 1.33), xticks=(0, .5, 1),
               yticks=(0, .5, 1), xlabel=r"Source $r_{20}$")
    axes[0].set_ylabel(r"GRAFT gain in $r_{20}$")
    return fig


def prism():
    data = pd.read_csv(DATA / "fig3e/prism_pairwise_ap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.55), layout="constrained")
    fig.suptitle("Paired improvement in drug-sensitivity ranking (PRISM)",
                 weight="bold", x=.015, ha="left")
    for ax, scenario, title in zip(
        axes, ("drug_entity_5fold", "leave_one_cell_out"),
        ("Held-out drug entities", "Held-out cell contexts"),
    ):
        rows = data.loc[data["scenario"].eq(scenario)].set_index("alternative").loc[list(PRISM_BASELINES)]
        gain, low, high = 100 * rows[["difference", "CI95_low", "CI95_high"]].to_numpy().T
        y = np.arange(len(rows))
        ax.axvline(0, color="#8b939b", lw=.65, ls="--")
        ax.errorbar(gain, y, xerr=[gain - low, high - gain], fmt="o", color="#b75a15",
                    ms=3.6, markeredgewidth=0, ecolor="black", lw=.6, capsize=2)
        for i, p in enumerate(rows["p_two_sided"]):
            marker = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
            ax.text(high[i] + .6, i, marker, va="center", fontsize=9)
        ax.set(yticks=y, yticklabels=rows.index, ylim=(len(y) - .55, -.45),
               xlim=(min(-1, low.min() - 1), max(40, high.max() + 5)),
               xlabel="GRAFT AP advantage (percentage points)", title=title)
        ax.tick_params(axis="y", length=0)
    return fig


def anchor_curves():
    data = pd.read_csv(DATA / "fig4bc/anchor_budget.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.38), layout="constrained")
    for ax, cohort, cells in zip(axes, ("LINCS", "External"), (INTERNAL, EXTERNAL)):
        ax.axhline(0, color="#8b939b", lw=.65, ls="--")
        for cell, marker in zip(cells, ("o", "s", "^", "D", "v")):
            rows = data.loc[data["cell"].eq(cell)].sort_values("k")
            k, gain, low, high = rows[["k", "gain", "draw_lo", "draw_hi"]].to_numpy().T
            color = CELL_COLORS[cell]
            ax.fill_between(k, low, high, color=color, lw=0, alpha=.17)
            ax.plot(k, gain, marker=marker, color=color, lw=1, ms=3.5, markeredgewidth=0, label=cell)
        ax.set(xticks=(0, 1, 2, 5, 10, 15), xlabel="Anchor count",
               ylabel=r"$\Delta r_{20}$", title=cohort)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.29), ncols=3, fontsize=6.5)
    fig.suptitle("Anchor-count response", weight="bold", x=.015, ha="left")
    return fig


def density_contours(ax, x, y, selected, color):
    x_edges = np.linspace(x.min() - 1, x.max() + 1, 361)
    y_edges = np.linspace(y.min() - 1, y.max() + 1, 361)
    x_centers = (x_edges[1:] + x_edges[:-1]) / 2
    y_centers = (y_edges[1:] + y_edges[:-1]) / 2
    counts = np.histogram2d(y[selected], x[selected], bins=[y_edges, x_edges])[0]
    smooth = gaussian_filter(counts, (.45 / np.diff(y_centers)[0], .45 / np.diff(x_centers)[0]),
                             mode="constant")
    density = np.sort(smooth.ravel())[::-1]
    mass = np.cumsum(density) / density.sum()
    cutoffs = np.searchsorted(mass, [.03, .05, .08, .12, .18, .25, .35, .50])
    ax.contour(x_centers, y_centers, smooth, levels=np.unique(density[cutoffs]),
               colors=[color], alpha=.8, linewidths=.38)


def atlas_neighbours():
    folder = DATA / "fig5e"
    enriched = pd.read_csv(folder / "moa_neighbor_enrichment.csv").sort_values("fold", ascending=False)
    membership = pd.read_csv(folder / "moa_membership.csv", index_col="chemical_index")
    points = pd.read_csv(folder / "atlas_umap.csv.gz")
    x, y = points[["UMAP1", "UMAP2"]].to_numpy().T
    scale = .52 * max(np.ptp(x), np.ptp(y))
    x_center, y_center = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    fig = plt.figure(figsize=(6.6, 3.42), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1.5, 1, 1))
    bars = fig.add_subplot(grid[:, 0])
    for i, row in enumerate(enriched.itertuples()):
        bars.errorbar(row.fold, i, xerr=[[row.fold - row.fold_lo], [row.fold_hi - row.fold]],
                      fmt="o", ms=3, markeredgewidth=0, lw=.7, color=MOA_COLORS[row.moa])
    bars.set(xscale="log", xlim=(1, 260), ylim=(len(enriched) - .4, -.6),
             yticks=np.arange(len(enriched)), yticklabels=enriched["moa"],
             xlabel="Same-MoA enrichment (fold)", title="Predicted gene-space neighbours")
    bars.set_xticks([1, 10, 100])
    bars.xaxis.set_major_formatter(ScalarFormatter())
    for i, moa in enumerate(ATLAS_CLASSES):
        ax = fig.add_subplot(grid[i // 2, i % 2 + 1])
        count = membership[moa].sum()
        selected = membership[moa].to_numpy()[points["chemical_index"]]
        color = MOA_COLORS[moa]
        ax.scatter(x, y, s=.14, c="#b9bec2", alpha=.12, lw=0, rasterized=True)
        ax.scatter(x[selected], y[selected], s=.7, c=color, alpha=.5, lw=0, rasterized=True)
        density_contours(ax, x, y, selected, color)
        ax.set(xlim=(x_center - scale, x_center + scale),
               ylim=(y_center - scale, y_center + scale), xticks=[], yticks=[],
               xlabel="UMAP1", ylabel="UMAP2", title=f"{moa} (n = {count})")
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["right", "top"]].set_visible(True)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    panel_names = ("fig2f", "fig2h", "fig3b", "fig3c", "fig3e", "fig4bc", "fig4e", "fig5e", "fig5f")
    parser.add_argument("--panel", choices=panel_names, action="append",
                        help="Select a panel or repeat to render several. Defaults to all panels.")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "axes.titleweight": "bold", "legend.frameon": False,
        "text.color": "black", "axes.labelcolor": "black",
    })

    plotters = {
        "fig2h": internal_gain,
        "fig3b": lambda: external_performance(DATA / "fig3b"),
        "fig3e": prism,
        "fig4bc": anchor_curves,
        "fig4e": lambda: improved_drugs(DATA),
        "fig5e": atlas_neighbours,
        "fig5f": lambda: atlas_programs(DATA / "fig5f"),
    }
    for panel in dict.fromkeys(args.panel or panel_names):
        if panel in plotters:
            fig = plotters[panel]()
        else:
            fig, ranks = benchmark(panel)
            ranks.to_csv(args.out / f"{panel}_ranks.csv")
        fig.savefig(args.out / f"{panel}.pdf", dpi=600,
                    metadata={"CreationDate": None, "Title": panel})
        fig.savefig(args.out / f"{panel}.png", dpi=225)
        plt.close(fig)
        print(f"Rendered {panel}")


if __name__ == "__main__":
    main()
