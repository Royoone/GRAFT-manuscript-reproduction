# GRAFT manuscript reproduction

Selected panels from *Cross-modal transfer predicts drug responses across cellular contexts without target-context drug measurements*. The inference and training code is in [GRAFT](https://github.com/Royoone/GRAFT).

## Run

From this directory with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The script writes PDF and PNG files to `outputs/`. Use `--panel fig3e` to select a single panel. Run `python verify_prism.py` to recompute all 20 paired PRISM comparisons from the out-of-fold scores.

| Panel | Inputs | Output |
| --- | --- | --- |
| [2f](figures/fig2f.pdf) | [LINCS run metrics](data/fig2f/run_metrics.csv) | 17 configurations ranked across 21 metrics. Dots show cell–seed runs. |
| [2h](figures/fig2h.pdf) | [Per-drug correlations](data/fig2h/drug_gain.csv) | GRAFT gain over the source mean for 641 drugs in each LINCS context. Labels show Spearman ρ. |
| [3b](figures/fig3b.pdf) | [Seed-level correlations](data/fig3b/seed_correlations.csv) | Top20 Pearson mean ± SD across three seeds per context. The last column summarizes the five context means. |
| [3c](figures/fig3c.pdf) | [External run metrics](data/fig3c/run_metrics.csv) | 14 configurations ranked across 12 metrics. Dots show cell means over seeds. |
| [3e](figures/fig3e.pdf) | [PRISM statistics and out-of-fold scores](data/fig3e/) | AP differences in percentage points for entities or cell contexts held out during drug-sensitivity readout fitting. Paired entity bootstrap 95% CIs use 2,000 draws. Stars use unadjusted two-sided paired permutation P values from 1,999 exchanges. |
| [4b–c](figures/fig4bc.pdf) | [Anchor-budget summary](data/fig4bc/anchor_budget.csv) | Adaptation gain over D0. Shading shows the empirical 95% range across 30 anchor lists after averaging three seeds. |
| [4e](figures/fig4e.pdf) | [Adaptation gains](data/fig4e/) | Fraction of drugs with positive mean gain after adaptation with ten anchors. Black marks show the fraction with mean gain > 0.01 and positive gain in at least 72 of 90 runs. |
| [5e](figures/fig5e.pdf) | [Atlas enrichment, UMAP and class membership](data/fig5e/) | Same-mechanism enrichment among 30 neighbors with bootstrap 95% CIs, plus four density maps from the saved UMAP coordinates. |
| [5f](figures/fig5f.pdf) | [Atlas community summaries](data/fig5f/) | Row-standardized mechanism-of-action occupancy and Hallmark response across eight communities. Percentages show the maximum raw occupancy per mechanism. |

The benchmark ranks use raw metrics averaged across seeds within each context, then across contexts. Bars use min–max normalization within each metric, with error metrics reversed.

## iPSC predictions

The 403 MiB NPZ contains signed expression changes predicted for 15 iPSC lines. Download it from [release v1.0.0](https://github.com/Royoone/GRAFT-manuscript-reproduction/releases/tag/v1.0.0) or run the following from this directory.

```bash
mkdir -p data/ipsc
gh release download v1.0.0 --pattern predicted_perturbations.npz --dir data/ipsc
```

Load `data/ipsc/predicted_perturbations.npz` with `numpy.load(..., allow_pickle=False)`.

| Array | Shape | Contents |
| --- | --- | --- |
| `prediction` | `(15, 7755, 976)` | `float32` predictions indexed by line, chemical entity and gene |
| `lines` | `(15,)` | Coded line IDs |
| `chemical_keys` | `(7755,)` | InChIKeys or `ID:BRD-…` |
| `genes` | `(976,)` | Readout gene IDs |

After downloading the NPZ, verify the data with `shasum -a 256 -c SHA256SUMS` (macOS) or `sha256sum -c SHA256SUMS` (Linux).

## Sources

The manuscript benchmarks and atlas analyses use [CMap2020/LINCS](https://clue.io/data/CMap2020#LINCS2020). The PRISM analysis uses [Corsello et al.](https://doi.org/10.1038/s43018-019-0018-6) data from the [DepMap Drug Repurposing Hub](https://depmap.org/repurposing/).
