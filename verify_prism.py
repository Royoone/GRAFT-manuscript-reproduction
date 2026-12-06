"""Verify the PRISM average-precision results in Fig. 3e."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent / "data" / "fig3e"
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 1999
BATCH = 96


def ranked(values, hits, entities):
    order = np.lexsort((np.arange(len(values)), entities, -values))
    sorted_scores = values[order]
    tie_ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    return order, tie_ends, hits[order]


def weighted_ap(weights, spec):
    order, tie_ends, flags = spec
    ordered = weights[:, order]
    positives = (ordered * flags).cumsum(axis=1)[:, tie_ends]
    total = ordered.cumsum(axis=1)[:, tie_ends]
    new_positives = np.diff(positives, axis=1, prepend=0)
    precision = np.divide(positives, total, out=np.zeros_like(positives), where=total > 0)
    return (precision * new_positives).sum(axis=1) / positives[:, -1]


def replay(scores, cells, entities, hits):
    n_entities = int(entities.max()) + 1
    counts = np.random.default_rng(20261117).multinomial(
        n_entities, np.full(n_entities, 1 / n_entities), size=N_BOOTSTRAP
    )
    swaps = np.random.default_rng(20261118).integers(
        0, 2, size=(N_PERMUTATIONS, n_entities), dtype=np.int8
    ).astype(bool)
    contexts = np.unique(cells)
    regimes, methods, _ = scores.shape
    points = np.zeros((regimes, methods))
    boots = np.zeros((regimes, methods, N_BOOTSTRAP))
    null = np.zeros((regimes, methods - 1, N_PERMUTATIONS))

    for cell in contexts:
        selected = cells == cell
        cell_entities, cell_hits = entities[selected], hits[selected]
        y = np.tile(cell_hits, 2)
        e = np.tile(cell_entities, 2)
        for i, predictions in enumerate(scores):
            values = predictions[:, selected]
            for j, method_scores in enumerate(values):
                spec = ranked(method_scores, cell_hits, cell_entities)
                points[i, j] += weighted_ap(np.ones((1, len(cell_hits))), spec)[0] / len(contexts)
                for start in range(0, N_BOOTSTRAP, BATCH):
                    batch = slice(start, start + BATCH)
                    weights = counts[batch][:, cell_entities].astype(np.float64)
                    boots[i, j, batch] += weighted_ap(weights, spec) / len(contexts)
            for j, alternative in enumerate(values[1:]):
                spec = ranked(np.r_[values[0], alternative], y, e)
                for start in range(0, N_PERMUTATIONS, BATCH):
                    batch = slice(start, start + BATCH)
                    mask = swaps[batch][:, cell_entities]
                    weights = np.concatenate((~mask, mask), axis=1).astype(np.float64)
                    difference = weighted_ap(weights, spec) - weighted_ap(1 - weights, spec)
                    null[i, j, batch] += difference / len(contexts)

    return points, boots, null


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/prism_recomputed.csv"))
    args = parser.parse_args()
    with np.load(DATA / "prism_out_of_fold.npz", allow_pickle=False) as data:
        _, entities = np.unique(data["chemical_key"], return_inverse=True)
        points, boots, null = replay(data["score"], data["cell"], entities, data["hit"])
        scenarios, methods = data["scenario"], data["method"]

    records = []
    for i, scenario in enumerate(scenarios):
        for j, alternative in enumerate(methods[1:], start=1):
            difference = points[i, 0] - points[i, j]
            low, high = np.quantile(boots[i, 0] - boots[i, j], [.025, .975])
            p = (1 + (np.abs(null[i, j - 1]) >= abs(difference) - 1e-14).sum()) / (1 + N_PERMUTATIONS)
            records.append({
                "scenario": scenario, "alternative": alternative.replace("_", " "),
                "GRAFT": points[i, 0], "alternative_value": points[i, j],
                "difference": difference, "CI95_low": low, "CI95_high": high, "p_two_sided": p,
            })
    table = pd.DataFrame(records).set_index(["scenario", "alternative"]).sort_index()
    reference = pd.read_csv(DATA / "prism_pairwise_ap.csv").set_index(table.index.names).sort_index()
    pd.testing.assert_frame_equal(table, reference[table.columns], atol=2e-12, rtol=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out)
    print(f"Verified {len(table)} paired PRISM AP results, confidence intervals and P values.")


if __name__ == "__main__":
    main()
