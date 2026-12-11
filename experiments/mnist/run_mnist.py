"""Compare greedy and swap-based exemplar selection on fixed MNIST clusters."""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.neighbors import radius_neighbors_graph

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1] / "SCCE-DMKD-main" / "TextExperiments"
sys.path.insert(0, str(BACKEND))
from ExemplarClusteringBackend import find_Y, swap_iteration


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--beta", type=int, action="append", required=True, metavar="B",
                    help="Total exemplar budget (one positive integer)")
    args = ap.parse_args()
    if len(args.beta) != 1 or args.beta[0] <= 0:
        ap.error("--beta must be provided exactly once as a positive integer")
    beta = args.beta[0]
    out = HERE / "results" / f"beta_{beta}"
    out.mkdir(parents=True, exist_ok=True)

    with np.load(HERE / "data" / "mnist_10k_tsne.npz", allow_pickle=False) as cache:
        z = cache["Z_tsne"].astype(np.float64)
        truth = cache["y_main"]
    labels = KMeans(n_clusters=10, random_state=42, n_init=20).fit(z).labels_
    clusters = [np.flatnonzero(labels == c).tolist() for c in range(10)]
    cluster_sets = [set(c) for c in clusters]
    eps = float(np.percentile(np.concatenate([pdist(z[c]) for c in clusters]), 10))
    graph = radius_neighbors_graph(z, eps, mode="connectivity", include_self=True).tocsr()
    neighbors = [
        {int(j) for j in graph.indices[graph.indptr[i]:graph.indptr[i + 1]]
         if labels[j] == labels[i]} | {i}
        for i in range(len(z))
    ]
    universe = set(range(len(z)))
    coverage, traces, exemplars = [], [], []
    cover, trace, step = swap_iteration(universe, neighbors, beta, clusters)
    ideal = (trace[0][1], max(r[2] for r in trace))
    for i, total, worst, _ in trace:
        traces.append(dict(beta=beta, step=i, total_pct=round(total * 100, 4),
                           worst_pct=round(worst * 100, 4), selected=int(i == step),
                           distance_pp=round(math.dist(ideal, (total, worst)) * 100, 4)))
    for method, sets, i in (("Greedy", trace[0][3], 0), ("Swap_Iteration", cover, step)):
        ids = find_Y(sets, neighbors)
        covered = set().union(*sets)
        counts = [len(covered & c) for c in cluster_sets]
        rates = [count / len(c) * 100 for count, c in zip(counts, clusters)]
        allocation = np.bincount(labels[ids], minlength=len(clusters))
        row = dict(beta=beta, method=method, step=i, eps=round(eps, 8),
                   exemplars=len(ids), covered=len(covered),
                   total_pct=round(len(covered) / len(z) * 100, 4),
                   worst_pct=round(min(rates), 4), empty_clusters=int((allocation == 0).sum()))
        for j, (rate, num) in enumerate(zip(rates, allocation)):
            row[f"c{j}_pct"], row[f"c{j}_ex"] = round(rate, 4), int(num)
        coverage.append(row)
        exemplars.extend(dict(beta=beta, method=method, sample_id=j,
                              cluster=int(labels[j]), digit=int(truth[j])) for j in ids)
        print(f"beta={beta:2d} {method:14s} S{i}: Total={row['total_pct']:.2f}% "
              f"Worst={row['worst_pct']:.2f}% Empty={row['empty_clusters']}")
    write_csv(out / "mnist_coverage.csv", coverage)
    write_csv(out / "mnist_trace.csv", traces)
    write_csv(out / "mnist_exemplars.csv", exemplars)


if __name__ == "__main__":
    main()
