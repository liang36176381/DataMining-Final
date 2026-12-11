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


def plot_results(out, beta, eps, trace, coverage, exemplars, images):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC", "DejaVu Sans"]
    gray, blue, red, green = "#374151", "#2563eb", "#dc2626", "#16a34a"

    def save(fig, name):
        fig.savefig(out / f"mnist_{name}_b{beta}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Plot the swap trajectory and the selected compromise.
    xs = [r["total_pct"] for r in trace]
    ys = [r["worst_pct"] for r in trace]
    chosen = next(r for r in trace if r["selected"])
    px, py = chosen["total_pct"], chosen["worst_pct"]
    ideal = xs[0], max(ys)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(xs, ys, "-o", color=blue, label="每輪交換軌跡")
    ax.scatter(xs[0], ys[0], color=gray, marker="s", s=80, label="原始 SCCRB（S0）", zorder=3)
    ax.scatter(*ideal, color=green, marker="D", s=90, label="理想點", zorder=3)
    ax.scatter(px, py, color=red, marker="*", s=190, label=f"選出的折衷解（S{chosen['step']}）", zorder=4)
    ax.plot([px, ideal[0]], [py, ideal[1]], "--", color=green)
    for r in trace:
        step, distance = r["step"], r["distance_pp"]
        d = f"{distance:.2f}" if distance < 1 else f"{distance:.1f}"
        ax.annotate(f"S{step}（d = {d}）", (r["total_pct"], r["worst_pct"]),
                    xytext=(-65, 6) if step == 0 else (6, -14 if r["selected"] else 6),
                    textcoords="offset points", color=red if r["selected"] else gray, fontsize=8)
    ax.set(title=f"MNIST 交換軌跡（β = {beta}、ε = {eps:.4f}）",
           xlabel="總覆蓋率 Total Coverage（%）", ylabel="最差群集覆蓋率 Worst-Cluster Coverage（%）")
    ax.margins(.15, .12)
    ax.grid(linestyle=":", alpha=.5)
    ax.legend(loc="center right")
    save(fig, "tradeoff")

    # Compare cluster coverage and changes in exemplar counts.
    before, after = coverage
    clusters = [f"C{i}" for i in range(10)]
    x = np.arange(len(clusters))
    before_rates, after_rates = ([r[f"c{i}_pct"] for i in x] for r in coverage)
    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.bar(x - .18, before_rates, width=.36, color=gray, label="原始 SCCRB")
    ax.bar(x + .18, after_rates, width=.36, color=blue, label="Swap-Iteration")
    for i in x:
        n0, n1 = before[f"c{i}_ex"], after[f"c{i}_ex"]
        if n0 != n1:
            ax.text(i, max(before_rates[i], after_rates[i]) + 1, f"{n0}->{n1}ex", ha="center", color=blue)
    ax.set(title=f"MNIST 各群集覆蓋率與代表點數 (C0–C9, beta={beta})",
           ylabel="群集覆蓋率 (%)", ylim=(0, max(40, max(before_rates + after_rates) + 5)))
    ax.set_xticks(x, clusters)
    ax.grid(axis="y", linestyle=":", alpha=.5)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "per_cluster")

    # Show which exemplars were exchanged.
    before, after = (
        sorted((r for r in exemplars if r["method"] == method), key=lambda r: (r["cluster"], r["digit"]))
        for method in ("Greedy", "Swap_Iteration")
    )
    before_ids = {r["sample_id"] for r in before}
    after_ids = {r["sample_id"] for r in after}
    page_size, ncols = 100, min(10, max(len(before), len(after)))
    n_pages = math.ceil(max(len(before), len(after)) / page_size)
    for page in range(n_pages):
        block = slice(page * page_size, (page + 1) * page_size)
        groups = ((before[block], after_ids, "原始 SCCRB", "紅框：換出", red),
                  (after[block], before_ids, "Swap-Iteration", "藍框：換入", blue))
        nrows = math.ceil(max(len(g[0]) for g in groups) / ncols)
        fig, axes = plt.subplots(2 * nrows, ncols, squeeze=False, figsize=(ncols + 2.5, 2.2 * nrows + 1))
        for group, (records, other, name, key, accent) in enumerate(groups):
            panel = axes[group * nrows:(group + 1) * nrows].flat
            for ax, r in zip(panel, records):
                sid = r["sample_id"]
                changed = sid not in other
                ax.imshow(images[sid].reshape(28, 28), cmap="gray_r", interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlabel(f"C{r['cluster']}/y={r['digit']}", fontsize=8, color=accent if changed else gray)
                for spine in ax.spines.values():
                    spine.set_color(accent if changed else "#cbd5e1")
                    spine.set_linewidth(2 if changed else .7)
            for ax in axes[group * nrows:(group + 1) * nrows].flat[len(records):]:
                ax.set_visible(False)
            first = axes[group * nrows, 0]
            first.text(-.12, .65, name, transform=first.transAxes, ha="right", fontweight="bold")
            first.text(-.12, .40, key, transform=first.transAxes, ha="right", color=accent, fontsize=9)
        suffix = f"_p{page + 1:02d}" if n_pages > 1 else ""
        fig.suptitle(f"MNIST 實際選出的代表點（β = {beta}）" + (f" {page + 1}/{n_pages}" if suffix else ""))
        fig.tight_layout()
        fig.savefig(out / f"mnist_exemplars_b{beta}{suffix}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--beta", type=int, action="append", required=True, metavar="B",
                    help="Total exemplar budget (one positive integer)")
    ap.add_argument("--plot", action="store_true", help="Save the figures for this budget")
    args = ap.parse_args()
    if len(args.beta) != 1 or args.beta[0] <= 0:
        ap.error("--beta must be provided exactly once as a positive integer")
    beta = args.beta[0]
    out = HERE / "results" / f"beta_{beta}"
    out.mkdir(parents=True, exist_ok=True)

    with np.load(HERE / "data" / "mnist_10k_tsne.npz", allow_pickle=False) as cache:
        z = cache["Z_tsne"].astype(np.float64)
        truth = cache["y_main"]
        images = cache["X_main"] if args.plot else None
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
    if args.plot:
        plot_results(out, beta, eps, traces, coverage, exemplars, images)


if __name__ == "__main__":
    main()
