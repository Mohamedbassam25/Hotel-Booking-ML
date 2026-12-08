import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.baseline import (
    FINAL_K,
    K_VALUES,
    MIN_CLUSTER_SHARE,
    SELECTED_COLS,
    internal_metrics,
    load_eval_sample,
    load_selected,
    min_share_pct,
    timed_fit,
)
from src.preprocessing.pipeline import build_preprocessor

LINKAGES = ["ward", "complete", "average"]
DENDROGRAM_FIGURE = "outputs/figures/clusters_dendrogram.png"
SEARCH_TABLE = "outputs/clustering_hierarchical_search.csv"


def agglo_pipeline(X, k, linkage_name="ward"):
    return Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", AgglomerativeClustering(n_clusters=k, linkage=linkage_name)),
    ])


def tune(X, k_values=None, linkages=None):
    k_values = K_VALUES if k_values is None else k_values
    linkages = LINKAGES if linkages is None else linkages
    rows = []
    for linkage_name in linkages:
        for k in k_values:
            pipe = agglo_pipeline(X, k, linkage_name)
            labels, fit_seconds = timed_fit(pipe, X)
            matrix = pipe.named_steps["pre"].transform(X)
            silhouette, dbi = internal_metrics(matrix, labels)
            rows.append({
                "linkage": linkage_name,
                "k": k,
                "silhouette": silhouette,
                "davies_bouldin": dbi,
                "min_share_pct": min_share_pct(labels),
                "eligible": min_share_pct(labels) >= MIN_CLUSTER_SHARE,
                "fit_seconds": fit_seconds,
            })
    return pd.DataFrame(rows)


def fit_config(X, k, linkage_name):
    pipe = agglo_pipeline(X, k, linkage_name)
    labels, fit_seconds = timed_fit(pipe, X)
    matrix = pipe.named_steps["pre"].transform(X)
    return labels, matrix, fit_seconds


def plot_dendrogram(X, path=DENDROGRAM_FIGURE, truncate=30):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    matrix = build_preprocessor(X).fit_transform(X)
    links = linkage(matrix, method="ward")
    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(links, truncate_mode="lastp", p=truncate, show_leaf_counts=True, ax=ax)
    ax.set_title(f"Hierarchical clustering dendrogram (ward, {len(X):,} sampled bookings)")
    ax.set_xlabel("cluster (number of bookings in brackets)")
    ax.set_ylabel("merge distance")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    X = load_selected()
    sample = load_eval_sample(X)
    print("agglomerative evaluation sample:", len(sample), "of", len(X), "training rows | columns:", SELECTED_COLS)
    print()
    labels, matrix, fit_seconds = fit_config(sample, FINAL_K, "ward")
    silhouette, dbi = internal_metrics(matrix, labels)
    print("baseline: linkage = ward | k =", FINAL_K)
    print("silhouette:", silhouette, "| davies-bouldin:", dbi, "| fit time:", fit_seconds, "s")
    print()
    table = tune(sample)
    print("search over linkage and k on the evaluation sample")
    print(table.sort_values("silhouette", ascending=False).to_string(index=False))
    print("search fit time total:", round(float(table["fit_seconds"].sum()), 2), "s")
    print()
    Path(SEARCH_TABLE).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SEARCH_TABLE, index=False)
    print("saved:", SEARCH_TABLE)
    print()
    pool = table[table["eligible"]]
    best = (pool if not pool.empty else table).sort_values("silhouette", ascending=False).iloc[0]
    labels, matrix, fit_seconds = fit_config(sample, int(best["k"]), best["linkage"])
    silhouette, dbi = internal_metrics(matrix, labels)
    sizes = pd.Series(labels).value_counts().sort_index()
    print("best:", f"linkage = {best['linkage']} | k = {int(best['k'])}")
    print("silhouette:", silhouette, "| davies-bouldin:", dbi, "| fit time:", fit_seconds, "s")
    print("cluster sizes:", [int(v) for v in sizes.values])
    print()
    print("saved:", plot_dendrogram(sample))


if __name__ == "__main__":
    main()
