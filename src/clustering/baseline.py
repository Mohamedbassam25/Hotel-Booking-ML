import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.pipeline import build_preprocessor

SELECTED_COLS = ["LeadTime", "TotalNights", "TotalGuests", "ADR", "MarketSegment"]
NUMERIC_COLS = ["LeadTime", "TotalNights", "TotalGuests", "ADR"]
CATEGORICAL_COLS = ["MarketSegment"]
RANDOM_STATE = 42
K_VALUES = list(range(2, 11))
FINAL_K = 5
ADR_CAP_QUANTILE = 0.99
SEARCH_SAMPLE_SIZE = 10000
SEARCH_SEED = 42
ELBOW_FIGURE = "outputs/figures/clusters_elbow.png"


def load_selected(path="data/X_train.csv"):
    X = pd.read_csv(path)[SELECTED_COLS].copy()
    cap = float(X["ADR"].quantile(ADR_CAP_QUANTILE))
    X["ADR"] = X["ADR"].clip(upper=cap)
    return X


def adr_cap(path="data/X_train.csv"):
    column = pd.read_csv(path, usecols=["ADR"])["ADR"]
    return round(float(column.quantile(ADR_CAP_QUANTILE)), 2), round(float(column.max()), 2)


def load_search_sample(X, n=SEARCH_SAMPLE_SIZE, seed=SEARCH_SEED):
    if n >= len(X):
        return X.reset_index(drop=True)
    return X.sample(n=n, random_state=seed).reset_index(drop=True)


def kmeans_pipeline(X, k, n_init=10, init="k-means++"):
    return Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", KMeans(n_clusters=k, n_init=n_init, init=init, random_state=RANDOM_STATE)),
    ])


def internal_metrics(matrix, labels):
    return (
        round(float(silhouette_score(matrix, labels)), 4),
        round(float(davies_bouldin_score(matrix, labels)), 4),
    )


def kmeans_elbow(X, search=None, k_values=None):
    k_values = K_VALUES if k_values is None else k_values
    search = load_search_sample(X) if search is None else search
    search_matrix_cache = {}
    rows = []
    for k in k_values:
        pipe = kmeans_pipeline(X, k)
        pipe.fit(X)
        inertia = float(pipe.named_steps["model"].inertia_)
        search_pipe = kmeans_pipeline(search, k)
        labels = search_pipe.fit_predict(search)
        if k not in search_matrix_cache:
            search_matrix_cache[k] = search_pipe.named_steps["pre"].transform(search)
        silhouette, dbi = internal_metrics(search_matrix_cache[k], labels)
        rows.append({
            "k": k,
            "inertia": inertia,
            "silhouette": silhouette,
            "davies_bouldin": dbi,
        })
    table = pd.DataFrame(rows)
    table["inertia_drop_pct"] = (-table["inertia"].pct_change() * 100).round(1)
    return table[["k", "inertia", "inertia_drop_pct", "silhouette", "davies_bouldin"]]


def plot_elbow(table, path=ELBOW_FIGURE, chosen_k=FINAL_K):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(table["k"], table["inertia"], marker="o")
    chosen = table.loc[table["k"] == chosen_k].iloc[0]
    axes[0].scatter([chosen_k], [chosen["inertia"]], s=140, facecolors="none", edgecolors="red", linewidths=2, label=f"chosen k = {chosen_k}")
    axes[0].set_title("inertia vs k (all 40,852 rows)")
    axes[0].set_xlabel("k (number of clusters)")
    axes[0].set_ylabel("inertia (within-cluster sum of squares)")
    axes[0].set_xticks(list(table["k"]))
    axes[0].legend()
    axes[1].plot(table["k"], table["silhouette"], marker="o", color="tab:green")
    axes[1].set_title("silhouette vs k (10,000-row search sample)")
    axes[1].set_xlabel("k (number of clusters)")
    axes[1].set_ylabel("silhouette score")
    axes[1].set_xticks(list(table["k"]))
    fig.suptitle("K-Means elbow and silhouette")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def cluster_tables(X, labels):
    frame = X.copy()
    frame["cluster"] = np.asarray(labels)
    sizes = frame.groupby("cluster").size()
    shares = (sizes / len(frame) * 100).round(1)
    means = frame.groupby("cluster")[NUMERIC_COLS].mean()
    medians = frame.groupby("cluster")[NUMERIC_COLS].median()
    return sizes, shares, means, medians


def segment_table(X, labels):
    frame = X.copy()
    frame["cluster"] = np.asarray(labels)
    rows = []
    for cluster, group in frame.groupby("cluster"):
        counts = group[CATEGORICAL_COLS[0]].value_counts()
        rows.append({
            "cluster": cluster,
            "dominant_segment": counts.index[0],
            "segment_bookings": int(counts.iloc[0]),
            "segment_share_pct": round(float(counts.iloc[0]) / len(group) * 100, 1),
        })
    return pd.DataFrame(rows)


def print_cluster_summary(X, labels, title):
    sizes, shares, means, medians = cluster_tables(X, labels)
    overall = X[NUMERIC_COLS].mean()
    print(title)
    print(f"{'cluster':>7} {'bookings':>9} {'share %':>8}")
    for cluster in sizes.index:
        print(f"{cluster:>7} {sizes[cluster]:>9} {shares[cluster]:>8.1f}")
    print(f"{'total':>7} {len(X):>9} {100.0:>8.1f}")
    print()
    print(f"{'cluster':>7} " + " ".join(f"{col:>22}" for col in NUMERIC_COLS))
    for cluster in means.index:
        cells = " ".join(
            f"{means.loc[cluster, col]:>10.2f} (x{means.loc[cluster, col] / overall[col]:>4.2f})"
            for col in NUMERIC_COLS
        )
        print(f"{cluster:>7} {cells}")
    print(f"{'overall':>7} " + " ".join(f"{overall[col]:>22.2f}" for col in NUMERIC_COLS))
    print()
    print(f"{'cluster':>7} " + " ".join(f"{col:>12}" for col in NUMERIC_COLS) + "   medians")
    for cluster in medians.index:
        print(f"{cluster:>7} " + " ".join(f"{medians.loc[cluster, col]:>12.2f}" for col in NUMERIC_COLS))
    print()
    segments = segment_table(X, labels)
    print(f"{'cluster':>7} {'dominant segment':>20} {'bookings':>9} {'share of cluster %':>19}")
    for row in segments.itertuples(index=False):
        print(f"{row.cluster:>7} {row.dominant_segment:>20} {row.segment_bookings:>9} {row.segment_share_pct:>19.1f}")


def main():
    X = load_selected()
    cap, raw_max = adr_cap()
    print("rows:", len(X), "| columns:", SELECTED_COLS)
    print("ADR capped at the training 99th percentile:", cap, "| raw max was", raw_max)
    print()
    table = kmeans_elbow(X)
    print(table.to_string(index=False))
    print()
    path = plot_elbow(table)
    print("saved:", path)
    print()

    pipe = kmeans_pipeline(X, FINAL_K)
    labels = pipe.fit_predict(X)
    matrix = pipe.named_steps["pre"].transform(X)
    print("final k-means fit: k =", FINAL_K, "| n_init = 10 | init = k-means++ | random_state =", RANDOM_STATE)
    print("rows:", len(X), "| features after preprocessing:", matrix.shape[1])
    print("inertia:", round(float(pipe.named_steps["model"].inertia_), 2))
    print("silhouette score on the training data:", round(float(silhouette_score(matrix, labels)), 4))
    print("davies-bouldin index on the training data:", round(float(davies_bouldin_score(matrix, labels)), 4))
    print()
    print_cluster_summary(X, labels, f"k-means k = {FINAL_K} on all {len(X)} training rows")


if __name__ == "__main__":
    main()
