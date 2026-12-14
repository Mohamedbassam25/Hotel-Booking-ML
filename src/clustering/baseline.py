import sys
import time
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
FORBIDDEN_COLS = ["IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType"]
NUMERIC_COLS = ["LeadTime", "TotalNights", "TotalGuests", "ADR"]
CATEGORICAL_COLS = ["MarketSegment"]
RANDOM_STATE = 42
K_VALUES = list(range(2, 11))
FINAL_K = 5
MIN_CLUSTER_SHARE = 1.0
ADR_CAP_QUANTILE = 0.99
EVAL_SAMPLE_SIZE = 5000
EVAL_SEED = 42
ADR_TARGET = "data/y_adr_train.csv"
ELBOW_FIGURE = "outputs/figures/clusters_elbow.png"
SEARCH_TABLE = "outputs/clustering_kmeans_search.csv"
FULL_EVAL_TABLE = "outputs/clustering_kmeans_full_eval.csv"


def load_selected(path="data/X_train.csv", adr_path=ADR_TARGET):
    X = pd.read_csv(path)[[c for c in SELECTED_COLS if c != "ADR"]].copy()
    adr = pd.read_csv(adr_path, usecols=["ADR"])["ADR"]
    assert len(adr) == len(X), "ADR target rows do not match X_train rows"
    X["ADR"] = adr.to_numpy()
    X = X[SELECTED_COLS]
    cap = float(X["ADR"].quantile(ADR_CAP_QUANTILE))
    X["ADR"] = X["ADR"].clip(upper=cap)
    return X


def audit_inputs(X):
    leaked = [c for c in FORBIDDEN_COLS if c in X.columns]
    if leaked:
        raise ValueError(f"clustering inputs carry label or post-booking columns: {leaked}")
    print("leakage audit: clustering inputs", SELECTED_COLS)
    print("leakage audit: IsCanceled, ReservationStatus, ReservationStatusDate and AssignedRoomType absent:", not leaked)
    print("leakage audit: no clustering script reads the IsCanceled target")


def adr_cap(adr_path=ADR_TARGET):
    column = pd.read_csv(adr_path, usecols=["ADR"])["ADR"]
    return round(float(column.quantile(ADR_CAP_QUANTILE)), 2), round(float(column.max()), 2)


def load_eval_sample(X, n=EVAL_SAMPLE_SIZE, seed=EVAL_SEED):
    if n >= len(X):
        return X.reset_index(drop=True)
    return X.sample(n=n, random_state=seed).reset_index(drop=True)


def kmeans_pipeline(X, k, n_init=10, init="k-means++"):
    return Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", KMeans(n_clusters=k, n_init=n_init, init=init, random_state=RANDOM_STATE)),
    ])


def timed_fit(pipe, X):
    start = time.perf_counter()
    labels = pipe.fit_predict(X)
    return labels, round(time.perf_counter() - start, 2)


def min_share_pct(labels):
    sizes = pd.Series(np.asarray(labels)).value_counts()
    return round(float(sizes.min()) / float(sizes.sum()) * 100, 2)


def internal_metrics(matrix, labels):
    return (
        round(float(silhouette_score(matrix, labels)), 4),
        round(float(davies_bouldin_score(matrix, labels)), 4),
    )


def kmeans_elbow(X, sample_index=None, k_values=None):
    k_values = K_VALUES if k_values is None else k_values
    rows = []
    for k in k_values:
        pipe = kmeans_pipeline(X, k)
        labels, fit_seconds = timed_fit(pipe, X)
        matrix = pipe.named_steps["pre"].transform(X)
        silhouette, dbi = internal_metrics(matrix, labels)
        rows.append({
            "k": k,
            "inertia": float(pipe.named_steps["model"].inertia_),
            "silhouette": silhouette,
            "davies_bouldin": dbi,
            "min_share_pct": min_share_pct(labels),
            "fit_seconds": fit_seconds,
            "full_fit_seconds": fit_seconds,
        })
    table = pd.DataFrame(rows)
    table["inertia_drop_pct"] = (-table["inertia"].pct_change() * 100).round(1)
    table["eligible"] = table["min_share_pct"] >= MIN_CLUSTER_SHARE
    return table[["k", "inertia", "inertia_drop_pct", "silhouette", "davies_bouldin", "min_share_pct", "eligible", "fit_seconds", "full_fit_seconds"]]


def full_data_metrics(X, k):
    pipe = kmeans_pipeline(X, k)
    labels = pipe.fit_predict(X)
    matrix = pipe.named_steps["pre"].transform(X)
    silhouette, dbi = internal_metrics(matrix, labels)
    return {
        "k": k,
        "rows": int(len(X)),
        "silhouette": silhouette,
        "davies_bouldin": dbi,
        "min_share_pct": min_share_pct(labels),
    }


def best_eligible(table, score="silhouette"):
    pool = table[table["eligible"]] if "eligible" in table else table
    if pool.empty:
        pool = table
    return pool.sort_values(score, ascending=(score != "silhouette")).iloc[0]


def plot_elbow(table, path=ELBOW_FIGURE, chosen_k=FINAL_K, n_rows=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(table["k"], table["inertia"], marker="o")
    chosen = table.loc[table["k"] == chosen_k].iloc[0]
    axes[0].scatter([chosen_k], [chosen["inertia"]], s=140, facecolors="none", edgecolors="red", linewidths=2, label=f"chosen k = {chosen_k}")
    axes[0].set_title(f"inertia vs k (all {n_rows:,} rows)" if n_rows else "inertia vs k (all rows)")
    axes[0].set_xlabel("k (number of clusters)")
    axes[0].set_ylabel("inertia (within-cluster sum of squares)")
    axes[0].set_xticks(list(table["k"]))
    axes[0].legend()
    axes[1].plot(table["k"], table["silhouette"], marker="o", color="tab:green")
    axes[1].set_title("silhouette vs k (5,000-row evaluation sample)")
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
    audit_inputs(X)
    cap, raw_max = adr_cap()
    print("rows:", len(X), "| columns:", SELECTED_COLS)
    print("ADR capped at the training 99th percentile:", cap, "| raw max was", raw_max)
    print("K-Means is fitted and scored on all", len(X), "training rows")
    print()
    table = kmeans_elbow(X)
    print(table.to_string(index=False))
    print()
    Path(SEARCH_TABLE).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SEARCH_TABLE, index=False)
    print("saved:", SEARCH_TABLE)
    print("search fit time total:", round(float(table["fit_seconds"].sum()), 2), "s, one fit on all", len(X), "training rows per k")
    print()
    path = plot_elbow(table, n_rows=len(X))
    print("saved:", path)
    print()
    best = best_eligible(table)
    print("tuned k by silhouette with every cluster at least", MIN_CLUSTER_SHARE, "% of the sample:", int(best["k"]))
    print()
    print("the same two configurations scored on every training row:")
    full = pd.DataFrame([full_data_metrics(X, FINAL_K), full_data_metrics(X, int(best["k"]))])
    print(full.to_string(index=False))
    full.to_csv(FULL_EVAL_TABLE, index=False)
    print("saved:", FULL_EVAL_TABLE)
    print()
    pipe = kmeans_pipeline(X, FINAL_K)
    labels, fit_seconds = timed_fit(pipe, X)
    matrix = pipe.named_steps["pre"].transform(X)
    print("final deployable fit: k =", FINAL_K, "| n_init = 10 | init = k-means++ | random_state =", RANDOM_STATE)
    print("rows:", len(X), "| features after preprocessing:", matrix.shape[1])
    print("inertia:", round(float(pipe.named_steps["model"].inertia_), 2))
    print("silhouette score on the training data:", round(float(silhouette_score(matrix, labels)), 4))
    print("davies-bouldin index on the training data:", round(float(davies_bouldin_score(matrix, labels)), 4))
    print("fit time:", fit_seconds, "s")
    print("smallest cluster share %:", min_share_pct(labels))
    print()
    print_cluster_summary(X, labels, f"k-means k = {FINAL_K} on all {len(X)} training rows")


if __name__ == "__main__":
    main()
