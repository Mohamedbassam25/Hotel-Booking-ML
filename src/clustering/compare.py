"""Head-to-head comparison of the three clustering algorithms.

Assembles the baseline and the tuned configuration of K-Means, agglomerative
hierarchical clustering and GMM into one table, using the three search tables
the algorithms already wrote:

    outputs/clustering_kmeans_search.csv       (baseline.py)
    outputs/clustering_hierarchical_search.csv (hierarchical.py)
    outputs/clustering_gmm_search.csv          (gmm.py)

Baseline is k = 5 for every algorithm, the configuration each script started
from. Tuned is the highest silhouette among the configurations that pass the
same 1% eligibility rule used by all three searches.

Two files are written from the same six rows:

    outputs/comparison_clustering.csv   the wide table, one row per algorithm and
                                        version, for reading and for the report
    outputs/results_clustering.csv      the same six rows through
                                        src/evaluation/record.py log_result, so
                                        clustering sits in the same
                                        results_<task>.csv schema as regression

The deployable configuration is K-Means with k = 5 fitted on all 40,852
training rows. It is reported on its own, as the protocol in NOTES.md says, and
is not one of the head-to-head rows.

Nothing here reads a label: no IsCanceled, no ReservationStatus, no outcome
column of any kind.
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.record import log_result
from src.clustering.baseline import (
    FINAL_K,
    MIN_CLUSTER_SHARE,
    SELECTED_COLS,
    internal_metrics,
    kmeans_pipeline,
    load_selected,
    min_share_pct,
    timed_fit,
)

KMEANS_TABLE = "outputs/clustering_kmeans_search.csv"
HIERARCHICAL_TABLE = "outputs/clustering_hierarchical_search.csv"
GMM_TABLE = "outputs/clustering_gmm_search.csv"
COMPARISON_TABLE = "outputs/comparison_clustering.csv"
RESULTS_TABLE = "outputs/results_clustering.csv"
CV_LABEL = "5,000-row common evaluation sample, seed 42"
CONFIG_MODEL_NAMES = {"KMeans": "KMeans", "Agglomerative": "AgglomerativeClustering", "GMM": "GaussianMixture"}


def best_eligible(table, eligible_column="eligible"):
    """Highest silhouette among the configurations that pass the 1% rule."""
    pool = table[table[eligible_column].astype(bool)]
    if pool.empty:
        raise SystemExit("no configuration passed the 1% rule in this table")
    return pool.sort_values("silhouette", ascending=False).iloc[0]


def row_from(algorithm, version, configuration, source, values, k):
    return {
        "algorithm": algorithm,
        "version": version,
        "configuration": configuration,
        "k": int(k),
        "silhouette": float(values["silhouette"]),
        "davies_bouldin": float(values["davies_bouldin"]),
        "min_share_pct": float(values["min_share_pct"]),
        "eligible": bool(values["eligible"]),
        "source": source,
        "fit_seconds": None if values.get("fit_seconds") is None else float(values["fit_seconds"]),
    }


def collect():
    rows = []

    kmeans = pd.read_csv(KMEANS_TABLE)
    baseline = kmeans[kmeans["k"] == FINAL_K].iloc[0]
    rows.append(row_from("KMeans", "baseline", f"k = {FINAL_K}",
                         KMEANS_TABLE, baseline, FINAL_K))
    tuned = best_eligible(kmeans)
    rows.append(row_from("KMeans", "tuned", f"k = {int(tuned['k'])}",
                         KMEANS_TABLE, tuned, tuned["k"]))

    hierarchical = pd.read_csv(HIERARCHICAL_TABLE)
    baseline = hierarchical[(hierarchical["linkage"] == "ward")
                            & (hierarchical["k"] == FINAL_K)].iloc[0]
    rows.append(row_from("Agglomerative", "baseline", f"ward, k = {FINAL_K}",
                         HIERARCHICAL_TABLE, baseline, FINAL_K))
    tuned = best_eligible(hierarchical)
    rows.append(row_from("Agglomerative", "tuned",
                         f"{tuned['linkage']}, k = {int(tuned['k'])}",
                         HIERARCHICAL_TABLE, tuned, tuned["k"]))

    gmm = pd.read_csv(GMM_TABLE)
    baseline = gmm[(gmm["covariance"] == "full")
                   & (gmm["components"] == FINAL_K)].iloc[0]
    rows.append(row_from("GMM", "baseline", f"full covariance, {FINAL_K} components",
                         GMM_TABLE, baseline, FINAL_K))
    tuned = best_eligible(gmm)
    rows.append(row_from("GMM", "tuned",
                         f"{tuned['covariance']} covariance, {int(tuned['components'])} components",
                         GMM_TABLE, tuned, tuned["components"]))

    return pd.DataFrame(rows)[[
        "algorithm", "version", "configuration", "k", "silhouette",
        "davies_bouldin", "min_share_pct", "eligible", "source", "fit_seconds",
    ]]


def deployable():
    """K-Means with k = 5 on all training rows: the configuration we deploy."""
    X = load_selected()
    pipe = kmeans_pipeline(X, FINAL_K)
    labels, fit_seconds = timed_fit(pipe, X)
    matrix = pipe.named_steps["pre"].transform(X)
    silhouette, dbi = internal_metrics(matrix, labels)
    return {
        "rows": len(X),
        "features": int(matrix.shape[1]),
        "silhouette": silhouette,
        "davies_bouldin": dbi,
        "min_share_pct": min_share_pct(labels),
        "inertia": round(float(pipe.named_steps["model"].inertia_), 2),
        "fit_seconds": fit_seconds,
        "labels": labels,
    }


def write_results(table):
    """Log the same six rows in the shared results_<task>.csv schema."""
    for _, row in table.iterrows():
        log_result(
            "clustering",
            CONFIG_MODEL_NAMES[row["algorithm"]],
            row["version"],
            {
                "silhouette": row["silhouette"],
                "davies_bouldin": row["davies_bouldin"],
                "min_share_pct": row["min_share_pct"],
                "eligible": bool(row["eligible"]),
                "k": int(row["k"]),
            },
            params={"configuration": row["configuration"], "k": int(row["k"])},
            fit_seconds=None if pd.isna(row["fit_seconds"]) else float(row["fit_seconds"]),
            cv=CV_LABEL,
        )
    print("saved:", RESULTS_TABLE, "through src/evaluation/record.py")


def main():
    Path(COMPARISON_TABLE).parent.mkdir(parents=True, exist_ok=True)
    table = collect()
    wide = table.drop(columns=["fit_seconds"])
    wide.to_csv(COMPARISON_TABLE, index=False)
    write_results(table)

    print("columns used for clustering:", SELECTED_COLS)
    print("eligibility rule: every cluster at least", MIN_CLUSTER_SHARE, "% of the evaluation sample")
    print("evaluation sample for every row below: 5,000 rows, seed 42")
    print()
    print(wide.to_string(index=False))
    print()
    print("saved:", COMPARISON_TABLE)
    print()

    final = deployable()
    print("deployable configuration: K-Means, k =", FINAL_K, "fitted on all",
          final["rows"], "training rows")
    print("features after preprocessing:", final["features"])
    print("silhouette:", final["silhouette"],
          "| davies-bouldin:", final["davies_bouldin"],
          "| smallest cluster share %:", final["min_share_pct"])
    print("inertia:", final["inertia"], "| fit time:", final["fit_seconds"], "s")


if __name__ == "__main__":
    main()
