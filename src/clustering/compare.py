import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.record import log_result

OUTPUTS = REPO_ROOT / "outputs"
CV_LABEL = "5,000-row common evaluation sample, seed 42"
CV_LABEL_FULL = "all 40,852 training rows, seed 42"
CV_BY_MODEL = {"KMeans": CV_LABEL_FULL}
BASELINE_K = 5
SEARCH_TABLES = {
    "KMeans": "outputs/clustering_kmeans_search.csv",
    "AgglomerativeClustering": "outputs/clustering_hierarchical_search.csv",
    "GaussianMixture": "outputs/clustering_gmm_search.csv",
}


def _best(table):
    pool = table[table["eligible"]] if "eligible" in table else table
    if pool.empty:
        pool = table
    return pool.sort_values("silhouette", ascending=False).iloc[0]


def _kmeans_rows(table):
    baseline = table.loc[table["k"].eq(BASELINE_K)].iloc[0]
    best = _best(table)
    return (
        {"row": baseline, "k": int(baseline["k"]), "configuration": f"k = {int(baseline['k'])}"},
        {"row": best, "k": int(best["k"]), "configuration": f"k = {int(best['k'])}"},
    )


def _hierarchical_rows(table):
    baseline = table.loc[table["linkage"].eq("ward") & table["k"].eq(BASELINE_K)].iloc[0]
    best = _best(table)
    return (
        {"row": baseline, "k": int(baseline["k"]), "configuration": f"ward, k = {int(baseline['k'])}"},
        {"row": best, "k": int(best["k"]), "configuration": f"{best['linkage']}, k = {int(best['k'])}"},
    )


def _gmm_rows(table):
    baseline = table.loc[table["covariance"].eq("full") & table["components"].eq(BASELINE_K)].iloc[0]
    best = _best(table)
    return (
        {
            "row": baseline,
            "k": int(baseline["components"]),
            "configuration": f"full covariance, {int(baseline['components'])} components",
        },
        {
            "row": best,
            "k": int(best["components"]),
            "configuration": f"{best['covariance']} covariance, {int(best['components'])} components",
        },
    )


ROW_BUILDERS = {
    "KMeans": _kmeans_rows,
    "AgglomerativeClustering": _hierarchical_rows,
    "GaussianMixture": _gmm_rows,
}


def main():
    for model, table_path in SEARCH_TABLES.items():
        table = pd.read_csv(REPO_ROOT / table_path)
        baseline, tuned = ROW_BUILDERS[model](table)
        for stage, entry in (("baseline", baseline), ("tuned", tuned)):
            row = entry["row"]
            log_result(
                task="clustering",
                model=model,
                stage=stage,
                cv=CV_BY_MODEL.get(model, CV_LABEL),
                metrics={
                    "silhouette": float(row["silhouette"]),
                    "davies_bouldin": float(row["davies_bouldin"]),
                    "min_share_pct": float(row["min_share_pct"]),
                    "eligible": bool(row["eligible"]),
                    "k": entry["k"],
                },
                params={"configuration": entry["configuration"], "k": entry["k"]},
                fit_seconds=float(row["fit_seconds"]),
            )
        print(f"{model}: baseline and tuned rows recorded")
    print("saved: outputs/results_clustering.csv")


if __name__ == "__main__":
    main()
