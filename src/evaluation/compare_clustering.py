"""Build the baseline-versus-tuned clustering report from saved results."""

import json
from pathlib import Path

import pandas as pd


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
METRICS = ["silhouette", "davies_bouldin", "min_share_pct"]
REPORT_MODELS = {
    "KMeans": ("KMeans", "outputs/clustering_kmeans_search.csv"),
    "AgglomerativeClustering": ("Agglomerative", "outputs/clustering_hierarchical_search.csv"),
    "GaussianMixture": ("GMM", "outputs/clustering_gmm_search.csv"),
}


def compare():
    results = pd.read_csv(OUTPUTS / "results_clustering.csv")
    models = results["model"].map(REPORT_MODELS)
    report = results.rename(columns={"stage": "version"}).assign(
        algorithm=models.str[0],
        configuration=results["params"].map(lambda params: json.loads(params)["configuration"]),
        source=models.str[1],
    )[["algorithm", "version", "configuration", "k", *METRICS, "eligible", "source"]]

    baselines = results.loc[results["stage"].eq("baseline")].set_index("model")
    is_tuned = results["stage"].eq("tuned")
    for metric in METRICS:
        baseline_scores = results["model"].map(baselines[metric])
        report[f"{metric}_delta"] = (report[metric] - baseline_scores).round(4).where(is_tuned)
    return report


def main():
    path = OUTPUTS / "comparison_clustering.csv"
    compare().to_csv(path, index=False)
    print("saved:", path)


if __name__ == "__main__":
    main()
