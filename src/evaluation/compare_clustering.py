import json
import re
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.compare_supervised import write_markdown

OUTPUTS = REPO_ROOT / "outputs"
METRICS = ["silhouette", "davies_bouldin", "min_share_pct"]
REPORT_MODELS = {
    "KMeans": ("KMeans", "outputs/clustering_kmeans_search.csv"),
    "AgglomerativeClustering": ("Agglomerative", "outputs/clustering_hierarchical_search.csv"),
    "GaussianMixture": ("GMM", "outputs/clustering_gmm_search.csv"),
}


def evaluation_rows(description):
    """The number of rows a clustering row was scored on, read from its cv description."""
    match = re.search(r"(\d[\d,]*)", str(description))
    if match is None:
        raise ValueError(f"no row count in the cv description {description!r}")
    return int(match.group(1).replace(",", ""))


def compare():
    results = pd.read_csv(OUTPUTS / "results_clustering.csv")
    models = results["model"].map(REPORT_MODELS)
    report = results.rename(columns={"stage": "version"}).assign(
        algorithm=models.str[0],
        configuration=results["params"].map(lambda params: json.loads(params)["configuration"]),
        source=models.str[1],
        evaluation_rows=results["cv"].map(evaluation_rows),
        evaluated_on=results["cv"],
    )[["algorithm", "version", "configuration", "k", "evaluation_rows", "evaluated_on", *METRICS, "eligible", "source"]]

    baselines = results.loc[results["stage"].eq("baseline")].set_index("model")
    is_tuned = results["stage"].eq("tuned")
    for metric in METRICS:
        baseline_scores = results["model"].map(baselines[metric])
        report[f"{metric}_delta"] = (report[metric] - baseline_scores).round(4).where(is_tuned)
    return report


def main():
    report = compare()
    csv_path = OUTPUTS / "comparison_clustering.csv"
    markdown_path = csv_path.with_suffix(".md")

    report.to_csv(csv_path, index=False)
    write_markdown(report.astype(object).where(report.notna(), ""), markdown_path)
    print("saved:", csv_path)
    print("saved:", markdown_path)


if __name__ == "__main__":
    main()
