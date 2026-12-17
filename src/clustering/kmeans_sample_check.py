"""Score K-Means on the same 5,000-row evaluation sample as agglomerative clustering and GMM.

The K-Means search in baseline.py is scored on all 40,852 training rows, while the
agglomerative and GMM searches are scored on one common 5,000-row sample (seed 42).
Their silhouettes therefore come from different populations. This script fits and
scores K-Means on that same sample, with the same preprocessing and metrics, so the
three algorithms can be compared on identical rows. The deployed model is unchanged.

    python src/clustering/kmeans_sample_check.py
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.baseline import (
    K_VALUES,
    MIN_CLUSTER_SHARE,
    internal_metrics,
    kmeans_pipeline,
    load_eval_sample,
    load_selected,
    min_share_pct,
)

OUTPUT = REPO_ROOT / "outputs" / "clustering_kmeans_sample_check.csv"


def main():
    sample = load_eval_sample(load_selected())
    rows = []
    for k in K_VALUES:
        pipeline = kmeans_pipeline(sample, k)
        labels = pipeline.fit_predict(sample)
        matrix = pipeline.named_steps["pre"].transform(sample)
        silhouette, davies_bouldin = internal_metrics(matrix, labels)
        share = min_share_pct(labels)
        rows.append({
            "k": k,
            "evaluation_rows": len(sample),
            "silhouette": silhouette,
            "davies_bouldin": davies_bouldin,
            "min_share_pct": share,
            "eligible": share >= MIN_CLUSTER_SHARE,
        })
    table = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    print(f"K-Means on the common {len(sample):,}-row evaluation sample, seed 42")
    print(table.to_string(index=False))
    best = table[table["eligible"]].sort_values("silhouette", ascending=False).iloc[0]
    print(f"best eligible: k = {int(best['k'])}, silhouette {best['silhouette']}")
    print("saved:", OUTPUT.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()
