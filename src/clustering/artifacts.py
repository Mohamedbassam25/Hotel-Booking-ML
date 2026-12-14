"""Fit and save the deployed K-Means segmenter.

The clustering artifact is written here, with the clustering code, so there is exactly
one place that produces `artifacts/kmeans.joblib`. `src/inference/fit_artifacts.py`
imports `fit_and_save_segmenter` instead of fitting K-Means itself.

Run from the repository root:

    python src/clustering/artifacts.py
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.baseline import FINAL_K, kmeans_pipeline, load_selected


def fit_and_save_segmenter(path, X=None):
    """Fit K-Means with k = FINAL_K on the selected inputs and save it to `path`."""
    if X is None:
        X = load_selected()
    segmenter = kmeans_pipeline(X, FINAL_K)
    labels = segmenter.fit_predict(X)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(segmenter, path)

    sizes = np.bincount(labels, minlength=FINAL_K)
    shares = {int(k): float(round(100.0 * v / len(labels), 2)) for k, v in enumerate(sizes)}
    return {
        "rows": int(len(X)),
        "k": FINAL_K,
        "sizes": sizes.tolist(),
        "shares_pct": shares,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit and save the deployed K-Means segmenter.")
    parser.add_argument("--path", default="artifacts/kmeans.joblib", help="where to write the artifact")
    args = parser.parse_args()

    info = fit_and_save_segmenter(REPO_ROOT / args.path)
    print(f"clustering artifact: {args.path}  k = {info['k']}  sizes {info['sizes']}")
