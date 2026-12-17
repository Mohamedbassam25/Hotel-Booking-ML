"""Fit and save the dimensionality-reduction objects as reusable artifacts.

PCA and LDA were compared in dimred_compare.py and are not part of the deployed
models (they lowered F1 and ROC-AUC). The brief still asks for every fitted
dimensionality-reduction object to be stored, so this script fits each one once on
the training split, inside the same Pipeline as the comparison (the shared
preprocessor first), and saves it:

    artifacts/pca.joblib             build_preprocessor + PCA, 21 components
    artifacts/lda.joblib             build_preprocessor + LDA, 1 component (IsCanceled)
    artifacts/dimred_metadata.json   what was fitted, on what, and the variance kept

The test files are never opened. Run from the repository root:

    python src/features/dimred_artifacts.py
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.baseline import load_training_data
from src.features.dimred_compare import PCA_COMPONENTS, RANDOM_STATE
from src.preprocessing.pipeline import build_preprocessor

ARTIFACTS = REPO_ROOT / "artifacts"


def fit_pca(X):
    pipeline = Pipeline([
        ("pre", build_preprocessor(X)),
        ("pca", PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X)
    return pipeline


def fit_lda(X, y):
    pipeline = Pipeline([
        ("pre", build_preprocessor(X)),
        ("lda", LinearDiscriminantAnalysis(n_components=1)),
    ])
    pipeline.fit(X, y)
    return pipeline


def main():
    X, y, _ = load_training_data()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    pca = fit_pca(X)
    ratios = pca["pca"].explained_variance_ratio_
    joblib.dump(pca, ARTIFACTS / "pca.joblib", compress=3)

    lda = fit_lda(X, y)
    joblib.dump(lda, ARTIFACTS / "lda.joblib", compress=3)

    preprocessed_columns = int(pca["pre"].transform(X.iloc[:1]).shape[1])
    metadata = {
        "fitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "training_rows": int(len(X)),
        "input_columns": list(X.columns),
        "preprocessed_columns": preprocessed_columns,
        "pca": {
            "artifact": "artifacts/pca.joblib",
            "components": PCA_COMPONENTS,
            "variance_kept": round(float(ratios.sum()), 4),
            "first_five_ratios": [round(float(r), 4) for r in ratios[:5]],
        },
        "lda": {
            "artifact": "artifacts/lda.joblib",
            "components": 1,
            "target": "IsCanceled",
            "classes": [int(c) for c in lda["lda"].classes_],
        },
        "used_by_deployed_models": False,
        "comparison": "outputs/comparison_dimred.csv",
    }
    (ARTIFACTS / "dimred_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"training rows: {len(X):,} | input columns: {X.shape[1]} | preprocessed columns: {preprocessed_columns}")
    print(f"PCA: {PCA_COMPONENTS} components keep {ratios.sum():.4f} of the variance -> artifacts/pca.joblib")
    print("LDA: 1 component separating IsCanceled 0 and 1 -> artifacts/lda.joblib")
    sample = lda.transform(X.iloc[:3])
    print("LDA scores of the first three training rows:", np.round(sample.ravel(), 3).tolist())
    print("saved: artifacts/dimred_metadata.json")


if __name__ == "__main__":
    main()
