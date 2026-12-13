"""Fit and save the inference artifacts the application loads.

The paths come from config.yaml, so this script writes exactly the files the rest
of the project expects:

    artifacts/regression.joblib      ADR model      (src/regression/train.py when it exists)
    artifacts/classification.joblib  IsCanceled model
    artifacts/kmeans.joblib          the deployed segmentation, K-Means k = 5
    artifacts/defaults.json          one representative booking, used to prefill the form
    artifacts/metadata.json          what was fitted, on what, and how it scored

Where a task already has its own training script, this script runs that script
instead of fitting a second, different model: the application must serve the model
the team selected, not a copy of it. Nothing is retrained at prediction time.

Run from the repository root, after the README pipeline has produced data/:

    python src/inference/fit_artifacts.py
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.baseline import FINAL_K, RANDOM_STATE, adr_cap, kmeans_pipeline, load_selected
from src.inference.predict import artifact_path, load_config
from src.preprocessing.pipeline import build_preprocessor

POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
CANCEL_THRESHOLD = 0.5


def load_supervised():
    """Training features and both targets, with post-booking columns removed."""
    config = load_config()
    data = config.get("paths", {}).get("data", {})
    X = pd.read_csv(REPO_ROOT / data.get("x_train", "data/X_train.csv"))
    y_adr = pd.read_csv(REPO_ROOT / data.get("y_adr_train", "data/y_adr_train.csv"))["ADR"]
    y_cancel = pd.read_csv(REPO_ROOT / data.get("y_train", "data/y_train.csv"))["IsCanceled"]
    dropped = [c for c in POST_BOOKING_COLS if c in X.columns]
    X = X.drop(columns=dropped)
    if not (len(X) == len(y_adr) == len(y_cancel)):
        raise SystemExit("X_train, y_adr_train and y_train have different row counts")
    return X, y_adr, y_cancel, dropped


def default_row(X: pd.DataFrame) -> dict:
    """One representative booking: median for numbers, most frequent for categories."""
    row = {}
    for column in X.columns:
        series = X[column]
        if pd.api.types.is_numeric_dtype(series):
            row[column] = float(series.median())
        else:
            row[column] = str(series.mode(dropna=True).iloc[0])
    return row


def regression_scores():
    """The selected regression model's scores, read from the team's results table."""
    path = REPO_ROOT / "outputs" / "results_regression.csv"
    if not path.exists():
        return {}, None
    table = pd.read_csv(path)
    tuned = table[table["stage"] == "tuned"].sort_values("mae")
    if tuned.empty:
        return {}, None
    best = tuned.iloc[0]
    return (
        {"mae": float(best["mae"]), "rmse": float(best["rmse"]), "r2": float(best["r2"]),
         "cv": str(best["cv"])},
        str(best["model"]),
    )


def classification_scores():
    """The selected classifier's scores, read from the team's results table."""
    path = REPO_ROOT / "outputs" / "results_classification.csv"
    if not path.exists():
        return {}, None
    table = pd.read_csv(path)
    tuned = table[table["stage"] == "tuned"].sort_values("f1", ascending=False)
    if tuned.empty:
        return {}, None
    best = tuned.iloc[0]
    scores = {
        "accuracy": float(best["accuracy"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "roc_auc": float(best["roc_auc"]),
        "average_precision": float(best["average_precision"]),
        "cv": str(best["cv"]),
        "confusion_matrix": {
            "tn": int(best["confusion_matrix_tn"]),
            "fp": int(best["confusion_matrix_fp"]),
            "fn": int(best["confusion_matrix_fn"]),
            "tp": int(best["confusion_matrix_tp"]),
        },
    }
    return scores, str(best["model"])


def parse_tasks(argv=None):
    parser = argparse.ArgumentParser(description="Fit and save the inference artifacts.")
    parser.add_argument(
        "--tasks",
        default="regression,classification,clustering",
        help="comma-separated subset of regression, classification, clustering "
             "(default: all three, which is what the application needs)",
    )
    args = parser.parse_args(argv)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    unknown = [task for task in tasks if task not in ("regression", "classification", "clustering")]
    if unknown:
        parser.error(f"unknown task(s): {', '.join(unknown)}")
    return tasks


def main(argv=None):
    tasks = parse_tasks(argv)
    started = time.time()
    paths = {kind: artifact_path(kind) for kind in ("regression", "classification", "clustering")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    X, y_adr, y_cancel, dropped = load_supervised()
    print(f"training rows: {len(X):,} | input columns: {X.shape[1]}")
    print(f"dropped as post-booking: {dropped}")

    train_script = REPO_ROOT / "src" / "regression" / "train.py"
    if "regression" not in tasks:
        print("\nskipping the regression artifact (not in --tasks)")
        regression_source = "skipped"
    elif train_script.exists():
        print("\n=== python src/regression/train.py ===", flush=True)
        completed = subprocess.run([sys.executable, str(train_script)], cwd=REPO_ROOT)
        if completed.returncode != 0:
            raise SystemExit("src/regression/train.py failed; artifacts were not written")
        regression_source = "src/regression/train.py, the tuned model selected in outputs/results_regression.csv"
    else:
        from sklearn.linear_model import LinearRegression
        pipeline = Pipeline([("pre", build_preprocessor(X)), ("model", LinearRegression())])
        pipeline.fit(X, y_adr)
        joblib.dump(pipeline, paths["regression"])
        regression_source = "LinearRegression fitted by this script, no src/regression/train.py in the checkout"
    print(f"regression artifact: {paths['regression'].relative_to(REPO_ROOT)}")

    classification_script = REPO_ROOT / "src" / "classification" / "train.py"
    if "classification" not in tasks:
        print("\nskipping the classification artifact (not in --tasks)")
        classification_source = "skipped"
    elif classification_script.exists():
        print("\n=== python src/classification/train.py ===", flush=True)
        completed = subprocess.run([sys.executable, str(classification_script)], cwd=REPO_ROOT)
        if completed.returncode != 0:
            raise SystemExit("src/classification/train.py failed; artifacts were not written")
        classification_source = "src/classification/train.py, the tuned model selected in outputs/results_classification.csv"
    else:
        cancel_pipeline = Pipeline([
            ("pre", build_preprocessor(X)),
            ("model", LogisticRegression(max_iter=1000)),
        ])
        cancel_pipeline.fit(X, y_cancel)
        joblib.dump(cancel_pipeline, paths["classification"])
        classification_source = "LogisticRegression fitted by this script, no src/classification/train.py in the checkout"
    print(f"classification artifact: {paths['classification'].relative_to(REPO_ROOT)}")

    if "clustering" in tasks:
        X_segments = load_selected()
        segmenter = kmeans_pipeline(X_segments, FINAL_K)
        labels = segmenter.fit_predict(X_segments)
        joblib.dump(segmenter, paths["clustering"])
        sizes = np.bincount(labels, minlength=FINAL_K)
        shares = {int(k): float(round(100.0 * v / len(labels), 2)) for k, v in enumerate(sizes)}
        print(f"clustering artifact: {paths['clustering'].relative_to(REPO_ROOT)}"
              f"  k = {FINAL_K}  sizes {sizes.tolist()}")
    else:
        print("\nskipping the clustering artifact (not in --tasks)")
        sizes, shares = np.zeros(FINAL_K, dtype=int), {}

    (REPO_ROOT / "artifacts" / "defaults.json").write_text(json.dumps(default_row(X), indent=2), encoding="utf-8")

    adr_scores, selected_regression = regression_scores()
    cancel_scores, selected_classification = classification_scores()
    metadata = {
        "fitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "training_rows": int(len(X)),
        "input_columns": list(X.columns),
        "dropped_as_post_booking": dropped,
        "cancel_threshold": CANCEL_THRESHOLD,
        "adr_clip": float(adr_cap()[0]),
        "artifact_paths": {kind: str(path.relative_to(REPO_ROOT)) for kind, path in paths.items()},
        "models": {
            "adr": {
                "artifact": str(paths["regression"].relative_to(REPO_ROOT)),
                "description": regression_source,
                "selected_model": selected_regression,
                "cv": adr_scores.get("cv", "chronological 5-fold on the training set"),
                "scores": {k: adr_scores[k] for k in ("mae", "rmse", "r2") if k in adr_scores},
            },
            "cancel": {
                "artifact": str(paths["classification"].relative_to(REPO_ROOT)),
                "description": classification_source,
                "selected_model": selected_classification,
                "cv": cancel_scores.get("cv", "chronological 5-fold (booking date)"),
                "scores": {k: cancel_scores[k] for k in (
                    "accuracy", "precision", "recall", "f1", "roc_auc",
                    "average_precision", "confusion_matrix") if k in cancel_scores},
            },
            "segmenter": {
                "artifact": str(paths["clustering"].relative_to(REPO_ROOT)),
                "description": f"KMeans k = {FINAL_K} on the five booking-time clustering inputs, ADR clipped at the training 99th percentile",
                "training_rows": int(len(X_segments)) if "clustering" in tasks else 0,
                "cluster_sizes": sizes.tolist(),
                "cluster_shares_pct": shares,
            },
        },
        "library_versions": {
            "scikit-learn": __import__("sklearn").__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (REPO_ROOT / "artifacts" / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nsaved defaults.json and metadata.json in {REPO_ROOT / 'artifacts'}")
    print(f"elapsed {metadata['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
