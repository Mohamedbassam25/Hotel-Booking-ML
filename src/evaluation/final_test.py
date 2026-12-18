import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import classification_metrics, regression_metrics
from src.inference.predict import load_artifacts, load_config
from src.preprocessing.outliers import COLS as OUTLIER_COLUMNS

RESULTS = REPO_ROOT / "outputs" / "final_test_results.csv"
# outputs/final_test_results_previous_build.csv keeps, unchanged, the first test run, which scored an
# earlier build of the artifacts fitted before the outlier caps. It is kept for the record and is never
# used to choose a model, a setting or a threshold.


def training_policy(pipeline, train, capped_train):
    pre = pipeline["pre"]
    numeric = pre.transformers_[0][2]
    scaler = pre.named_transformers_["num"]["scaler"]
    for policy, frame in (("uncapped", train), ("capped", capped_train)):
        values = frame[numeric]
        if np.allclose(scaler.mean_, values.mean()) and np.allclose(scaler.var_, values.var(ddof=0)):
            return policy
    raise ValueError(f"Training features do not match {type(pipeline['model']).__name__}")


def apply_caps(frame, caps):
    capped = frame.copy()
    for column, limit in caps.items():
        capped[column] = frame[column].clip(upper=limit)
    return capped


def load_holdout(artifacts):
    config = load_config()
    paths = config["paths"]["data"]
    metadata = artifacts["metadata"]
    columns = metadata["input_columns"]
    if {"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate"}.intersection(columns):
        raise ValueError("Unexpected target or outcome in the supervised model inputs")
    features = pd.read_csv(REPO_ROOT / paths["features"])
    train, test = train_test_split(
        features, test_size=0.2, random_state=config["seed"], stratify=features["IsCanceled"]
    )
    if len(train) != metadata["training_rows"]:
        raise ValueError("Training row count differs from the saved models")
    train = train.assign(ADR=train["ADR"].clip(upper=metadata["adr_clip"]))
    caps = train[[c for c in OUTLIER_COLUMNS if c in columns]].quantile(0.99)
    capped_train = apply_caps(train, caps)
    policies = {
        key: training_policy(artifacts[key], train, capped_train)
        for key in ("adr", "cancel", "segmenter")
    }

    test = test.reset_index(drop=True)
    X = pd.read_csv(REPO_ROOT / paths["x_test"])[columns]
    adr = pd.read_csv(REPO_ROOT / paths["y_adr_test"])["ADR"]
    canceled = pd.read_csv(REPO_ROOT / paths["y_test"])["IsCanceled"]
    if not adr.equals(test["ADR"]) or not canceled.equals(test["IsCanceled"]):
        raise ValueError("Test targets do not match the original split and row order")
    original = test[columns]
    capped = apply_caps(original, caps)
    if not X.equals(original) and not X.equals(capped):
        raise ValueError("Test features do not match the original split and row order")
    frames = {"uncapped": original, "capped": capped}
    inputs = {key: frames[policy] for key, policy in policies.items()}
    return inputs, adr, canceled, policies


def evaluate(artifacts, inputs, adr, canceled, policies):
    regressor = artifacts["adr"]
    classifier = artifacts["cancel"]
    segmenter = artifacts["segmenter"]
    metadata = artifacts["metadata"]
    threshold = metadata["cancel_threshold"]
    adr_scores = regression_metrics(adr, regressor.predict(inputs["adr"]))
    probabilities = classifier.predict_proba(inputs["cancel"])[:, 1]
    cancel_scores = classification_metrics(canceled, probabilities >= threshold, probabilities)
    cancel_scores["threshold"] = threshold

    bookings = inputs["segmenter"].assign(ADR=adr.clip(upper=metadata["adr_clip"]))
    matrix = segmenter["pre"].transform(bookings[segmenter.feature_names_in_])
    kmeans = segmenter["model"]
    labels = kmeans.predict(matrix)
    sizes = np.bincount(labels, minlength=kmeans.n_clusters)
    with config_context(working_memory=128):
        silhouette = silhouette_score(matrix, labels)

    cluster_scores = {
        "k": kmeans.n_clusters,
        "adr_source": "observed",
        "adr_clip": metadata["adr_clip"],
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin_score(matrix, labels),
        "cluster_sizes": json.dumps(sizes.tolist()),
        "min_share_pct": 100 * sizes.min() / len(labels),
    }
    rows = []
    for task, key, scores in (
        ("regression", "adr", adr_scores),
        ("classification", "cancel", cancel_scores),
        ("clustering", "segmenter", cluster_scores),
    ):
        rows.append({
            "task": task,
            "model": type(artifacts[key]["model"]).__name__,
            "artifacts_fitted_at": metadata.get("fitted_at"),
            "test_rows": len(inputs[key]),
            "outlier_policy": policies[key],
            **scores,
        })
    return pd.json_normalize(rows, sep="_")


def print_results(results):
    for _, row in results.round(4).iterrows():
        print("  ".join(f"{key}={value}" for key, value in row.dropna().items()))


def saved_for(results, metadata):
    """True when the saved test results were computed on the artifacts that are deployed now."""
    if "artifacts_fitted_at" not in results.columns:
        return False
    return set(results["artifacts_fitted_at"].astype(str)) == {str(metadata.get("fitted_at"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score the deployed artifacts once on the locked test split.")
    parser.add_argument(
        "--new-artifacts",
        action="store_true",
        help="score again only because the artifacts were refitted; never use it to compare settings",
    )
    args = parser.parse_args(argv)
    artifacts = load_artifacts()
    if RESULTS.exists():
        saved = pd.read_csv(RESULTS)
        if saved_for(saved, artifacts["metadata"]):
            print("Final results for the deployed artifacts already exist. The test split is not scored again.")
            print_results(saved)
            return 0
        if not args.new_artifacts:
            print("outputs/final_test_results.csv was computed on a different build of the artifacts.")
            print("If the artifacts were refitted on purpose, run once more with --new-artifacts.")
            print("Settings and models must never be chosen from these numbers.")
            return 1
        RESULTS.unlink()
    inputs, adr, canceled, policies = load_holdout(artifacts)
    results = evaluate(artifacts, inputs, adr, canceled, policies)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS, index=False, mode="x", float_format="%.12g")
    print_results(results)
    print("saved:", RESULTS.relative_to(REPO_ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
