import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterGrid

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.baseline import (
    CV_LABEL,
    TASK,
    build_pipeline,
    chronological_folds,
    evaluate,
    load_training_data,
    model_names,
)
from src.evaluation.record import log_result
from src.tuning.search import _load_config, run_search

# Every key starts with "model__" because the estimator sits inside a Pipeline
# whose last step is named "model"; the preprocessor is refitted on each fold's
# training rows, so tuning cannot leak validation rows into the preprocessing.
SEARCH_SPACES = {
    "LogisticRegression": {
        "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"],
    },
    "DecisionTreeClassifier": {
        "model__max_depth": [3, 5, 8, 12, 20, None],
        "model__min_samples_leaf": [1, 5, 20, 50],
        "model__min_samples_split": [2, 10, 30],
        "model__criterion": ["gini", "entropy"],
        "model__class_weight": [None, "balanced"],
    },
    "RandomForestClassifier": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [8, 12, 16, None],
        "model__min_samples_leaf": [1, 3, 5, 10, 20],
        "model__max_features": ["sqrt", 0.5],
        "model__class_weight": [None, "balanced"],
    },
    "XGBClassifier": {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [3, 4, 6],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__min_child_weight": [1, 5],
    },
}

# Settings sampled per model. A random search never tries more settings than exist.
N_ITER = {
    "LogisticRegression": 12,
    "DecisionTreeClassifier": 25,
    "RandomForestClassifier": 12,
    "XGBClassifier": 10,
}


def search_model(name, config, X, y, booking_dates):
    """Run the randomized search for one model. Writes outputs/tuning/classification_<name>.json."""
    n_iter = min(N_ITER[name], len(ParameterGrid(SEARCH_SPACES[name])))
    start = time.perf_counter()
    search = run_search(
        build_pipeline(name, X, config["seed"]),
        SEARCH_SPACES[name],
        X,
        y,
        task=TASK,
        model_name=name,
        booking_dates=booking_dates,
        n_iter=n_iter,
        config=config,
    )
    return search, n_iter, time.perf_counter() - start

def load_best_params(name, config):
    """The best settings the search saved for one model."""
    path = REPO_ROOT / config["paths"]["outputs"]["tuning"] / f"{TASK}_{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(REPO_ROOT)} is missing: run src/classification/tune.py first")
    return json.loads(path.read_text(encoding="utf-8"))["best_params_"]

def refit_and_log(name, params, config, X, y, folds):
    """Item 9: rebuild the pipeline with the best settings, score it like the baseline, log a tuned row.

    The scores use the same chronological folds and the same pooled-validation scoring as the
    baseline rows, so a baseline row and a tuned row differ only in the model settings.
    """
    pipeline = build_pipeline(name, X, config["seed"]).set_params(**params)
    scores, fit_seconds, _, _, _ = evaluate(pipeline, X, y, folds)
    log_result(
        TASK,
        name,
        "tuned",
        scores,
        params=params,
        fit_seconds=fit_seconds,
        cv=CV_LABEL,
        config=config,
    )
    return scores, fit_seconds

def selected_model(config):
    """The tuned model with the best F1 in results_classification.csv, and its best settings."""
    results = pd.read_csv(REPO_ROOT / "outputs" / f"results_{TASK}.csv")
    # The results file keeps every row ever recorded, so the rule ranks only the models this
    # pipeline runs: the list in config.yaml.
    tuned = results[(results["stage"] == "tuned") & results["model"].isin(model_names(config))]
    if tuned.empty:
        raise ValueError("Run src/classification/tune.py first: no tuned rows found")
    selection = config["tasks"][TASK]["selection"]
    best = tuned.sort_values(selection["metric"], ascending=selection["direction"] == "minimize").iloc[0]
    return best["model"], load_best_params(best["model"], config)

def main(refit_only=False):
    config = _load_config()
    selection = config["tasks"][TASK]["selection"]
    X, y, booking_dates = load_training_data(config)
    folds = chronological_folds(booking_dates, len(X), config)

    mode = "refit only, from the saved search results" if refit_only else "search, then refit"
    print(f"tuning {TASK} models ({mode}), {CV_LABEL}, training set only")
    print("selection metric:", selection["metric"], f"({selection['direction']}, scoring={selection['scoring']})")
    print()

    tuned = {}
    for name in model_names(config):
        print(name)
        if refit_only:
            params = load_best_params(name, config)
        else:
            search, n_iter, seconds = search_model(name, config, X, y, booking_dates)
            params = search.best_params_
            print("  settings tried:", n_iter)
            print(f"  best mean CV {selection['metric']} during the search: {search.best_score_:.4f}")
            print("  search seconds:", round(seconds, 1))
        print("  best settings :", params)

        scores, fit_seconds = refit_and_log(name, params, config, X, y, folds)
        tuned[name] = scores
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]:
            print(f"  {key:18s}: {scores[key]:.4f}")
        cm = scores["confusion_matrix"]
        print("  confusion matrix  :", f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")
        print("  fit seconds       :", round(fit_seconds, 1))
        print()

    best_name = max(tuned, key=lambda name: tuned[name][selection["metric"]])
    print(f"selected model (highest tuned {selection['metric']}):", best_name, round(float(tuned[best_name][selection['metric']]), 4))
    print("saved: outputs/results_classification.csv and outputs/tuning/classification_<model>.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune every classification model in config.yaml and log the tuned rows.")
    parser.add_argument(
        "--refit-only",
        action="store_true",
        help="skip the search and refit from outputs/tuning/classification_<model>.json",
    )
    main(refit_only=parser.parse_args().refit_only)