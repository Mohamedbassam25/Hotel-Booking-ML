import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.record import log_result
from src.regression.models import (
    CV_LABEL,
    TASK,
    build_pipeline,
    chronological_folds,
    evaluate,
    load_training_data,
    model_names,
)
from src.tuning.search import _load_config, run_search

SEARCH_SPACES = {
    "LinearRegression": {
        "model__fit_intercept": [True, False],
        "model__positive": [True, False],
    },
    "DecisionTreeRegressor": {
        "model__max_features": [0.5, 1.0],
        "model__max_depth": [6, 8, 10, 12, 15, 20, None],
        "model__min_samples_leaf": [1, 5, 10, 20, 50],
        "model__min_samples_split": [2, 10, 20],
    },
    "RandomForestRegressor": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [10, 15, 20, None],
        "model__min_samples_leaf": [1, 2, 5],
        "model__max_features": [0.3, 0.5, "sqrt", 1.0],
    },
    "XGBRegressor": {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [3, 4, 6, 8],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__min_child_weight": [1, 5],
    },
}

N_ITER = {
    "LinearRegression": 4,
    "DecisionTreeRegressor": 25,
    "RandomForestRegressor": 12,
    "XGBRegressor": 10,
}


def main():
    config = _load_config()
    seed = config["seed"]
    selection = config["tasks"][TASK]["selection"]
    X, y, booking_dates = load_training_data(config)
    folds = chronological_folds(booking_dates, len(X), config)

    print(f"tuning {TASK} models, {CV_LABEL}, training set only")
    print("selection metric:", selection["metric"], f"({selection['direction']})")
    print()

    tuned = {}
    for name in model_names(config):
        start = time.perf_counter()
        search = run_search(
            build_pipeline(name, X, seed),
            SEARCH_SPACES[name],
            X,
            y,
            task=TASK,
            model_name=name,
            booking_dates=booking_dates,
            n_iter=N_ITER[name],
            config=config,
        )
        search_seconds = time.perf_counter() - start

        best = build_pipeline(name, X, seed).set_params(**search.best_params_)
        scores, fit_seconds, _, _ = evaluate(best, X, y, folds)
        log_result(
            TASK,
            name,
            "tuned",
            scores,
            params=search.best_params_,
            fit_seconds=fit_seconds,
            cv=CV_LABEL,
            config=config,
        )
        tuned[name] = scores

        print(name)
        print("  settings tried:", N_ITER[name])
        print("  best settings:", search.best_params_)
        print("  MAE :", round(float(scores["mae"]), 2))
        print("  RMSE:", round(float(scores["rmse"]), 2))
        print("  R2  :", round(float(scores["r2"]), 3))
        print("  search seconds:", round(search_seconds, 1))
        print()

    best_name = min(tuned, key=lambda name: tuned[name]["mae"])
    print("selected model (lowest tuned MAE):", best_name, round(float(tuned[best_name]["mae"]), 2))
    print("saved: outputs/results_regression.csv and outputs/tuning/regression_<model>.json")


if __name__ == "__main__":
    main()
