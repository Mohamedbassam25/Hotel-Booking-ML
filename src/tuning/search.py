import json
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _load_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _chronological_folds(booking_dates, n_rows, n_splits):
    dates = pd.DatetimeIndex(booking_dates).normalize()
    if len(dates) != n_rows or dates.hasnans:
        raise ValueError("Provide one valid booking date for each training row")

    days, day_indices = np.unique(dates.to_numpy(), return_inverse=True)
    return [
        (
            np.flatnonzero(np.isin(day_indices, train_days)),
            np.flatnonzero(np.isin(day_indices, validation_days)),
        )
        for train_days, validation_days in TimeSeriesSplit(n_splits=n_splits).split(days)
    ]


def search_record(task, model_name, param_distributions, scoring, n_iter, config, n_rows, n_folds):
    """What was searched and how, saved beside the results so every tuning file explains itself."""
    grid_size = 1
    for values in param_distributions.values():
        grid_size *= len(values)
    selection = config["tasks"][task]["selection"]
    record = {
        "task": task,
        "model": model_name,
        "method": "RandomizedSearchCV",
        "search_space": {key: list(values) for key, values in param_distributions.items()},
        "settings_in_space": grid_size,
        "settings_tried": min(n_iter, grid_size),
        "scoring": scoring if isinstance(scoring, str) else getattr(scoring, "__name__", str(scoring)),
        "selection_metric": selection["metric"],
        "selection_direction": selection["direction"],
        "cv": f"chronological {n_folds}-fold on booking date (TimeSeriesSplit over booking days)",
        "training_rows": int(n_rows),
        "seed": config["seed"],
    }
    if record["scoring"] == "neg_mean_absolute_error":
        record["note"] = "scores are negative MAE: the best score is the one closest to zero"
    return record


def silhouette_scorer(estimator, X, y=None):
    labels = estimator.predict(X)
    if not 2 <= len(np.unique(labels)) < len(labels):
        return -1.0

    if isinstance(estimator, Pipeline) and len(estimator.steps) > 1:
        X = estimator[:-1].transform(X)
    return silhouette_score(X, labels)


def run_search(
    estimator,
    param_distributions,
    X_train,
    y_train=None,
    *,
    task,
    model_name,
    booking_dates,
    scoring=None,
    n_iter=10,
    output_dir=None,
    config=None,
):
    if config is None:
        config = _load_config()
    if task not in config["tasks"]:
        raise ValueError(f"Unknown tuning task: {task}")
    task_config = config["tasks"][task]
    if not re.fullmatch(r"[\w-]+", model_name):
        raise ValueError("model_name must use letters, digits, underscores, or hyphens")
    if model_name not in task_config["models"]:
        raise ValueError(f"{model_name} is not listed in config.yaml for {task}")

    if scoring is None:
        scoring = silhouette_scorer if task == "clustering" else task_config["selection"]["scoring"]
    if scoring is silhouette_scorer and not hasattr(estimator, "predict"):
        raise ValueError("Silhouette CV requires a clustering estimator with predict")
    if output_dir is None:
        output_dir = REPO_ROOT / config["paths"]["outputs"]["tuning"]

    n_rows = X_train.shape[0] if hasattr(X_train, "shape") else len(X_train)
    folds = _chronological_folds(booking_dates, n_rows, config["cv_folds"])
    search = RandomizedSearchCV(
        estimator,
        param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=folds,
        random_state=config["seed"],
    )
    search.fit(X_train, y_train)

    results = _json_value({
        "search": search_record(task, model_name, param_distributions, scoring, n_iter,
                                config, n_rows, len(folds)),
        "best_params_": search.best_params_,
        "best_score_": search.best_score_,
        "cv_results_": search.cv_results_,
    })
    destination = Path(output_dir) / f"{task}_{model_name}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        temp_path = Path(temp_dir) / destination.name
        temp_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp_path.replace(destination)

    return search


def _training_booking_dates(features_path, X_train, seed):
    arrival_columns = {
        "ArrivalDateYear": "year",
        "ArrivalMonth": "month",
        "ArrivalDateDayOfMonth": "day",
    }
    matching_columns = [*arrival_columns, "TotalNights", "TotalGuests", "MarketSegment"]
    features = pd.read_csv(features_path, usecols=[*matching_columns, "LeadTime", "IsCanceled"])
    train_indices, _ = train_test_split(
        features.index, test_size=0.2, random_state=seed, stratify=features["IsCanceled"]
    )
    uncapped_train = features.loc[train_indices].reset_index(drop=True)
    if not uncapped_train[matching_columns].equals(X_train[matching_columns]):
        raise ValueError("The saved training split does not match the engineered data and configured seed")

    arrival_parts = uncapped_train[list(arrival_columns)]
    arrival_dates = pd.to_datetime(arrival_parts.rename(columns=arrival_columns))
    return arrival_dates - pd.to_timedelta(uncapped_train["LeadTime"], unit="D")


def main():
    """A self-check of run_search that never touches outputs/tuning.

    It runs a two-setting LinearRegression search on the real training split and
    writes its JSON to a temporary folder, so the team's tuning results in
    outputs/tuning/ (written by src/regression/tune.py and src/classification/tune.py)
    can never be overwritten by this demonstration.
    """
    from src.preprocessing.pipeline import build_preprocessor
    from src.regression.baseline import POST_BOOKING_COLS

    config = _load_config()
    data_paths = config["paths"]["data"]
    X_train = pd.read_csv(REPO_ROOT / data_paths["x_train"])
    y_train = pd.read_csv(REPO_ROOT / data_paths["y_adr_train"])["ADR"]
    booking_dates = _training_booking_dates(
        REPO_ROOT / data_paths["features"], X_train, config["seed"]
    )
    X_train = X_train.drop(columns=POST_BOOKING_COLS, errors="ignore")
    model = Pipeline([
        ("pre", build_preprocessor(X_train)),
        ("model", LinearRegression()),
    ])
    with TemporaryDirectory() as scratch:
        search = run_search(
            model,
            {"model__fit_intercept": [True, False]},
            X_train,
            y_train,
            task="regression",
            model_name="LinearRegression",
            booking_dates=booking_dates,
            n_iter=2,
            output_dir=scratch,
            config=config,
        )
        saved = json.loads((Path(scratch) / "regression_LinearRegression.json").read_text(encoding="utf-8"))
    print(f"self-check: LinearRegression best CV score {search.best_score_:.4f} (negative MAE)")
    print(f"self-check: {saved['search']['settings_tried']} settings, {saved['search']['cv']}")
    print("outputs/tuning/ was not touched; the real searches are run by the tune.py scripts")


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    main()
