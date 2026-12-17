import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import regression_metrics
from src.preprocessing.pipeline import build_preprocessor
from src.tuning.search import _chronological_folds, _load_config, _training_booking_dates

TASK = "regression"
POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
CV_LABEL = "chronological 5-fold (booking date)"


def model_names(config=None):
    config = config or _load_config()
    return list(config["tasks"][TASK]["models"])


def make_estimator(name, seed):
    if name == "LinearRegression":
        return LinearRegression()
    if name == "DecisionTreeRegressor":
        return DecisionTreeRegressor(random_state=seed)
    if name == "RandomForestRegressor":
        return RandomForestRegressor(random_state=seed, n_jobs=-1)
    if name == "XGBRegressor":
        return XGBRegressor(random_state=seed, n_jobs=-1, verbosity=0)
    raise ValueError(f"Unknown regression model: {name}")


def build_pipeline(name, X, seed):
    return Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", make_estimator(name, seed)),
    ])


def load_training_data(config=None):
    config = config or _load_config()
    paths = config["paths"]["data"]
    X = pd.read_csv(REPO_ROOT / paths["x_train"])
    y = pd.read_csv(REPO_ROOT / paths["y_adr_train"])["ADR"]
    if len(X) != len(y):
        raise ValueError("X_train and y_adr_train row counts differ")
    booking_dates = _training_booking_dates(REPO_ROOT / paths["features"], X, config["seed"])
    X = X.drop(columns=[c for c in POST_BOOKING_COLS if c in X.columns])
    return X, y, booking_dates


def chronological_folds(booking_dates, n_rows, config=None):
    config = config or _load_config()
    return _chronological_folds(booking_dates, n_rows, config["cv_folds"])


def evaluate(pipeline, X, y, folds):
    predictions = np.empty(len(y))
    scored = np.zeros(len(y), dtype=bool)
    fit_seconds = 0.0
    for train_idx, valid_idx in folds:
        model = clone(pipeline)
        start = time.perf_counter()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        fit_seconds += time.perf_counter() - start
        predictions[valid_idx] = model.predict(X.iloc[valid_idx])
        scored[valid_idx] = True
    y_true = y.to_numpy()[scored]
    y_pred = predictions[scored]
    return regression_metrics(y_true, y_pred), fit_seconds, y_true, y_pred


STOCHASTIC_MODELS = set()


def ranked_tuned(config=None):
    config = config or _load_config()
    results = pd.read_csv(REPO_ROOT / "outputs" / f"results_{TASK}.csv")
    tuned = results[(results["stage"] == "tuned") & results["model"].isin(model_names(config))]
    if tuned.empty:
        raise ValueError("Run src/regression/tune.py first: no tuned rows found")
    selection = config["tasks"][TASK]["selection"]
    metric = selection["metric"]
    ascending = selection["direction"] == "minimize"
    ranked = tuned.sort_values(metric, ascending=ascending).reset_index(drop=True)

    band = float(selection.get("tie_band", 0.0))
    best_value = float(ranked.loc[0, metric])
    limit = best_value + band if ascending else best_value - band
    tied = ranked[ranked[metric] <= limit] if ascending else ranked[ranked[metric] >= limit]
    if len(tied) < 2:
        return ranked.iloc[0], [ranked.loc[0, "model"]], f"no tie: {metric} {best_value:.4f}"

    tie_metric = selection.get("tie_metric", "rmse")
    tie_values = tied[tie_metric].astype(float)
    tie_best = float(tie_values.min())
    pct = float(selection.get("tie_band_pct", 0.0)) / 100.0
    close = tied[tie_values <= tie_best * (1 + pct)]
    note = (f"{len(tied)} models within {band:g} {metric} of the best "
            f"({', '.join(f'{row.model} {row[metric]:.3f}' for _, row in tied.iterrows())}); "
            f"best {tie_metric} {tie_best:.3f}")
    if len(close) == 1 or not selection.get("tie_prefer_deterministic", False):
        return close.iloc[0], list(tied["model"]), note

    deterministic = close[~close["model"].isin(STOCHASTIC_MODELS)]
    chosen = deterministic.iloc[0] if not deterministic.empty else close.iloc[0]
    return chosen, list(tied["model"]), note + f"; {tie_metric} also tied, so a deterministic model wins"


def selected_model(config=None):
    config = config or _load_config()
    best, _, _ = ranked_tuned(config)
    tuning_file = REPO_ROOT / config["paths"]["outputs"]["tuning"] / f"{TASK}_{best['model']}.json"
    params = json.loads(tuning_file.read_text(encoding="utf-8"))["best_params_"]
    return best["model"], params


def selection_note(config=None):
    _, _, note = ranked_tuned(config)
    return note
