import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import classification_metrics
from src.evaluation.record import log_result
from src.preprocessing.pipeline import build_preprocessor
from src.tuning.search import _chronological_folds, _load_config, _training_booking_dates

TASK = "classification"
# Columns that are only known after the booking is confirmed.
POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
CV_LABEL = "chronological 5-fold (booking date)"


def model_names(config=None):
    config = config or _load_config()
    return list(config["tasks"][TASK]["models"])


def make_estimator(name, seed):
    """One untuned estimator. Every setting is the library default except where a comment says otherwise.

    `max_iter` is raised only so the solver converges and `n_jobs=-1` only uses the machine's
    cores; neither is tuning.
    """
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=1000)
    if name == "DecisionTreeClassifier":
        return DecisionTreeClassifier(random_state=seed)
    if name == "RandomForestClassifier":
        return RandomForestClassifier(random_state=seed, n_jobs=-1)
    if name == "XGBClassifier":
        return XGBClassifier(random_state=seed, n_jobs=-1, verbosity=0)
    raise ValueError(f"Unknown classification model: {name}")


def describe_estimator(estimator):
    """`Name(key=value, ...)` with only the settings this project changed from the library defaults.

    XGBoost's own repr lists every parameter it has, which does not fit a table cell.
    """
    name = type(estimator).__name__
    try:
        defaults = type(estimator)().get_params()
    except Exception:
        return repr(estimator)
    chosen = {key: value for key, value in estimator.get_params().items()
              if repr(defaults.get(key)) != repr(value)}
    if not chosen:
        return f"{name}()"
    return f"{name}(" + ", ".join(f"{key}={value!r}" for key, value in chosen.items()) + ")"


def build_pipeline(name, X, seed):
    return Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", make_estimator(name, seed)),
    ])


def load_training_data(config=None):
    """Training rows only. The test files are never opened here."""
    config = config or _load_config()
    paths = config["paths"]["data"]
    X = pd.read_csv(REPO_ROOT / paths["x_train"])
    y = pd.read_csv(REPO_ROOT / paths["y_train"])["IsCanceled"]
    if len(X) != len(y):
        raise ValueError("X_train and y_train row counts differ")
    # The booking dates are rebuilt from the full column set, so this must run before the drop.
    booking_dates = _training_booking_dates(REPO_ROOT / paths["features"], X, config["seed"])
    X = X.drop(columns=[c for c in POST_BOOKING_COLS if c in X.columns])
    return X, y, booking_dates


def chronological_folds(booking_dates, n_rows, config=None):
    config = config or _load_config()
    return _chronological_folds(booking_dates, n_rows, config["cv_folds"])


def evaluate(pipeline, X, y, folds):
    """Fit a clone on each training part, predict each validation part, score all of them together.

    TimeSeriesSplit never validates the first chunk of rows, so cross_val_predict cannot be used.
    """
    labels = np.zeros(len(y), dtype=int)
    probabilities = np.zeros(len(y))
    scored = np.zeros(len(y), dtype=bool)
    fit_seconds = 0.0
    for train_idx, valid_idx in folds:
        model = clone(pipeline)
        start = time.perf_counter()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        fit_seconds += time.perf_counter() - start
        labels[valid_idx] = model.predict(X.iloc[valid_idx])
        probabilities[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
        scored[valid_idx] = True
    y_true = y.to_numpy()[scored]
    y_pred = labels[scored]
    y_proba = probabilities[scored]
    return classification_metrics(y_true, y_pred, y_proba), fit_seconds, y_true, y_pred, y_proba


def update_notes_md(notes_path: Path, n_train: int, n_cols: int, n_scored: int, cancel_rate: float,
                    results: dict, settings: dict) -> None:
    """Replaces only Section 3 (Baseline result) in NOTES.md without touching anything else."""
    if not notes_path.exists():
        raise FileNotFoundError(f"Could not find {notes_path}")

    metric_rows = "\n".join(
        f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} "
        f"| {m['roc_auc']:.4f} | {m['average_precision']:.4f} | {seconds:.1f} |"
        for name, (m, seconds) in results.items()
    )
    matrix_rows = "\n".join(
        f"| {name} | {m['confusion_matrix']['tp']} | {m['confusion_matrix']['fn']} "
        f"| {m['confusion_matrix']['fp']} | {m['confusion_matrix']['tn']} |"
        for name, (m, _) in results.items()
    )
    settings_rows = "\n".join(f"| {name} | `{text}` |" for name, text in settings.items())
    new_section = (
        "## 3. Baseline result\n\n"
        f"The {len(settings)} untuned models, each inside a Pipeline with `build_preprocessor`:\n\n"
        "| Model | Settings |\n"
        "|---|---|\n"
        f"{settings_rows}\n\n"
        "Every other setting is the scikit-learn default; `max_iter` is raised only so the solver converges "
        "on the one-hot columns and `n_jobs=-1` only uses the machine's cores. None of this is tuning.\n\n"
        f"- Method: {CV_LABEL} on the training set only ({n_train:,} rows, {n_cols} input columns). "
        "Each fold trains on earlier bookings and validates on the next block of later bookings, "
        "the same folds that `run_search` uses for tuning. The test set was not opened.\n"
        f"- Scored rows: {n_scored:,} of {n_train:,}. The first block of bookings is only ever training data, "
        f"so it is never scored. The cancellation rate among the scored rows is {cancel_rate * 100:.1f}%.\n"
        "- All class metrics are for the cancellation class (1), computed on the pooled validation predictions.\n\n"
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Fit seconds |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"{metric_rows}\n\n"
        "| Model | TP | FN | FP | TN |\n"
        "|---|---|---|---|---|\n"
        f"{matrix_rows}"
    )

    content = notes_path.read_text(encoding="utf-8")

    # Matches from "## 3. Baseline result" up to the next "## " heading or end of file
    pattern = re.compile(r"## 3\. Baseline result.*?(?=\n## |\Z)", re.DOTALL)

    if pattern.search(content):
        # The match swallows the blank line before the next heading, so put it back.
        updated_content = pattern.sub(lambda _: new_section + "\n", content, count=1)
    else:
        # Appends the section at the end if "## 3. Baseline result" does not exist yet
        updated_content = content.rstrip() + "\n\n" + new_section + "\n"

    notes_path.write_text(updated_content, encoding="utf-8")
    print(f"Updated {notes_path} successfully.")


def main():
    config = _load_config()
    seed = config["seed"]
    X, y, booking_dates = load_training_data(config)
    folds = chronological_folds(booking_dates, len(X), config)

    print("rows:", len(X), "| input columns:", X.shape[1])
    print("post-booking columns excluded:", POST_BOOKING_COLS)
    print("cancel rate (all training rows):", round(float(y.mean()), 3))
    print(f"baseline models, {CV_LABEL}, training set only")
    print()

    results = {}
    settings = {}
    scored_true = None
    for name in model_names(config):
        pipeline = build_pipeline(name, X, seed)
        settings[name] = describe_estimator(pipeline.named_steps["model"])
        metrics, fit_seconds, y_true, _, _ = evaluate(pipeline, X, y, folds)
        path = log_result(
            TASK,
            name,
            "baseline",
            metrics,
            params=pipeline.named_steps["model"].get_params(),
            fit_seconds=fit_seconds,
            cv=CV_LABEL,
            config=config,
        )
        results[name] = (metrics, fit_seconds)
        scored_true = y_true

        print(name)
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]:
            print(f"  {key:18s}: {metrics[key]:.4f}")
        cm = metrics["confusion_matrix"]
        print("  confusion matrix  :", f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")
        print("  fit seconds       :", round(fit_seconds, 1))

    cancel_rate = float(scored_true.mean())
    print()
    print(f"scored rows: {len(scored_true)} | cancel rate among them: {cancel_rate:.3f}")
    print(f"always-'no cancel' accuracy on scored rows: {1 - cancel_rate:.4f}")
    print("saved:", path.relative_to(REPO_ROOT))

    notes_file = Path(__file__).resolve().parent / "NOTES.md"
    update_notes_md(notes_file, len(X), X.shape[1], len(scored_true), cancel_rate, results, settings)


if __name__ == "__main__":
    main()