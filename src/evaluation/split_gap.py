"""Explain the gap between the chronological CV scores and the final test scores.

The selected tuned pipelines are scored on the training split only, once with the
chronological folds used everywhere else and once with shuffled 5-fold CV, which
mixes periods the same way the random train/test split does. The test files are
never opened here. Writes outputs/split_gap.csv.

    python src/evaluation/split_gap.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification import baseline as classification
from src.classification.tune import selected_model as selected_classifier
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.regression import models as regression
from src.tuning.search import _load_config

OUTPUT = REPO_ROOT / "outputs" / "split_gap.csv"


def regression_rows(config):
    X, y, dates = regression.load_training_data(config)
    name, params = regression.selected_model(config)
    pipeline = regression.build_pipeline(name, X, config["seed"]).set_params(**params)
    folds = regression.chronological_folds(dates, len(X), config)
    chronological, _, _, _ = regression.evaluate(pipeline, X, y, folds)
    shuffled_cv = KFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    shuffled = regression_metrics(y, cross_val_predict(pipeline, X, y, cv=shuffled_cv))
    return [
        {"task": "regression", "model": name, "folds": "chronological 5-fold", **chronological},
        {"task": "regression", "model": name, "folds": "shuffled 5-fold", **shuffled},
    ]


def classification_rows(config):
    X, y, dates = classification.load_training_data(config)
    name, params = selected_classifier(config)
    pipeline = classification.build_pipeline(name, X, config["seed"]).set_params(**params)
    folds = classification.chronological_folds(dates, len(X), config)
    chronological, _, _, _, _ = classification.evaluate(pipeline, X, y, folds)
    shuffled_cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    probability = cross_val_predict(pipeline, X, y, cv=shuffled_cv, method="predict_proba")[:, 1]
    shuffled = classification_metrics(y.to_numpy(), (probability >= 0.5).astype(int), probability)
    rows = []
    for label, scores in (("chronological 5-fold", chronological), ("shuffled 5-fold", shuffled)):
        flat = {key: value for key, value in scores.items() if key != "confusion_matrix"}
        rows.append({"task": "classification", "model": name, "folds": label, **flat})
    return rows


def main():
    config = _load_config()
    table = pd.DataFrame(regression_rows(config) + classification_rows(config))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False, float_format="%.6f")
    shown = table.dropna(axis=1, how="all").round(4)
    print(shown.to_string(index=False))
    print("saved:", OUTPUT.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()
