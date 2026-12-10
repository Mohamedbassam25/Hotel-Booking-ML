import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold


SEARCH_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "tuning"
CV_FOLDS = 5
RANDOM_STATE = 42
DEFAULT_SCORING = {
    "regression": "neg_mean_absolute_error",
    "classification": "f1",
    "clustering": None,
}


def _encode_search_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "rvs") and hasattr(value, "dist"):
        return {
            "distribution": value.dist.name,
            "args": value.args,
            "kwargs": value.kwds,
        }
    raise TypeError(f"Cannot save a search space containing {type(value).__name__}")


def run_search(
    estimator,
    param_distributions,
    X_train,
    y_train=None,
    *,
    task,
    model_name,
    scoring=None,
    cv=None,
    n_iter=10,
    output_dir=SEARCH_OUTPUT_DIR,
):
    if task not in DEFAULT_SCORING:
        raise ValueError("task must be regression, classification, or clustering")
    if not re.fullmatch(r"[\w-]+", model_name):
        raise ValueError("model_name must use letters, digits, underscores, or hyphens")

    if scoring is None:
        scoring = DEFAULT_SCORING[task]
    if scoring is None:
        raise ValueError("Pass a scoring function for clustering")

    if cv is None:
        splitter = StratifiedKFold if task == "classification" else KFold
        cv = splitter(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search_space_json = json.dumps(
        param_distributions, default=_encode_search_value, indent=2, allow_nan=False
    )
    search = RandomizedSearchCV(
        estimator,
        param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=RANDOM_STATE,
    )
    search.fit(X_train, y_train)

    destination = Path(output_dir) / f"{task}_{model_name}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        temp_path = Path(temp_dir) / destination.name
        temp_path.write_text(search_space_json + "\n", encoding="utf-8")
        temp_path.replace(destination)

    return search
