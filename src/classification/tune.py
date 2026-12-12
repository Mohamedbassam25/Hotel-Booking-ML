import sys
import time
from pathlib import Path

from sklearn.model_selection import ParameterGrid

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.baseline import (
    CV_LABEL,
    TASK,
    build_pipeline,
    load_training_data,
    model_names,
)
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
}

# Settings sampled per model. A random search never tries more settings than exist.
N_ITER = {
    "LogisticRegression": 12,
    "DecisionTreeClassifier": 25,
    "RandomForestClassifier": 12,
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


def main():
    config = _load_config()
    selection = config["tasks"][TASK]["selection"]
    X, y, booking_dates = load_training_data(config)

    print(f"tuning {TASK} models, {CV_LABEL}, training set only")
    print("selection metric:", selection["metric"], f"({selection['direction']}, scoring={selection['scoring']})")
    print()

    best_scores = {}
    for name in model_names(config):
        search, n_iter, seconds = search_model(name, config, X, y, booking_dates)
        best_scores[name] = search.best_score_
        print(name)
        print("  settings tried:", n_iter)
        print("  best settings :", search.best_params_)
        print(f"  best mean CV {selection['metric']}: {search.best_score_:.4f}")
        print("  search seconds:", round(seconds, 1))
        print()

    best_name = max(best_scores, key=best_scores.get)
    print(f"highest mean CV {selection['metric']}:", best_name, round(best_scores[best_name], 4))
    print("saved: outputs/tuning/classification_<model>.json")


if __name__ == "__main__":
    main()