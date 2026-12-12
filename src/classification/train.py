import sys
import time
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.baseline import build_pipeline, load_training_data
from src.classification.tune import selected_model
from src.tuning.search import _load_config


def train(config=None):
    """Fit the selected tuned classifier on all training rows and save it as a plain Pipeline.

    The model is the tuned row with the best F1 in outputs/results_classification.csv, with the
    settings saved by the search in outputs/tuning/classification_<model>.json. The test set is not opened.
    """
    config = config or _load_config()
    X, y, _ = load_training_data(config)
    name, params = selected_model(config)
    pipeline = build_pipeline(name, X, config["seed"]).set_params(**params)
    start = time.perf_counter()
    pipeline.fit(X, y)
    fit_seconds = time.perf_counter() - start
    path = REPO_ROOT / config["paths"]["artifacts"]["classification"]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path, compress=3)
    return path, name, params, fit_seconds, list(X.columns)


def main():
    path, name, params, fit_seconds, columns = train()
    print("model:", name, "(tuned)", params)
    print("trained on all training rows, input columns:", len(columns))
    print("fit seconds:", round(fit_seconds, 1))
    print("saved:", path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()