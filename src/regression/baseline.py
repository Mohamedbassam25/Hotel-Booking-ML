import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.record import log_result
from src.regression.models import (
    CV_LABEL,
    POST_BOOKING_COLS,
    TASK,
    build_pipeline,
    chronological_folds,
    evaluate,
    load_training_data,
    model_names,
)
from src.tuning.search import _load_config


def main():
    config = _load_config()
    seed = config["seed"]
    X, y, booking_dates = load_training_data(config)
    folds = chronological_folds(booking_dates, len(X), config)

    print("rows:", len(X), "| input columns:", X.shape[1])
    print("post-booking columns excluded:", POST_BOOKING_COLS)
    print(f"baseline models, {CV_LABEL}, training set only")
    print()

    for name in model_names(config):
        pipeline = build_pipeline(name, X, seed)
        scores, fit_seconds, _, _ = evaluate(pipeline, X, y, folds)
        path = log_result(
            TASK,
            name,
            "baseline",
            scores,
            params=pipeline.named_steps["model"].get_params(),
            fit_seconds=fit_seconds,
            cv=CV_LABEL,
            config=config,
        )
        print(f"{name}")
        print("  MAE :", round(float(scores["mae"]), 2))
        print("  RMSE:", round(float(scores["rmse"]), 2))
        print("  R2  :", round(float(scores["r2"]), 3))
        print("  fit seconds:", round(fit_seconds, 1))
    print()
    print("saved:", path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
