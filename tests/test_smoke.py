import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.record import log_result
from src.regression.models import build_pipeline, evaluate, model_names


def test_main_cli_lists_commands():
    completed = subprocess.run(
        [sys.executable, "main.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    for command in ["analyze", "train", "tune", "evaluate", "predict", "app"]:
        assert command in completed.stdout


def test_log_result_writes_and_replaces_rows(tmp_path):
    first = {"mae": 20.0, "mse": 400.0, "rmse": 20.0, "r2": 0.3}
    second = {"mae": 19.0, "mse": 361.0, "rmse": 19.0, "r2": 0.4}
    log_result("regression", "LinearRegression", "baseline", first, cv="smoke", output_dir=tmp_path)
    log_result("regression", "LinearRegression", "tuned", second, cv="smoke", output_dir=tmp_path)
    path = log_result("regression", "LinearRegression", "baseline", second, cv="smoke", output_dir=tmp_path)

    table = pd.read_csv(path)
    assert path.name == "results_regression.csv"
    assert len(table) == 2
    assert list(table["stage"]) == ["baseline", "tuned"]
    assert table.loc[table["stage"] == "baseline", "mae"].item() == 19.0


def test_regression_models_fit_and_predict():
    rng = np.random.default_rng(42)
    n_rows = 120
    X = pd.DataFrame({
        "LeadTime": rng.integers(0, 300, n_rows),
        "TotalNights": rng.integers(1, 8, n_rows),
        "MarketSegment": rng.choice(["Online TA", "Direct", "Groups"], n_rows),
    })
    y = pd.Series(80 + 0.1 * X["LeadTime"] + 5 * X["TotalNights"] + rng.normal(0, 5, n_rows))
    folds = [(np.arange(0, 60), np.arange(60, 90)), (np.arange(0, 90), np.arange(90, 120))]

    for name in model_names():
        scores, fit_seconds, y_true, y_pred = evaluate(build_pipeline(name, X, 42), X, y, folds)
        assert len(y_true) == len(y_pred) == 60
        assert np.isfinite(y_pred).all()
        assert set(scores) >= {"mae", "rmse", "r2"}
        assert fit_seconds >= 0
