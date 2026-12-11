import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.regression.models import (
    CV_LABEL,
    TASK,
    build_pipeline,
    chronological_folds,
    evaluate,
    load_training_data,
)
from src.tuning.search import _load_config

PRED_FIGURE = "regression_predicted_vs_actual.png"
RESID_FIGURE = "regression_residuals.png"
VIEW_QUANTILE = 0.995


def selected_model(config):
    results = pd.read_csv(REPO_ROOT / "outputs" / f"results_{TASK}.csv")
    tuned = results[results["stage"] == "tuned"]
    if tuned.empty:
        raise ValueError("Run src/regression/tune.py first: no tuned rows found")
    best = tuned.sort_values(config["tasks"][TASK]["selection"]["metric"]).iloc[0]
    tuning_file = REPO_ROOT / config["paths"]["outputs"]["tuning"] / f"{TASK}_{best['model']}.json"
    params = json.loads(tuning_file.read_text(encoding="utf-8"))["best_params_"]
    return best["model"], params


def plot_predicted_vs_actual(y_true, y_pred, name, scores, path):
    upper = float(np.quantile(np.concatenate([y_true, y_pred]), VIEW_QUANTILE))
    shown = (y_true <= upper) & (y_pred <= upper)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_true[shown], y_pred[shown], s=4, alpha=0.25)
    ax.plot([0, upper], [0, upper], color="black", linewidth=1, label="perfect prediction")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("actual ADR")
    ax.set_ylabel("predicted ADR")
    ax.set_title(f"{name} (tuned): predicted vs actual ADR\nMAE {scores['mae']:.2f}, R2 {scores['r2']:.3f}, {CV_LABEL}")
    ax.legend(loc="upper left")
    ax.text(0.98, 0.02, f"{(~shown).sum()} of {len(y_true)} points above {upper:.0f} not shown", transform=ax.transAxes, ha="right", fontsize=8)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)


def plot_residuals(y_true, y_pred, name, path):
    residuals = y_true - y_pred
    low, high = np.quantile(residuals, [1 - VIEW_QUANTILE, VIEW_QUANTILE])
    upper = float(np.quantile(y_pred, VIEW_QUANTILE))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    shown = (y_pred <= upper) & (residuals >= low) & (residuals <= high)
    axes[0].scatter(y_pred[shown], residuals[shown], s=4, alpha=0.25)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xlabel("predicted ADR")
    axes[0].set_ylabel("residual (actual - predicted)")
    axes[0].set_title("residuals vs predicted ADR")
    axes[1].hist(residuals[(residuals >= low) & (residuals <= high)], bins=80)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_xlabel("residual (actual - predicted)")
    axes[1].set_ylabel("bookings")
    axes[1].set_title(f"residual distribution, median {np.median(residuals):.2f}")
    fig.suptitle(f"{name} (tuned) residuals, {CV_LABEL}, middle 99% of residuals shown")
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)


def main():
    config = _load_config()
    X, y, booking_dates = load_training_data(config)
    folds = chronological_folds(booking_dates, len(X), config)
    name, params = selected_model(config)
    pipeline = build_pipeline(name, X, config["seed"]).set_params(**params)
    scores, _, y_true, y_pred = evaluate(pipeline, X, y, folds)

    figures = REPO_ROOT / config["paths"]["outputs"]["figures"]
    figures.mkdir(parents=True, exist_ok=True)
    plot_predicted_vs_actual(y_true, y_pred, name, scores, figures / PRED_FIGURE)
    plot_residuals(y_true, y_pred, name, figures / RESID_FIGURE)

    print("model:", name, "(tuned)", params)
    print("validation predictions:", len(y_true))
    print("MAE :", round(float(scores["mae"]), 2))
    print("R2  :", round(float(scores["r2"]), 3))
    print("saved:", f"outputs/figures/{PRED_FIGURE}")
    print("saved:", f"outputs/figures/{RESID_FIGURE}")


if __name__ == "__main__":
    main()
