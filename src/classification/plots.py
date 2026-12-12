import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.baseline import (
    CV_LABEL,
    TASK,
    build_pipeline,
    chronological_folds,
    evaluate,
    load_training_data,
)
from src.classification.tune import selected_model
from src.tuning.search import _load_config

CONFUSION_FIGURE = "classification_confusion_matrix.png"
ROC_FIGURE = "classification_roc.png"
PR_FIGURE = "classification_pr.png"

# One model, one series: the blue is the model, gray is reference, orange marks the operating point.
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#8a8a8a"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e3e3e3"
THRESHOLD = 0.5


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=INK_SECONDARY)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _marker(ax, x, y):
    ax.plot([x], [y], marker="o", markersize=10, color=ORANGE, markeredgecolor="white", markeredgewidth=2, linestyle="none", zorder=5)


def plot_confusion_matrix(cm, name, scores, path):
    counts = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    row_share = counts / counts.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#eaf2fc", BLUE])

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(row_share, cmap=cmap, vmin=0, vmax=1)
    labels = [["true negative", "false positive"], ["false negative", "true positive"]]
    for i in range(2):
        for j in range(2):
            dark = row_share[i, j] > 0.55
            ax.text(j, i, f"{counts[i, j]:,}\n{row_share[i, j]:.1%} of row\n({labels[i][j]})",
                    ha="center", va="center", fontsize=11, color="white" if dark else INK)
    ax.set_xticks([0, 1], ["no cancel", "cancel"])
    ax.set_yticks([0, 1], ["no cancel", "cancel"])
    ax.set_xlabel("predicted", color=INK)
    ax.set_ylabel("actual", color=INK)
    ax.tick_params(colors=INK_SECONDARY, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(
        f"{name} (tuned): confusion matrix at threshold {THRESHOLD}\n"
        f"precision {scores['precision']:.3f}, recall {scores['recall']:.3f}, F1 {scores['f1']:.3f}\n"
        f"{CV_LABEL}, training set only",
        fontsize=10, color=INK,
    )
    fig.savefig(path, bbox_inches="tight", dpi=120, facecolor="white")
    plt.close(fig)


def plot_roc(y_true, y_proba, name, scores, path):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    cm = scores["confusion_matrix"]
    op_fpr = cm["fp"] / (cm["fp"] + cm["tn"])
    op_tpr = cm["tp"] / (cm["tp"] + cm["fn"])

    fig, ax = plt.subplots(figsize=(6.2, 6))
    _style(ax)
    ax.plot([0, 1], [0, 1], color=GRAY, linewidth=1.5, linestyle="--")
    ax.text(0.80, 0.72, "chance (AUC 0.5)", color=INK_SECONDARY, fontsize=9, rotation=45, ha="center", va="center")
    ax.plot(fpr, tpr, color=BLUE, linewidth=2)
    _marker(ax, op_fpr, op_tpr)
    ax.annotate(f"threshold {THRESHOLD}\nrecall {op_tpr:.2f}\nfalse alarm rate {op_fpr:.2f}",
                (op_fpr, op_tpr), xytext=(0.5, 0.2), fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 1})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("false positive rate (no-cancel bookings flagged as cancel)")
    ax.set_ylabel("true positive rate (recall)")
    ax.set_title(f"{name} (tuned): ROC curve, AUC {scores['roc_auc']:.3f}\n{CV_LABEL}, training set only", fontsize=10, color=INK)
    fig.savefig(path, bbox_inches="tight", dpi=120, facecolor="white")
    plt.close(fig)


def plot_precision_recall(y_true, y_proba, name, scores, path):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    prevalence = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(6.2, 6))
    _style(ax)
    ax.axhline(prevalence, color=GRAY, linewidth=1.5, linestyle="--")
    ax.text(0.02, prevalence + 0.015, f"no skill: precision equals the cancel rate ({prevalence:.3f})", color=INK_SECONDARY, fontsize=9)
    ax.plot(recall, precision, color=BLUE, linewidth=2)
    _marker(ax, scores["recall"], scores["precision"])
    ax.annotate(f"threshold {THRESHOLD}\nrecall {scores['recall']:.2f}, precision {scores['precision']:.2f}",
                (scores["recall"], scores["precision"]), xytext=(0.2, 0.42), fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 1})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("recall (share of real cancellations caught)")
    ax.set_ylabel("precision (share of flagged bookings that cancel)")
    ax.set_title(f"{name} (tuned): precision-recall curve, PR-AUC {scores['average_precision']:.3f}\n{CV_LABEL}, training set only", fontsize=10, color=INK)
    fig.savefig(path, bbox_inches="tight", dpi=120, facecolor="white")
    plt.close(fig)


def main():
    config = _load_config()
    X, y, booking_dates = load_training_data(config)
    folds = chronological_folds(booking_dates, len(X), config)
    name, params = selected_model(config)
    pipeline = build_pipeline(name, X, config["seed"]).set_params(**params)
    scores, _, y_true, _, y_proba = evaluate(pipeline, X, y, folds)

    figures = REPO_ROOT / config["paths"]["outputs"]["figures"]
    figures.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(scores["confusion_matrix"], name, scores, figures / CONFUSION_FIGURE)
    plot_roc(y_true, y_proba, name, scores, figures / ROC_FIGURE)
    plot_precision_recall(y_true, y_proba, name, scores, figures / PR_FIGURE)

    print("model:", name, "(tuned)", params)
    print(f"scored rows: {len(y_true)} | F1 {scores['f1']:.4f} | ROC-AUC {scores['roc_auc']:.4f} | PR-AUC {scores['average_precision']:.4f}")
    for figure in (CONFUSION_FIGURE, ROC_FIGURE, PR_FIGURE):
        print("saved:", (figures / figure).relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()