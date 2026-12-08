"""Print evaluation metrics for predictions supplied by a baseline.

For Milestone 1, callers pass training targets and their corresponding
out-of-fold predictions from cross-validation. Keep the test set held out.
"""

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)


def regression_metrics(y_true, y_pred):
    """Print MAE, RMSE, and R² for ADR predictions."""
    print(f"MAE: {mean_absolute_error(y_true, y_pred):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_true, y_pred):.2f}")
    print(f"R2: {r2_score(y_true, y_pred):.3f}")


def classification_metrics(y_true, y_pred):
    """Print metrics for cancellation labels with 1 as the positive class."""
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision (class 1): {precision:.3f}")
    print(f"Recall (class 1): {recall:.3f}")
    print(f"F1 (class 1): {f1:.3f}")
    print(f"Confusion matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
