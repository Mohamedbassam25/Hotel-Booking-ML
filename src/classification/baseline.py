import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import classification_metrics
from src.preprocessing.pipeline import build_preprocessor

# Columns that are only known after the booking is confirmed.
POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
N_FOLDS = 5
RANDOM_STATE = 42


def update_notes_md(notes_path: Path, n_rows: int, n_cols: int, cancel_rate: float, metrics: dict) -> None:
    """Replaces only Section 3 (Baseline result) in NOTES.md without touching anything else."""
    if not notes_path.exists():
        raise FileNotFoundError(f"Could not find {notes_path}")

    cm = metrics["confusion_matrix"]
    new_section = (
        "## 3. Baseline result\n\n"
        "Model: `LogisticRegression(max_iter=1000)` inside a Pipeline with `build_preprocessor`. "
        "The only non-default setting is `max_iter`, raised so the solver converges on the one-hot columns; it is not tuning.\n\n"
        f"- Method: {N_FOLDS}-fold stratified cross-validation on the training set only "
        f"({n_rows:,} rows, {n_cols} input columns, {cancel_rate * 100:.1f}% cancellations). The test set was not opened.\n"
        f"- Accuracy: {metrics['accuracy']:.4f}\n"
        f"- Precision (class 1): {metrics['precision']:.4f}\n"
        f"- Recall (class 1): {metrics['recall']:.4f}\n"
        f"- F1 (class 1): {metrics['f1']:.4f}\n"
        f"- ROC-AUC: {metrics['roc_auc']:.4f}\n"
        f"- Average precision (PR-AUC): {metrics['average_precision']:.4f}\n\n"
        "All class metrics are for the cancellation class (1), computed from out-of-fold predictions.\n\n"
        "| | predicted cancel | predicted no cancel |\n"
        "|---|---|---|\n"
        f"| actual cancel | TP = {cm['tp']} | FN = {cm['fn']} |\n"
        f"| actual no cancel | FP = {cm['fp']} | TN = {cm['tn']} |"
    )

    content = notes_path.read_text(encoding="utf-8")

    # Matches from "## 3. Baseline result" up to the next "## " heading or end of file
    pattern = re.compile(r"## 3\. Baseline result.*?(?=\n## |\Z)", re.DOTALL)

    if pattern.search(content):
        updated_content = pattern.sub(new_section, content, count=1)
    else:
        # Appends the section at the end if "## 3. Baseline result" does not exist yet
        updated_content = content.rstrip() + "\n\n" + new_section + "\n"

    notes_path.write_text(updated_content, encoding="utf-8")
    print(f"Updated {notes_path} successfully.")


def main():
    # Milestone 1 rule: training files only, the test files are never opened.
    X = pd.read_csv(REPO_ROOT / "data" / "X_train.csv")
    y = pd.read_csv(REPO_ROOT / "data" / "y_train.csv")["IsCanceled"]
    assert len(X) == len(y), "X_train and y_train row counts differ"

    dropped = [c for c in POST_BOOKING_COLS if c in X.columns]
    X = X.drop(columns=dropped)

    print("rows:", len(X), "| input columns:", X.shape[1])
    print("dropped as post-booking:", dropped)
    print("cancel rate:", round(y.mean(), 3))

    model = Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", LogisticRegression(max_iter=1000)),
    ])

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_pred = cross_val_predict(model, X, y, cv=cv, method="predict")
    y_proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

    print(f"LogisticRegression baseline, {N_FOLDS}-fold stratified CV on the training set only")
    m = classification_metrics(y, y_pred, y_proba)
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]:
        print(f"{k:18s}: {m[k]:.4f}")
    cm = m["confusion_matrix"]
    print("confusion matrix:", f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")
    print(f"always-'no cancel' accuracy: {1 - y.mean():.4f}")

    # Write results into NOTES.md inside the folder
    notes_file = Path(__file__).resolve().parent / "NOTES.md"
    update_notes_md(notes_file, len(X), X.shape[1], float(y.mean()), m)


if __name__ == "__main__":
    main()