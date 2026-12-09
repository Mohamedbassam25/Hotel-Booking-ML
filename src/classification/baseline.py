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

POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
N_FOLDS = 5
RANDOM_STATE = 42

def main():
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
    
    notes_path = Path(__file__).with_name("NOTES.md")

    with open(notes_path, "w") as f:
        f.write("# Evaluation Results\n\n")

        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]:
            f.write(f"{k}: {m[k]:.4f}\n")

        f.write("\nConfusion Matrix:\n")
        f.write(f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}\n")
        f.write(f"\nAlways-'no cancel' accuracy: {1 - y.mean():.4f}\n")

if __name__ == "__main__":
    main()