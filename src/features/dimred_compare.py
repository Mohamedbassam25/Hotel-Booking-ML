import sys
from pathlib import Path

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import classification_metrics
from src.preprocessing.pipeline import build_preprocessor

# Columns that are only known after the booking is confirmed (same rule as the classification baseline).
POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
N_FOLDS = 5
RANDOM_STATE = 42
PCA_COMPONENTS = 21  # keeps 95% of the variance, from src/features/dimred.py

# (model name, estimator, feature spaces to run). The project asks for at least two
# supervised models with and without PCA, and original/PCA/LDA for at least one model.
RUNS = [
    ("LogisticRegression", lambda: LogisticRegression(max_iter=1000), ["Original", "PCA", "LDA"]),
    ("RandomForest", lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1), ["Original", "PCA"]),
]

DIMRED = {
    "Original": [],
    "PCA": [("dimred", PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE))],
    "LDA": [("dimred", LinearDiscriminantAnalysis(n_components=1))],
}

# Width of the matrix that reaches the classifier for each feature space.
N_FEATURES = {"Original": None, "PCA": PCA_COMPONENTS, "LDA": 1}


def main():
    X = pd.read_csv(REPO_ROOT / "data" / "X_train.csv")
    y = pd.read_csv(REPO_ROOT / "data" / "y_train.csv")["IsCanceled"]
    assert len(X) == len(y), "X_train and y_train row counts differ"

    dropped = [c for c in POST_BOOKING_COLS if c in X.columns]
    X = X.drop(columns=dropped)
    print("rows:", len(X), "| input columns:", X.shape[1], "| dropped:", dropped)

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for model_name, make_model, spaces in RUNS:
        for name in spaces:
            model = Pipeline([
                ("pre", build_preprocessor(X)),
                *DIMRED[name],
                ("model", make_model()),
            ])
            y_pred = cross_val_predict(model, X, y, cv=cv, method="predict")
            y_proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            m = classification_metrics(y, y_pred, y_proba)
            rows.append({
                "model": model_name,
                "features": name,
                "n_input_columns": N_FEATURES[name] or X.shape[1],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "average_precision": m["average_precision"],
            })
            print(f"{model_name:18s} {name:9s} acc={m['accuracy']:.4f} f1={m['f1']:.4f} roc_auc={m['roc_auc']:.4f}")

    table = pd.DataFrame(rows)
    out = REPO_ROOT / "outputs" / "comparison_dimred.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    # Same table as Markdown, ready to paste into the report.
    md = REPO_ROOT / "outputs" / "comparison_dimred.md"
    columns = ["model", "features", "n_input_columns", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    header = "| " + " | ".join(columns) + " |"
    divider = "|" + "---|" * len(columns)
    lines = [header, divider]
    for _, row in table.iterrows():
        cells = [row["model"], row["features"], str(int(row["n_input_columns"]))]
        cells += [f"{row[c]:.4f}" for c in columns[3:]]
        lines.append("| " + " | ".join(cells) + " |")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("saved:", out)
    print("saved:", md)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
