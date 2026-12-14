import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.baseline import chronological_folds, evaluate, load_training_data
from src.preprocessing.pipeline import build_preprocessor

POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
N_FOLDS = 5
RANDOM_STATE = 42
PCA_COMPONENTS = 21
TUNING_DIR = REPO_ROOT / "outputs" / "tuning"

RUNS = [
    ("LogisticRegression", "LogisticRegression", lambda: LogisticRegression(max_iter=1000), ["Original", "PCA", "LDA"]),
    ("RandomForest", "RandomForestClassifier", lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1), ["Original", "PCA"]),
]

DIMRED = {
    "Original": [],
    "PCA": [("dimred", PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE))],
    "LDA": [("dimred", LinearDiscriminantAnalysis(n_components=1))],
}

N_FEATURES = {"Original": None, "PCA": PCA_COMPONENTS, "LDA": 1}


def load_best_params(model_name):
    path = TUNING_DIR / f"classification_{model_name}.json"
    if not path.exists():
        print(f"WARNING: {path.name} not found, using library defaults")
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("best_params_", {})


def make_tuned_estimator(tuning_name, factory):
    params = load_best_params(tuning_name)
    estimator = factory()
    clean = {key.split("__", 1)[1]: value for key, value in params.items() if key.startswith("model__")}
    if clean:
        estimator.set_params(**clean)
    print(f"{tuning_name}: tuned params {clean if clean else '{} (defaults)'}")
    return estimator


def main():
    X, y, booking_dates = load_training_data()
    folds = chronological_folds(booking_dates, len(X))
    print("rows:", len(X), "| input columns:", X.shape[1], "| cv: chronological 5-fold (booking date)")

    rows = []
    for model_name, tuning_name, factory, spaces in RUNS:
        for name in spaces:
            model = Pipeline([
                ("pre", build_preprocessor(X)),
                *DIMRED[name],
                ("model", make_tuned_estimator(tuning_name, factory)),
            ])
            m, fit_seconds, _, _, _ = evaluate(model, X, y, folds)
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
