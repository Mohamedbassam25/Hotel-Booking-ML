import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.pipeline import build_preprocessor
from src.evaluation.metrics import regression_metrics

POST_BOOKING_COLS = ["BookingChanges", "DaysInWaitingList", "AssignedRoomType"]
N_FOLDS = 5
RANDOM_STATE = 42


def main():
    X = pd.read_csv(REPO_ROOT / "data" / "X_train.csv")
    y = pd.read_csv(REPO_ROOT / "data" / "y_adr_train.csv")["ADR"]
    assert len(X) == len(y), "X_train and y_adr_train row counts differ"

    dropped = [c for c in POST_BOOKING_COLS if c in X.columns]
    X = X.drop(columns=dropped)

    print("rows:", len(X), "| input columns:", X.shape[1])
    print("dropped as post-booking:", dropped)

    model = Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", LinearRegression()),
    ])

    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_pred = cross_val_predict(model, X, y, cv=cv)

    print(f"LinearRegression baseline, {N_FOLDS}-fold CV on the training set only")
    scores = regression_metrics(y, y_pred)
    print("MAE :", round(float(scores["mae"]), 2))
    print("RMSE:", round(float(scores["rmse"]), 2))
    print("R2  :", round(float(scores["r2"]), 3))


if __name__ == "__main__":
    main()
