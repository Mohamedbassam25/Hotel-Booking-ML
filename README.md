# Hotel-Booking-ML


Binary classification of hotel booking cancellations (IsCanceled) and ADR regression
on the H2 hotel booking dataset.

## Dataset
`data/H2.csv` - 79,330 rows x 31 columns.

## Setup

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Pipeline order

Run from the repository root, in this exact order.

1. `python src/data/load_data.py` - sanity check: shape, dtypes, missing counts
2. `python src/data/inspect_data.py` - duplicates, ranges, category cardinality
3. `python src/data/clean_data.py` - writes `data/H2_clean.csv`
4. `python src/data/features.py` - writes `data/H2_features.csv`
5. `python src/preprocessing/split.py` - writes `data/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` (80/20, stratified)
6. `python src/preprocessing/outliers.py` - caps numeric outliers at the train 99th percentile
7. `python src/preprocessing/dedupe_test.py` - drops test rows identical to train rows
8. `python src/data/eda.py` - writes figures to `outputs/figures/`
9. `python src/preprocessing/audit.py` - leakage audit

## Reusable preprocessing

`src/preprocessing/pipeline.py` exposes `build_preprocessor(X)`.
It returns a ColumnTransformer: median impute + standard scale for numeric columns,
most-frequent impute + one-hot for categorical columns.

Always `fit_transform` on training data and `transform` on test data.

## Decisions made

- Dropped 25,904 exact duplicate rows. Cancel rate fell from 41.7% to 30.5%.
- Dropped `Company` (95% missing) and `Agent` (kept as `HasAgent` flag).
- Dropped `ReservationStatus` and `ReservationStatusDate` (direct target leakage).
- Dropped rows with no guests and rows with ADR <= 0.
- Capped numeric outliers at the train 99th percentile instead of dropping rows.
- Grouped countries outside the top 10 into `Other`.
- Capped `ADR` in X: the regression task must drop it from X and use it as y only.
