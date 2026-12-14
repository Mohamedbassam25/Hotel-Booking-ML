# Hotel-Booking-ML


Binary classification of hotel booking cancellations (IsCanceled) and ADR regression
on the H2 hotel booking dataset.

## Repository
https://github.com/Mohamedbassam25/Hotel-Booking-ML

Submitted commit: cf500c2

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
4. `python src/data/features.py` - builds the feature columns and removes duplicate rows, writes `data/H2_features.csv`
5. `python src/preprocessing/split.py` - writes `data/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` (80/20, stratified) and the regression target `data/y_adr_train.csv`, `data/y_adr_test.csv`
6. `python src/preprocessing/outliers.py` - caps numeric outliers at the train 99th percentile (`ADR` excluded)
7. `python src/data/eda.py` - writes figures to `outputs/figures/`
8. `python src/preprocessing/audit.py` - leakage audit

## Reusable preprocessing

`src/preprocessing/pipeline.py` exposes `build_preprocessor(X)`.
It returns a ColumnTransformer: median impute + standard scale for numeric columns,
most-frequent impute + one-hot for categorical columns.

Always `fit_transform` on training data and `transform` on test data.

## Shared evaluation metrics

`src/evaluation/metrics.py` provides `regression_metrics(y_true, y_pred)` and
`classification_metrics(y_true, y_pred, y_proba)`. Import them from `src.evaluation.metrics`.
For Milestone 1, pass the training targets and their corresponding out-of-fold
predictions from cross-validation. For classification, also pass the out-of-fold
probabilities for `IsCanceled = 1`. Keep the test set held out.

## Decisions made

- Duplicates are removed in `features.py`, once the feature columns exist, on every column except the target `IsCanceled`: two bookings with the same features but different outcomes are different observations. 27,026 duplicate feature rows removed (78,092 to 51,066); the cancel rate fell from 42.2% to 30.8%.
- Dropped `Company` (95% missing) and `Agent` (kept as `HasAgent` flag).
- Dropped `ReservationStatus` and `ReservationStatusDate` (direct target leakage) and `AssignedRoomType` (only known at check-in).
- Dropped rows with no guests and rows with ADR <= 0.
- Capped numeric outliers at the train 99th percentile instead of dropping rows. `ADR` is not capped.
- Grouped countries outside the top 10 into `Other`.
- `ADR` is the regression target: `split.py` writes it to `data/y_adr_train.csv` and `data/y_adr_test.csv` and drops it from X.

## Clustering (Task C)

Run after the pipeline above, from the repository root.

1. `python src/clustering/baseline.py` - K-Means search on all 40,852 training rows, writes `outputs/clustering_kmeans_search.csv`, `outputs/clustering_kmeans_full_eval.csv` and `outputs/figures/clusters_elbow.png`
2. `python src/clustering/hierarchical.py` - ward search on the same sample, writes `outputs/clustering_hierarchical_search.csv` and `outputs/figures/clusters_dendrogram.png`
3. `python src/clustering/gmm.py` - GMM search on the same sample, writes `outputs/clustering_gmm_search.csv`
4. `python src/clustering/compare.py` - reads the three search tables and records the six baseline and tuned rows in `outputs/results_clustering.csv`
5. `python src/evaluation/compare_clustering.py` - reads those six rows, adds the delta columns and writes `outputs/comparison_clustering.csv` and `comparison_clustering.md`, the table the report quotes
6. `python src/clustering/clusters_profile.py` - writes `outputs/clusters_profile.csv`
7. `python src/clustering/pca_clusters.py` - writes `outputs/figures/clusters_pca.png`

Steps 1-3 fit the models and their results are already committed. Steps 4-7 build the comparison
pack and only read what is in the repository plus the split files. Re-running step 1 overwrites
the committed `clustering_kmeans_search.csv` and `clusters_elbow.png`, so run it only when you
mean to replace them; the fit is seeded (42), but a different scikit-learn version can move the
third decimal.

The deployed segmentation is K-Means with k = 5 fitted on all 40,852 training rows. The
head-to-head table, the segment profile and the reasoning behind k = 5 are in
`src/clustering/NOTES.md`, section 5.

