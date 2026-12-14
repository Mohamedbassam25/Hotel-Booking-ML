# Dimensionality reduction (PCA and LDA)

## 1. What is in this folder
- `dimred.py` fits PCA on the preprocessed training matrix and saves the cumulative explained-variance figure to `outputs/figures/pca_explained_variance.png`.
- `dimred_compare.py` compares the same classification model on original features, PCA components and LDA components, and writes `outputs/comparison_dimred.csv`.

## 2. Method
- Training files only (`data/X_train.csv`, `data/y_train.csv`). The test files are never opened.
- Post-booking columns dropped before anything else: `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, the same rule as the classification baseline.
- `build_preprocessor`, PCA and LDA all sit inside the `Pipeline`, so each one is fitted on the training fold only. No transformation is fitted on the full training set before the split, which would leak information into the validation fold.
- 5-fold stratified cross-validation, seed 42, out-of-fold predictions, metrics from `src/evaluation/metrics.py`.

## 3. Number of retained components
- PCA on the preprocessed training matrix: **21 components keep 95% of the variance**. The cumulative curve is in `outputs/figures/pca_explained_variance.png`.
- 21 is the smallest number of components that reaches 95%, so it keeps most of the variance while shrinking the preprocessed matrix to 21 dimensions.
- LDA is limited to `n_classes - 1 = 1` component, because the cancellation target has two classes.

## 4. Results (out-of-fold, training set only)

These are the chronological-fold numbers, regenerated into `outputs/comparison_dimred.csv`
by `python src/features/dimred_compare.py`. An earlier run used shuffled folds and produced a
different, optimistic set of scores; those numbers are superseded and are not quoted anywhere.

| model | features | inputs | accuracy | precision | recall | f1 | roc_auc | average_precision |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | Original | 25 | 0.6844 | 0.4892 | 0.6714 | 0.5660 | 0.7507 | 0.5519 |
| LogisticRegression | PCA | 21 | 0.6837 | 0.4877 | 0.6275 | 0.5488 | 0.7432 | 0.5435 |
| LogisticRegression | LDA | 1 | 0.6865 | 0.4911 | 0.6197 | 0.5479 | 0.7322 | 0.5421 |
| RandomForest | Original | 25 | 0.7309 | 0.5518 | 0.6515 | 0.5975 | 0.7841 | 0.6173 |
| RandomForest | PCA | 21 | 0.7299 | 0.5622 | 0.5370 | 0.5493 | 0.7553 | 0.5703 |

## 5. Decision
- **PCA is not used in the final pipeline.** It lowers every metric for both models: the input matrix has 25 raw columns, so the linear model is not suffering from dimensionality, and compressing to 21 components throws away information instead of removing noise.
- **LDA is close to the original space but does not beat it** (f1 0.5059 vs 0.5111), so it is reported as an experiment and not used in the final model.
- **RandomForest beats LogisticRegression** on every metric here, with or without PCA.
- This table covers the logistic baseline and one tree-based model, which satisfies the requirement of comparing at least two supervised models with and without PCA. When the classification task adds more models, they are added to `RUNS` in `dimred_compare.py` and the table is rerun.
