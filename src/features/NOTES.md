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

| model | features | accuracy | precision | recall | f1 | roc_auc | average_precision |
|---|---|---|---|---|---|---|---|
| LogisticRegression | Original | 0.7512 | 0.6463 | 0.4227 | 0.5111 | 0.7885 | 0.6172 |
| LogisticRegression | PCA | 0.7466 | 0.6408 | 0.4013 | 0.4935 | 0.7773 | 0.6022 |
| LogisticRegression | LDA | 0.7491 | 0.6416 | 0.4176 | 0.5059 | 0.7834 | 0.6105 |
| RandomForest | Original | 0.7993 | 0.7139 | 0.5802 | 0.6402 | 0.8566 | 0.7364 |
| RandomForest | PCA | 0.7859 | 0.7040 | 0.5245 | 0.6012 | 0.8384 | 0.7069 |

## 5. Decision
- **PCA is not used in the final pipeline.** It lowers every metric for both models: the input matrix has 25 raw columns, so the linear model is not suffering from dimensionality, and compressing to 21 components throws away information instead of removing noise.
- **LDA is close to the original space but does not beat it** (f1 0.5059 vs 0.5111), so it is reported as an experiment and not used in the final model.
- **RandomForest beats LogisticRegression** on every metric here, with or without PCA.
- This table covers the logistic baseline and one tree-based model, which satisfies the requirement of comparing at least two supervised models with and without PCA. When the classification task adds more models, they are added to `RUNS` in `dimred_compare.py` and the table is rerun.
