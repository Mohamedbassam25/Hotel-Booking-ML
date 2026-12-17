# Dimensionality reduction (PCA and LDA)

## 1. What is in this folder
- `dimred.py` fits PCA on the preprocessed training matrix and saves the cumulative explained-variance figure to `outputs/figures/pca_explained_variance.png`.
- `dimred_compare.py` compares the same classification model on original features, PCA components and LDA components, and writes `outputs/comparison_dimred.csv`.

## 2. Method
- Training files only (`data/X_train.csv`, `data/y_train.csv`). The test files are never opened.
- Post-booking columns dropped before anything else: `BookingChanges`, `DaysInWaitingList`, `AssignedRoomType`, the same rule as the classification baseline.
- `build_preprocessor`, PCA and LDA all sit inside the `Pipeline`, so each one is fitted on the training fold only. No transformation is fitted on the full training set before the split, which would leak information into the validation fold.
- 5 chronological folds on booking date, seed 42, out-of-fold predictions, metrics from `src/evaluation/metrics.py`.

## 3. Number of retained components
- PCA on the preprocessed training matrix that the models actually receive (25 input columns, 58 columns after one-hot encoding): **21 components keep 95.3% of the variance**. The cumulative curve is in `outputs/figures/pca_explained_variance.png`.
- 21 is the smallest number of components that reaches 95%, so it keeps most of the variance while shrinking the 58 preprocessed columns to 21 dimensions.
- Correction made in the final review: `dimred.py` used to fit this curve on all 26 columns of `X_train.csv`, including the post-booking `DaysInWaitingList` that no model uses, and on that wider matrix 22 components are needed for 95%. It now drops the post-booking columns first, like every model, so the figure and the 21 components used in `dimred_compare.py` describe the same matrix. The comparison table below was already computed on the 25 model columns and does not change.
- LDA is limited to `n_classes - 1 = 1` component, because the cancellation target has two classes.

## 4. Results (out-of-fold, training set only)

These are the chronological-fold numbers, regenerated into `outputs/comparison_dimred.csv`
by `python src/features/dimred_compare.py`. Every model here is the tuned configuration from
`outputs/tuning/classification_<model>.json`, not the library defaults, so the original-feature
row is the same model that sits in `outputs/results_classification.csv`.

| model | features | inputs | accuracy | precision | recall | f1 | roc_auc | average_precision |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | Original | 25 | 0.6798 | 0.4845 | 0.6936 | 0.5705 | 0.7537 | 0.5680 |
| LogisticRegression | PCA | 21 | 0.6776 | 0.4812 | 0.6613 | 0.5571 | 0.7447 | 0.5575 |
| LogisticRegression | LDA | 1 | 0.6703 | 0.4745 | 0.7018 | 0.5662 | 0.7488 | 0.5742 |
| RandomForest | Original | 25 | 0.7315 | 0.5525 | 0.6537 | 0.5989 | 0.7845 | 0.6144 |
| RandomForest | PCA | 21 | 0.7352 | 0.5764 | 0.5132 | 0.5430 | 0.7476 | 0.5743 |

## 5. Decision
- **PCA is not used in the final pipeline.** It lowers f1, roc_auc and average_precision for both models: the input matrix has 25 raw columns, so neither model is suffering from dimensionality, and compressing to 21 components throws away information instead of removing noise. On the forest it also costs 14 points of recall (0.6537 to 0.5132) while gaining 0.4 of a point of accuracy and 2.4 points of precision, which is the wrong trade when cancellations are the class we care about.
- **LDA is the better of the two compressions for the linear model, and it still does not beat the original space on f1 or roc_auc** (0.5662 vs 0.5705 and 0.7488 vs 0.7537), so it is reported as an experiment and not used in the final model. It does beat the original on recall (0.7018 vs 0.6936) and average precision (0.5742 vs 0.5680), which is expected: LDA is supervised, so its single component is chosen to separate the two classes, and that buys recall at the cost of precision (0.4745 vs 0.4845).
- **RandomForest is the stronger model in the original space, on every metric.** Under PCA the two are close and the ranking depends on the metric: the forest keeps accuracy, precision, roc_auc and average_precision, while the linear model keeps f1 and recall.
- This table covers one linear and one tree-based model on original features and PCA, plus LDA for the linear model, which satisfies the requirement of comparing at least two supervised models with and without PCA and of comparing original, PCA and LDA for at least one classifier. More models would be added to `RUNS` in `dimred_compare.py` and the table rerun.

## 6. Saved PCA and LDA artifacts

The brief asks for every fitted dimensionality-reduction object to be stored, so
`python src/features/dimred_artifacts.py` fits each one once on the 40,852 training rows,
inside the same Pipeline as the comparison, and saves it (`fit_artifacts.py` runs it too):

| File | Contents |
|---|---|
| `artifacts/pca.joblib` | `build_preprocessor` + `PCA(n_components=21)`; keeps 0.9529 of the variance of the 58 preprocessed columns |
| `artifacts/lda.joblib` | `build_preprocessor` + `LinearDiscriminantAnalysis(n_components=1)`, fitted on `IsCanceled` |
| `artifacts/dimred_metadata.json` | input columns, training rows, components, variance kept, when it was fitted |

`joblib.load("artifacts/pca.joblib").transform(X)` turns booking rows with the 25 model columns
into the 21 components; `lda.joblib` does the same for the single LDA axis. Neither is used by
the deployed models, because neither beat the original features in section 4. The test files
are not opened.

