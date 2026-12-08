# NOTES - Evaluation and Coordination

## 1. Final prediction point

We predict at booking confirmation; anything unknown then is excluded.

## 2. Leakage risk table

| Task | Leakage risk | Mitigation |
| --- | --- | --- |
| Regression | `ADR` as an input | `split.py` removes it from `X` and saves it separately as the regression target. |
| Classification | `IsCanceled` as an input | `split.py` saves the label in a separate target file and removes it from `X`. |
| Classification | `ReservationStatus` and `ReservationStatusDate` reveal the outcome | `features.py` removes both columns. |
| Regression and classification | `BookingChanges`, `DaysInWaitingList`, and `AssignedRoomType` contain post-booking information | `features.py` removes `BookingChanges` and `AssignedRoomType`. The regression baseline drops `DaysInWaitingList`. Apply the same exclusion in the classification baseline. |
| Regression and classification | Fitting the preprocessor before cross-validation shares information across folds | Put `build_preprocessor(X)` inside the model pipeline so it is fitted on each fold's training rows. |
| Regression and classification | Outlier thresholds computed before cross-validation can use validation-fold rows | `outliers.py` derives the thresholds from the training split. The current cross-validation scores use those precomputed thresholds, which is a limitation. |
| Classification | Unstratified folds can change the cancellation rate across folds | Use `StratifiedKFold` to keep class proportions similar. |
| Clustering | `IsCanceled` or reservation status as an input would make the interpretation circular | Use booking-time columns and exclude cancellation labels and status fields. |
| Clustering | Features on different scales can dominate the distance calculation | Scale numeric features with the shared preprocessor inside the clustering pipeline. |
| All tasks | Comparing baseline performance on the held-out split | Use training-only cross-validation for supervised scores and training data for clustering metrics. |
| All tasks | Identical feature rows can appear in both splits | Document the overlap as a known limitation of the current pipeline. |
| Models using guest history | The random split can place related bookings on both sides | Document the risk from history features such as `IsRepeatedGuest` and `PreviousCancellations` when reporting the baseline scores. |

## 3. Import method

The regression baseline imports `regression_metrics` from the shared module. The classification baseline can use `classification_metrics` once it is added.

```python
from src.evaluation.metrics import classification_metrics, regression_metrics

adr_scores = regression_metrics(y_adr_train, adr_cv_predictions)
cancellation_scores = classification_metrics(
    y_train, cancellation_cv_predictions, cancellation_cv_probabilities
)
```

Each caller passes actual training targets and their corresponding out-of-fold predictions. The regression function returns a dictionary with the keys `mae`, `mse`, `rmse`, and `r2`. The classification function takes one out-of-fold probability per booking for `IsCanceled = 1`. Its dictionary includes `roc_auc`, `average_precision`, and `confusion_matrix` with the `tn`, `fp`, `fn`, and `tp` counts.

## 4. Riskiest item

The random split is the biggest risk. If related bookings from the same guest appear on both sides, fields such as `IsRepeatedGuest` and `PreviousCancellations` can give the model access to related booking patterns during training. The resulting validation scores may be optimistic for future bookings.

## 5. Clean clone test

Fresh clone of GitHub `main` at `4ebed44`. Installed `requirements.txt` in a new Python 3.13.17 virtual environment, then ran `clean_data.py`, `features.py`, `split.py`, and `outliers.py` in that order. The pipeline produced 51,066 feature rows and a 40,852-row training split. Baseline scores use training data.

| Member | Folder | Command | Result |
| --- | --- | --- | --- |
| 1 | `src/regression` | `python src/regression/baseline.py` | Passed. Five-fold CV: MAE 19.05, RMSE 36.44, R² 0.411. |
| 2 | `src/classification` | `python src/classification/baseline.py` | Exit 2: `[Errno 2] No such file or directory`. `baseline.py` is missing from this revision. |
| 3 | `src/clustering` | `python src/clustering/baseline.py` | Passed. K-Means with k = 5 on 40,852 training rows: inertia 92,826.25, silhouette 0.2329, Davies–Bouldin index 1.3741. The script generated the elbow plot. |

## 6. Reported problems

The following issues were observed in the repo. Team notification status is unverified.

- The milestone guide lists `python src/preprocessing/dedupe_test.py`. That file was removed in commit `fe25778`, so the command fails with `[Errno 2] No such file or directory`. The current pipeline order is in `README.md`.
- The README describes bookings with identical features and different cancellation outcomes as distinct observations. `features.py` excludes `IsCanceled` from the duplicate key and keeps the first row. The team still needs to reconcile the documented rule with the implementation.

## 7. Milestone 2 plan

These are proposed experiments for the team to confirm before implementation.

- **Remaining models (Persons 1, 2, and 3).** Person 1 will compare `RandomForestRegressor` with linear regression using MAE and RMSE. Person 2 will compare `RandomForestClassifier` and `GradientBoostingClassifier` with logistic regression using cancellation-class F1, precision, and recall. Person 3 will compare a Gaussian mixture model with K-Means on the same training sample using silhouette, Davies–Bouldin index, and cluster sizes.
- **Tuning (Persons 1 and 2).** Use `RandomizedSearchCV` with chronological cross-validation on the training period. Search `n_estimators` and `max_depth` for the random forests, and `n_estimators` and `learning_rate` for gradient boosting. Budget up to 30 minutes per model. Select regression settings by lower validation MAE and classification settings by higher class-1 F1. Reserve the held-out period for final evaluation.
- **PCA and LDA (Person 3, with Person 2 for classification).** Compare PCA with the original feature representation for clustering and classification. Evaluate LDA for classification using the training labels. Fit each transformation using training rows within each fold for classification, and use the same training sample for the clustering comparison. Measure the change in class-1 F1, silhouette, and cluster sizes against the corresponding baselines.
- **Deployment (Person 4).** Save the selected fitted pipelines as `joblib` files under `artifacts/`. Add a command-line prediction script under `src/inference/` that accepts a new booking in the agreed input format and applies the same feature transformations. Verify that the loaded pipeline gives the same prediction as the fitted pipeline for a sample booking.

First step: Agree on a booking-date cutoff, regenerate the chronological split, and rerun the baselines so the new experiments have a comparable reference.
