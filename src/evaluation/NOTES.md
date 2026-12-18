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

## 8. Milestone 2 status (final review)

Sections 1 to 7 record Milestone 1 and are kept as they were written. Two items in them are now
out of date and are closed here: the classification baseline drops `DaysInWaitingList` like the
regression baseline, and every supervised score uses chronological folds instead of
`StratifiedKFold`. The plan in section 7 proposed `GradientBoostingClassifier`; at the final review the team had
three models in `config.yaml` (linear, decision tree, random forest) for both supervised tasks.
Section 9 records the candidate models that were evaluated and the four-model set the pipeline keeps.

### 8.1 Leakage risk table, final state

| Task | Risk | How it is handled now | Check |
| --- | --- | --- | --- |
| All | Outcome columns `ReservationStatus`, `ReservationStatusDate` | removed in `features.py` | `audit.py` hard check |
| All | Post-booking columns `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList` | first two removed in `features.py`; `DaysInWaitingList` dropped by every model, PCA and LDA included | `audit.py` hard check, `metadata.json` input list |
| Classification | `DepositType` (Non Refund is 97% cancelled) | removed in `features.py` | `audit.py` hard check |
| Regression | `ADR` as an input | only in `y_adr_*.csv`; it is not an input of either supervised model | `audit.py` hard check |
| Classification | `IsCanceled` as an input | only in `y_*.csv` | `audit.py` hard check |
| Clustering | `IsCanceled` or status as a feature | not among the five clustering inputs | `src/clustering/baseline.py` refuses them |
| All | Preprocessing fitted outside the folds | imputer, scaler, encoder, PCA and LDA inside the Pipeline | code review |
| All | Training on later bookings than the ones validated | chronological folds on booking date (`src/tuning/search.py`) | same folds in baseline, tuning and PCA/LDA |
| All | Test split used for choices | only five scripts name the test files; `final_test.py` scores each artifact build once | `audit.py` hard check, `final_test.py` |
| All | Country grouping counted before the split | the train-only top 10 is identical | `audit.py` hard check |
| Inference | Serving data prepared differently from training | `predict.py` uses the H2 week rule, clips at the training caps and offers only categories the encoder saw | `audit.py` hard check, `tests/test_inference.py` |
| All | Random split puts one guest on both sides | kept as a known limitation; test scores are optimistic, chronological CV is the realistic estimate | `outputs/split_gap.csv` |
| All | Outlier caps computed before CV | kept as a known limitation, very small effect, `ADR` never capped | documented |

### 8.2 Why the test scores are higher than the CV scores

`src/evaluation/split_gap.py` scores the two selected pipelines on the training split twice, with
the chronological folds and with shuffled 5-fold CV. Shuffled folds mix months the way the random
test split does, and they land on the test level, so the gap is explained by the split type:

| Model | Chronological CV | Shuffled CV (train) | Locked test |
| --- | --- | --- | --- |
| XGBRegressor (current build) | MAE 17.91, R2 0.365 | MAE 11.83, R2 0.533 | MAE 11.99, R2 0.753 |
| RandomForestRegressor (previous build) | MAE 18.62, R2 0.390 | MAE 10.69, R2 0.542 | MAE 10.63, R2 0.691 |
| RandomForestClassifier | F1 0.599, ROC-AUC 0.784 | F1 0.676, ROC-AUC 0.858 | F1 0.680, ROC-AUC 0.865 |

For both regression builds the shuffled rows land on the test level (XGBRegressor 11.83 against
11.99, forest 10.69 against 10.63), so the gap between chronological CV and the test split comes from
the split type. The test R2 is higher than the shuffled R2 in both cases because the most extreme training
prices (two bookings above 500, the largest 5,400) inflate the squared errors inside the training
folds, while the highest ADR in the test split is 375.5.

The two regression builds disagree on the test split in a way the CV rows already show: the forest's
shuffled MAE (10.69) is below XGBRegressor's (11.83), so the forest is better whenever periods are
mixed, while on the chronological folds the boosted model is ahead by 0.72 MAE. The selection rule
reads the chronological folds, which is why XGBRegressor is deployed; the report says so plainly
rather than switching models after seeing the test rows.

### 8.3 The four final-test runs

| Run | File | Artifacts scored | Regression MAE | Classification F1 |
| --- | --- | --- | --- | --- |
| First | `outputs/final_test_results_previous_build.csv` | an earlier build, fitted on the training rows before the outlier caps | 10.6207 | 0.6804 |
| Second | `outputs/final_test_results_rf_build.csv` | the capped random-forest build, the one the application served before the candidate models were added | 10.6350 | 0.6800 |
| Third | `outputs/final_test_results_mlp_build.csv` | the build in which the candidate models were added and the selection rule moved the regression artifact to the MLP | 13.9671 | 0.6800 |
| Fourth (current) | `outputs/final_test_results.csv` | the current build: MLPRegressor replaced by XGBRegressor in the regression set, the classification artifact unchanged | 11.9850 | 0.6800 |

Each run was needed because the artifacts changed. No model, setting, threshold or feature was chosen
from any of the four results, and the classification numbers are identical in the last three runs
because that artifact did not change. `final_test.py` still refuses to score the same build twice,
and every file is kept.

### 8.4 Reruns and checks

- Every script in the README order was rerun from `clean_data.py` on a fresh environment
  (Python 3.13, the pinned `requirements.txt`). Every committed table reproduced to the printed
  decimals: the six regression rows, the six classification rows, the six clustering rows, the
  clustering searches, the PCA/LDA table and the segment profile. Only timing columns changed.
- When the candidate models were added, the whole supervised side was rerun the same way on a
  single-core machine (Python 3.10, the same pinned versions plus xgboost 3.0.4). The rows for the
  three original models per task reproduced their earlier values to the decimals shown, which is the
  check that the new code did not disturb them. The final set keeps four models per task; the kept
  rows are the same records, and the comparison tables were rebuilt from them.
- `python -m pytest -q` passes 22 tests with the committed models; with an empty `artifacts/`
  (a fresh submission ZIP) the 7 tests that need fitted models skip and the other 15 pass.
- `python main.py audit` passes all 8 hard checks.
- A ZIP built with the README command (no `.joblib` files) was extracted into empty folders and run
  twice, with no file taken from the repository: once with `python main.py train --task all`, and
  once step by step through the README order. Every step finished; the CLI fitted the K-Means
  artifact before the clustering profile needed it. The refitted models gave the same prediction
  for the default booking as the committed ones (ADR 115.52, cancellation probability 0.1714,
  cluster 2). That run deployed the random forest; with the current build the same booking gives
  ADR 112.39, cancellation probability 0.1714 and cluster 2. `final_test.py` then correctly refused to reuse the committed test results for the new
  build, and pytest showed 21 passed and 1 skipped (that same stamp check).

### 8.5 Problems found and fixed in the final review

| Problem | Owner | Fix |
| --- | --- | --- |
| New bookings got ISO week numbers, which differ from the H2 file on 23,288 of 40,852 training rows (16 June 2016: week 25 in the data, 24 in the code) | Mohamed Bassam | `predict.py` uses the file's own rule, which matches all 79,330 rows; audit check and tests added |
| The prediction form and CLI offered country `IRL`, which the models never saw, and not `USA` | Mohamed Bassam | category lists read from the fitted encoder; test added |
| A new booking was not clipped at the training caps before scoring | Mohamed Bassam | caps saved by `outliers.py`, stored in `metadata.json`, applied in `predict.py`; test added |
| Fitted PCA and LDA were not saved as artifacts | Mohamed Bassam | `src/features/dimred_artifacts.py` writes `pca.joblib`, `lda.joblib`, `dimred_metadata.json` |
| The PCA variance figure was fitted with `DaysInWaitingList` included (22 components for 95%) | Mohamed Bassam | fitted on the 25 model columns, 21 components keep 95.3% |
| README and preprocessing NOTES said identical-feature bookings with different outcomes are both kept | Mohamed Bassam, Ziad | text corrected: the first is kept (200 patterns, 1,675 rows) |
| `outputs/final_test_results.csv` described an earlier artifact build | Ziad | results stamped with `fitted_at`; first run kept as its own file (8.3) |
| `python src/tuning/search.py` overwrote `regression_LinearRegression.json` with a 2-setting demo; tuning files did not record their search | Ziad | the self-check writes to a temporary folder; every tuning file has a `search` record |
| The CLI built the clustering profile and PCA figure before `kmeans.joblib` existed, so a fresh ZIP failed | Ziad | the CLI fits the K-Means artifact first when it is missing; README order fixed |
| `compare --task clustering` did not refresh `results_clustering.csv` first | Ziad | it runs `src/clustering/compare.py` first, as Ziad's commit `c417a27` already did for `cluster --refresh` |
| The clustering comparison table did not say how many rows each row was scored on | Ziad | `evaluation_rows` and `evaluated_on` columns |
| `train --task regression` skipped the baseline while `--task classification` ran it | Ziad | both run baseline then train |
| Clustering NOTES declared a winner across different populations (all rows vs a 5,000-row sample) | Mohamed Fawzy | K-Means also scored on the same sample; no winner declared |
| The app said `artifacts/` is gitignored, and its behaviour without fitted models was untested | Mohamed Fawzy | new application, captions read from the output files, tests with and without models |
| Classification NOTES said `*.joblib` files are ignored by git and that the best settings stayed inside their grids | Youssef Elnaggar | corrected: two best settings sit on a grid edge |
| The report said `ADR` is an input of the classifier; `split.py` removes it from X | Youssef Elnaggar, Ziad | report corrected in sections 3 and 6 |
| The tests failed instead of skipping when `artifacts/` was empty | Youssef Amr | model-dependent tests skip with the command that fits the models |

## 9. Candidate models and the final four-model set

The brief lists eight candidate model families for classification (naive Bayes, linear, K-nearest
neighbours, decision tree, random forest, gradient boosting, support vector machine, multilayer
perceptron) and asks for at least three, each evaluated untuned and tuned. The team had three. The
candidate families were added on request and evaluated the same way as the originals, each with an
untuned baseline and a tuned row on the same chronological folds. The final set keeps the original
three models per task plus the single best new candidate for each task:

| Task | Models in the pipeline |
| --- | --- |
| Regression | LinearRegression, DecisionTreeRegressor, RandomForestRegressor, XGBRegressor |
| Classification | LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, XGBClassifier |

`outputs/results_<task>.csv` is the recorder's log and keeps a row for every model that was ever
scored, so it holds rows for models that are no longer in the pipeline. The comparison tables, the
application and the report read the model list from `config.yaml` and show only these four per task
(`src/evaluation/compare_supervised.py` filters on it, and so does the tuning page of the app).

Decisions this addition forced, all recorded where they are made:

- **The selection rule needed a tie-break.** When every candidate was in the table the two best
  tuned regression rows landed 0.011 MAE apart, which a 5-fold CV cannot separate. `config.yaml`
  records the rule (tie band 0.05 MAE, then RMSE, then a preference for a model that trains
  deterministically) and `src/regression/models.py::ranked_tuned` implements it, so the artifact and
  the documents cannot disagree. In the final four-model set the rule is not reached: XGBRegressor
  leads the next regression row by 0.72 MAE.
- **The deployed regression model changed twice.** It moved from the tuned random forest to the
tuned MLP when the candidate models were added, and then to XGBRegressor on 17 Dec 2026, when the
MLP was removed from the set on request; both moves follow the rule reading the chronological
folds. On the locked test split the forest has the lower MAE and the boosted model the lower RMSE
and the higher R2; the report records that, and the choice was not revisited after the test was
scored.
- **The deployed classifier did not change.** The tuned random forest still has the highest F1.
