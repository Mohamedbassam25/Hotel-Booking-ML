# NOTES - Classification (IsCanceled)

## 1. Prediction point

We predict cancellation at the moment the booking is confirmed.

## 2. Column decisions

| Column | Decision | Reason |
|---|---|---|
| IsCanceled | target | what we predict; stored in `y_train.csv`, never an input |
| ReservationStatus | removed | it is the outcome (Canceled / Check-Out / No-Show), removed in `features.py`, must never come back |
| ReservationStatusDate | removed | date the final status was set, happens after the booking and reveals the outcome |
| AssignedRoomType | removed | room is assigned at check-in, not at booking; removed in `features.py` |
| BookingChanges | removed | amendments happen after the booking and correlate strongly with the outcome; removed in `features.py` |
| DepositType | removed | behaves like a record of the outcome rather than a booking term: in the raw H2 file 99.8% of the 12,868 Non Refund bookings are cancelled, the opposite of what a non-refundable deposit should mean; removed in `features.py` |
| DaysInWaitingList | out | waiting time accrues after the booking is made; dropped in `baseline.py` |
| ADR | not in X | `split.py` moves it to `y_adr_train.csv` as the regression target, so it is not an input of this baseline (price is known at booking, so adding it back is a Milestone 2 option) |
| LeadTime | in | days between booking and arrival, known at booking |
| ArrivalDateYear | in | arrival date is fixed at booking; kept, but the data covers only 2015-2017 so the model cannot learn real year trends |
| ArrivalDateWeekNumber | in | arrival week, known at booking |
| ArrivalDateDayOfMonth | in | arrival day, known at booking |
| ArrivalMonth | in | arrival month (numeric), known at booking |
| StaysInWeekendNights | in | nights booked, part of the reservation |
| StaysInWeekNights | in | nights booked, part of the reservation |
| TotalNights | in | derived from the two columns above |
| Adults | in | guests declared at booking |
| Children | in | guests declared at booking |
| Babies | in | guests declared at booking |
| TotalGuests | in | derived from Adults, Children, Babies |
| IsFamily | in | derived: children or babies present |
| Meal | in | meal plan is part of the booking agreement |
| MarketSegment | in | segment is recorded at booking |
| DistributionChannel | in | booking channel is known at booking |
| HasAgent | in | derived from Agent: booked through an agent or not |
| CountryGroup | in | guest country (top 10 + Other), known at booking |
| IsRepeatedGuest | in | guest history, known before this booking (random-split risk, see section 5) |
| PreviousCancellations | in | guest history, known before this booking (random-split risk, see section 5) |
| PreviousBookingsNotCanceled | in | guest history, known before this booking |
| ReservedRoomType | in | room type requested at booking |
| CustomerType | in | Transient / Contract / Group, known at booking |
| RequiredCarParkingSpaces | in | requested at booking |
| TotalOfSpecialRequests | in | recorded at booking |

## 3. Baseline result

The 4 untuned models, each inside a Pipeline with `build_preprocessor`:

| Model | Settings |
|---|---|
| LogisticRegression | `LogisticRegression(max_iter=1000)` |
| DecisionTreeClassifier | `DecisionTreeClassifier(random_state=42)` |
| RandomForestClassifier | `RandomForestClassifier(n_jobs=-1, random_state=42)` |
| XGBClassifier | `XGBClassifier(base_score=None, booster=None, callbacks=None,
              colsample_bylevel=None, colsample_bynode=None,
              colsample_bytree=None, device=None, early_stopping_rounds=None,
              enable_categorical=False, eval_metric=None, feature_types=None,
              feature_weights=None, gamma=None, grow_policy=None,
              importance_type=None, interaction_constraints=None,
              learning_rate=None, max_bin=None, max_cat_threshold=None,
              max_cat_to_onehot=None, max_delta_step=None, max_depth=None,
              max_leaves=None, min_child_weight=None, missing=nan,
              monotone_constraints=None, multi_strategy=None, n_estimators=None,
              n_jobs=-1, num_parallel_tree=None, ...)` |

Every other setting is the scikit-learn default; `max_iter` is raised only so the solver converges on the one-hot columns and `n_jobs=-1` only uses the machine's cores. None of this is tuning.

- Method: chronological 5-fold (booking date) on the training set only (40,852 rows, 25 input columns). Each fold trains on earlier bookings and validates on the next block of later bookings, the same folds that `run_search` uses for tuning. The test set was not opened.
- Scored rows: 38,606 of 40,852. The first block of bookings is only ever training data, so it is never scored. The cancellation rate among the scored rows is 30.7%.
- All class metrics are for the cancellation class (1), computed on the pooled validation predictions.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Fit seconds |
|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.7236 | 0.5614 | 0.4494 | 0.4992 | 0.7467 | 0.5748 | 0.5 |
| DecisionTreeClassifier | 0.6689 | 0.4663 | 0.5536 | 0.5062 | 0.6367 | 0.3953 | 0.6 |
| RandomForestClassifier | 0.7560 | 0.6287 | 0.4987 | 0.5562 | 0.7862 | 0.6065 | 5.7 |
| XGBClassifier | 0.7510 | 0.6046 | 0.5433 | 0.5723 | 0.7725 | 0.6057 | 0.9 |

| Model | TP | FN | FP | TN |
|---|---|---|---|---|
| LogisticRegression | 5319 | 6516 | 4155 | 22616 |
| DecisionTreeClassifier | 6552 | 5283 | 7498 | 19273 |
| RandomForestClassifier | 5902 | 5933 | 3485 | 23286 |
| XGBClassifier | 6430 | 5405 | 4206 | 22565 |

## 4. Interpretation

1. Accuracy against the "never cancels" rule: always predicting "no cancel" gives 69.3% accuracy on the scored rows without learning anything. RandomForest (75.6%) beats it by about 6 points, XGBoost (75.1%) by 5.8 and LogisticRegression (72.4%) by 3.1; the default DecisionTree (66.9%) is below it. Accuracy alone hides how each model behaves on cancellations.
2. Recall: no model catches more than 56% before tuning. The DecisionTree catches the most real cancellations (0.554) and pays for it with the weakest precision of the four (0.466). RandomForest misses 5,933 cancellations (recall 0.499) and LogisticRegression 6,515 (0.450). Missed cancellations are the costly error, because the hotel wants to know before they happen so it can resell the room.
3. Precision: RandomForest is right 62.9% of the time when it says "will cancel", XGBoost 60.5%, LogisticRegression 56.1% and the DecisionTree 46.6%.
4. F1 and ranking quality: XGBoost has the best untuned F1 (0.572), ahead of RandomForest (0.556), the DecisionTree (0.506) and LogisticRegression (0.499). On ROC-AUC the order is RandomForest (0.786), XGBoost (0.773), LogisticRegression (0.747) and the DecisionTree (0.637). The default DecisionTree is fully grown, so it memorises the training bookings and its ROC-AUC and PR-AUC (0.395) are the weakest of the four.
5. The boosted model and the forest are close before tuning and lead on different metrics: XGBoost has the best F1 and the best precision, the forest the best ROC-AUC and PR-AUC (0.786 and 0.607 against 0.773 and 0.606). The DecisionTree is the clearest illustration that the metric matters: it has the second-best recall and the worst ROC-AUC, because it flags many bookings it cannot rank.
6. Compared with Milestone 1: the same LogisticRegression scored F1 0.522 and ROC-AUC 0.795 under shuffled stratified folds, and scores 0.499 and 0.747 under chronological folds. The time-ordered check is stricter, because every validation booking is later than the bookings the model trained on. We treat the chronological numbers as the reference.

## 5. Leakage risks

Direct leakage: `ReservationStatus` and `ReservationStatusDate` are the answer itself in another form, so they were removed in `features.py` and must never return under any name. Timing leakage: `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` are recorded after the booking, and `BookingChanges` in particular correlates strongly with cancellation, so they are excluded. Outcome-like column: `DepositType` is removed in `features.py` because almost every Non Refund booking is cancelled (99.8% in the raw file), so the value acts as a record of the outcome rather than a term known at confirmation. Target leakage: `IsCanceled` is kept in a separate file `y_train.csv` and is not in `X_train.csv`. Preprocessing leakage: the imputer, scaler and one-hot encoder sit inside the Pipeline, so they are fitted only on each fold's training rows. Guest-history leakage: `IsRepeatedGuest` and `PreviousCancellations` describe the guest's past, and with a random split the same guest can land in both train and validation. In Milestone 2 the baselines use chronological folds, so validation bookings always come after training bookings; this removes the look-ahead but not repeat guests, because one guest can still appear on both sides of a fold. Split leakage: folds are built with `TimeSeriesSplit` on the booking date (arrival date minus `LeadTime`), the same folds `run_search` uses, so baseline and tuned scores are comparable; the cancellation rate is not forced equal across folds (30.7% among the scored rows, 30.8% overall). Tuning leakage: the best settings were chosen on the same folds that score them, so the tuned numbers are slightly optimistic; the test set was not used for tuning. Another known limitation: the 99th-percentile outlier caps in `outliers.py` were computed on the whole training split before cross-validation, so validation rows influenced them slightly.

## 6. How to run

```
python src/classification/baseline.py 
python src/classification/tune.py
python src/classification/tune.py --refit-only
python src/classification/plots.py
python src/classification/train.py
```

`baseline.py` writes the four baseline rows to `outputs/results_classification.csv` (re-running replaces them) and refreshes Section 3 of this file. `tune.py` runs the searches in Section 7, writes `outputs/tuning/classification_<model>.json`, then refits each model with its best settings and logs a `tuned` row. The search for the forest takes about 2.5 minutes. `--refit-only` skips every search and reuses the saved JSON files.

## 7. Hyperparameter search

- Optimisation metric: F1 of the cancellation class (`scoring="f1"`, set in `config.yaml`), maximised.
- Method: `RandomizedSearchCV` through `run_search`, with the same chronological 5-fold split as the baselines and `random_state=42`. The preprocessor is inside the pipeline, so it is refitted on each fold's training rows. The test set is not used.
- Each search space is saved with its results in `outputs/tuning/classification_<model>.json`.

| Model | Search space | Settings tried | Best settings | Best mean CV F1 |
|---|---|---|---|---|
| LogisticRegression | `C` in {0.001, 0.01, 0.1, 1, 10, 100}; `class_weight` in {None, balanced} | 12 (all) | `C` = 0.01, `class_weight` = balanced | 0.5568 |
| DecisionTreeClassifier | `max_depth` in {3, 5, 8, 12, 20, None}; `min_samples_leaf` in {1, 5, 20, 50}; `min_samples_split` in {2, 10, 30}; `criterion` in {gini, entropy}; `class_weight` in {None, balanced} | 25 of 288 | `max_depth` = None, `min_samples_leaf` = 50, `min_samples_split` = 10, `criterion` = entropy, `class_weight` = balanced | 0.5425 |
| RandomForestClassifier | `n_estimators` in {100, 200, 300}; `max_depth` in {8, 12, 16, None}; `min_samples_leaf` in {1, 3, 5, 10, 20}; `max_features` in {sqrt, 0.5}; `class_weight` in {None, balanced} | 12 of 240 | `n_estimators` = 300, `max_depth` = 16, `min_samples_leaf` = 10, `max_features` = 0.5, `class_weight` = balanced | 0.5619 |
| XGBClassifier | `n_estimators` in {100, 200, 400}; `max_depth` in {3, 4, 6}; `learning_rate` in {0.03, 0.05, 0.1}; `subsample` in {0.8, 1.0}; `min_child_weight` in {1, 5} | 10 of 108 | `n_estimators` = 200, `max_depth` = 6, `learning_rate` = 0.05, `subsample` = 0.8, `min_child_weight` = 1 | 0.5344 |

The best mean CV F1 is the average of the five per-fold scores during the search, so it is not the same number as the pooled F1 in the results table. `class_weight` = balanced won for the three models that have that setting, which trades precision for recall on the 31% cancellation class. Where the best settings sit in their grids: `C` = 0.01 for LogisticRegression is inside its grid. Two best settings sit at the upper edge of their grid, `min_samples_leaf` = 50 for the decision tree and `n_estimators` = 300 for the forest, so larger values were never tried and might score higher; that is recorded as a limitation rather than claimed as an optimum. The forest's `max_depth` = 16 and `min_samples_leaf` = 10 are inside their grids. The forest search tried only 12 of 240 combinations to keep it affordable, so the best forest is the best of a sample, not a guaranteed optimum. Each tuning file now also records its search space, scoring and number of settings tried under `search`. XGBoost tries 10 of its 108 settings to keep the search affordable, so its best setting is the best of a sample of its space, the same limitation the forest has. Its best settings and best mean CV F1 are in `outputs/tuning/classification_XGBClassifier.json` and in the table above, which quotes the refitted scores.

### Baseline vs tuned

Each model is refitted with its best settings and scored exactly like its baseline: same chronological folds, same pooled validation predictions, class 1 metrics. Both rows are in `outputs/results_classification.csv`.

| Model | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| LogisticRegression | baseline | 0.7236 | 0.5614 | 0.4494 | 0.4992 | 0.7467 | 0.5748 |
| LogisticRegression | tuned | 0.6798 | 0.4845 | 0.6936 | 0.5705 | 0.7537 | 0.5680 |
| DecisionTreeClassifier | baseline | 0.6689 | 0.4663 | 0.5536 | 0.5062 | 0.6367 | 0.3953 |
| DecisionTreeClassifier | tuned | 0.6796 | 0.4842 | 0.6948 | 0.5707 | 0.7564 | 0.5838 |
| RandomForestClassifier | baseline | 0.7560 | 0.6287 | 0.4987 | 0.5562 | 0.7862 | 0.6065 |
| RandomForestClassifier | tuned | 0.7315 | 0.5525 | 0.6537 | 0.5989 | 0.7845 | 0.6144 |
| XGBClassifier | baseline | 0.7510 | 0.6046 | 0.5433 | 0.5723 | 0.7725 | 0.6057 |
| XGBClassifier | tuned | 0.7632 | 0.6356 | 0.5332 | 0.5799 | 0.7832 | 0.6246 |

1. F1 improved for all four models: LogisticRegression 0.499 to 0.571, DecisionTree 0.506 to 0.571, RandomForest 0.556 to 0.599 and XGBoost 0.572 to 0.580.
2. For LogisticRegression and RandomForest the gain comes from recall, bought with lower precision and lower accuracy. `class_weight` = balanced moves the decision point toward predicting a cancellation, so those models catch more real cancellations and raise more false alarms. The forest's ROC-AUC barely moved (0.786 to 0.784), so it did not learn to separate the classes better; it only operates at a better point for F1.
3. The DecisionTree is the one that really improved: ROC-AUC rose from 0.637 to 0.756 and accuracy rose slightly (0.669 to 0.680). Limiting the tree with `min_samples_leaf` = 50 stopped it memorising the training bookings.
4. XGBoost is the strongest untuned model (F1 0.572, already above the tuned logistic regression and decision tree) and tuning added only 0.008, mostly precision. It is the only model of the four that is competitive with the forest on F1.
5. Selected model: the tuned RandomForestClassifier has the highest F1 (0.599), 0.019 ahead of the tuned XGBoost (0.580), and the highest ROC-AUC of the tuned rows (0.784, XGBoost 0.783). XGBoost is ahead on accuracy (0.763 against 0.732), precision (0.636 against 0.553) and PR-AUC (0.625 against 0.614), so the two are close and the fixed rule (highest tuned F1, `config.yaml`) is what decides. The forest still misses about a third of the cancellations (4,098 of 11,835 scored cancellations), so the hotel should treat its output as a risk ranking, not a certainty.
6. These tuned scores are slightly optimistic because the settings were chosen on the same folds; the held-out test set is only used once, at the end.

### Plots for the selected model

`python src/classification/plots.py` picks the tuned model with the best F1 (RandomForestClassifier) and draws three figures from its pooled validation predictions on the training set, using the same chronological folds as the table above. The test set is not used. In each figure the orange point is the model at the default 0.5 threshold.

| File | What it shows |
|---|---|
| `outputs/figures/classification_confusion_matrix.png` | Counts and row percentages: 65.4% of real cancellations are caught (7,737 of 11,835) and 23.4% of kept bookings are flagged by mistake (6,266 of 26,771). |
| `outputs/figures/classification_roc.png` | True positive rate against false positive rate, AUC 0.784, with the chance line for reference. |
| `outputs/figures/classification_pr.png` | Precision against recall, PR-AUC 0.614, with the no-skill line at the cancellation rate (0.307). |

The curves show that the threshold is a choice: moving along them trades missed cancellations against false alarms, and the 0.5 point is not necessarily the best one for the hotel.

## 8. Final model and saved artifact

- Selected model: the tuned row with the best F1 in `outputs/results_classification.csv`, which is `RandomForestClassifier` (F1 0.599), with the settings saved in `outputs/tuning/classification_RandomForestClassifier.json`. `selected_model()` in `tune.py` makes this choice, so rerunning the search can change the model without editing `train.py`. The next best tuned row is XGBoost at F1 0.580, so the rule picks the forest by 0.019 and no tie-break is needed; the forest also leads on ROC-AUC (0.784 against 0.783), while XGBoost leads on accuracy, precision and PR-AUC.
- `train()` in `src/classification/train.py` fits that pipeline (shared preprocessor plus model) on all 40,852 training rows and 25 input columns, then saves it with `joblib.dump(..., compress=3)` to `artifacts/classification.joblib`, the path set in `config.yaml`. It takes about 10 seconds and the file is about 16 MB. The test set is not opened; the single final evaluation on it belongs to `final_test.py`.
- How to use the artifact: `joblib.load("artifacts/classification.joblib")` gives a plain scikit-learn Pipeline. `predict_proba` on a DataFrame with the 25 training columns returns the cancellation probability in column 1, and the application compares it with the 0.5 threshold. `train()` returns the path, model name, settings, fit seconds and column list.
- The team commits `artifacts/classification.joblib` to the repository so the application runs from a fresh clone; `python src/classification/train.py` rebuilds it from the saved search results. The file is left out of the submission ZIP, as the brief asks.
- Checks run: the loaded file gives the same probabilities as a freshly fitted pipeline (largest difference 2e-16), and the columns have the same names and order as the data `fit_artifacts.py` uses.
- Limitation: the balanced class weights push the forest toward predicting cancellations (at the 0.5 threshold it flags 36.3% of the scored bookings while 30.7% really cancel), so the probability should be read as a risk score, not as the literal chance that the booking cancels.

## 9. Final test result

`src/evaluation/final_test.py` scored the deployed `artifacts/classification.joblib` on the locked test split (10,214 rows, 3,142 cancellations) at the 0.5 threshold. The settings and the model were fixed before this run, and nothing was changed after it. The numbers are in `outputs/final_test_results.csv`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| RandomForestClassifier (tuned) | 0.7820 | 0.6199 | 0.7530 | 0.6800 | 0.8645 | 0.7432 |

| | Predicted cancel | Predicted no cancel |
|---|---|---|
| Actual cancel | TP 2,366 | FN 776 |
| Actual no cancel | FP 1,451 | TN 5,621 |

1. On the test bookings the model catches 75.3% of the real cancellations (2,366 of 3,142) and flags 20.5% of the kept bookings by mistake (1,451 of 7,072).
2. Accuracy 0.782 is about 9 points above the "never cancels" rule, which would score 0.692 on this test set (7,072 of 10,214).
3. The test scores are higher than the chronological cross-validation (F1 0.599, ROC-AUC 0.784). The test split is random, so test bookings come from the same months as the training bookings, while every chronological fold predicts later bookings from earlier ones. Scoring the same tuned pipeline with shuffled stratified 5-fold cross-validation on the training set gives F1 0.676 and ROC-AUC 0.858, close to the test result, so the gap comes from the type of split, not from leakage.
4. For bookings in a future period, the chronological F1 of 0.599 is the more realistic estimate.
5. An earlier test run (F1 0.6804, ROC-AUC 0.8644) scored a build of the artifact that was fitted before the outlier caps were applied. The artifact was refitted on the capped training data that every cross-validation score uses, and the table above is for the model the application serves.
6. The test split has been scored three times in total, once per artifact build, because the candidate models were added and every artifact was refitted. The classification artifact did not change, so this run reproduced the previous numbers to the decimals shown (F1 0.6800, ROC-AUC 0.8645). The regression artifact did change and its row moved; the regression notes keep both builds side by side. No model, setting or threshold was chosen from any of the three runs.
