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
| BookingChanges | out | amendments happen after the booking and correlate strongly with the outcome |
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

Three untuned models, each inside a Pipeline with `build_preprocessor`: `LogisticRegression(max_iter=1000)`, `DecisionTreeClassifier(random_state=42)` and `RandomForestClassifier(random_state=42)`. Every other setting is the scikit-learn default; `max_iter` is raised only so the solver converges on the one-hot columns, and `n_jobs=-1` only speeds up the forest. None of this is tuning.

- Method: chronological 5-fold (booking date) on the training set only (40,852 rows, 25 input columns). Each fold trains on earlier bookings and validates on the next block of later bookings, the same folds that `run_search` uses for tuning. The test set was not opened.
- Scored rows: 38,606 of 40,852. The first block of bookings is only ever training data, so it is never scored. The cancellation rate among the scored rows is 30.7%.
- All class metrics are for the cancellation class (1), computed on the pooled validation predictions.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Fit seconds |
|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.7236 | 0.5614 | 0.4495 | 0.4993 | 0.7467 | 0.5748 | 1.0 |
| DecisionTreeClassifier | 0.6689 | 0.4663 | 0.5536 | 0.5062 | 0.6367 | 0.3953 | 0.8 |
| RandomForestClassifier | 0.7560 | 0.6287 | 0.4987 | 0.5562 | 0.7862 | 0.6065 | 1.5 |

| Model | TP | FN | FP | TN |
|---|---|---|---|---|
| LogisticRegression | 5320 | 6515 | 4156 | 22615 |
| DecisionTreeClassifier | 6552 | 5283 | 7498 | 19273 |
| RandomForestClassifier | 5902 | 5933 | 3485 | 23286 |

## 4. Interpretation

1. Accuracy vs the "never cancels" baseline: always predicting "no cancel" gives 69.3% accuracy on the scored rows without learning anything. RandomForest (75.6%) beats it by about 6 points and LogisticRegression (72.4%) by about 3, but the untuned DecisionTree (66.9%) is below it. Accuracy alone hides how each model behaves on cancellations.
2. Recall: no model catches more than 55% of the real cancellations. DecisionTree has the highest recall (0.554) but pays for it with the lowest precision (0.466, 7,498 false alarms). RandomForest still misses 5,933 cancellations (recall 0.499) and LogisticRegression 6,515 (recall 0.450). Missed cancellations are the costly error, because the hotel wants to know before they happen so it can resell the room.
3. Precision: RandomForest is right 62.9% of the time when it says "will cancel", LogisticRegression 56.1%, DecisionTree 46.6%.
4. F1 and ranking quality: RandomForest is best on F1 (0.556), ahead of DecisionTree (0.506) and LogisticRegression (0.499), and on ROC-AUC (0.786 vs 0.747 and 0.637). The default DecisionTree is fully grown, so it memorises the training bookings; its ROC-AUC and PR-AUC (0.395) are the weakest. All three are untuned, so Milestone 2 tuning should move these numbers, and a lower decision threshold could trade precision for recall.
5. Compared with Milestone 1: the same LogisticRegression scored F1 0.522 and ROC-AUC 0.795 under shuffled stratified folds, and scores 0.499 and 0.747 under chronological folds. The time-ordered check is stricter, because every validation booking is later than the bookings the model trained on. We treat the chronological numbers as the reference.

## 5. Leakage risks

Direct leakage: ReservationStatus and ReservationStatusDate are the answer itself in another form, so they were removed in features.py and must never return under any name. Timing leakage: BookingChanges, DaysInWaitingList and AssignedRoomType are recorded after the booking, and BookingChanges in particular correlates strongly with cancellation, so they are excluded. Target leakage: IsCanceled is kept in a separate file (y_train.csv) and is not in X_train.csv. Preprocessing leakage: the imputer, scaler and one-hot encoder sit inside the Pipeline, so they are fitted only on each fold's training rows. Guest-history leakage: IsRepeatedGuest and PreviousCancellations describe the guest's past, and with a random split the same guest can land in both train and validation. In Milestone 2 the baselines use chronological folds, so validation bookings always come after training bookings; this removes the look-ahead but not repeat guests, because one guest can still appear on both sides of a fold. Split leakage: folds are built with TimeSeriesSplit on the booking date (arrival date minus LeadTime), the same folds run_search uses, so baseline and tuned scores are comparable; the cancellation rate is not forced equal across folds (30.7% among the scored rows, 30.8% overall). Another known limitation: the 99th-percentile outlier caps in outliers.py were computed on the whole training split before cross-validation, so validation rows influenced them slightly.

## 6. How to run

python src/classification/baseline.py 
python src/classification/tune.py

baseline.py writes the three baseline rows to outputs/results_classification.csv (re-running replaces them) and refreshes Section 3 of this file. tune.py runs the searches in Section 7 and writes outputs/tuning/classification_<model>.json; the search for the forest takes about 2.5 minutes.

## 7. Hyperparameter search

- Optimisation metric: F1 of the cancellation class (`scoring="f1"`, set in `config.yaml`), maximised.
- Method: `RandomizedSearchCV` through `run_search`, with the same chronological 5-fold split as the baselines and `random_state=42`. The preprocessor is inside the pipeline, so it is refitted on each fold's training rows. The test set is not used.
- Each search space is saved with its results in `outputs/tuning/classification_<model>.json`.

| Model | Search space | Settings tried | Best settings | Best mean CV F1 |
|---|---|---|---|---|
| LogisticRegression | `C` in {0.001, 0.01, 0.1, 1, 10, 100}; `class_weight` in {None, balanced} | 12 (all) | `C` = 0.01, `class_weight` = balanced | 0.5568 |
| DecisionTreeClassifier | `max_depth` in {3, 5, 8, 12, 20, None}; `min_samples_leaf` in {1, 5, 20, 50}; `min_samples_split` in {2, 10, 30}; `criterion` in {gini, entropy}; `class_weight` in {None, balanced} | 25 of 288 | `max_depth` = None, `min_samples_leaf` = 50, `min_samples_split` = 10, `criterion` = entropy, `class_weight` = balanced | 0.5425 |
| RandomForestClassifier | `n_estimators` in {100, 200, 300}; `max_depth` in {8, 12, 16, None}; `min_samples_leaf` in {1, 3, 5, 10, 20}; `max_features` in {sqrt, 0.5}; `class_weight` in {None, balanced} | 12 of 240 | `n_estimators` = 300, `max_depth` = 16, `min_samples_leaf` = 10, `max_features` = 0.5, `class_weight` = balanced | 0.5619 |

The best mean CV F1 is the average of the five per-fold scores during the search, so it is not the same number as the pooled F1 in the results table. `class_weight` = balanced won for all three models, which trades precision for recall on the 31% cancellation class. The first run picked the edge of two grids (`C` = 0.01 and `min_samples_leaf` = 10), so both grids were widened by one value; the best settings stayed inside the grid, which means the grid is wide enough. The forest search tried only 12 of 240 combinations to keep it affordable, so the best forest is the best of a sample, not a guaranteed optimum.