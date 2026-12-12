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

1. Accuracy vs the "never cancels" baseline: always predicting "no cancel" gives about 69.2% accuracy without learning anything. Our 75.6% beats it by about 6.4 points, so the model adds something, but accuracy alone hides how it behaves on cancellations.
2. Recall (0.432): the model catches only about 43% of the bookings that were really canceled; 7,139 cancellations are missed. This is the weak spot, because the hotel wants to know about cancellations before they happen so it can resell the room.
3. Precision (0.659): when the model says "will cancel", it is right about 66% of the time; 2,813 predictions are false alarms.
4. F1 (0.522) combines the two into one number for quick comparison. ROC-AUC of 0.795 shows the model ranks cancellations reasonably, so a lower decision threshold or a better model in Milestone 2 could trade precision for higher recall.

## 5. Leakage risks

Direct leakage: `ReservationStatus` and `ReservationStatusDate` are the answer itself in another form, so they were removed in `features.py` and must never return under any name. Timing leakage: `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` are recorded after the booking, and `BookingChanges` in particular correlates strongly with cancellation, so they are excluded. Target leakage: `IsCanceled` is kept in a separate file (`y_train.csv`) and is not in `X_train.csv`. Preprocessing leakage: the imputer, scaler and one-hot encoder sit inside the Pipeline, so they are fitted only on each fold's training rows. Guest-history leakage: `IsRepeatedGuest` and `PreviousCancellations` describe the guest's past, and with a random split the same guest can land in both train and validation; we do not fix this in Milestone 1 and record it as a known limitation, to be addressed with a time-based split in Milestone 2. Split leakage: `StratifiedKFold` keeps the cancellation rate near 30.8% in every fold. Another known limitation: the 99th-percentile outlier caps in `outliers.py` were computed on the whole training split before cross-validation, so validation rows influenced them slightly.

## 6. How to run

python src/classification/baseline.py