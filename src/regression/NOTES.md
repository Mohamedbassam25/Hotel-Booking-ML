# NOTES - Regression (ADR)

## 1. Prediction point
We predict at booking confirmation; anything unknown then is excluded.

Why this point: the nightly price is agreed when the booking is confirmed, so a useful prediction can only use the booking details and the guest's history known at that moment.

## 2. Column decisions

| Column | Decision | Reason |
|---|---|---|
| ADR | target | this is what we predict, never an input; stored alone in `data/y_adr_train.csv` |
| LeadTime | in | days between booking and arrival, known at booking because the arrival date is set |
| ArrivalDateYear | in | arrival year is known at booking; kept as a simple price-level signal, see note below |
| ArrivalDateWeekNumber | in | arrival week is known at booking |
| ArrivalDateDayOfMonth | in | arrival day is known at booking |
| ArrivalMonth | in | arrival month (as a number) is known at booking and drives season prices |
| StaysInWeekendNights | in | weekend nights booked, part of the reservation |
| StaysInWeekNights | in | week nights booked, part of the reservation |
| Adults | in | number of adults on the booking |
| Children | in | number of children on the booking |
| Babies | in | number of babies on the booking |
| Meal | in | meal plan chosen, part of the booking agreement |
| MarketSegment | in | market segment (Online TA, Groups, Direct...) is known at booking |
| DistributionChannel | in | booking channel is known at booking |
| IsRepeatedGuest | in | past guest history, already known at booking |
| PreviousCancellations | in | past guest history, already known at booking |
| PreviousBookingsNotCanceled | in | past guest history, already known at booking |
| ReservedRoomType | in | room type reserved, known at booking |
| CustomerType | in | Transient / Group / Contract, known at booking |
| RequiredCarParkingSpaces | in | requested at booking |
| TotalOfSpecialRequests | in | special requests recorded at booking |
| TotalNights | in | derived from the two night columns, both known at booking |
| TotalGuests | in | derived from adults, children and babies |
| IsFamily | in | derived: children or babies on the booking |
| HasAgent | in | derived from Agent: booking came through an agent or OTA |
| CountryGroup | in | guest country grouped (top 10 + Other), known at booking |
| DaysInWaitingList | out | waiting days happen after the booking, unknown at confirmation |
| BookingChanges | out | changes happen after the booking; already removed in `features.py`, the script drops it if it ever returns |
| AssignedRoomType | out | assigned at check-in, not at booking; already removed in `features.py`, the script drops it if it ever returns |
| DepositType | not present | dropped in `features.py`: near-constant after dedupe (98.3% No Deposit) and measured no gain on ADR; not leakage for regression |
| IsCanceled | not present | classification target, kept out of `X_train.csv`; it is the booking outcome, not known at booking |
| ReservationStatus | not present | booking outcome (Canceled / Check-Out / No-Show), removed in `features.py` |
| ReservationStatusDate | not present | date the outcome was recorded, removed in `features.py` |

Note on ArrivalDateYear: the data covers only a few years, so the model can learn "this year was expensive" instead of the real price drivers. I keep it because prices rise year to year in this data and the year is known at booking, but I record that it does not generalise to years outside the data.

## 3. Baseline result
- Model: LinearRegression with default settings, inside a Pipeline with `build_preprocessor(X)`
- Inputs: 25 columns of `X_train.csv` (DaysInWaitingList dropped)
- MAE: 19.05
- RMSE: 36.44
- R2: 0.411
- Metrics: computed by `regression_metrics` from `src/evaluation/metrics.py` (shared team module)
- Method: 5-fold cross-validation (KFold, shuffle, random_state 42) on the training set only, out-of-fold predictions from `cross_val_predict`; the test set was not opened

## 4. Interpretation
1. R2 = 0.411: the model explains about 41% of the variance in the nightly price; the other 59% is not captured by a straight-line fit on these columns.
2. MAE = 19.05: on average the prediction is about 19 per night away from the real price, against a mean ADR of about 114 in training.
3. RMSE (36.44) is almost twice the MAE (19.05), so a small number of large errors pull the average up; ADR is not capped and reaches 5,400 in training, and those extreme prices are where the model misses most.
4. Biggest error sources: price does not move linearly with season, lead time or room type, the categorical columns become many one-hot columns that each get one fixed weight, and price drivers such as room availability and demand on the day are not in the data at all.

## 5. Leakage risks
Leakage here means a column enters the model that is not known at booking confirmation, so the score looks better than the model really is. First, post-booking columns: `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` are recorded after confirmation and relate to price, so all three are kept out of X (`DaysInWaitingList` is dropped in `baseline.py`, the other two are already removed in `features.py`). Second, the target itself: if `ADR` stayed in X the R2 would be 1.0 with nothing learned, so `split.py` moves it to `y_adr_train.csv` and it never appears in `X_train.csv`. Third, preprocessing: fitting the imputer and scaler on all data before splitting leaks fold information, so `build_preprocessor` sits inside the Pipeline and is fitted inside each CV fold on the training part only. Fourth, outcome columns: `IsCanceled`, `ReservationStatus` and `ReservationStatusDate` describe what happened to the booking and must never come back into X. Fifth, outlier caps: `outliers.py` computes the 99th-percentile caps on the whole training set before cross-validation, so each validation fold slightly shaped the caps on a few input columns (not on `ADR`, which is never capped); the effect is very small and it is recorded as a known limitation. Sixth, train/test overlap and guest history: the split is random, so near-duplicate rows and the same guest (`IsRepeatedGuest`, `PreviousCancellations`) can sit in both sets; this is a known limitation for Milestone 1, and the test set is not touched at all here.

## 6. How to run
python src/regression/baseline.py
