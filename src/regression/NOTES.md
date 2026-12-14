# NOTES - Regression (ADR)

Sections 1 to 6 record Milestone 1 (one untuned baseline). Sections 7 to 13 record Milestone 2 (three models, baseline and tuned). The prediction point and the column decisions in sections 1 and 2 apply to both.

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

## 7. Milestone 2 protocol

All Milestone 2 regression scores use the same evaluation, so every baseline and tuned score is directly comparable.

- Data: `data/X_train.csv` and `data/y_adr_train.csv` only (40,852 rows, 25 input columns after `DaysInWaitingList` is dropped). The test set was not opened.
- Folds: 5 chronological folds from the team's `src/tuning/search.py` (`TimeSeriesSplit` over booking dates, where booking date = arrival date minus `LeadTime`). Each fold trains on earlier bookings and validates on later ones.
- Scores: MAE, MSE, RMSE and R2 from the shared `regression_metrics`, computed once on all validation predictions together (38,606 rows; the earliest block is never a validation row in a time split).
- Recording: every row is written with the shared `log_result` into `outputs/results_regression.csv`, with the settings used and the total training time over the 5 folds.
- Why the folds changed from Milestone 1: shuffled folds let a model learn from bookings made after the ones it is scored on, including a guest's later bookings. Chronological folds always predict later bookings from earlier ones, which is what the hotel does in practice. They are stricter, so LinearRegression's MAE rises from 19.05 (Milestone 1, shuffled) to 22.28 (Milestone 2, chronological) with the same model.

## 8. Models and search spaces

The models are the three listed for regression in `config.yaml`, each inside a Pipeline with the shared `build_preprocessor`. Tuning uses the team's `run_search` (`RandomizedSearchCV` on the same chronological folds, `random_state` 42), optimising `neg_mean_absolute_error`, the selection metric set in `config.yaml`.

| Model | Baseline settings | Search space | Settings tried |
|---|---|---|---|
| LinearRegression | defaults | `fit_intercept` [True, False], `positive` [True, False] | 4 (all) |
| DecisionTreeRegressor | defaults, `random_state` 42 | `max_depth` [6, 8, 10, 12, 15, 20, None], `min_samples_leaf` [1, 5, 10, 20, 50], `min_samples_split` [2, 10, 20], `max_features` [0.5, 1.0] | 25 of 210 |
| RandomForestRegressor | defaults (100 trees), `random_state` 42 | `n_estimators` [100, 200, 300], `max_depth` [10, 15, 20, None], `min_samples_leaf` [1, 2, 5], `max_features` [0.3, 0.5, "sqrt", 1.0] | 12 of 144 |

`criterion="absolute_error"` was tried for the decision tree and removed: on 40,852 rows a single search did not finish in 10 minutes, so it does not fit the team's time budget.

Full search results, including the score of every setting tried, are in `outputs/tuning/regression_<model>.json`.

## 9. Results: baseline vs tuned

| Model | Stage | MAE | RMSE | R2 | Training time (s, 5 folds) |
|---|---|---|---|---|---|
| LinearRegression | baseline | 22.28 | 39.37 | 0.325 | 0.5 |
| LinearRegression | tuned | 22.28 | 39.37 | 0.325 | 0.7 |
| DecisionTreeRegressor | baseline | 24.11 | 43.75 | 0.167 | 1.4 |
| DecisionTreeRegressor | tuned | 21.02 | 40.24 | 0.295 | 0.7 |
| RandomForestRegressor | baseline | 19.31 | 39.60 | 0.317 | 22.9 |
| RandomForestRegressor | tuned | 18.62 | 37.42 | 0.390 | 12.9 |

- LinearRegression: tuning found that the default settings were already best, so the tuned row equals the baseline.
- DecisionTreeRegressor: tuning helped most (MAE 24.11 to 21.02). The default tree grows until every leaf is pure and memorises the training rows; limiting depth to 20 and requiring 10 rows per leaf stops that.
- RandomForestRegressor: best in both stages. Tuning lowered MAE by 0.69 and raised R2 from 0.317 to 0.390, and training was faster because each split considers half the columns (`max_features` 0.5).
- The `best_score_` inside each tuning JSON is the mean of the five fold MAEs (for example 18.73 for the random forest), while the table scores all validation rows together. The ranking is the same in both.

Training times depend on the computer and will differ between runs.

Reproducibility: all scores use a fixed seed (42) and pinned library versions. The tuned RandomForestRegressor's scores can still differ by about 0.01 between computers (for example MAE 18.62 or 18.63, R2 0.390 or 0.389). With `max_features` 0.5, each split chooses among a random half of the columns, and tiny floating-point differences between machines can change which of two nearly equal splits is taken. The best settings and the selected model stay the same. The other five rows stayed identical to the decimals shown.

## 10. Model selection

Selected model: **RandomForestRegressor, tuned** (`n_estimators` 100, `max_depth` None, `min_samples_leaf` 1, `max_features` 0.5).

- Criterion: lowest tuned MAE on the chronological cross-validation, as set in `config.yaml` (`selection.metric: mae`, `direction: minimize`).
- It also has the lowest RMSE and the highest R2, so the choice does not depend on which metric is used.
- `src/regression/train.py` fits this pipeline on all 40,852 training rows and saves it as `artifacts/regression.joblib` (scikit-learn Pipeline: shared preprocessor + model). The team commits the fitted artifacts so the app runs from a fresh clone; `python src/regression/train.py` rebuilds it.

### Final test result

The selected model was scored once on the locked test split (10,214 rows) by the team's `src/evaluation/final_test.py`; the result is in `outputs/final_test_results.csv`.

| Model | Test rows | MAE | RMSE | R2 |
|---|---|---|---|---|
| RandomForestRegressor (tuned) | 10,214 | 10.62 | 22.12 | 0.690 |

- The test scores are much better than the chronological cross-validation (MAE 18.62, R2 0.390). The test split is random, so test bookings come from the same months as the training bookings, while chronological validation always predicts later months. Scoring the same model with shuffled 5-fold cross-validation on the training set gives MAE 10.69, which matches the test MAE, so the gap comes from the split type, not from leakage.
- The test RMSE (22.12) is lower than the shuffled cross-validation RMSE (32.12) because the most extreme prices, up to 5,400, fall in the training split.
- For future bookings, the chronological MAE of 18.62 is the more realistic estimate; the test MAE of 10.62 measures accuracy on bookings from the same period as the training data.
- The committed artifact was fitted on the training features without the outlier caps (`outlier_policy` uncapped in the results file); fitting on the capped features instead gives practically the same test scores (MAE 10.64, R2 0.691).

## 11. Figures

Both figures use the selected model's chronological validation predictions, training set only.

- `outputs/figures/regression_predicted_vs_actual.png`: points follow the diagonal, so the model has learned the main price pattern; the spread around the line is the MAE of 18.62. The 351 bookings above an ADR of 244 are outside the view and the figure says so.
- `outputs/figures/regression_residuals.png`: the median residual (actual minus predicted) is +8.72, so the model tends to predict slightly too low. Prices rise over time in this data, and tree models cannot predict values beyond those they were trained on, so a model trained on earlier bookings lags behind later prices. This is the main error pattern to address next.

## 12. Milestone 2 leakage update

- Fixed: inside cross-validation, a model is never trained on bookings made after the ones it is scored on. A repeat guest can still appear in both parts, but only the realistic way round: their earlier bookings (and `IsRepeatedGuest`, `PreviousCancellations`) help predict their later ones, never the reverse.
- Unchanged and still in place: `ADR` is only the target; `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` stay out; the preprocessor is fitted inside each fold; the tuning search uses training rows only, so the test set plays no part in choosing settings or the model.
- Remaining limitations: the outlier caps from `outliers.py` are still computed on the whole training split before cross-validation (very small effect, `ADR` is never capped); the train/test split itself is still random, so the final test score (MAE 10.62) is optimistic for future bookings; section 10 explains the gap.

## 13. How to run (Milestone 2)

From the repo root, after the four data scripts:

```
python src/regression/baseline.py
python src/regression/tune.py
python src/regression/plots.py
python src/regression/train.py
```

`baseline.py` and `tune.py` write `outputs/results_regression.csv` and `outputs/tuning/regression_<model>.json`; `plots.py` writes the two figures; `train.py` writes `artifacts/regression.joblib`.
