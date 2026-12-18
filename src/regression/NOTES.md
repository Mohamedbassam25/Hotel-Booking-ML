# NOTES - Regression (ADR)

Sections 1 to 6 record Milestone 1 (one untuned baseline). Sections 7 to 13 record Milestone 2 (four models, baseline and tuned). The prediction point and the column decisions in sections 1 and 2 apply to both.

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
Leakage here means a column enters the model that is not known at booking confirmation, so the score looks better than the model really is. First, post-booking columns: `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` are recorded after confirmation and relate to price, so all three are kept out of X (`DaysInWaitingList` is dropped in `models.py`, the other two are already removed in `features.py`). Second, the target itself: if `ADR` stayed in X the R2 would be 1.0 with nothing learned, so `split.py` moves it to `y_adr_train.csv` and it never appears in `X_train.csv`. Third, preprocessing: fitting the imputer and scaler on all data before splitting leaks fold information, so `build_preprocessor` sits inside the Pipeline and is fitted inside each CV fold on the training part only. Fourth, outcome columns: `IsCanceled`, `ReservationStatus` and `ReservationStatusDate` describe what happened to the booking and must never come back into X. Fifth, outlier caps: `outliers.py` computes the 99th-percentile caps on the whole training set before cross-validation, so each validation fold slightly shaped the caps on a few input columns (not on `ADR`, which is never capped); the effect is very small and it is recorded as a known limitation. Sixth, train/test overlap and guest history: the split is random, so near-duplicate rows and the same guest (`IsRepeatedGuest`, `PreviousCancellations`) can sit in both sets; this is a known limitation for Milestone 1, and the test set is not touched at all here.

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

The models are the four listed for regression in `config.yaml`, each inside a Pipeline with the shared `build_preprocessor`. Tuning uses the team's `run_search` (`RandomizedSearchCV` on the same chronological folds, `random_state` 42), optimising `neg_mean_absolute_error`, the selection metric set in `config.yaml`.

| Model | Baseline settings | Search space | Settings tried |
|---|---|---|---|
| LinearRegression | defaults | `fit_intercept` [True, False], `positive` [True, False] | 4 (all) |
| DecisionTreeRegressor | defaults, `random_state` 42 | `max_depth` [6, 8, 10, 12, 15, 20, None], `min_samples_leaf` [1, 5, 10, 20, 50], `min_samples_split` [2, 10, 20], `max_features` [0.5, 1.0] | 25 of 210 |
| RandomForestRegressor | defaults (100 trees), `random_state` 42 | `n_estimators` [100, 200, 300], `max_depth` [10, 15, 20, None], `min_samples_leaf` [1, 2, 5], `max_features` [0.3, 0.5, "sqrt", 1.0] | 12 of 144 |
| XGBRegressor | defaults (100 trees, depth 6, learning rate 0.3), `random_state` 42 | `n_estimators` [100, 200, 400], `max_depth` [3, 4, 6, 8], `learning_rate` [0.03, 0.05, 0.1], `subsample` [0.8, 1.0], `min_child_weight` [1, 5] | 10 of 144 |

Two things about this table:

- `criterion="absolute_error"` was tried for the decision tree and removed: on 40,852 rows a single search did not finish in 10 minutes, so it does not fit the team's time budget.
- The boosted trees try fewer settings than the decision tree and the forest (10 instead of 25 and 12) because one fit of them costs seconds rather than a fraction of one. Their best setting is therefore the best of a sample of their space, which is already recorded as a limitation for the forest.

Full search results, including the score of every setting tried, are in `outputs/tuning/regression_<model>.json`.

## 9. Results: baseline vs tuned

| Model | Stage | MAE | RMSE | R2 | Training time (s, 5 folds) |
|---|---|---|---|---|---|
| LinearRegression | baseline | 22.28 | 39.37 | 0.325 | 0.5 |
| LinearRegression | tuned | 22.28 | 39.37 | 0.325 | 0.5 |
| DecisionTreeRegressor | baseline | 24.11 | 43.75 | 0.167 | 1.0 |
| DecisionTreeRegressor | tuned | 21.02 | 40.24 | 0.295 | 0.8 |
| RandomForestRegressor | baseline | 19.31 | 39.60 | 0.317 | 48.5 |
| RandomForestRegressor | tuned | 18.62 | 37.42 | 0.390 | 27.1 |
| XGBRegressor | baseline | 18.20 | 41.93 | 0.234 | 1.5 |
| XGBRegressor | tuned | 17.91 | 38.20 | 0.365 | 4.9 |

- LinearRegression: tuning found that the default settings were already best, so the tuned row equals the baseline.
- DecisionTreeRegressor: tuning helped most (MAE 24.11 to 21.02). The default tree grows until every leaf is pure and memorises the training rows; limiting depth to 20 and requiring 10 rows per leaf stops that.
- RandomForestRegressor: best of the original three. Tuning lowered MAE by 0.69 and raised R2 from 0.317 to 0.390, and training was faster because each split considers half the columns (`max_features` 0.5).
- XGBRegressor: the lowest MAE of the eight rows (17.91). Its untuned baseline already has the lowest MAE of the four baselines (18.20, ahead of the tuned forest's 18.62), but a poor RMSE (41.93) and R2 (0.234): the 100 default shallow trees miss the expensive bookings badly. Tuning (400 trees, depth 6, learning rate 0.05, subsample 0.8, 5 rows per leaf) cuts the RMSE by 3.73 and lifts R2 to 0.365, so the search earns its place on the metric that punishes the large misses even though MAE moves only 0.29.
- The gap to the next row is wide: the boosted model is 0.72 MAE ahead of the tuned forest, so the choice does not depend on the tie-break in section 10. It is not ahead on everything: the forest still has the lower RMSE (37.42 against 38.20) and the higher R2 (0.390 against 0.365), which is recorded here and in the report rather than hidden.
- The `best_score_` inside each tuning JSON is the mean of the five fold scores (for example 18.73 for the random forest), while the table scores all validation rows together. The ranking is the same in both.

Training times depend on the computer and will differ between runs.

Reproducibility: all scores use a fixed seed (42) and pinned library versions. The tuned RandomForestRegressor's scores can still differ by about 0.01 between computers (for example MAE 18.62 or 18.63, R2 0.390 or 0.389). With `max_features` 0.5, each split chooses among a random half of the columns, and tiny floating-point differences between machines can change which of two nearly equal splits is taken. The other rows reproduced to the decimals shown when this table was rebuilt. XGBoost is deterministic for a fixed seed and library version, but it samples rows (`subsample` 0.8) and trains in parallel, so a different xgboost build can move its scores in the last decimal.

## 10. Model selection

Selected model: **XGBRegressor, tuned** (400 trees, depth 6, learning rate 0.05, subsample 0.8, `min_child_weight` 5).

- Criterion, as set in `config.yaml` (`selection.metric: mae`, `direction: minimize`).
- It wins on MAE outright: 17.905 against 18.621 for the tuned random forest, 0.72 apart.
- It does not win on everything: the forest has the lower RMSE (37.421 against 38.202) and the higher R2 (0.390 against 0.365). The rule in `config.yaml` ranks on MAE first, so the boosted model is the one deployed; both numbers are recorded here rather than explained away, and the test split was not consulted to revisit the choice.
- `config.yaml` also records a tie-break for rows within 0.05 MAE of the best: RMSE decides, and a tie on both metrics goes to a model that trains deterministically. `ranked_tuned` in `models.py` applies it. No tuned row is within 0.05 MAE of XGBRegressor, so the tie-break is not used, and `STOCHASTIC_MODELS` is empty because all four models train deterministically for a fixed seed.
- What is honest to say about the boosted model: it has the lowest average error of the four and it is the cheapest to fit by a wide margin (4.9 s over the five folds against 27.1 s for the forest), but its R2 stays below the forest's, and its residuals show why: the median residual is +5.85 and 63% of the validation bookings are under-predicted (section 11).
- `src/regression/train.py` fits this pipeline on all 40,852 training rows and saves it as `artifacts/regression.joblib` (scikit-learn Pipeline: shared preprocessor + model), and prints the selection line above, so the deployed artifact and this section cannot drift apart. The team commits the fitted artifacts so the app runs from a fresh clone; `python src/regression/train.py` rebuilds it.

### Final test result

The selected model is scored on the locked test split (10,214 rows) by the team's `src/evaluation/final_test.py`; the result is in `outputs/final_test_results.csv`.

| Model | Test rows | MAE | RMSE | R2 |
|---|---|---|---|---|
| XGBRegressor (tuned) | 10,214 | 11.99 | 19.74 | 0.753 |

- The test MAE (11.99) is much lower than the chronological MAE (17.91) because the team's train/test split is random, so the test bookings come from the same period as the training bookings. Shuffled 5-fold CV on the training split gives a similar MAE (11.83), so the test score is what a random split predicts.
- The test RMSE is lower than the cross-validation RMSE because the most extreme prices, up to 5,400, fall in the training split.
- For future bookings, the chronological MAE (17.91) is the more realistic estimate; the test MAE measures accuracy on bookings from the same period as the training data.
- No model, setting or threshold was chosen from the test score.

## 11. Figures

Both figures use the selected model's chronological validation predictions, training set only.

- `outputs/figures/regression_predicted_vs_actual.png`: points follow the diagonal, so the model has learned the main price pattern; the spread around the line is the MAE of 17.91. 327 points whose actual or predicted ADR is above 254 are outside the view, and the figure says so.
- `outputs/figures/regression_residuals.png`: the median residual (actual minus predicted) is +5.85, so the ensemble still leans low, and 63% of the bookings are under-predicted. Its largest prediction is 892.55, because boosting sums many small steps rather than reading one leaf. The tuned random forest had a median residual of +8.72; the boosted model is less biased but its R2 (0.365) still trails the forest's (0.390), because the very expensive bookings are where it misses most.

## 12. Milestone 2 leakage update

- Fixed: inside cross-validation, a model is never trained on bookings made after the ones it is scored on. A repeat guest can still appear in both parts, but only the realistic way round: their earlier bookings (and `IsRepeatedGuest`, `PreviousCancellations`) help predict their later ones, never the reverse.
- Unchanged and still in place: `ADR` is only the target; `BookingChanges`, `DaysInWaitingList` and `AssignedRoomType` stay out; the preprocessor is fitted inside each fold; the tuning search uses training rows only, so the test set plays no part in choosing settings or the model.
- Remaining limitations, both from shared team steps used by every task: the team's shared `outliers.py` step computes the outlier caps on the whole training split before cross-validation (very small effect, `ADR` is never capped); the team's shared random train/test split in `split.py` means the final test score (MAE 11.99) is optimistic for future bookings; section 10 explains the gap.

## 13. How to run (Milestone 2)

From the repo root, after the four data scripts:

```
python src/regression/baseline.py
python src/regression/tune.py
python src/regression/plots.py
python src/regression/train.py
```

`baseline.py` and `tune.py` write `outputs/results_regression.csv` and `outputs/tuning/regression_<model>.json`; `plots.py` writes the two figures; `train.py` writes `artifacts/regression.joblib`.
