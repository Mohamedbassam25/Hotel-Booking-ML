# NOTES - Preprocessing

## 1. Prediction point
We predict at booking confirmation; anything unknown at that moment is excluded.

## 2. Data understanding
- 79,330 rows x 31 columns.
- Missing: Children 4, Country 24.
- 25,902 exact duplicate rows in the raw file.
- Company 95% missing, Agent 224 distinct values, Country 166 distinct values.
- 167 rows with no guests and 1,208 rows with ADR <= 0 in the raw file; 1,071 of those ADR rows remain after the no-guest rows are removed.

## 3. Cleaning decisions
| Decision | What | Why |
| --- | --- | --- |
| Drop Company | whole column | 95% missing |
| Agent to HasAgent | 224 values to 0/1 | too many categories to model stably |
| Country to CountryGroup | 166 values to 11 | top 10 kept, rest Other |
| Drop no-guest rows | 167 rows | not a real booking |
| Drop ADR <= 0 | 1,071 rows (after the no-guest drop) | impossible price |
| Strip whitespace | all text columns | values arrived padded |
| "NULL" to missing | Agent, Company | the word NULL was stored as text |

Duplicates are not dropped in cleaning. They are dropped in `features.py`, after the
feature columns exist: the outcome bookkeeping fields (`ReservationStatus`,
`ReservationStatusDate`) and `AssignedRoomType` are removed first, then duplicates are
dropped on every remaining column except `IsCanceled`: 27,026 duplicate feature rows
removed, 78,092 rows to 51,066. The cancel rate falls from 42.2% to 30.8%.
`BookingChanges` and `DepositType` are dropped after the dedupe, so the duplicate key
stays the booking attributes. `IsCanceled` is not part of the duplicate key, so rows that
share every feature are kept once, with the outcome of the first row in file order. This
matters for 200 feature patterns (1,675 rows) that appear with both outcomes: each keeps
one row and one label. It is a known limitation: the alternative, keeping both labels for
identical inputs, would put contradictory copies of the same booking into the data.

## 4. Missing values
| Column | Filled with | Why |
| --- | --- | --- |
| Children | 0 | most bookings have no children |
| Country | Unknown | keeps the row without inventing a country |
| Agent | Unknown | keeps the row; the column is then dropped and only HasAgent survives |

## 5. Derived features
| Feature | From | Why |
| --- | --- | --- |
| ArrivalMonth | ArrivalDateMonth | month name is not a number |
| TotalNights | weekend + week nights | one length signal |
| TotalGuests | adults + children + babies | one party-size signal |
| IsFamily | children + babies > 0 | separates family bookings |
| HasAgent | Agent not Unknown | keeps the signal without 224 columns |
| CountryGroup | Country | groups rare countries |

## 6. Train/test split
80/20, stratified on IsCanceled, random_state 42, on the deduplicated feature table.
40,852 train, 10,214 test, 30.8% cancel in both. ADR leaves X here and is saved as the
regression target (`data/y_adr_train.csv`, `data/y_adr_test.csv`), split alongside the
rows so it stays aligned.

## 7. Outliers
Capped at the train 99th percentile, no rows dropped. LeadTime 336 (was 629),
StaysInWeekNights 7 (25), StaysInWeekendNights 3 (10), PreviousCancellations 1 (21),
PreviousBookingsNotCanceled 4 (72), DaysInWaitingList 17 (391).
Quantiles computed from train only. ADR is not capped: it is the regression target and
keeps its full range (1 to 5,400). The six caps are also written to `data/outlier_caps.json`;
`src/inference/fit_artifacts.py` copies the five that are model inputs into
`artifacts/metadata.json`, and `src/inference/predict.py` clips a new booking at the same
limits, so a booking typed in the application is prepared exactly like a training row.
`TotalNights` is built in `features.py` before capping, so it keeps its raw value (up to 34)
in training, and inference builds it from the raw nights before clipping as well.

## 8. Pipeline
build_preprocessor(X): 20 numeric columns median impute + StandardScaler; 6 categorical
columns most-frequent impute + OneHotEncoder(handle_unknown="ignore"). 59 features out.
Fit on train, transform on test. Every model goes inside a Pipeline with this
preprocessor, and cross-validation runs on the Pipeline, so imputation, scaling and
encoding are fitted inside each fold.

## 9. Leakage audit
- IsCanceled is not in X.
- ReservationStatus and ReservationStatusDate removed; AssignedRoomType removed (only known at check-in).
- BookingChanges removed: it is recorded after the booking is confirmed, so it is not available at the stated prediction point. DepositType removed: in H2_clean 12,868 rows are Non Refund and 99.81% of them were cancelled; on the deduplicated table 829 rows at 97.10%, and in train 665 at 97.44%. A non-refundable deposit should make a booking less likely to be cancelled, not almost certain to be, so the value behaves like an outcome record rather than a booking-time condition, and it would let the classifier read the label almost directly. Both are dropped after dedupe, so the duplicate key stays the booking attributes.
- Highest absolute correlation with the target 0.195 (LeadTime).
- No constant columns.
- 351 feature rows appear in both train and test, covering 362 test rows: 326 carry the same label as their twin in train and 36 carry the opposite label. The 36 are 0.35% of the test set and form an irreducible error floor, since identical inputs cannot be separated. The overlap has three sources: 191 of the 347 pairs differ only in ADR, which is out of X as the regression target; 156 differ only in BookingChanges or DepositType, dropped after dedupe; and capping adds the last 4. Not target leakage, but the audit counts them.
- ADR must be dropped from X for the regression task; it is, and it is saved as the target.
- Remaining risk: the split is random, so the same guest can appear in several bookings. IsRepeatedGuest and PreviousCancellations come from guest history, so part of a guest's history sits in train and part in test (temporal leakage).
- CountryGroup keeps the 10 most frequent countries. They are counted in `features.py` before the split, so `audit.py` rebuilds the feature table, splits it exactly like `split.py` and recounts on the training rows only: the same 10 countries come out (PRT, FRA, GBR, DEU, ESP, ITA, BEL, BRA, NLD, USA), so the grouping carries no information from the test rows.
- `audit.py` also searches every Python file in `src/`, `tests/` and `main.py` for the test file names. Only `split.py`, `outliers.py`, `audit.py`, the self-check at the bottom of `pipeline.py` and `src/evaluation/final_test.py` name them.

- `ArrivalDateWeekNumber` in H2 is not the ISO week: weeks start on Sunday and week 1 is the week that holds 1 January (for example 16 June 2016 is week 25, ISO week 24). That rule reproduces the column on all 79,330 raw rows, while ISO weeks differ on 42,689 of them. `src/inference/predict.py` derives the week of a new booking with this rule, and the audit checks it on every row, so a booking typed in the application gets the same week number a training row with that date has.

Hard checks printed by `python src/preprocessing/audit.py` (all 8 pass):

| Check | Result |
| --- | --- |
| IsCanceled is not a column of X_train or X_test | PASS |
| ReservationStatus and ReservationStatusDate are not columns of X | PASS |
| X_train has no constant columns | PASS |
| ADR is not a column of X_train or X_test | PASS |
| BookingChanges, AssignedRoomType and DepositType are not columns of X | PASS |
| CountryGroup's top 10 countries are the same on training rows only | PASS |
| The week rule used for new bookings reproduces ArrivalDateWeekNumber on every raw row | PASS |
| Only the allowed scripts name the test files | PASS |

## 10. How to run
1. python src/data/load_data.py
2. python src/data/inspect_data.py
3. python src/data/clean_data.py
4. python src/data/features.py
5. python src/preprocessing/split.py
6. python src/preprocessing/outliers.py
7. python src/data/eda.py
8. python src/preprocessing/audit.py
