# NOTES - Preprocessing

## 1. Prediction point
We predict at booking confirmation; anything unknown at that moment is excluded.

## 2. Data understanding
- 79,330 rows x 31 columns.
- Missing: Children 4, Country 24.
- 25,902 exact duplicate rows in the raw file (25,904 once whitespace is stripped and the text "NULL" becomes missing).
- Company 95% missing, Agent 224 distinct values, Country 166 distinct values.
- 167 rows with no guests, 1,071 rows with ADR <= 0.

## 3. Cleaning decisions
| Decision | What | Why |
| --- | --- | --- |
| Drop Company | whole column | 95% missing |
| Agent to HasAgent | 224 values to 0/1 | too many categories to model stably |
| Country to CountryGroup | 166 values to 11 | top 10 kept, rest Other |
| Drop no-guest rows | 167 rows | not a real booking |
| Drop ADR <= 0 | 1,071 rows | impossible price |
| Strip whitespace | all text columns | values arrived padded |
| "NULL" to missing | Agent, Company | the word NULL was stored as text |

Duplicates are not dropped in cleaning. They are dropped in `features.py`, after the
feature columns exist, on every column except `IsCanceled`: 27,026 duplicate feature
rows removed, 78,092 rows to 51,066. The cancel rate falls from 42.2% to 30.8%.
Two bookings with the same features and different outcomes are different
observations, so the target is never part of the duplicate key.

## 4. Missing values
| Column | Filled with | Why |
| --- | --- | --- |
| Children | 0 | most bookings have no children |
| Country | Unknown | keeps the row without inventing a country |
| Agent | Unknown | same reason |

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
PreviousBookingsNotCanceled 4 (72), BookingChanges 3 (18), DaysInWaitingList 17 (391).
Quantiles computed from train only. ADR is not capped: it is the regression target and
keeps its full range (1 to 5,400).

## 8. Pipeline
build_preprocessor(X): 21 numeric columns median impute + StandardScaler; 7 categorical
columns most-frequent impute + OneHotEncoder(handle_unknown="ignore"). 63 features out.
Fit on train, transform on test. Every model goes inside a Pipeline with this
preprocessor, and cross-validation runs on the Pipeline, so imputation, scaling and
encoding are fitted inside each fold.

## 9. Leakage audit
- IsCanceled is not in X.
- ReservationStatus and ReservationStatusDate removed; AssignedRoomType removed (only known at check-in).
- Highest absolute correlation with the target 0.195 (LeadTime).
- No constant columns.
- 163 feature rows appear in both train and test: pairs that differ only in IsCanceled (154 before capping), plus rows made identical by the 99th-percentile cap. The split is random, so such pairs can land on both sides. Not target leakage, but the audit counts them.
- ADR must be dropped from X for the regression task; it is, and it is saved as the target.
- Remaining risk: the split is random, so the same guest can appear in several bookings. IsRepeatedGuest and PreviousCancellations come from guest history, so part of a guest's history sits in train and part in test (temporal leakage).

## 10. How to run
1. python src/data/clean_data.py
2. python src/data/features.py
3. python src/preprocessing/split.py
4. python src/preprocessing/outliers.py
