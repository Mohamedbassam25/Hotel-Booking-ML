# NOTES - Preprocessing 

## 1. Prediction point
We predict at booking confirmation; anything unknown at that moment is excluded.

## 2. Data understanding
- 79,330 rows x 31 columns.
- Missing: Children 4, Country 24.
- 25,904 exact duplicate rows.
- Company 95% missing, Agent 224 distinct values, Country 166 distinct values.
- 154 rows with no guests, 953 rows with ADR <= 0.

## 3. Cleaning decisions
| Decision | What | Why |
| --- | --- | --- |
| Drop duplicates | 25,904 rows | identical in all 31 columns; cancel rate fell from 41.7% to 30.5% |
| Drop Company | whole column | 95% missing |
| Agent to HasAgent | 224 values to 0/1 | too many categories to model stably |
| Country to CountryGroup | 166 values to 11 | top 10 kept, rest Other |
| Drop no-guest rows | 154 rows | not a real booking |
| Drop ADR <= 0 | 953 rows | impossible price |
| Strip whitespace | all text columns | values arrived padded |
| "NULL" to missing | Agent, Company | the word NULL was stored as text |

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
80/20, stratified on IsCanceled, random_state 42. 41,855 train, 10,464 test, 30.5% cancel in both. 193 test rows identical to train rows removed, leaving 10,271.

## 7. Outliers
Capped at the train 99th percentile, no rows dropped. ADR 236 (was 5,400), LeadTime 342 (629), StaysInWeekNights 7 (22), StaysInWeekendNights 3 (10), PreviousCancellations 1 (21), PreviousBookingsNotCanceled 4 (71), BookingChanges 3 (18), DaysInWaitingList 33 (391). Quantiles computed from train only.

## 8. Pipeline
build_preprocessor(X): 22 numeric columns median impute + StandardScaler; 8 categorical columns most-frequent impute + OneHotEncoder(handle_unknown="ignore"). 72 features out. Fit on train, transform on test.

## 9. Leakage audit
- IsCanceled is not in X.
- ReservationStatus and ReservationStatusDate removed.
- Highest absolute correlation with the target 0.187 (LeadTime).
- No constant columns.
- Zero identical rows between train and test after dedupe.
- ADR must be dropped from X for the regression task.

## 10. How to run
1. python src/data/clean_data.py
2. python src/data/features.py
3. python src/preprocessing/split.py
4. python src/preprocessing/outliers.py
5. python src/preprocessing/dedupe_test.py