# NOTES - Clustering (Milestone 1)

An initial untuned K-Means experiment on the training set (`data/X_train.csv`,
40,852 rows). Every number below is printed by `python src/clustering/baseline.py`;
none of it is estimated by hand. Random seed 42.

## 1. Selected columns

Five booking-time columns: `LeadTime`, `TotalNights`, `TotalGuests`, `ADR` (numeric)
and `MarketSegment` (categorical, 8 values: Online TA 27,645, Offline TA/TO 5,315,
Direct 4,342, Groups 1,691, Corporate 1,675, Aviation 156, Complementary 26,
Undefined 2).

All five are known when the booking is made: how far ahead it was booked, how long
and how expensive it is, who is coming, and through which channel. Inside clustering
only, `ADR` is clipped at the training 99th percentile (238.07, raw max 5,400),
because one 5,400 booking otherwise becomes a one-booking cluster. The clip is local
to `load_selected` in baseline.py; `data/X_train.csv` is not changed.

## 2. Column decisions and encoding

| Column | In or out | Reason |
| --- | --- | --- |
| LeadTime | in | days between booking and arrival |
| TotalNights | in | length of stay as one number |
| TotalGuests | in | party size as one number |
| ADR | in | price per night, clipped at 238.07 for clustering |
| MarketSegment | in | booking channel; the one categorical feature. One-hot encoded (all 8 values become columns) inside `build_preprocessor` after most-frequent imputation, not by hand |
| IsCanceled | out | classification target; clustering must not see the label |
| ReservationStatus, ReservationStatusDate | out | the outcome itself; already absent from X |
| AssignedRoomType | out | assigned at check-in, dropped in preprocessing |
| StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, IsFamily | out | summed into TotalNights and TotalGuests |
| Arrival date fields | out | calendar position, not a property of the booking |
| Meal, DistributionChannel, ReservedRoomType, DepositType, CustomerType, CountryGroup | out | categorical; extra one-hot blocks would outweigh the four numeric features in Euclidean distance |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | out | guest history, not this booking |
| BookingChanges, DaysInWaitingList, TotalOfSpecialRequests, RequiredCarParkingSpaces, HasAgent | out | booking-management attributes |

Scaling: the shared `build_preprocessor` applies median imputation and
`StandardScaler` to the numeric columns, so Euclidean distance sees comparable
scales. 4 numeric + 8 one-hot columns = 12 features.

## 3. Choosing k

K-Means for k = 2 to 10. Inertia is on all 40,852 rows; silhouette and
Davies-Bouldin are on a 10,000-row random sample (seed 42).

| k | inertia | drop vs k-1 | silhouette | DBI |
| --- | --- | --- | --- | --- |
| 2 | 145,751.4 | - | 0.2488 | 1.5586 |
| 3 | 117,668.1 | 19.3% | 0.2490 | 1.4442 |
| 4 | 103,911.1 | 11.7% | 0.2445 | 1.3145 |
| 5 | 92,826.3 | 10.7% | 0.2308 | 1.3822 |
| 6 | 83,828.3 | 9.7% | 0.2127 | 1.3587 |
| 7 | 78,491.0 | 6.4% | 0.2108 | 1.3135 |
| 8 | 74,090.5 | 5.6% | 0.2110 | 1.3777 |
| 9 | 69,932.6 | 5.6% | 0.2127 | 1.3927 |
| 10 | 67,674.1 | 3.2% | 0.1996 | 1.3954 |

The inertia curve bends gradually with no sharp knee, and silhouette falls after
k = 4. This Milestone 1 experiment fixes k = 5, which gives segments large enough to
describe; the exact number of clusters stays an open question for the next
milestone. The plot is `outputs/figures/clusters_elbow.png` with k = 5 marked.

Final k = 5 fit on all rows (n_init 10, k-means++): inertia 92,826.25, silhouette
0.2329, Davies-Bouldin 1.3741. These are preliminary metrics on the training data.

## 4. Cluster sizes

| Cluster | Bookings | Share |
| --- | --- | --- |
| 0 | 7,325 | 17.9% |
| 1 | 5,965 | 14.6% |
| 2 | 18,309 | 44.8% |
| 3 | 3,002 | 7.3% |
| 4 | 6,251 | 15.3% |
| total | 40,852 | 100.0% |

## 5. Cluster profiles

Mean of each numeric column per cluster, with the ratio to the overall mean in
brackets.

| Cluster | LeadTime | TotalNights | TotalGuests | ADR | Dominant segment |
| --- | --- | --- | --- | --- | --- |
| 0 | 204.20 (x2.65) | 3.34 (x1.05) | 2.01 (x0.99) | 101.67 (x0.90) | Online TA 66.9% |
| 1 | 70.26 (x0.91) | 3.00 (x0.94) | 3.13 (x1.53) | 174.26 (x1.54) | Online TA 83.9% |
| 2 | 43.11 (x0.56) | 2.77 (x0.87) | 2.05 (x1.01) | 104.41 (x0.92) | Online TA 70.6% |
| 3 | 91.63 (x1.19) | 7.92 (x2.48) | 2.03 (x1.00) | 107.82 (x0.95) | Online TA 72.9% |
| 4 | 27.63 (x0.36) | 2.13 (x0.67) | 1.00 (x0.49) | 97.92 (x0.86) | Online TA 42.1% |
| overall | 77.15 | 3.19 | 2.04 | 113.37 | Online TA 67.7% |

Medians:

| Cluster | LeadTime | TotalNights | TotalGuests | ADR |
| --- | --- | --- | --- | --- |
| 0 | 190.00 | 3.00 | 2.00 | 99.00 |
| 1 | 55.00 | 3.00 | 3.00 | 171.00 |
| 2 | 36.00 | 3.00 | 2.00 | 101.00 |
| 3 | 82.50 | 7.00 | 2.00 | 103.28 |
| 4 | 12.00 | 2.00 | 1.00 | 92.00 |

## 6. Cluster interpretation

**Cluster 2, the volume core (44.8%).** Booked about six weeks ahead, 2.8 nights,
two guests, close to the average price. The ordinary booking.

**Cluster 0, early planners (17.9%).** A lead time of 204 days, 2.6 times the
average, with an ordinary stay at a below-average price.

**Cluster 4, last-minute solo travellers (15.3%).** One guest, booked 27.6 days
ahead, the lowest price of the five groups. The only cluster where Online TA is not
the majority (42.1%).

**Cluster 1, groups and families at a premium (14.6%).** 3.1 guests against 2.0
overall and an ADR of 174, 1.5 times the average.

**Cluster 3, week-long stays (7.3%).** 7.9 nights, 2.5 times the average, at an
ordinary price. The smallest group.

MarketSegment adds little contrast: Online TA is 67.7% of all bookings and the
largest segment in every cluster. The groups are driven by the numeric columns.

## 7. Preliminary leakage audit

- `IsCanceled` is the classification target and is not a clustering input.
  `ReservationStatus` and `ReservationStatusDate` describe the outcome and are not in
  `X_train.csv`.
- All five inputs are known at booking confirmation, the prediction point.
  `AssignedRoomType`, assigned at check-in, is dropped in preprocessing.
- The script reads `data/X_train.csv` only and never touches the test set.
  Imputation, scaling and one-hot encoding are fitted on training rows inside
  `build_preprocessor`; the ADR clip quantile is computed from training rows.
- No label is used to choose k or to fit the model.
- Remaining risk: the split is a random 80/20, so the same guest can appear in
  several training bookings. That matters for the supervised models, not for the
  test set here.

## 8. How to run

From the repository root, after the preprocessing steps in the README:

```
python src/clustering/baseline.py
```

The script prints the k table, the silhouette and Davies-Bouldin of the final k = 5
fit, the cluster sizes and the profile tables, and writes
`outputs/figures/clusters_elbow.png`.
