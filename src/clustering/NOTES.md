# NOTES - Clustering (Milestone 2)

Task C on the corrected training set (`data/X_train.csv`, 40,852 rows). Every number
below is printed by the scripts in `src/clustering/`; none is estimated by hand.
Random seed 42 everywhere (KMeans, GMM, the samples, PCA).

Protocol: every metric in the head-to-head comparison and every hyperparameter search
is computed on one common evaluation sample of 5,000 rows drawn once from the training
set with seed 42, so all three algorithms and all their configurations are scored on
identical rows. The final deployable configuration is K-Means with k = 5 fitted on all
40,852 training rows; it is reported separately and is not part of the head-to-head
table. Training time is recorded for every configuration.

## 1. Selected columns

Five booking-time columns: `LeadTime`, `TotalNights`, `TotalGuests`, `ADR` (numeric)
and `MarketSegment` (categorical, 8 values: Online TA 27,645, Offline TA/TO 5,315,
Direct 4,342, Groups 1,691, Corporate 1,675, Aviation 156, Complementary 26,
Undefined 2).

All five are known when the booking is made: how far ahead it was booked, how long
and how expensive it is, who is coming, and through which channel. Inside clustering
only, `ADR` is clipped at the training 99th percentile (238.07, raw max 5,400),
because one 5,400 booking otherwise becomes a one-booking cluster. `ADR` is the regression target, so `split.py`
keeps it out of `data/X_train.csv` and writes it to `data/y_adr_train.csv`;
`load_selected` reads the other four columns from X_train and joins `ADR` from the
target file by row order, then clips it. Neither file is changed.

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
`StandardScaler` to the numeric columns, so every distance-based method (K-Means,
Ward and average linkage, GMM) sees comparable scales. 4 numeric + 8 one-hot
columns = 12 features.
