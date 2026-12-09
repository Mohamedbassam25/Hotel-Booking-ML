# NOTES - Clustering (Task C)

Task C on the corrected training set (`data/X_train.csv`, 40,852 rows). Every number
below is printed by the scripts in `src/clustering/`; none is estimated by hand.
Random seed 42 everywhere (KMeans, GMM, the samples, PCA).

Protocol: every metric in the head-to-head comparison and every hyperparameter search
is computed on one common evaluation sample of 5,000 rows drawn once from the training
set with seed 42, so all three algorithms and all their configurations are scored on
identical rows. The final deployable configuration is K-Means with k = 5 fitted on all
40,852 training rows; it is reported separately and is not part of the head-to-head
table. Training time is recorded for every configuration.

Model selection. The comparison table scores each algorithm at its best silhouette on the same
5,000 rows, but it does not decide what we deploy. For K-Means, silhouette is best at k = 2
(0.2614) and then stays close for every k up to 10, so it does not tell us which k to keep. The
number of clusters comes from the inertia drop instead: 19.3% going from k = 2 to k = 3, 11.7% to
k = 4, 10.7% to k = 5, 9.7% to k = 6, and k = 7 and above break the 1% rule. The deployed model is
K-Means with k = 5 fitted on all 40,852 rows, and its smallest cluster is still 7.42% of the data.
Ward with k = 2 has the best silhouette in the table, but two clusters just split the data in half
and there is nothing to describe, so it is reported and not used.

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




## 3. Hierarchical clustering

Agglomerative clustering runs on the same 5,000-row evaluation sample (seed 42). Full
agglomerative clustering on 40,852 rows would need a 40,852 x 40,852 distance matrix, so
the sample is the documented representative-subset strategy the brief allows, and every
algorithm is scored on identical rows.

Search space: linkage in {ward, complete, average} x k in 2..10, 27 configurations.
Optimization metric: silhouette, with Davies-Bouldin reported alongside and the same
label-free eligibility rule as K-Means, every cluster at least 1% of the sample. Without
that rule complete and average linkage win on silhouette (0.71, 0.76) by isolating a
single booking, which is a degenerate solution and not a segmentation.

Table: `outputs/clustering_hierarchical_search.csv`, 27 rows, columns linkage, k,
silhouette, davies_bouldin, min_share_pct, eligible, fit_seconds. 22 of the 27 are
ineligible.

Baseline configuration: ward, k = 5, silhouette 0.1825, Davies-Bouldin 1.4426.
After the search: ward, k = 2, silhouette 0.2702, Davies-Bouldin 1.3992, cluster sizes
4,126 and 874 on the sample.

Dendrogram: `outputs/figures/clusters_dendrogram.png`, ward linkage on the sample,
truncated to the last 30 merges with booking counts on the leaves.

The classification label is never read by this script. Linkage and k are chosen from
silhouette and cluster share only.

Source mapping for the two derived columns (brief section 4):
TotalNights = StaysInWeekendNights + StaysInWeekNights
TotalGuests = Adults + Children + Babies

## 4. Gaussian mixture

GMM runs on the same 5,000-row evaluation sample (seed 42), fitted with n_init = 3.

Search space: covariance in {full, diag} x components in 2..10, 18 configurations.
Criterion: the highest silhouette among the configurations whose smallest cluster holds
at least 1% of the sample, the same label-free rule used for K-Means and hierarchical.
Davies-Bouldin is reported next to it, and BIC is reported as a second view of the
GMM fit; BIC is not the selection rule.

Table: outputs/clustering_gmm_search.csv, 18 rows, columns covariance, components,
silhouette, davies_bouldin, bic, min_share_pct, eligible, fit_seconds. 11 of the 18 are
ineligible.

Baseline configuration: full covariance, 5 components, silhouette 0.1222,
Davies-Bouldin 1.7914, smallest cluster 0.50% of the sample. It fails the 1% rule, so it
is kept as a reference row only and is not a candidate for the final model.

After the search: full covariance, 2 components, silhouette 0.1444, Davies-Bouldin
2.0701, cluster sizes 4,572 and 428 on the sample, smallest share 8.56%.

The lowest BIC belongs to diag with 8 components (-379,165.4), which is not the
silhouette choice. BIC keeps improving as components are added, so it is reported and
not used to select.

Refit of the selected configuration on all 40,852 training rows: silhouette 0.1472,
Davies-Bouldin 2.2192, cluster sizes 37,302 and 3,550, smallest cluster share 8.69%.

The classification label is never read by this script either. Covariance and the number
of components are chosen from silhouette and cluster share only

Leakage: all five inputs are known when the booking is made, and the script never reads
IsCanceled, ReservationStatus or AssignedRoomType, so the clusters cannot be built from the answer.
