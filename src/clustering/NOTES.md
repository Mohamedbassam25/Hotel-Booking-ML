# NOTES - Clustering (Task C)

Task C on the corrected training set (`data/X_train.csv`, 40,852 rows). Every number
below is printed by the scripts in `src/clustering/`; none is estimated by hand.
Random seed 42 everywhere (KMeans, GMM, the samples, PCA).

Protocol: K-Means is fitted and scored on all 40,852 training rows, as the brief asks,
so its silhouette, Davies-Bouldin index and cluster shares all come from the full training
set. Agglomerative clustering and GMM are fitted and scored on one common evaluation sample
of 5,000 rows drawn once from the training set with seed 42, the documented
representative-subset strategy the brief allows, so those two are compared on identical
rows. The final deployable configuration is K-Means with k = 5 fitted on all 40,852
training rows. Training time is recorded for every configuration.

Model selection. The comparison table scores each algorithm at its best silhouette, K-Means on
all 40,852 training rows and the other two on the shared sample, but it does not decide what we
deploy. For K-Means, silhouette is best at k = 2
(0.2588) and then stays close for every k up to 10, so it does not tell us which k to keep. The
number of clusters comes from the inertia drop instead: 19.3% going from k = 2 to k = 3, 11.7% to
k = 4, 10.7% to k = 5, 9.7% to k = 6, and k = 7 and above break the 1% rule. The deployed model is
K-Means with k = 5 fitted on all 40,852 rows, and its smallest cluster is still 7.35% of the data.
Ward with k = 2 has the highest silhouette on the 5,000-row sample, but two clusters just split the
data in half and there is nothing to describe, so it is reported and not used. Section 5.2 compares
all three algorithms on identical rows.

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
the sample is the documented representative-subset strategy the brief allows, and
agglomerative clustering and GMM are scored on identical rows (K-Means is scored on all
40,852 training rows).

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

Search space: covariance in {full, diag, tied, spherical} x components in 2..10, 36
configurations. Criterion: the highest silhouette among the configurations whose smallest
cluster holds at least 1% of the sample, the same label-free rule used for K-Means and
hierarchical. Davies-Bouldin is reported next to it, and BIC is reported as a second view
of the GMM fit; BIC is not the selection rule.

Table: outputs/clustering_gmm_search.csv, 36 rows, columns covariance, components,
silhouette, davies_bouldin, bic, min_share_pct, eligible, fit_seconds. 18 of the 36 are
eligible.

Baseline configuration: full covariance, 5 components, silhouette 0.1222,
Davies-Bouldin 1.7914, smallest cluster 0.50% of the sample. It fails the 1% rule, so it is
a reference point and never a candidate; it is still the baseline row the tuned
configuration is compared against in outputs/results_clustering.csv.

After the search: spherical covariance, 3 components, silhouette 0.2611,
Davies-Bouldin 1.5176, smallest cluster 17.78% of the sample.

The lowest BIC belongs to diag with 8 components (-379,165.4), which is not the
silhouette choice. BIC keeps improving as components are added, so it is reported and
not used to select.

The GMM search is a comparison, not the production model: the deployed segmenter stays
K-Means with k = 5, chosen by the inertia drop described at the top of these notes and
reported in section 5 and artifacts/metadata.json.

The classification label is never read by this script either. Covariance and the number
of components are chosen from silhouette and cluster share only

Leakage: all five inputs are known when the booking is made, and no clustering script reads
IsCanceled, ReservationStatus, ReservationStatusDate or AssignedRoomType, so the clusters cannot
be built from the answer. `python src/clustering/baseline.py` runs this audit before it fits
anything and stops if a label or post-booking column ever reaches the clustering inputs.


## 5. Head-to-head comparison, the five segments and the PCA view

`outputs/results_clustering.csv` records the tuned K-Means row at its best silhouette, which is
k = 2, while the deployed segmenter is K-Means with k = 5. That is not a contradiction: the
results table scores each configuration on its own evaluation rows under the silhouette rule, and
the deployment decision comes from the inertia drop described at the top of these notes. The
deployed model is the one in `artifacts/kmeans.joblib` and `artifacts/metadata.json`.

### 5.1 The scripts and what they write

| Command (run from the repository root) | Writes |
| --- | --- |
| `python src/clustering/baseline.py` | `outputs/clustering_kmeans_search.csv` and `outputs/figures/clusters_elbow.png` |
| `python src/clustering/kmeans_sample_check.py` | `outputs/clustering_kmeans_sample_check.csv`, K-Means on the common 5,000-row sample |
| `python src/clustering/compare.py` | `outputs/results_clustering.csv`, the six rows in the shared results schema |
| `python src/evaluation/compare_clustering.py` | `outputs/comparison_clustering.csv` and `outputs/comparison_clustering.md` with the delta columns |
| `python src/clustering/clusters_profile.py` | `outputs/clusters_profile.csv` |
| `python src/clustering/pca_clusters.py` | `outputs/figures/clusters_pca.png` |

Run them after the pipeline in the README (steps 1-8), because they read
`data/X_train.csv` and `data/y_adr_train.csv` and those files are not in the repository.
Every number in this section comes from that order, so `LeadTime` is capped at the training
99th percentile (336 days, raw maximum 629) exactly as `src/preprocessing/outliers.py` leaves
it, and `ADR` is clipped at 238.07 inside `load_selected`.

`src/clustering/compare.py` writes the six rows. It reads the three search tables from sections 3
and 4 (`clustering_kmeans_search.csv`, `clustering_hierarchical_search.csv`,
`clustering_gmm_search.csv`) and records one baseline row and one tuned row per algorithm through
`src/evaluation/record.py`, so every number in the table below is a row one of those scripts
printed and clustering sits in the same `results_<task>.csv` schema as regression and
classification. It fits nothing.

`src/evaluation/compare_clustering.py` fits nothing either. It reads those six rows back from
`outputs/results_clustering.csv`, adds the three delta columns and writes the wide table quoted
below, so the two scripts never write the same path.

### 5.2 Baseline versus tuned, all three algorithms

The K-Means rows are scored on all 40,852 training rows, as the brief asks: k = 5 at silhouette
0.2329, Davies-Bouldin 1.3741 and a smallest cluster of 7.35%, and k = 2 at 0.2588, 1.5337 and
23.59%. The Agglomerative and GMM rows are scored on the one common evaluation sample of 5,000
rows (seed 42), the documented representative-subset strategy, so those two are compared on
identical rows. The deployed k = 5 fit quoted in 5.4 is that full-data number. Baseline is k = 5 for all three algorithms, the configuration
each script started from. Tuned is the highest silhouette among the configurations that pass
the 1% eligibility rule.

| Algorithm | Version | Configuration | k | Silhouette | Davies-Bouldin | Smallest cluster % | Eligible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K-Means | baseline | k = 5 | 5 | 0.2329 | 1.3741 | 7.35 | yes |
| K-Means | tuned | k = 2 | 2 | **0.2588** | 1.5337 | 23.59 | yes |
| Agglomerative | baseline | ward, k = 5 | 5 | 0.1825 | 1.4426 | 5.46 | yes |
| Agglomerative | tuned | ward, k = 2 | 2 | **0.2702** | 1.3992 | 17.48 | yes |
| GMM | baseline | full covariance, 5 components | 5 | 0.1222 | 1.7914 | 0.50 | **no** |
| GMM | tuned | spherical covariance, 3 components | 3 | **0.2611** | 1.5176 | 17.78 | yes |

What the table says:

- **Every algorithm improves on its own baseline.** K-Means 0.2329 to 0.2588, ward 0.1825 to
  0.2702, GMM 0.1222 to 0.2611. The GMM baseline is the one row that does not clear the 1%
  rule: its fifth component holds 0.50% of the sample, so that row is a reference point and
  never a candidate.
- **The highest silhouette in the study is a degenerate solution.** Complete linkage at k = 2
  scores 0.7131 and average linkage at k = 2 scores 0.7574, far above everything else, and both
  are ineligible: their smallest cluster holds 0.24% and 0.02% of the sample, one or two
  bookings. They are rejected by the same 1% rule that was applied to every other configuration.
  A score that high on this data means the algorithm isolated an outlier, not that it found
  segments.
- **The K-Means rows and the other four rows are scored on different rows.** K-Means is scored
  on all 40,852 training rows, ward and GMM on the 5,000-row sample, so their silhouettes are
  not directly comparable. `src/clustering/kmeans_sample_check.py` therefore also fits and
  scores K-Means on the same 5,000-row sample with the same preprocessing and metrics
  (`outputs/clustering_kmeans_sample_check.csv`): its best eligible setting is again k = 2, at
  0.2614 (k = 5: 0.2290, against 0.2329 on all rows).
- **On identical rows the three algorithms land close together.** On the 5,000-row sample:
  ward k = 2 at 0.2702, K-Means k = 2 at 0.2614, GMM spherical with 3 components at 0.2611.
  The spread is 0.009, smaller than the gap each one closes against its own baseline, so no
  algorithm separates this feature space clearly better than the others. GMM reaches its score
  with the simplest covariance shape in its search space.
- **BIC does not agree with silhouette, and is reported only as a second view.** Its lowest
  value is diagonal covariance with 8 components (-379,165.4), a configuration whose smallest
  cluster holds 0.80% of the sample and is therefore ineligible. BIC keeps improving as
  components are added, so it is never used to select.
- **No winner is declared on silhouette.** Ward with k = 2 is the highest number on the common
  sample, but by less than 0.01, and every algorithm's best is a two- or three-cluster split
  that leaves little to describe. The deployed configuration is chosen on interpretability and
  the inertia elbow instead, as the model-selection paragraph at the top of these notes explains.

The deployed model is K-Means with k = 5 fitted on all 40,852 training rows. Its own fit, as
`src/clustering/baseline.py` prints it: silhouette 0.2329, Davies-Bouldin 1.3741, smallest cluster 7.35% of the
training data, inertia 92,826.25, 12 features after preprocessing, fit time 0.26 s. As the
protocol says, it is reported separately and is not one of the rows above.

### 5.3 The five segments

Deployed model, K-Means k = 5 on all 40,852 training rows. Full table in
`outputs/clusters_profile.csv`. Means per cluster, against the average booking
(LeadTime 77.2, TotalNights 3.19, TotalGuests 2.04, ADR 113.37):

| Cluster | Bookings | Share | Lead time | Nights | Guests | ADR | Dominant segment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 18,309 | 44.8% | 43.1 | 2.77 | 2.05 | 104.41 | Online TA 71% |
| 0 | 7,325 | 17.9% | 204.2 | 3.34 | 2.01 | 101.67 | Online TA 67% |
| 4 | 6,251 | 15.3% | 27.6 | 2.13 | 1.00 | 97.92 | Online TA 42%, Corporate 21% |
| 1 | 5,965 | 14.6% | 70.3 | 3.00 | 3.13 | 174.26 | Online TA 84% |
| 3 | 3,002 | 7.3% | 91.6 | 7.92 | 2.03 | 107.82 | Online TA 73% |

- **Cluster 2, 44.8% of the training data, the mass market.** Booked 43 days ahead, two guests,
  2.8 nights, a rate just under the average (104 against 113). This is the ordinary booking
  through an online agent, and it is the cluster any policy change hits first because of its
  size.
- **Cluster 0, 17.9%, the far-ahead planners.** The longest lead time of the five by a wide
  margin: 204 days, almost seven months, against 92 days for the next longest. Three nights at
  an ordinary rate. Booked long before arrival, which makes them the segment where a
  cancellation policy matters most and where a re-pricing decision has the longest time to play
  out.
- **Cluster 4, 15.3%, the last-minute solo booking.** 28 days ahead, 2.1 nights, one guest, the
  lowest rate of the five (97.9), and the only cluster where Corporate is a visible second
  channel (21% against 42% Online TA). Short horizon, small party, low value.
- **Cluster 1, 14.6%, the high-rate larger party.** Three guests and a rate of 174.3, 54% above
  the average, through online agents (84%). Party size and price move together here, which is
  why the two variables load on the same principal component in 5.4.
- **Cluster 3, 7.3%, the long stay.** 7.9 nights, two and a half times the average, at an
  ordinary nightly rate (107.8). At those means it produces the highest revenue per booking of
  the five, about 854 against 523 for the high-rate cluster and 209 to 340 for the rest.

None of the five segments is defined by cancelling: `IsCanceled` is not in the feature space and
took no part in choosing k. The profile describes who books and how, and the cancellation
question is answered in the classification notes.

### 5.4 The PCA two-dimensional view

`outputs/figures/clusters_pca.png` projects the deployed segmentation on the first two
principal components: an 8,000-booking seeded sample of the training set drawn as one dot per
booking, with the five cluster centroids marked on top of them and cluster sizes in the legend.

- PC1 explains 34.2% of the variance and loads on `TotalGuests` (+0.70) and `ADR` (+0.65): the
  party-size-and-price axis. Right means larger parties paying more, left means small cheap
  bookings.
- PC2 explains 26.7% and loads on `LeadTime` (+0.69) and `TotalNights` (+0.65): the
  planning-horizon-and-length axis. Up means booked far ahead and staying longer.
- Together the two components carry 60.9% of the variance, so the picture is a fair summary of
  a 12-column space.
- Where the centroids fall: cluster 1 (high rate, three guests) is far to the right at
  (+2.13, -0.67); cluster 4 (last-minute solo) far to the left at (-1.55, -0.60); cluster 3
  (long stays) at the top at (+0.36, +1.68); cluster 0 (far-ahead planners) just below it at
  (+0.05, +1.27); and cluster 2, the mass market, sits almost on the origin at (-0.24, -0.36)
  because it is the bulk of the data.
- The separation is real but soft at the edges, which matches the silhouette of 0.23: the
  clusters differ in their means, not in hard boundaries, so a booking near a boundary can sit
  on either side. That is expected for booking attributes and is why the segments are described
  by their means rather than by the exact membership of any single booking.

## 6. Held-out check of the deployed segmentation

The clustering never uses the test split to choose anything. After the supervised models were
fixed, `src/evaluation/final_test.py` assigned the 10,214 locked test bookings to the five
deployed clusters (ADR clipped at the training 99th percentile, 238.07, and `LeadTime` at the
training cap of 336 days, exactly as the training rows were prepared) and scored them:

| Rows | Silhouette | Davies-Bouldin | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 | Cluster 4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Training, 40,852 | 0.2329 | 1.3741 | 17.9% | 14.6% | 44.8% | 7.3% | 15.3% |
| Test, 10,214 | 0.2304 | 1.3754 | 17.8% | 14.9% | 44.3% | 7.3% | 15.7% |

The two quality scores and every cluster share move by less than one percentage point on
bookings the model never saw, so the five segments are a stable property of the data and not
of the training sample. The numbers are in `outputs/final_test_results.csv`.

## 7. The application

`src/app/app.py` is the Streamlit interface (`python main.py app`). It reads only files the
pipeline already wrote and never refits on a prediction.

| Page | What it shows | Files it reads |
| --- | --- | --- |
| Overview | the pipeline, the prediction point, the selected models with CV and test scores, the team | `artifacts/metadata.json`, `outputs/final_test_results.csv` |
| Dataset and EDA | raw-file checks, the row funnel from 79,330 to 40,852 / 10,214, segment charts, EDA figures | `data/H2.csv`, `data/H2_features.csv` when generated, `outputs/figures/` |
| Leakage audit | every excluded column and why, fold-level fitting, the locked test split, a button that runs `audit.py` | `src/preprocessing/audit.py` |
| Model comparison | baseline vs tuned charts for all three tasks, original vs PCA vs LDA, K-Means on the common sample | `outputs/results_*.csv`, `outputs/comparison_*.csv`, `outputs/clustering_kmeans_sample_check.csv` |
| Tuning results | search space, best settings and every setting tried, the clustering searches | `outputs/tuning/*.json`, `outputs/clustering_*_search.csv` |
| Score a booking | a form with five example bookings; ADR, cancellation probability and segment | `artifacts/*.joblib`, `outputs/clusters_profile.csv` |
| Customer segments | the five segments, their profiles, the held-out check, PCA and elbow figures | `outputs/clusters_profile.csv`, `outputs/results_clustering.csv` |
| Selected models and test | CV vs test for both models, test confusion matrix, why the scores differ | `outputs/final_test_results.csv`, `outputs/split_gap.csv` |
| Artifacts and commands | model, PCA and LDA files with their timestamp, CLI commands, a guarded refit button | `artifacts/` |

Reliability rules the application follows:

- The category lists in the form come from the fitted one-hot encoder, so the form can only
  offer values the models saw in training.
- A missing file produces a message naming the command that creates it, never a crash, so the
  app opens on a fresh clone.
- The sidebar warns when `outputs/final_test_results.csv` belongs to an older build of the
  artifacts.
- With no fitted models (a fresh submission ZIP) every page still opens; the sidebar and the
  booking page say which command fits them, instead of failing.
- `tests/test_app.py` opens every page with Streamlit's `AppTest` and submits every example
  booking; the example test skips when `artifacts/` holds no fitted models.

