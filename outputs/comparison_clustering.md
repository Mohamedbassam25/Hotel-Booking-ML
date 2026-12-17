| algorithm | version | configuration | k | evaluation_rows | evaluated_on | silhouette | davies_bouldin | min_share_pct | eligible | source | silhouette_delta | davies_bouldin_delta | min_share_pct_delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KMeans | baseline | k = 5 | 5 | 40852 | all 40,852 training rows, seed 42 | 0.2329 | 1.3741 | 7.35 | True | outputs/clustering_kmeans_search.csv |  |  |  |
| KMeans | tuned | k = 2 | 2 | 40852 | all 40,852 training rows, seed 42 | 0.2588 | 1.5337 | 23.59 | True | outputs/clustering_kmeans_search.csv | 0.0259 | 0.1596 | 16.24 |
| Agglomerative | baseline | ward, k = 5 | 5 | 5000 | 5,000-row common evaluation sample, seed 42 | 0.1825 | 1.4426 | 5.46 | True | outputs/clustering_hierarchical_search.csv |  |  |  |
| Agglomerative | tuned | ward, k = 2 | 2 | 5000 | 5,000-row common evaluation sample, seed 42 | 0.2702 | 1.3992 | 17.48 | True | outputs/clustering_hierarchical_search.csv | 0.0877 | -0.0434 | 12.02 |
| GMM | baseline | full covariance, 5 components | 5 | 5000 | 5,000-row common evaluation sample, seed 42 | 0.1222 | 1.7914 | 0.5 | False | outputs/clustering_gmm_search.csv |  |  |  |
| GMM | tuned | spherical covariance, 3 components | 3 | 5000 | 5,000-row common evaluation sample, seed 42 | 0.2611 | 1.5176 | 17.78 | True | outputs/clustering_gmm_search.csv | 0.1389 | -0.2738 | 17.28 |
