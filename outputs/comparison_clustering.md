| algorithm | version | configuration | k | silhouette | davies_bouldin | min_share_pct | eligible | source | silhouette_delta | davies_bouldin_delta | min_share_pct_delta |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KMeans | baseline | k = 5 | 5 | 0.229 | 1.3821 | 7.42 | True | outputs/clustering_kmeans_search.csv |  |  |  |
| KMeans | tuned | k = 2 | 2 | 0.2614 | 1.5046 | 23.56 | True | outputs/clustering_kmeans_search.csv | 0.0324 | 0.1225 | 16.14 |
| Agglomerative | baseline | ward, k = 5 | 5 | 0.1825 | 1.4426 | 5.46 | True | outputs/clustering_hierarchical_search.csv |  |  |  |
| Agglomerative | tuned | ward, k = 2 | 2 | 0.2702 | 1.3992 | 17.48 | True | outputs/clustering_hierarchical_search.csv | 0.0877 | -0.0434 | 12.02 |
| GMM | baseline | full covariance, 5 components | 5 | 0.1236 | 1.9291 | 4.84 | True | outputs/clustering_gmm_search.csv |  |  |  |
| GMM | tuned | spherical covariance, 3 components | 3 | 0.2615 | 1.5426 | 18.0 | True | outputs/clustering_gmm_search.csv | 0.1379 | -0.3865 | 13.16 |
