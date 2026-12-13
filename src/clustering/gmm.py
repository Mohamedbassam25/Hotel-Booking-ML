import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.baseline import (
    FINAL_K,
    MIN_CLUSTER_SHARE,
    RANDOM_STATE,
    SELECTED_COLS,
    internal_metrics,
    load_eval_sample,
    load_selected,
    min_share_pct,
    timed_fit,
)
from src.preprocessing.pipeline import build_preprocessor

COMPONENTS = list(range(2, 11))
COVARIANCE_TYPES = ["full", "diag", "tied", "spherical"]
N_INIT = 3
SEARCH_TABLE = "outputs/clustering_gmm_search.csv"


def gmm_pipeline(X, n_components, covariance_type="full"):
    return Pipeline([
        ("pre", build_preprocessor(X)),
        ("model", GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            n_init=N_INIT,
            random_state=RANDOM_STATE,
        )),
    ])


def fit_config(X, n_components, covariance_type="full"):
    pipe = gmm_pipeline(X, n_components, covariance_type)
    labels, fit_seconds = timed_fit(pipe, X)
    matrix = pipe.named_steps["pre"].transform(X)
    return labels, matrix, pipe.named_steps["model"], fit_seconds


def tune(X, components=None, covariance_types=None):
    components = COMPONENTS if components is None else components
    covariance_types = COVARIANCE_TYPES if covariance_types is None else covariance_types
    rows = []
    for covariance_type in covariance_types:
        for n_components in components:
            labels, matrix, model, fit_seconds = fit_config(X, n_components, covariance_type)
            silhouette, dbi = internal_metrics(matrix, labels)
            share = min_share_pct(labels)
            rows.append({
                "covariance": covariance_type,
                "components": n_components,
                "silhouette": silhouette,
                "davies_bouldin": dbi,
                "bic": round(float(model.bic(matrix)), 1),
                "min_share_pct": share,
                "eligible": share >= MIN_CLUSTER_SHARE,
                "fit_seconds": fit_seconds,
            })
    return pd.DataFrame(rows)


def main():
    X = load_selected()
    sample = load_eval_sample(X)
    print("gmm evaluation sample:", len(sample), "of", len(X), "training rows | columns:", SELECTED_COLS)
    print()
    labels, matrix, model, fit_seconds = fit_config(sample, FINAL_K, "full")
    silhouette, dbi = internal_metrics(matrix, labels)
    print("baseline: covariance = full | components =", FINAL_K)
    print("silhouette:", silhouette, "| davies-bouldin:", dbi, "| fit time:", fit_seconds, "s")
    print()
    table = tune(sample)
    print("search over covariance type and number of components on the evaluation sample")
    print(table.sort_values("silhouette", ascending=False).to_string(index=False))
    print("search fit time total:", round(float(table["fit_seconds"].sum()), 2), "s")
    print()
    Path(SEARCH_TABLE).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SEARCH_TABLE, index=False)
    print("saved:", SEARCH_TABLE)
    print()
    pool = table[table["eligible"]]
    best = (pool if not pool.empty else table).sort_values("silhouette", ascending=False).iloc[0]
    lowest = table.sort_values("bic").iloc[0]
    print("best by silhouette:", f"covariance = {best['covariance']} | components = {int(best['components'])}")
    print("lowest bic:", f"covariance = {lowest['covariance']} | components = {int(lowest['components'])}")
    print()
    labels, matrix, model, fit_seconds = fit_config(X, int(best["components"]), best["covariance"])
    silhouette, dbi = internal_metrics(matrix, labels)
    sizes = pd.Series(labels).value_counts().sort_index()
    print("best config refit on all", len(X), "training rows")
    print("silhouette:", silhouette, "| davies-bouldin:", dbi, "| fit time:", fit_seconds, "s")
    print("cluster sizes:", [int(v) for v in sizes.values])
    print("smallest cluster share %:", min_share_pct(labels))


if __name__ == "__main__":
    main()
