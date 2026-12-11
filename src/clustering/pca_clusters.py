"""Two-dimensional PCA view of the deployed cluster structure.

Fits the deployed K-Means (k = 5 on all 40,852 training rows), projects the
preprocessed bookings on their first two principal components and draws the
clusters with their centroids. The explained variance of both components is
printed on the axes and in the title.

Label-free: the figure uses cluster assignments and booking attributes only.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.baseline import FINAL_K, RANDOM_STATE, kmeans_pipeline, load_selected

PCA_FIGURE = "outputs/figures/pca_clusters_2d.png"
PLOT_SAMPLE = 8000


def main():
    X = load_selected()
    pipe = kmeans_pipeline(X, FINAL_K)
    labels = pipe.fit_predict(X)
    matrix = pipe.named_steps["pre"].transform(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coordinates = pca.fit_transform(matrix)
    explained = pca.explained_variance_ratio_

    names = pipe.named_steps["pre"].get_feature_names_out()
    for component in range(2):
        order = np.argsort(np.abs(pca.components_[component]))[::-1][:3]
        loadings = ", ".join(
            f"{names[i].split('__')[-1]} {pca.components_[component][i]:+.2f}" for i in order
        )
        print(f"PC{component + 1} loadings: {loadings}")

    rng = np.random.RandomState(RANDOM_STATE)
    sample = rng.choice(len(coordinates), min(PLOT_SAMPLE, len(coordinates)), replace=False)

    figure, axes = plt.subplots(figsize=(8, 6))
    scatter = axes.scatter(
        coordinates[sample, 0], coordinates[sample, 1],
        c=labels[sample], cmap="tab10", s=6, alpha=0.65, linewidths=0,
    )

    centroids = np.vstack([
        coordinates[labels == cluster].mean(axis=0) for cluster in sorted(set(labels.tolist()))
    ])
    axes.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=180,
                 c="black", edgecolors="white", linewidths=1.2, zorder=3)

    sizes = np.bincount(labels)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7,
                   color=scatter.cmap(scatter.norm(cluster)),
                   label=f"cluster {cluster}: {size:,} bookings ({size / len(labels):.1%})")
        for cluster, size in enumerate(sizes) if size > 0
    ]
    axes.legend(handles=handles, frameon=False, fontsize=8, loc="best")

    axes.set_xlabel(f"PC1 ({explained[0]:.1%} of variance)")
    axes.set_ylabel(f"PC2 ({explained[1]:.1%} of variance)")
    axes.set_title(
        f"K-Means (k={FINAL_K}) on {len(X):,} training bookings - clusters in the first two components\n"
        f"PC1 + PC2 explain {explained.sum():.1%} of the variance"
    )
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    figure.tight_layout()

    Path(PCA_FIGURE).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PCA_FIGURE, dpi=150)
    plt.close(figure)

    print(f"clusters: {len(sizes)}   plotted bookings: {len(sample)}")
    print(f"explained variance: PC1 {explained[0]:.4f}  PC2 {explained[1]:.4f}  "
          f"total {explained.sum():.4f}")
    print("saved:", PCA_FIGURE)


if __name__ == "__main__":
    main()
