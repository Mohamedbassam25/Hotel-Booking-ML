import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.preprocessing.pipeline import build_preprocessor

X = pd.read_csv(REPO_ROOT / "data" / "X_train.csv")
pre = build_preprocessor(X)
Xt = pre.fit_transform(X)
if hasattr(Xt, "toarray"):
    Xt = Xt.toarray()
print("rows:", Xt.shape[0], "| features after preprocessing:", Xt.shape[1])

pca = PCA(n_components=min(Xt.shape), random_state=42)
pca.fit(Xt)
cum = np.cumsum(pca.explained_variance_ratio_)
print("cumulative explained variance (first 10):", np.round(cum[:10], 4))
print("components for 95%:", int((cum < 0.95).sum()) + 1)
out = REPO_ROOT / "outputs" / "figures" / "pca_explained_variance.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.figure(figsize=(7, 4))
plt.plot(np.arange(1, len(cum) + 1), cum)
plt.axhline(0.95, linestyle="--", linewidth=1)
plt.xlabel("components")
plt.ylabel("cumulative explained variance")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved:", out)
