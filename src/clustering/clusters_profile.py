import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib

from src.clustering.baseline import (
    CATEGORICAL_COLS,
    FINAL_K,
    NUMERIC_COLS,
    load_selected,
)

PROFILE_TABLE = "outputs/clusters_profile.csv"
ARTIFACT = "artifacts/kmeans.joblib"
TOP_SEGMENTS = 3


def describe(row, overall):
    """A short plain-language reading of one cluster against all bookings."""
    traits = []

    lead = row["mean_LeadTime"] / overall["LeadTime"]
    if lead >= 1.5:
        traits.append("very long lead time")
    elif lead >= 1.15:
        traits.append("longer lead time")
    elif lead <= 0.7:
        traits.append("short lead time")
    else:
        traits.append("average lead time")

    price = row["mean_ADR"] / overall["ADR"]
    if price >= 1.15:
        traits.append("above-average price")
    elif price <= 0.85:
        traits.append("low price")
    else:
        traits.append("typical price")

    guests = row["mean_TotalGuests"]
    if guests >= 2.5:
        traits.append("larger parties")
    elif guests <= 1.5:
        traits.append("one or two guests")
    else:
        traits.append("two guests")

    nights = row["mean_TotalNights"]
    if nights >= 4:
        traits.append("long stays")
    elif nights <= 1.5:
        traits.append("one-night stays")
    else:
        traits.append("two to three nights")

    return (f"{row['dominant_segment']} bookings dominate "
            f"({row['segment_share_pct']:.0f}%), " + ", ".join(traits) + ".")


def load_segmenter(path=ARTIFACT):
    """The deployed segmenter, or a clear message about the missing artifact."""
    artifact = REPO_ROOT / path
    if not artifact.exists():
        raise SystemExit(f"{path} is missing: run python src/clustering/artifacts.py first")
    return joblib.load(artifact)


def main():
    X = load_selected()
    pipe = load_segmenter()
    labels = pipe.predict(X)
    matrix = pipe.named_steps["pre"].transform(X)

    frame = X.copy()
    frame["cluster"] = labels
    overall = X[NUMERIC_COLS].mean()

    rows = []
    for cluster, group in frame.groupby("cluster"):
        mix = group[CATEGORICAL_COLS[0]].value_counts(normalize=True).head(TOP_SEGMENTS)
        row = {
            "cluster": int(cluster),
            "bookings": int(len(group)),
            "share_pct": round(len(group) / len(frame) * 100, 1),
            **{f"mean_{name}": round(float(group[name].mean()), 2) for name in NUMERIC_COLS},
            "dominant_segment": str(mix.index[0]),
            "segment_share_pct": round(float(mix.iloc[0]) * 100, 1),
            "segment_mix": ", ".join(f"{name} {share:.0%}" for name, share in mix.items()),
        }
        row["interpretation"] = describe(row, overall)
        rows.append(row)

    profile = pd.DataFrame(rows).sort_values("bookings", ascending=False)
    Path(PROFILE_TABLE).parent.mkdir(parents=True, exist_ok=True)
    profile.to_csv(PROFILE_TABLE, index=False)

    print("deployed segmentation: K-Means, k =", FINAL_K, "from", ARTIFACT, "|", len(X), "training rows")
    print("features after preprocessing:", matrix.shape[1])
    print()
    print(profile.to_string(index=False))
    print()
    print("all bookings, for reference:")
    print("  " + "  ".join(f"{name} {overall[name]:.2f}" for name in NUMERIC_COLS))
    print()
    print("saved:", PROFILE_TABLE)


if __name__ == "__main__":
    main()
