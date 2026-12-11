"""Profile of the deployed K-Means segmentation, written for interpretation.

Fits K-Means with k = 5 on all 40,852 training rows, the configuration NOTES.md
deploys, and writes one row per cluster to outputs/clusters_profile.csv: how many
bookings, the share of the data, the mean of each of the four numeric attributes,
the MarketSegment mix, and a short plain-language reading of the numbers.

Label-free: no IsCanceled, no ReservationStatus, no outcome column is read.
"""

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.baseline import (
    CATEGORICAL_COLS,
    FINAL_K,
    NUMERIC_COLS,
    kmeans_pipeline,
    load_selected,
)
from src.preprocessing.pipeline import build_preprocessor

PROFILE_TABLE = "outputs/clusters_profile.csv"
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


def main():
    X = load_selected()
    pipe = kmeans_pipeline(X, FINAL_K)
    labels = pipe.fit_predict(X)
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

    print("deployed segmentation: K-Means, k =", FINAL_K, "on", len(X), "training rows")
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
