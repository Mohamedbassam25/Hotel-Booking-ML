import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "outputs/figures"

def main():
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv("data/H2_clean.csv")
    num = df.select_dtypes(include="number")

    print("--- skew ---")
    print(num.skew().sort_values(ascending=False).round(2).head(12))

    print("\n--- outliers (IQR rule) ---")
    for c in ["ADR", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights",
              "PreviousCancellations", "BookingChanges", "DaysInWaitingList"]:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = ((df[c] < lo) | (df[c] > hi)).sum()
        print(f"{c}: {n} outliers | normal range {lo:.1f} to {hi:.1f}")

    fig, ax = plt.subplots()
    df["ADR"].hist(bins=60, ax=ax)
    ax.set_title("ADR distribution")
    ax.set_xlabel("ADR")
    fig.savefig(f"{FIG}/adr_hist.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots()
    df["LeadTime"].hist(bins=60, ax=ax)
    ax.set_title("LeadTime distribution")
    ax.set_xlabel("LeadTime")
    fig.savefig(f"{FIG}/leadtime_hist.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    df.groupby("MarketSegment")["IsCanceled"].mean().sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Cancel rate by market segment")
    ax.set_xlabel("cancel rate")
    fig.savefig(f"{FIG}/cancel_by_segment.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    corr = num.corr()
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation matrix")
    fig.savefig(f"{FIG}/corr_matrix.png", bbox_inches="tight")
    plt.close(fig)

    print("\nsaved 4 figures in", FIG)

if __name__ == "__main__":
    main()