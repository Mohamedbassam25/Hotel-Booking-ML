import json

import pandas as pd

COLS = ["LeadTime", "StaysInWeekNights", "StaysInWeekendNights",
        "PreviousCancellations", "PreviousBookingsNotCanceled",
        "DaysInWaitingList"]
CAPS_PATH = "data/outlier_caps.json"


def main():
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")

    caps = {}
    for c in COLS:
        cap = X_train[c].quantile(0.99)
        print(f"{c}: cap at {cap:.1f} | max was {X_train[c].max():.1f}")
        X_train[c] = X_train[c].clip(upper=cap)
        X_test[c] = X_test[c].clip(upper=cap)
        caps[c] = float(cap)

    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    with open(CAPS_PATH, "w", encoding="utf-8") as handle:
        json.dump(caps, handle, indent=2)
    print("\nsaved capped X_train.csv and X_test.csv")
    print("saved the training caps in", CAPS_PATH, "so inference applies the same limits")


if __name__ == "__main__":
    main()
