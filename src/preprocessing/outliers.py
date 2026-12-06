import pandas as pd
COLS = ["ADR", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights",
        "PreviousCancellations", "PreviousBookingsNotCanceled",
        "BookingChanges", "DaysInWaitingList"]

def main():
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")

    for c in COLS:
        cap = X_train[c].quantile(0.99)
        print(f"{c}: cap at {cap:.1f} | max was {X_train[c].max():.1f}")
        X_train[c] = X_train[c].clip(upper=cap)
        X_test[c] = X_test[c].clip(upper=cap)

    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    print("\nsaved capped X_train.csv and X_test.csv")

if __name__ == "__main__":
    main()