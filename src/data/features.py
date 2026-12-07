import pandas as pd

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

def main():
    df = pd.read_csv("data/H2_clean.csv")
    print("rows:", len(df))

    df["ArrivalMonth"] = df["ArrivalDateMonth"].map(MONTHS)
    df = df.drop(columns=["ArrivalDateMonth"])

    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = (df["Adults"] + df["Children"] + df["Babies"]).astype(int)
    df["IsFamily"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["HasAgent"] = (df["Agent"] != "Unknown").astype(int)

    top = df["Country"].value_counts().head(10).index
    df["CountryGroup"] = df["Country"].where(df["Country"].isin(top), "Other")
    df = df.drop(columns=["Country", "Agent"])

    df = df.drop(columns=["ReservationStatus", "ReservationStatusDate", "AssignedRoomType"])

    feature_cols = [c for c in df.columns if c != "IsCanceled"]
    before = len(df)
    df = df.drop_duplicates(subset=feature_cols)

    df = df.drop(columns=["BookingChanges", "DepositType"])

    print("duplicate feature rows removed:", before - len(df))
    print("rows after dedupe:", len(df))
    print("cancel rate after dedupe:", round(df.IsCanceled.mean(), 3))
    print("columns now:", df.shape[1])
    print(list(df.columns))
    df.to_csv("data/H2_features.csv", index=False)
    print("saved data/H2_features.csv")

if __name__ == "__main__":
    main()