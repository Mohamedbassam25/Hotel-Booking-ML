import pandas as pd

def main():
    df = pd.read_csv("data/H2.csv")
    print("rows at start:", len(df))
    print("cancel rate at start:", round(df.IsCanceled.mean(), 3))

    text_cols = df.select_dtypes(exclude="number").columns
    for c in text_cols:
        df[c] = df[c].astype("string").str.strip()
    df[text_cols] = df[text_cols].replace("NULL", pd.NA)

    df = df.drop(columns=["Company"])

    before = len(df)
    df = df.drop_duplicates()
    print("duplicates removed:", before - len(df))

    before = len(df)
    df = df[(df.Adults + df.Children.fillna(0) + df.Babies) > 0]
    print("no-guest rows removed:", before - len(df))

    before = len(df)
    df = df[df.ADR > 0]
    print("ADR<=0 rows removed:", before - len(df))

    df["Children"] = df["Children"].fillna(0)
    df["Country"] = df["Country"].fillna("Unknown")
    df["Agent"] = df["Agent"].fillna("Unknown")

    print("rows at end:", len(df))
    print("cancel rate at end:", round(df.IsCanceled.mean(), 3))
    print("missing left:", df.isna().sum().sum())

    df.to_csv("data/H2_clean.csv", index=False)
    print("saved data/H2_clean.csv")

if __name__ == "__main__":
    main()