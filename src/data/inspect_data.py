import pandas as pd

def main():
    df = pd.read_csv("data/H2.csv")

    print("shape:", df.shape)
    print("duplicate rows:", df.duplicated().sum())

    num = df.select_dtypes(include="number")
    print("\n--- numeric summary ---")
    print(num.describe().T[["min", "25%", "50%", "75%", "max"]])

    print("\n--- categorical columns ---")
    for c in df.select_dtypes(exclude="number").columns:
        print(f"{c}: {df[c].nunique()} unique")
        print("   top:", df[c].value_counts().head(3).to_dict())

    print("\n--- sanity ---")
    no_guests = ((df.Adults == 0) & (df.Children == 0) & (df.Babies == 0)).sum()
    print("rows with no guests:", no_guests)
    print("ADR <= 0:", (df.ADR <= 0).sum())
    print("LeadTime == 0:", (df.LeadTime == 0).sum())

if __name__ == "__main__":
    main()