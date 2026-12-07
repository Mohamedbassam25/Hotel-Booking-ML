import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    df = pd.read_csv("data/H2_features.csv")

    y = df["IsCanceled"]
    y_adr = df["ADR"]
    X = df.drop(columns=["IsCanceled", "ADR"])

    X_train, X_test, y_train, y_test, adr_train, adr_test = train_test_split(
        X, y, y_adr, test_size=0.2, random_state=42, stratify=y
    )

    print("train:", X_train.shape, "test:", X_test.shape)
    print("cancel rate train:", round(y_train.mean(), 3))
    print("cancel rate test:", round(y_test.mean(), 3))
    print("ADR target rows train:", len(adr_train), "test:", len(adr_test))

    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    y_train.to_csv("data/y_train.csv", index=False)
    y_test.to_csv("data/y_test.csv", index=False)
    adr_train.to_frame("ADR").to_csv("data/y_adr_train.csv", index=False)
    adr_test.to_frame("ADR").to_csv("data/y_adr_test.csv", index=False)
    print("saved split files in data/ (X, y, y_adr for train and test)")

if __name__ == "__main__":
    main()