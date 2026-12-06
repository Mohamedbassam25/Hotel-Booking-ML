import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    df = pd.read_csv("data/H2_features.csv")
    X = df.drop(columns=["IsCanceled"])
    y = df["IsCanceled"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("train:", X_train.shape, "test:", X_test.shape)
    print("cancel rate train:", round(y_train.mean(), 3))
    print("cancel rate test:", round(y_test.mean(), 3))

    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    y_train.to_csv("data/y_train.csv", index=False)
    y_test.to_csv("data/y_test.csv", index=False)
    print("saved split files in data/")

if __name__ == "__main__":
    main()