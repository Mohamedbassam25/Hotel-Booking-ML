import pandas as pd

def main():
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")
    y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]

    train_keys = set(map(tuple, X_train.values))
    keep = [tuple(r) not in train_keys for r in X_test.values]

    print("test rows before:", len(X_test))
    print("overlapping removed:", len(X_test) - sum(keep))

    X_test[keep].to_csv("data/X_test.csv", index=False)
    y_test[keep].to_csv("data/y_test.csv", index=False)
    print("test rows after:", sum(keep))

if __name__ == "__main__":
    main()