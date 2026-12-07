import pandas as pd

def main():
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")
    y_train = pd.read_csv("data/y_train.csv").iloc[:, 0]

    print("--- 1. target inside features? ---")
    print("IsCanceled in X:", "IsCanceled" in X_train.columns)

    print("\n--- 2. known leaky columns ---")
    for c in ["ReservationStatus", "ReservationStatusDate"]:
        print(c, "in X:", c in X_train.columns)

    print("\n--- 3. correlation with target ---")
    num = X_train.select_dtypes(include="number")
    corr = num.corrwith(y_train).abs().sort_values(ascending=False)
    print(corr.head(8).round(3))

    print("\n--- 4. constant columns ---")
    const = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    print(const)

    print("\n--- 5. train/test overlap ---")
    y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]
    tr = set(map(tuple, X_train.values))
    te = set(map(tuple, X_test.values))
    overlap = tr & te
    print("identical rows in both:", len(overlap))

    train_labels = {}
    for row, label in zip(map(tuple, X_train.values), y_train):
        train_labels.setdefault(row, set()).add(label)

    same = 0
    diff = 0
    for row, label in zip(map(tuple, X_test.values), y_test):
        if row in train_labels:
            if label in train_labels[row]:
                same += 1
            else:
                diff += 1
    print("overlap rows in test with same label:", same)
    print("overlap rows in test with different label:", diff)
if __name__ == "__main__":
    main()