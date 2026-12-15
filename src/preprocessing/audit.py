import sys

import pandas as pd

TARGET = "IsCanceled"
STATUS_COLUMNS = ["ReservationStatus", "ReservationStatusDate"]
REGRESSION_TARGET = "ADR"


def load_split():
    """Read the four split files. Targets come back as series."""
    X_train = pd.read_csv("data/X_train.csv")
    X_test = pd.read_csv("data/X_test.csv")
    y_train = pd.read_csv("data/y_train.csv").iloc[:, 0]
    y_test = pd.read_csv("data/y_test.csv").iloc[:, 0]
    return X_train, X_test, y_train, y_test


def print_sections(X_train, X_test, y_train, y_test):
    """The five sections the report quotes. Warnings only, never failing."""
    print("--- 1. target inside features? ---")
    print("IsCanceled in X:", "IsCanceled" in X_train.columns)

    print("\n--- 2. known leaky columns ---")
    for c in STATUS_COLUMNS:
        print(c, "in X:", c in X_train.columns)

    print("\n--- 3. correlation with target ---")
    num = X_train.select_dtypes(include="number")
    corr = num.corrwith(y_train).abs().sort_values(ascending=False)
    print(corr.head(8).round(3))

    print("\n--- 4. constant columns ---")
    const = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    print(const)

    print("\n--- 5. train/test overlap ---")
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


def run_checks(X_train, X_test):
    """Hard invariants. Each one returns the offending columns, empty when it holds."""
    checks = []

    leaked_target = [TARGET] if TARGET in X_train.columns or TARGET in X_test.columns else []
    checks.append(("IsCanceled is not a column of X_train or X_test", leaked_target))

    leaked_status = [
        c for c in STATUS_COLUMNS if c in X_train.columns or c in X_test.columns
    ]
    checks.append((
        "ReservationStatus and ReservationStatusDate are not columns of X_train or X_test",
        leaked_status,
    ))

    constants = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    checks.append(("X_train has no constant columns", constants))

    # ADR is the regression target; it must never reach a classification feature set.
    leaked_regression_target = (
        [REGRESSION_TARGET]
        if REGRESSION_TARGET in X_train.columns or REGRESSION_TARGET in X_test.columns
        else []
    )
    checks.append(("ADR is not a column of X_train or X_test", leaked_regression_target))

    return checks


def print_checks(checks):
    """One PASS/FAIL line per check, then a count of the failures."""
    print("\n--- 6. hard checks ---")
    failed = 0
    for name, offenders in checks:
        if offenders:
            failed += 1
            print(f"FAIL  {name}: found {', '.join(offenders)}")
        else:
            print(f"PASS  {name}")
    if failed:
        print(f"\n{failed} of {len(checks)} hard checks failed")
    else:
        print(f"\nall {len(checks)} hard checks passed")
    return failed


def main():
    X_train, X_test, y_train, y_test = load_split()
    print_sections(X_train, X_test, y_train, y_test)
    failed = print_checks(run_checks(X_train, X_test))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
