import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET = "IsCanceled"
STATUS_COLUMNS = ["ReservationStatus", "ReservationStatusDate"]
REGRESSION_TARGET = "ADR"
TEST_FILE_PATTERN = re.compile(r"X_test|y_test|x_test|y_adr_test")
ALLOWED_TEST_READERS = {
    "src/preprocessing/split.py",
    "src/preprocessing/outliers.py",
    "src/preprocessing/pipeline.py",
    "src/preprocessing/audit.py",
    "src/evaluation/final_test.py",
}
MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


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


def training_country_counts(seed=42):
    """Rebuild the feature table with the raw Country kept aside, split it like split.py, count countries on train rows."""
    df = pd.read_csv(REPO_ROOT / "data" / "H2_clean.csv")
    df["ArrivalMonth"] = df["ArrivalDateMonth"].map(MONTHS)
    df = df.drop(columns=["ArrivalDateMonth"])
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = (df["Adults"] + df["Children"] + df["Babies"]).astype(int)
    df["IsFamily"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["HasAgent"] = (df["Agent"] != "Unknown").astype(int)
    top = df["Country"].value_counts().head(10).index
    df["CountryGroup"] = df["Country"].where(df["Country"].isin(top), "Other")
    df = df.drop(columns=["Agent", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType"])
    key = [c for c in df.columns if c not in (TARGET, "Country")]
    df = df.drop_duplicates(subset=key).drop(columns=["BookingChanges", "DepositType"])
    features = pd.read_csv(REPO_ROOT / "data" / "H2_features.csv")
    rebuilt = df.drop(columns=["Country"]).reset_index(drop=True)
    if not rebuilt.equals(features[rebuilt.columns]):
        raise ValueError("could not rebuild data/H2_features.csv; rerun the pipeline from clean_data.py")
    train, _ = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[TARGET])
    return set(top), set(train["Country"].value_counts().head(10).index)


def week_rule_mismatches():
    """Rows of data/H2.csv whose ArrivalDateWeekNumber differs from the week rule predict.py uses."""
    from datetime import date
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.inference.predict import arrival_week_number
    raw = pd.read_csv(REPO_ROOT / "data" / "H2.csv",
                      usecols=["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber"])
    rows = zip(raw["ArrivalDateYear"], raw["ArrivalDateMonth"].str.strip().map(MONTHS),
               raw["ArrivalDateDayOfMonth"], raw["ArrivalDateWeekNumber"])
    return sum(arrival_week_number(date(y, m, d)) != w for y, m, d, w in rows)


def scripts_reading_test_split():
    """Every Python file under src/ or tests/ or main.py that names a test-split file."""
    files = [REPO_ROOT / "main.py", *sorted((REPO_ROOT / "src").rglob("*.py"))]
    tests = REPO_ROOT / "tests"
    if tests.exists():
        files += sorted(tests.rglob("*.py"))
    readers = set()
    for path in files:
        if TEST_FILE_PATTERN.search(path.read_text(encoding="utf-8")):
            readers.add(path.relative_to(REPO_ROOT).as_posix())
    return readers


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

    post_booking = [c for c in ["BookingChanges", "AssignedRoomType", "DepositType"]
                    if c in X_train.columns or c in X_test.columns]
    checks.append(("BookingChanges, AssignedRoomType and DepositType are not columns of X", post_booking))

    full_top, train_top = training_country_counts()
    country_gap = sorted(full_top ^ train_top)
    checks.append((
        "CountryGroup's top 10 countries are the same when counted on training rows only",
        country_gap,
    ))

    wrong_weeks = week_rule_mismatches()
    checks.append((
        "the week rule used for new bookings reproduces ArrivalDateWeekNumber on every raw row",
        [f"{wrong_weeks} rows differ"] if wrong_weeks else [],
    ))

    extra_readers = sorted(scripts_reading_test_split() - ALLOWED_TEST_READERS)
    checks.append((
        "only the split, outlier, audit, pipeline self-check and final_test scripts name the test files",
        extra_readers,
    ))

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
