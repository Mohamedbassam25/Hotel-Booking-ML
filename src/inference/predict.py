"""Score one booking with the saved artifacts.

The application never retrains. It loads artifacts/*.joblib once, takes a single
booking as a dictionary, checks it, rebuilds the engineered columns the same way
src/data/features.py does, and returns the ADR prediction, the cancellation
probability and the cluster the booking falls into.

A booking is given with human fields, not with the 25 model columns:

    LeadTime, ArrivalDateMonth, ArrivalDateYear, ArrivalDateDayOfMonth,
    StaysInWeekendNights, StaysInWeekNights, Adults,
    Children, Babies, Meal, MarketSegment, DistributionChannel, IsRepeatedGuest,
    PreviousCancellations, PreviousBookingsNotCanceled, ReservedRoomType,
    CustomerType, RequiredCarParkingSpaces, TotalOfSpecialRequests,
    CountryGroup, HasAgent

or with an arrival date instead of the three calendar fields, in which case the
calendar fields are derived from it. ArrivalDateWeekNumber (the H2 file's own
Sunday-start rule), ArrivalMonth, TotalNights, TotalGuests and IsFamily are always
derived, never typed, so a single sample cannot contradict itself.

The row is then clipped at the same training 99th-percentile caps that
src/preprocessing/outliers.py applied to X_train (saved in artifacts/metadata.json),
after the derived columns are built, in the same order as the training data.
The allowed category values are read from the fitted one-hot encoder.
"""

import json
import sys
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIG_PATH = REPO_ROOT / "config.yaml"
ARTIFACT_DIR = REPO_ROOT / "artifacts"
DEFAULT_ARTIFACTS = {
    "regression": "artifacts/regression.joblib",
    "classification": "artifacts/classification.joblib",
    "clustering": "artifacts/kmeans.joblib",
}
PROFILE_CSV = REPO_ROOT / "outputs" / "clusters_profile.csv"
KMEANS_CSV = REPO_ROOT / "outputs" / "clustering_kmeans_search.csv"

MARKET_SEGMENTS = ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate",
                   "Aviation", "Complementary", "Undefined"]
DISTRIBUTION_CHANNELS = ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
MEALS = ["BB", "SC", "HB", "FB"]
CUSTOMER_TYPES = ["Transient", "Transient-Party", "Contract", "Group"]
ROOM_TYPES = ["A", "B", "C", "D", "E", "F", "G"]
COUNTRY_GROUPS = ["PRT", "FRA", "DEU", "GBR", "ESP", "ITA", "BEL", "BRA", "USA",
                  "NLD", "Other"]
MONTH_NUMBERS = {name: number for number, name in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}

SEGMENT_NAMES = {
    2: "the mass market",
    0: "the far-ahead planners",
    4: "the last-minute solo booking",
    1: "the high-rate larger party",
    3: "the long stay",
}

INT_FIELDS = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
              "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
              "PreviousBookingsNotCanceled", "RequiredCarParkingSpaces",
              "TotalOfSpecialRequests", "HasAgent"]
CHOICE_FIELDS = {
    "Meal": MEALS,
    "MarketSegment": MARKET_SEGMENTS,
    "DistributionChannel": DISTRIBUTION_CHANNELS,
    "ReservedRoomType": ROOM_TYPES,
    "CustomerType": CUSTOMER_TYPES,
    "CountryGroup": COUNTRY_GROUPS,
}
LIMITS = {
    "LeadTime": (0, 730),
    "StaysInWeekendNights": (0, 7),
    "StaysInWeekNights": (0, 30),
    "Adults": (0, 10),
    "Children": (0, 10),
    "Babies": (0, 10),
    "IsRepeatedGuest": (0, 1),
    "PreviousCancellations": (0, 20),
    "PreviousBookingsNotCanceled": (0, 50),
    "RequiredCarParkingSpaces": (0, 5),
    "TotalOfSpecialRequests": (0, 10),
    "HasAgent": (0, 1),
}


class BookingError(ValueError):
    """A booking that cannot be scored, with a readable reason."""


def load_config() -> dict:
    """The project configuration, which names the artifact files."""
    if not CONFIG_PATH.exists():
        return {}
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}


def artifact_path(kind: str) -> Path:
    """Where config.yaml says an artifact lives, with a fallback for a missing config."""
    configured = load_config().get("paths", {}).get("artifacts", {}).get(kind)
    return REPO_ROOT / (configured or DEFAULT_ARTIFACTS[kind])


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    """Load the fitted pipelines and their metadata once per process."""
    paths = {
        "adr": artifact_path("regression"),
        "cancel": artifact_path("classification"),
        "segmenter": artifact_path("clustering"),
    }
    missing = [str(path.relative_to(REPO_ROOT)) for path in paths.values() if not path.exists()]
    if missing:
        raise BookingError(
            "artifacts are missing: " + ", ".join(missing)
            + ". Run `python src/inference/fit_artifacts.py` once, from the repository root."
        )
    artifacts = {name: joblib.load(path) for name, path in paths.items()}
    metadata_path = ARTIFACT_DIR / "metadata.json"
    defaults_path = ARTIFACT_DIR / "defaults.json"
    artifacts["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    artifacts["defaults"] = json.loads(defaults_path.read_text(encoding="utf-8")) if defaults_path.exists() else {}
    return artifacts


def input_columns() -> list:
    """The 25 model columns, in the order the artifacts were fitted on."""
    artifacts = load_artifacts()
    columns = artifacts["metadata"].get("input_columns")
    if not columns:
        raise BookingError("artifacts/metadata.json has no input_columns; refit the artifacts")
    return columns


def arrival_week_number(day: date) -> int:
    """The week number the H2 file uses: weeks start on Sunday and week 1 holds 1 January.

    This rule reproduces ArrivalDateWeekNumber on all 79,330 rows of data/H2.csv
    (src/preprocessing/audit.py checks it). ISO weeks differ on most rows, for example
    16 June 2016 is week 25 in the data and ISO week 24.
    """
    sunday_offset = (date(day.year, 1, 1).weekday() + 1) % 7
    return (day.timetuple().tm_yday - 1 + sunday_offset) // 7 + 1


def choice_fields() -> dict:
    """The allowed value of every category field, read from the fitted one-hot encoder.

    The lists in CHOICE_FIELDS are the fallback and the display order; a value is only
    offered when the saved classifier actually saw it during training.
    """
    try:
        pre = load_artifacts()["cancel"]["pre"]
        columns = pre.transformers_[1][2]
        categories = pre.named_transformers_["cat"]["onehot"].categories_
    except (BookingError, KeyError, AttributeError, IndexError):
        return dict(CHOICE_FIELDS)
    fitted = {column: [str(value) for value in values] for column, values in zip(columns, categories)}
    fields = {}
    for name, fallback in CHOICE_FIELDS.items():
        seen = fitted.get(name)
        if not seen:
            fields[name] = list(fallback)
            continue
        ordered = [value for value in fallback if value in seen]
        fields[name] = ordered + [value for value in seen if value not in ordered]
    return fields


def outlier_caps() -> dict:
    """The training 99th-percentile caps from outliers.py, as saved in artifacts/metadata.json."""
    return {name: float(limit) for name, limit in load_artifacts()["metadata"].get("outlier_caps", {}).items()}


def apply_caps(row: dict) -> list:
    """Clip a model row at the training caps, exactly as outliers.py clipped X_train. Returns the clipped names."""
    clipped = []
    for name, limit in outlier_caps().items():
        if name in row and row[name] > limit:
            row[name] = int(limit) if isinstance(row[name], (int, np.integer)) and float(limit).is_integer() else limit
            clipped.append(name)
    return clipped


DEFAULT_ARRIVAL = "2016-06-16"


def default_booking() -> dict:
    """A representative booking, used to prefill a form or a template.

    The calendar fields are derived from one arrival date, so the command line and
    the web form prefill exactly the same booking and return the same numbers.
    """
    artifacts = load_artifacts()
    defaults = dict(artifacts["defaults"])
    for derived in ("TotalNights", "TotalGuests", "IsFamily", "ArrivalMonth",
                    "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth"):
        defaults.pop(derived, None)
    parsed = date.fromisoformat(DEFAULT_ARRIVAL)
    defaults["ArrivalDate"] = DEFAULT_ARRIVAL
    defaults["ArrivalDateYear"] = parsed.year
    defaults["ArrivalDateWeekNumber"] = arrival_week_number(parsed)
    defaults["ArrivalDateDayOfMonth"] = parsed.day
    defaults["ArrivalDateMonth"] = list(MONTH_NUMBERS)[parsed.month - 1]
    return defaults


def _coerce_int(name: str, value) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    raise BookingError(f"{name} must be a whole number, got {value!r}")


def validate(booking: dict) -> dict:
    """Check one booking and return it as clean values, or raise BookingError.

    Every problem is reported, not just the first, because the person typing the
    numbers is usually testing the form.
    """
    problems = []
    clean = dict(booking)

    for name in INT_FIELDS:
        if name not in clean or clean[name] in (None, ""):
            problems.append(f"{name} is required")
            continue
        try:
            number = _coerce_int(name, clean[name])
        except BookingError as error:
            problems.append(str(error))
            continue
        low, high = LIMITS[name]
        if not low <= number <= high:
            problems.append(f"{name} must be between {low} and {high}, got {number}")
            continue
        clean[name] = number

    for name, allowed in choice_fields().items():
        value = clean.get(name)
        if value in (None, ""):
            problems.append(f"{name} is required")
        elif value not in allowed:
            problems.append(f"{name} must be one of {', '.join(allowed)}, got {value!r}")
        else:
            clean[name] = value

    calendar = ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"]
    parsed = None
    if clean.get("ArrivalDate"):
        try:
            parsed = date.fromisoformat(str(clean["ArrivalDate"]))
        except ValueError:
            problems.append(f"ArrivalDate must look like 2016-08-14, got {clean['ArrivalDate']!r}")
    elif all(clean.get(field) not in (None, "") for field in calendar):
        if clean["ArrivalDateMonth"] not in MONTH_NUMBERS:
            problems.append(f"ArrivalDateMonth must be a month name, got {clean['ArrivalDateMonth']!r}")
        else:
            try:
                parsed = date(_coerce_int("ArrivalDateYear", clean["ArrivalDateYear"]),
                              MONTH_NUMBERS[clean["ArrivalDateMonth"]],
                              _coerce_int("ArrivalDateDayOfMonth", clean["ArrivalDateDayOfMonth"]))
            except (BookingError, ValueError) as error:
                problems.append(f"the arrival date is not a real date: {error}")
    else:
        problems.append("give either ArrivalDate (2016-08-14) or ArrivalDateYear, ArrivalDateMonth and ArrivalDateDayOfMonth")

    if parsed is not None:
        if not 2015 <= parsed.year <= 2018:
            problems.append(f"ArrivalDate year must be between 2015 and 2018, got {parsed.year}")
        clean["ArrivalDateYear"] = parsed.year
        clean["ArrivalDateMonth"] = list(MONTH_NUMBERS)[parsed.month - 1]
        clean["ArrivalDateDayOfMonth"] = parsed.day
        clean["ArrivalDateWeekNumber"] = arrival_week_number(parsed)

    if problems:
        raise BookingError("this booking cannot be scored:\n  - " + "\n  - ".join(problems))
    return clean


def build_row(booking: dict) -> pd.DataFrame:
    """Turn a validated booking into the one-row frame the pipelines expect."""
    clean = validate(booking)
    row = dict(clean)
    row["TotalNights"] = clean["StaysInWeekendNights"] + clean["StaysInWeekNights"]
    row["TotalGuests"] = clean["Adults"] + clean["Children"] + clean["Babies"]
    row["IsFamily"] = int((clean["Children"] + clean["Babies"]) > 0)
    row["ArrivalMonth"] = MONTH_NUMBERS[clean["ArrivalDateMonth"]]
    clipped = apply_caps(row)
    if row["TotalNights"] < 1:
        raise BookingError("this booking cannot be scored:\n  - a booking needs at least one night "
                           "(StaysInWeekendNights + StaysInWeekNights must be at least 1)")
    if row["TotalGuests"] < 1:
        raise BookingError("this booking cannot be scored:\n  - a booking needs at least one guest "
                           "(Adults + Children + Babies must be at least 1)")
    columns = input_columns()
    missing = [column for column in columns if column not in row]
    if missing:
        raise BookingError("the artifacts expect columns this booking does not have: " + ", ".join(missing))
    frame = pd.DataFrame([{column: row[column] for column in columns}])
    frame.attrs["clipped"] = clipped
    return frame


def predict_adr(booking: dict) -> dict:
    artifacts = load_artifacts()
    frame = build_row(booking)
    value = float(artifacts["adr"].predict(frame)[0])
    adr_model = artifacts["metadata"].get("models", {}).get("adr", {})
    scores = adr_model.get("scores", {})
    return {
        "adr": round(value, 2),
        "clipped_inputs": frame.attrs.get("clipped", []),
        "model": adr_model.get("selected_model") or "regression model",
        "mae": scores.get("mae"),
        "rmse": scores.get("rmse"),
        "r2": scores.get("r2"),
    }


def predict_cancel(booking: dict) -> dict:
    artifacts = load_artifacts()
    frame = build_row(booking)
    probability = float(artifacts["cancel"].predict_proba(frame)[0][1])
    threshold = float(artifacts["metadata"].get("cancel_threshold", 0.5))
    scores = artifacts["metadata"].get("models", {}).get("cancel", {}).get("scores", {})
    return {
        "probability": round(probability, 4),
        "threshold": threshold,
        "will_cancel": probability >= threshold,
        "model": artifacts["metadata"].get("models", {}).get("cancel", {}).get("selected_model"),
        "f1": scores.get("f1"),
        "roc_auc": scores.get("roc_auc"),
    }


def segment_profile() -> pd.DataFrame:
    if not PROFILE_CSV.exists():
        raise BookingError(
            "outputs/clusters_profile.csv is missing. Run `python src/clustering/clusters_profile.py` first."
        )
    return pd.read_csv(PROFILE_CSV).set_index("cluster")


def segment_frame(booking: dict, adr: float) -> pd.DataFrame:
    """The five clustering inputs for one booking, with ADR clipped as the segmenter was fitted."""
    clean = validate(booking)
    clip = float(load_artifacts()["metadata"].get("adr_clip", 238.07))
    lead_time = min(float(clean["LeadTime"]), outlier_caps().get("LeadTime", float("inf")))
    return pd.DataFrame([{
        "LeadTime": lead_time,
        "TotalNights": clean["StaysInWeekendNights"] + clean["StaysInWeekNights"],
        "TotalGuests": clean["Adults"] + clean["Children"] + clean["Babies"],
        "ADR": min(float(adr), clip),
        "MarketSegment": clean["MarketSegment"],
    }])

def assign_cluster(frame: pd.DataFrame) -> int:
    """The deployed segmenter's cluster for one clustering frame."""
    return int(load_artifacts()["segmenter"].predict(frame)[0])
def predict_segment(booking: dict, adr: float = None) -> dict:
    """Assign the booking to a cluster, using the ADR prediction when none is given."""
    artifacts = load_artifacts()
    if adr is None:
        adr = float(artifacts["adr"].predict(build_row(booking))[0])
        source = "predicted by the regression model"
    else:
        source = "given"
    frame = segment_frame(booking, adr)
    cluster = assign_cluster(frame)
    profile = segment_profile()
    row = profile.loc[cluster]
    return {
        "cluster": cluster,
        "segment": SEGMENT_NAMES.get(cluster, f"cluster {cluster}"),
        "adr_used": round(float(adr), 2),
        "adr_for_segment": round(float(frame["ADR"].iloc[0]), 2),
        "adr_clipped": bool(float(adr) > float(frame["ADR"].iloc[0])),
        "adr_source": source,
        "bookings": int(row["bookings"]),
        "share_pct": float(row["share_pct"]),
        "mean_lead_time": float(row["mean_LeadTime"]),
        "mean_nights": float(row["mean_TotalNights"]),
        "mean_guests": float(row["mean_TotalGuests"]),
        "mean_adr": float(row["mean_ADR"]),
        "segment_mix": str(row["segment_mix"]),
        "description": str(row["interpretation"]),
    }


def predict_all(booking: dict, adr: float = None) -> dict:
    """Everything the application shows for one booking."""
    adr_result = predict_adr(booking)
    cancel_result = predict_cancel(booking)
    segment_result = predict_segment(booking, adr=adr)
    return {"adr": adr_result, "cancel": cancel_result, "segment": segment_result}
