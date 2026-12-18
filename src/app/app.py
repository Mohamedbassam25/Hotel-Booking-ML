"""Web interface for the City Hotel (H2) booking project.

Run from the repository root:

    python main.py app
    streamlit run src/app/app.py

Every page reads files the pipeline already wrote (outputs/, artifacts/, data/H2.csv).
The models are loaded once from artifacts/ and are never retrained when a booking is
scored. A page whose input file is missing says which command creates it instead of
failing, so the application also opens on a fresh clone.
"""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import predict as scoring

OUTPUTS = REPO_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TUNING = OUTPUTS / "tuning"
ARTIFACTS = REPO_ROOT / "artifacts"
DATA = REPO_ROOT / "data"

TEAM = [
    ("Youssef Amr", "Eng-Youssef-Amr-Abdelrahman", "ADR regression, shared results recorder, tests"),
    ("Youssef Elnaggar", "Yousef-Elnaggar", "IsCanceled classification"),
    ("Mohamed Fawzy", "hsjsbsbsbbsgg", "Clustering and this application"),
    ("Ziad", "Zeyad-Ibrahem", "Shared metrics, tuning engine, configuration, command line, final test"),
    ("Mohamed Bassam", "Mohamedbassam25", "Data pipeline, leakage audit, PCA and LDA, inference and artifacts"),
]

EXCLUDED_COLUMNS = [
    ("IsCanceled", "classification target", "Kept in data/y_train.csv, never in X; also kept out of clustering."),
    ("ADR", "regression target", "Kept in data/y_adr_train.csv, never in X for the supervised models."),
    ("ReservationStatus", "booking outcome", "Canceled / Check-Out / No-Show is the answer itself; removed in features.py."),
    ("ReservationStatusDate", "booking outcome", "Date the outcome was recorded; removed in features.py."),
    ("AssignedRoomType", "known only at check-in", "The room is assigned on arrival; removed in features.py."),
    ("BookingChanges", "known only after booking", "Amendments happen after confirmation; removed in features.py."),
    ("DaysInWaitingList", "known only after booking", "Waiting days accrue after the request; dropped by every model."),
    ("DepositType", "behaves like an outcome", "97% of Non Refund bookings in train are cancelled; removed in features.py."),
    ("Company", "95% missing", "Dropped in clean_data.py."),
    ("Agent", "224 identifiers", "Replaced by the HasAgent flag."),
    ("Country", "166 codes", "Replaced by CountryGroup: the 10 most frequent countries plus Other."),
]

PRESETS = {
    "Typical online booking": {},
    "Planned far ahead": {"LeadTime": 220, "MarketSegment": "Offline TA/TO", "TotalOfSpecialRequests": 0},
    "Last-minute solo trip": {"LeadTime": 3, "Adults": 1, "StaysInWeekendNights": 0, "StaysInWeekNights": 1,
                              "TotalOfSpecialRequests": 0},
    "Family summer holiday": {"LeadTime": 90, "Adults": 2, "Children": 2, "StaysInWeekendNights": 2,
                              "StaysInWeekNights": 5, "ArrivalDate": "2016-08-10", "TotalOfSpecialRequests": 2,
                              "ReservedRoomType": "F"},
    "Repeat corporate guest": {"LeadTime": 10, "Adults": 1, "MarketSegment": "Corporate",
                               "DistributionChannel": "Corporate", "IsRepeatedGuest": 1, "HasAgent": 0,
                               "PreviousBookingsNotCanceled": 3, "StaysInWeekendNights": 0,
                               "StaysInWeekNights": 2, "TotalOfSpecialRequests": 0},
}

st.set_page_config(page_title="City Hotel booking intelligence", page_icon="🏨", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    .hero {padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1.2rem;
           background: linear-gradient(120deg, #0f3d5e 0%, #1f6f8b 60%, #2a9d8f 100%); color: #ffffff;}
    .hero h1 {color: #ffffff; margin: 0 0 .3rem 0; font-size: 1.9rem;}
    .hero p {color: #e8f4f2; margin: 0; font-size: 1rem;}
    .verdict {padding: .9rem 1.1rem; border-radius: 10px; font-weight: 600; margin: .4rem 0 .8rem 0;}
    .verdict.keep {background: #e7f5ee; color: #135c3a; border: 1px solid #b6e2c9;}
    .verdict.cancel {background: #fdecea; color: #8a1c13; border: 1px solid #f5c2bd;}
    .muted {color: #6b7280; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def artifacts():
    return scoring.load_artifacts()


@st.cache_data
def read_csv(path: str):
    return pd.read_csv(path)


@st.cache_data
def read_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def artifacts_or_none():
    try:
        return artifacts()
    except scoring.BookingError:
        return None


@st.cache_data
def configured_models(task: str) -> tuple:
    """The models config.yaml runs for one task, in its order."""
    config = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    return tuple(config["tasks"][task]["models"])


def table(name: str):
    path = OUTPUTS / name
    if not path.exists():
        st.info(f"outputs/{name} has not been created yet. Run `python main.py train --task all`.")
        return None
    frame = read_csv(str(path))
    # outputs/results_<task>.csv keeps a row for every model ever scored, including models the
    # pipeline no longer runs; every page shows only the models config.yaml lists now, exactly
    # as src/evaluation/compare_supervised.py does for the comparison tables.
    if name.startswith("results_") and "model" in frame.columns:
        task = name[len("results_"):-len(".csv")]
        if task in ("regression", "classification", "clustering"):
            frame = frame[frame["model"].isin(configured_models(task))]
    return frame


def show_table(frame, **kwargs):
    if frame is not None:
        st.dataframe(frame, use_container_width=True, hide_index=True, **kwargs)


def figure(name: str, caption: str = None):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"outputs/figures/{name} has not been created yet.")


def card(column, label: str, value: str, note: str = None):
    column.metric(label, value, border=True)
    if note:
        column.caption(note)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def final_test_row(task: str):
    frame = table("final_test_results.csv")
    if frame is None or task not in set(frame["task"]):
        return None
    return frame[frame["task"] == task].iloc[0]


def final_test_is_current(bundle) -> bool:
    frame = table("final_test_results.csv")
    if frame is None or bundle is None or "artifacts_fitted_at" not in frame.columns:
        return False
    return set(frame["artifacts_fitted_at"].astype(str)) == {str(bundle["metadata"].get("fitted_at"))}


def page_overview():
    hero("City Hotel booking intelligence",
         "Predict the nightly rate, flag likely cancellations and place each booking in a customer segment, "
         "using only what is known when the booking is confirmed.")
    bundle = artifacts_or_none()
    meta = bundle["metadata"] if bundle else {}
    models = meta.get("models", {})
    adr_cv = models.get("adr", {}).get("scores", {})
    cancel_cv = models.get("cancel", {}).get("scores", {})
    adr_test = final_test_row("regression")
    cancel_test = final_test_row("classification")

    first, second, third, fourth = st.columns(4)
    card(first, "Raw bookings (H2)", "79,330", "31 source columns")
    card(second, "Training rows", f"{meta.get('training_rows', 40852):,}", "plus 10,214 locked test rows")
    card(third, "ADR model, test MAE", f"{adr_test['mae']:.2f}" if adr_test is not None else "n/a",
         f"chronological CV MAE {adr_cv.get('mae', float('nan')):.2f}")
    card(fourth, "Cancellation model, test F1", f"{cancel_test['f1']:.3f}" if cancel_test is not None else "n/a",
         f"chronological CV F1 {cancel_cv.get('f1', float('nan')):.3f}")

    st.subheader("How the project works")
    steps = pd.DataFrame([
        ("1. Clean", "src/data/clean_data.py", "drop Company, empty and zero-price bookings, fix NULL text"),
        ("2. Engineer", "src/data/features.py", "derive nights, guests, family, agent and country group; drop outcome columns; deduplicate"),
        ("3. Split", "src/preprocessing/split.py", "80/20 stratified on IsCanceled, seed 42; the test part stays locked"),
        ("4. Cap", "src/preprocessing/outliers.py", "clip six count columns at the training 99th percentile"),
        ("5. Compare", "baseline.py and tune.py per task", "every candidate model of a task, untuned and tuned, chronological 5-fold CV"),
        ("6. Reduce", "src/features/dimred_compare.py", "original features vs PCA vs LDA"),
        ("7. Deploy", "src/inference/fit_artifacts.py", "fit the selected pipelines once and save them in artifacts/"),
        ("8. Test once", "src/evaluation/final_test.py", "score the deployed artifacts on the locked test split"),
    ], columns=["Step", "Script", "What it does"])
    show_table(steps)

    st.subheader("Prediction point")
    st.write("We predict at booking confirmation; anything unknown then is excluded. Every model and the "
             "clustering only see columns that exist at that moment.")

    st.subheader("Team")
    show_table(pd.DataFrame(
        [(name, f"https://github.com/{account}", role) for name, account, role in TEAM],
        columns=["Member", "GitHub", "Ownership"],
    ), column_config={"GitHub": st.column_config.LinkColumn("GitHub")})


def page_dataset():
    st.header("Dataset and exploratory analysis")
    raw_path = DATA / "H2.csv"
    if raw_path.exists():
        raw = read_csv(str(raw_path))
        first, second, third, fourth = st.columns(4)
        first.metric("Raw rows", f"{len(raw):,}", border=True)
        second.metric("Columns", raw.shape[1], border=True)
        third.metric("Exact duplicate rows", f"{int(raw.duplicated().sum()):,}", border=True)
        fourth.metric("Raw cancellation rate", f"{raw['IsCanceled'].mean():.1%}", border=True)
        missing = raw.isna().sum()
        missing = missing[missing > 0]
        text_null = {column: int((raw[column].astype(str).str.strip() == "NULL").sum())
                     for column in ("Agent", "Company") if column in raw.columns}
        left, right = st.columns(2)
        with left:
            st.subheader("Missing values in the raw file")
            show_table(pd.DataFrame(
                [(c, int(v), "empty cell") for c, v in missing.items()]
                + [(c, v, "the text NULL") for c, v in text_null.items()],
                columns=["Column", "Rows", "Kind"]))
        with right:
            st.subheader("Column types")
            kinds = raw.dtypes.astype(str).value_counts().rename_axis("type").reset_index(name="columns")
            show_table(kinds)
    else:
        st.warning("data/H2.csv is missing from the checkout.")

    st.subheader("From raw file to modelling table")
    funnel = pd.DataFrame([
        ("Raw H2.csv", 79330, "as downloaded"),
        ("After cleaning", 78092, "167 bookings with no guests and 1,071 with ADR <= 0 removed"),
        ("After deduplication", 51066, "27,026 rows with identical booking features removed"),
        ("Training split", 40852, "80%, stratified on IsCanceled, seed 42"),
        ("Locked test split", 10214, "20%, opened once by final_test.py"),
    ], columns=["Stage", "Rows", "What happened"])
    st.bar_chart(funnel.set_index("Stage")["Rows"], horizontal=True, height=260)
    show_table(funnel, column_config={"Rows": st.column_config.NumberColumn(format="%d")})

    features = DATA / "H2_features.csv"
    if features.exists():
        frame = read_csv(str(features))
        st.subheader("Modelling table")
        first, second, third, fourth = st.columns(4)
        first.metric("Bookings", f"{len(frame):,}", border=True)
        second.metric("Cancellation rate", f"{frame['IsCanceled'].mean():.1%}", border=True)
        third.metric("Median ADR", f"{frame['ADR'].median():.2f}", border=True)
        fourth.metric("Median lead time", f"{frame['LeadTime'].median():.0f} days", border=True)
        left, right = st.columns(2)
        with left:
            st.caption("Bookings by market segment")
            st.bar_chart(frame["MarketSegment"].value_counts(), horizontal=True, height=300)
        with right:
            st.caption("Cancellation rate by market segment")
            rate = frame.groupby("MarketSegment")["IsCanceled"].mean().sort_values()
            st.bar_chart(rate, horizontal=True, height=300)
    else:
        st.info("data/H2_features.csv is generated, not committed. Run `python main.py train --task data` "
                "to see the live summary of the modelling table.")

    st.subheader("Figures")
    left, right = st.columns(2)
    with left:
        figure("adr_hist.png", "ADR distribution")
        figure("corr_matrix.png", "Correlation of numeric columns")
    with right:
        figure("leadtime_hist.png", "Lead time distribution")
        figure("cancel_by_segment.png", "Cancellations by market segment")


def page_leakage():
    st.header("Leakage audit")
    st.write("Leakage means a column the model would not have at prediction time, or information from the "
             "test rows, reaches training. The project removes it at three levels.")
    st.subheader("1. Columns that never reach a model")
    show_table(pd.DataFrame(EXCLUDED_COLUMNS, columns=["Column", "Why it is excluded", "Where"]))
    st.subheader("2. Fitting happens inside the folds")
    st.write("The imputer, scaler, one-hot encoder, PCA and LDA all sit inside a scikit-learn Pipeline, so in "
             "every cross-validation fold they are fitted on that fold's training rows only. Folds are "
             "chronological on the booking date (arrival date minus lead time), so a model is never validated "
             "on bookings made before the ones it learned from.")
    st.subheader("3. The test split is locked")
    st.write("Only split.py, outliers.py, audit.py, the self-check in pipeline.py and final_test.py name the "
             "test files; audit.py fails if any other script does. final_test.py refuses to score the test "
             "split a second time for the same artifacts.")
    st.subheader("Known limitations")
    st.markdown(
        "- The outlier caps are computed on the whole training split before cross-validation, so validation "
        "rows had a very small influence on six count columns.\n"
        "- The train/test split is random, so the same returning guest can appear on both sides; the test "
        "score is therefore optimistic for future bookings, and the chronological CV score is the realistic one.\n"
        "- 200 booking patterns appeared with both outcomes; deduplication keeps the first of each."
    )
    if st.button("Run the leakage audit now"):
        with st.spinner("Running src/preprocessing/audit.py ..."):
            completed = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "preprocessing" / "audit.py")],
                                       cwd=REPO_ROOT, capture_output=True, text=True)
        if completed.returncode == 0:
            st.success("All hard checks passed.")
        else:
            st.error("The audit failed or the data files are missing. Run `python main.py train --task data` first.")
        st.code(completed.stdout or completed.stderr)


def supervised_comparison(task: str, metrics: list, lower_is_better: set):
    frame = table(f"results_{task}.csv")
    if frame is None:
        return
    chosen = st.radio("Metric", metrics, horizontal=True, key=f"metric_{task}")
    wide = frame.pivot(index="model", columns="stage", values=chosen).reindex(columns=["baseline", "tuned"])
    st.bar_chart(wide, stack=False, height=320, y_label=chosen)
    hint = "lower is better" if chosen in lower_is_better else "higher is better"
    st.caption(f"{chosen}: {hint}. Chronological 5-fold cross-validation on the training split only.")
    columns = ["model", "stage", *metrics, "fit_seconds"]
    show_table(frame[[c for c in columns if c in frame.columns]].round(4))


def page_comparison():
    st.header("Model comparison")
    bundle = artifacts_or_none()
    models = bundle["metadata"].get("models", {}) if bundle else {}
    regression_tab, classification_tab, dimred_tab, clustering_tab = st.tabs(
        ["Regression (ADR)", "Classification (IsCanceled)", "PCA and LDA", "Clustering"])
    with regression_tab:
        st.write(f"Selection rule: lowest tuned MAE, with the tie-band recorded in config.yaml "
                 f"(rows within 0.05 MAE are tied and the lower RMSE decides). Selected: "
                 f"**{models.get('adr', {}).get('selected_model', 'n/a')}**.")
        supervised_comparison("regression", ["mae", "rmse", "r2", "mse"], {"mae", "rmse", "mse"})
    with classification_tab:
        st.write(f"Selection rule: highest tuned F1 for the cancellation class. Selected: "
                 f"**{models.get('cancel', {}).get('selected_model', 'n/a')}**.")
        supervised_comparison("classification",
                              ["f1", "recall", "precision", "accuracy", "roc_auc", "average_precision"], set())
    with dimred_tab:
        frame = table("comparison_dimred.csv")
        if frame is not None:
            frame = frame.assign(run=frame["model"] + " · " + frame["features"])
            st.bar_chart(frame.set_index("run")[["f1", "roc_auc"]], stack=False, height=300)
            show_table(frame.drop(columns=["run"]).round(4))
        st.caption("PCA keeps 21 components (95% of the variance of the preprocessed training matrix); LDA has "
                   "one component because the target has two classes. Neither beats the original features on F1 "
                   "or ROC-AUC, so the deployed models use the original features.")
        figure("pca_explained_variance.png", "Cumulative explained variance of PCA")
    with clustering_tab:
        frame = table("comparison_clustering.csv")
        if frame is not None:
            frame = frame.assign(run=frame["algorithm"] + " · " + frame["version"])
            st.bar_chart(frame.set_index("run")["silhouette"], height=280)
            show_table(frame.drop(columns=["run", "source"], errors="ignore"))
        st.caption("K-Means is scored on all 40,852 training rows; agglomerative clustering and GMM on one common "
                   "5,000-row sample (seed 42), so the evaluation_rows column matters when comparing them. A "
                   "configuration is eligible only if its smallest cluster holds at least 1% of the rows.")
        same = table("clustering_kmeans_sample_check.csv")
        if same is not None:
            st.write("K-Means scored on the same 5,000-row sample, for a like-for-like comparison:")
            show_table(same)


def page_tuning():
    st.header("Hyperparameter tuning")
    st.write("RandomizedSearchCV through src/tuning/search.py, on the chronological 5-fold split of the "
             "training data, seed 42. Regression optimises MAE, classification optimises F1. The test split "
             "is never used.")
    files = sorted(TUNING.glob("*.json")) if TUNING.exists() else []
    # outputs/tuning keeps the search record of every model ever run; the page lists the models
    # the pipeline runs today, which are the ones in config.yaml.
    try:
        from src.tuning.search import _load_config
        tasks = _load_config()["tasks"]
        configured = {f"{task_name}_{model}"
                      for task_name, spec in tasks.items() for model in spec.get("models", [])}
        files = [path for path in files if path.stem in configured]
    except Exception:
        pass
    if files:
        name = st.selectbox("Search", [path.stem for path in files])
        payload = read_json(str(TUNING / f"{name}.json"))
        task, model = name.split("_", 1)
        spaces = {}
        try:
            if task == "regression":
                from src.regression.tune import SEARCH_SPACES as spaces
            else:
                from src.classification.tune import SEARCH_SPACES as spaces
        except Exception:
            spaces = {}
        left, middle, right = st.columns(3)
        score = payload.get("best_score_")
        label = "Best mean fold MAE" if task == "regression" else "Best mean fold F1"
        shown = -score if (task == "regression" and score is not None) else score
        left.metric(label, f"{shown:.4f}" if shown is not None else "n/a", border=True)
        results = payload.get("cv_results_", {})
        middle.metric("Settings tried", len(results.get("params", [])), border=True)
        space = spaces.get(model, {})
        combos = 1
        for values in space.values():
            combos *= len(values)
        right.metric("Size of the search space", combos if space else "n/a", border=True)
        st.subheader("Best settings")
        st.json(payload.get("best_params_", {}))
        if space:
            st.subheader("Search space")
            show_table(pd.DataFrame([(key.replace("model__", ""), ", ".join(map(str, values)))
                                     for key, values in space.items()], columns=["Parameter", "Values"]))
        if results.get("params"):
            st.subheader("Every setting tried")
            tried = pd.DataFrame(results["params"])
            tried.columns = [c.replace("model__", "") for c in tried.columns]
            mean = pd.Series(results["mean_test_score"], dtype="float")
            tried.insert(0, "rank", results["rank_test_score"])
            tried["mean CV score"] = -mean if task == "regression" else mean
            tried["std"] = results["std_test_score"]
            show_table(tried.sort_values("rank").round(4).astype(str))
    else:
        st.info("No tuning results yet. Run `python main.py tune --task regression` and "
                "`python main.py tune --task classification`.")

    st.subheader("Clustering parameter searches")
    choice = st.radio("Algorithm", ["K-Means", "Agglomerative", "Gaussian mixture"], horizontal=True)
    names = {"K-Means": "clustering_kmeans_search.csv", "Agglomerative": "clustering_hierarchical_search.csv",
             "Gaussian mixture": "clustering_gmm_search.csv"}
    frame = table(names[choice])
    show_table(frame)
    if choice == "Agglomerative":
        figure("clusters_dendrogram.png", "Ward dendrogram on the 5,000-row evaluation sample")
    elif choice == "Gaussian mixture":
        st.caption("BIC is reported as a second view; the selection rule is silhouette among eligible settings.")
    else:
        figure("clusters_elbow.png", "Inertia and silhouette against k")


def booking_from_preset(defaults: dict, preset: dict) -> dict:
    booking = dict(defaults)
    booking.update(preset)
    return booking


def page_predict():
    st.header("Score a booking")
    bundle = artifacts_or_none()
    if bundle is None:
        st.warning("The saved models are missing. Run `python src/inference/fit_artifacts.py` once, then reload.")
        return
    choices = scoring.choice_fields()
    caps = scoring.outlier_caps()
    preset_name = st.radio("Start from an example", list(PRESETS), horizontal=True)
    booking = booking_from_preset(scoring.default_booking(), PRESETS.get(preset_name or "Typical online booking", {}))

    def pick(label, field, key):
        options = choices[field]
        value = booking.get(field)
        return st.selectbox(label, options, index=options.index(value) if value in options else 0, key=key)

    suffix = preset_name or "default"
    with st.form("booking"):
        st.subheader("Stay")
        first, second, third = st.columns(3)
        with first:
            lead_time = st.number_input("Lead time (days)", 0, 730, int(booking["LeadTime"]), key=f"lead{suffix}",
                                        help=f"Values above the training cap of {caps.get('LeadTime', 336):.0f} days "
                                             f"are scored at the cap.")
            arrival = st.date_input("Arrival date", date.fromisoformat(booking["ArrivalDate"]),
                                    min_value=date(2015, 1, 1), max_value=date(2018, 12, 31), key=f"arr{suffix}")
        with second:
            weekend_nights = st.number_input("Weekend nights", 0, 7, int(booking["StaysInWeekendNights"]),
                                             key=f"wkd{suffix}")
            week_nights = st.number_input("Week nights", 0, 30, int(booking["StaysInWeekNights"]), key=f"wk{suffix}")
        with third:
            room_type = pick("Reserved room type", "ReservedRoomType", f"room{suffix}")
            meal = pick("Meal plan", "Meal", f"meal{suffix}")

        st.subheader("Guests")
        first, second, third = st.columns(3)
        with first:
            adults = st.number_input("Adults", 0, 10, int(booking["Adults"]), key=f"ad{suffix}")
        with second:
            children = st.number_input("Children", 0, 10, int(booking["Children"]), key=f"ch{suffix}")
        with third:
            babies = st.number_input("Babies", 0, 10, int(booking["Babies"]), key=f"bb{suffix}")

        st.subheader("Channel and customer")
        first, second, third = st.columns(3)
        with first:
            market_segment = pick("Market segment", "MarketSegment", f"ms{suffix}")
            channel = pick("Distribution channel", "DistributionChannel", f"dc{suffix}")
        with second:
            customer_type = pick("Customer type", "CustomerType", f"ct{suffix}")
            country_group = pick("Country group", "CountryGroup", f"cg{suffix}")
        with third:
            has_agent = st.checkbox("Booked through an agent", value=bool(booking["HasAgent"]), key=f"ag{suffix}")
            repeated = st.checkbox("Repeated guest", value=bool(booking["IsRepeatedGuest"]), key=f"rg{suffix}")

        st.subheader("History and requests")
        first, second, third, fourth = st.columns(4)
        with first:
            previous_cancellations = st.number_input("Previous cancellations", 0, 20,
                                                     int(booking["PreviousCancellations"]), key=f"pc{suffix}")
        with second:
            previous_bookings = st.number_input("Previous bookings kept", 0, 50,
                                                int(booking["PreviousBookingsNotCanceled"]), key=f"pb{suffix}")
        with third:
            parking = st.number_input("Parking spaces", 0, 5, int(booking["RequiredCarParkingSpaces"]),
                                      key=f"pk{suffix}")
        with fourth:
            special_requests = st.number_input("Special requests", 0, 10, int(booking["TotalOfSpecialRequests"]),
                                               key=f"sr{suffix}")

        with st.expander("Optional: use a known nightly rate for the segment"):
            adr_override = st.number_input("ADR per night (0 uses the regression prediction)", 0.0, 5000.0, 0.0, 1.0,
                                           key=f"adr{suffix}")
        submitted = st.form_submit_button("Score this booking", type="primary", use_container_width=True)

    if not submitted:
        st.caption("Choose an example or edit the fields, then press Score this booking. "
                   "Nights, guests and the family flag are derived automatically.")
        return

    entered = {
        "LeadTime": lead_time, "ArrivalDate": arrival.isoformat(),
        "StaysInWeekendNights": weekend_nights, "StaysInWeekNights": week_nights,
        "Adults": adults, "Children": children, "Babies": babies, "Meal": meal,
        "MarketSegment": market_segment, "DistributionChannel": channel, "CustomerType": customer_type,
        "CountryGroup": country_group, "ReservedRoomType": room_type,
        "IsRepeatedGuest": int(repeated), "HasAgent": int(has_agent),
        "PreviousCancellations": previous_cancellations, "PreviousBookingsNotCanceled": previous_bookings,
        "RequiredCarParkingSpaces": parking, "TotalOfSpecialRequests": special_requests,
    }
    try:
        result = scoring.predict_all(entered, adr=adr_override if adr_override > 0 else None)
        row = scoring.build_row(entered)
    except scoring.BookingError as error:
        st.error(str(error))
        return

    adr, cancel, segment = result["adr"], result["cancel"], result["segment"]
    st.subheader("Result")
    first, second, third = st.columns(3)
    card(first, "Predicted ADR", f"{adr['adr']:.2f} per night",
         f"{adr['model']}, typical error about {adr['mae']:.2f} (CV MAE)")
    card(second, "Cancellation probability", f"{cancel['probability']:.1%}",
         f"{cancel['model']}, decision threshold {cancel['threshold']:.2f}")
    card(third, "Customer segment", f"Cluster {segment['cluster']}", segment["segment"])

    st.progress(min(max(cancel["probability"], 0.0), 1.0))
    if cancel["will_cancel"]:
        st.markdown('<div class="verdict cancel">At the 0.50 threshold this booking is flagged as likely to '
                    'cancel.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="verdict keep">At the 0.50 threshold this booking is expected to be kept.</div>',
                    unsafe_allow_html=True)
    st.caption("The classifier was trained with balanced class weights, so the probability is a risk score for "
               "ranking bookings rather than a calibrated chance.")

    st.write(f"**Segment {segment['cluster']}, {segment['segment']}.** {segment['description']} "
             f"It holds {segment['bookings']:,} training bookings ({segment['share_pct']:.1f}%), with a mean lead "
             f"time of {segment['mean_lead_time']:.0f} days, {segment['mean_nights']:.1f} nights, "
             f"{segment['mean_guests']:.1f} guests and a mean ADR of {segment['mean_adr']:.2f}.")
    notes = []
    if adr.get("clipped_inputs"):
        limits = ", ".join(f"{name} at {caps[name]:.0f}" for name in adr["clipped_inputs"])
        notes.append(f"Scored with {limits}, the training caps the models were fitted with.")
    notes.append(f"The segment used ADR {segment['adr_for_segment']:.2f} ({segment['adr_source']}"
                 + (", clipped at the training 99th percentile" if segment["adr_clipped"] else "") + ").")
    for note in notes:
        st.caption(note)
    with st.expander("The exact row the models received"):
        st.dataframe(row.T.rename(columns={0: "value"}).astype(str), use_container_width=True)


def page_clustering():
    st.header("Customer segments")
    bundle = artifacts_or_none()
    segmenter = bundle["metadata"].get("models", {}).get("segmenter", {}) if bundle else {}
    st.write("K-Means with k = 5 on five booking-time attributes (lead time, total nights, total guests, ADR "
             "clipped at its training 99th percentile, market segment), fitted on all 40,852 training rows. "
             "IsCanceled and the reservation status are never used.")
    profile = table("clusters_profile.csv")
    if profile is not None:
        profile = profile.sort_values("bookings", ascending=False)
        st.bar_chart(profile.assign(cluster=profile["cluster"].astype(str)).set_index("cluster")["share_pct"],
                     height=240, y_label="share of training bookings (%)")
        for _, row in profile.iterrows():
            name = scoring.SEGMENT_NAMES.get(int(row["cluster"]), f"cluster {int(row['cluster'])}")
            with st.container(border=True):
                left, right = st.columns([1, 3])
                card(left, f"Cluster {int(row['cluster'])}", f"{row['share_pct']:.1f}%", name)
                right.write(f"{row['interpretation']}")
                right.caption(f"Mean lead time {row['mean_LeadTime']:.0f} days · {row['mean_TotalNights']:.2f} nights · "
                              f"{row['mean_TotalGuests']:.2f} guests · ADR {row['mean_ADR']:.2f} · {row['segment_mix']}")
    test_row = final_test_row("clustering")
    results = table("results_clustering.csv")
    if test_row is not None and results is not None:
        train_row = results[(results["model"] == "KMeans") & (results["k"] == int(test_row["k"]))]
        if not train_row.empty:
            train_row = train_row.iloc[0]
            st.caption(f"Held-out check: on the 10,214 test bookings the deployed model gives silhouette "
                       f"{test_row['silhouette']:.4f} and Davies-Bouldin {test_row['davies_bouldin']:.4f}, against "
                       f"{train_row['silhouette']:.4f} and {train_row['davies_bouldin']:.4f} on the training rows.")
    left, right = st.columns(2)
    with left:
        figure("clusters_pca.png", "The five segments on the first two principal components")
    with right:
        figure("clusters_elbow.png", "Inertia and silhouette against k")
    if segmenter:
        st.caption(f"Saved model: {segmenter.get('description')}.")


def page_final():
    st.header("Selected models and final evaluation")
    bundle = artifacts_or_none()
    if bundle is None:
        st.warning("The saved models are missing. Run `python src/inference/fit_artifacts.py`.")
        return
    meta = bundle["metadata"]
    models = meta.get("models", {})
    current = final_test_is_current(bundle)
    st.caption(f"Artifacts fitted {meta.get('fitted_at')} on {meta.get('training_rows', 0):,} training rows "
               f"with scikit-learn {meta.get('library_versions', {}).get('scikit-learn')}.")
    if not current:
        st.warning("outputs/final_test_results.csv does not belong to these artifacts. If they were refitted on "
                   "purpose, run `python src/evaluation/final_test.py --new-artifacts` once.")

    adr_cv = models.get("adr", {}).get("scores", {})
    cancel_cv = models.get("cancel", {}).get("scores", {})
    adr_test = final_test_row("regression")
    cancel_test = final_test_row("classification")

    st.subheader(f"ADR regression: {models.get('adr', {}).get('selected_model')}")
    rows = [("Chronological 5-fold CV (training split)", adr_cv.get("mae"), adr_cv.get("rmse"), adr_cv.get("r2"))]
    if adr_test is not None:
        rows.append(("Locked test split, scored once", adr_test["mae"], adr_test["rmse"], adr_test["r2"]))
    show_table(pd.DataFrame(rows, columns=["Evaluation", "MAE", "RMSE", "R2"]).round(4))
    left, right = st.columns(2)
    with left:
        figure("regression_predicted_vs_actual.png", "Predicted vs actual ADR (cross-validation)")
    with right:
        figure("regression_residuals.png", "Residuals (cross-validation)")

    st.subheader(f"IsCanceled classification: {models.get('cancel', {}).get('selected_model')}")
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    rows = [("Chronological 5-fold CV (training split)", *[cancel_cv.get(k) for k in keys])]
    if cancel_test is not None:
        rows.append(("Locked test split, scored once", *[cancel_test[k] for k in keys]))
    show_table(pd.DataFrame(rows, columns=["Evaluation", *keys]).round(4))
    if cancel_test is not None:
        st.caption("Test confusion matrix at threshold 0.5")
        matrix = pd.DataFrame(
            [[int(cancel_test["confusion_matrix_tp"]), int(cancel_test["confusion_matrix_fn"])],
             [int(cancel_test["confusion_matrix_fp"]), int(cancel_test["confusion_matrix_tn"])]],
            index=["actual cancel", "actual kept"], columns=["predicted cancel", "predicted kept"])
        st.dataframe(matrix, use_container_width=False)
    first, second, third = st.columns(3)
    with first:
        figure("classification_confusion_matrix.png", "Confusion matrix (cross-validation)")
    with second:
        figure("classification_roc.png", "ROC curve (cross-validation)")
    with third:
        figure("classification_pr.png", "Precision-recall curve (cross-validation)")
    st.subheader("Why the test scores are higher than cross-validation")
    st.write("The test split is random, so its bookings come from the same months as the training bookings, while "
             "every chronological fold predicts later bookings from earlier ones. Scoring the same pipelines with "
             "shuffled folds on the training split reproduces the test level, so the gap comes from the type of "
             "split, not from leakage. For future bookings the chronological numbers are the realistic estimate.")
    gap = table("split_gap.csv")
    if gap is not None:
        show_table(gap.dropna(axis=1, how="all").round(4))
        st.caption("Written by `python src/evaluation/split_gap.py` from the training split only.")


def page_artifacts():
    st.header("Saved artifacts and how to run")
    bundle = artifacts_or_none()
    rows = []
    for name in ["regression.joblib", "classification.joblib", "kmeans.joblib", "metadata.json", "defaults.json",
                 "pca.joblib", "lda.joblib", "dimred_metadata.json"]:
        path = ARTIFACTS / name
        rows.append((name, path.exists(), round(path.stat().st_size / 1_048_576, 2) if path.exists() else None))
    show_table(pd.DataFrame(rows, columns=["File", "Present", "Size (MB)"]))
    st.caption("The application loads these files and never retrains on a prediction. The .joblib files are "
               "committed to the repository so the app runs from a fresh clone, and they are left out of the "
               "submission ZIP; `python src/inference/fit_artifacts.py` recreates them. pca.joblib and lda.joblib "
               "are the fitted dimensionality-reduction pipelines from the PCA and LDA comparison; the deployed "
               "models do not use them.")
    if bundle is not None:
        st.write(f"Fitted at **{bundle['metadata'].get('fitted_at')}**. Inputs are clipped at the training caps: "
                 + ", ".join(f"{k} {v:g}" for k, v in scoring.outlier_caps().items()) + ".")
    st.subheader("Command line")
    st.code(
        "python main.py analyze                          # dataset summary\n"
        "python main.py train --task all                 # data pipeline, models and artifacts\n"
        "python main.py tune --task regression           # hyperparameter search\n"
        "python main.py evaluate --task all              # comparison tables\n"
        "python main.py cluster                          # deployed segmentation\n"
        "python main.py predict --task all               # score the default booking\n"
        "python main.py app                              # this interface",
        language="bash",
    )
    with st.expander("Refit the artifacts from the training split"):
        st.warning("Refitting writes new artifacts with a new timestamp. The saved test results then no longer "
                   "belong to them until `python src/evaluation/final_test.py --new-artifacts` is run once.")
        confirm = st.checkbox("I understand, refit now")
        if st.button("Refit artifacts", disabled=not confirm):
            with st.spinner("Fitting on the training split ..."):
                completed = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "inference" / "fit_artifacts.py")],
                                           cwd=REPO_ROOT, capture_output=True, text=True)
            st.code(completed.stdout or completed.stderr)
            st.cache_resource.clear()
            scoring.load_artifacts.cache_clear()
            if completed.returncode == 0:
                st.success("Artifacts refitted and reloaded.")
            else:
                st.error("Refitting failed; the previous artifacts are unchanged if the error came before saving.")


PAGES = {
    "Overview": page_overview,
    "Dataset and EDA": page_dataset,
    "Leakage audit": page_leakage,
    "Model comparison": page_comparison,
    "Tuning results": page_tuning,
    "Score a booking": page_predict,
    "Customer segments": page_clustering,
    "Selected models and test": page_final,
    "Artifacts and commands": page_artifacts,
}


def main():
    st.sidebar.markdown("### 🏨 City Hotel (H2)")
    st.sidebar.caption("CSE382 · regression, classification and clustering")
    requested = st.query_params.get("view")
    page = st.sidebar.radio("Page", list(PAGES), index=list(PAGES).index(requested) if requested in PAGES else 0)
    st.sidebar.divider()
    bundle = artifacts_or_none()
    if bundle is None:
        st.sidebar.warning("Models not fitted yet: run python src/inference/fit_artifacts.py")
    else:
        st.sidebar.success("Models loaded from artifacts/")
        if not final_test_is_current(bundle):
            st.sidebar.warning("Test results belong to an older build")
    st.sidebar.caption("github.com/Mohamedbassam25/Hotel-Booking-ML")
    PAGES[page]()


main()
