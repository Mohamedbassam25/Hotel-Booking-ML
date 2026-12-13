"""Web interface for the City Hotel booking project.

Every view here answers one line of the project requirement: dataset information,
model comparison, tuning results, the clustering analysis, the selected model and
its evaluation, and the single-sample prediction form that returns an ADR, a
cancellation probability and the booking's segment.

Run from the repository root:

    python main.py app
    streamlit run src/app/app.py

The models are loaded from artifacts/ once per process; nothing is retrained when
the page is submitted. If the artifacts are missing, run
`python src/inference/fit_artifacts.py` first.
"""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import predict as scoring

OUTPUTS = REPO_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
SEGMENT_ORDER = [2, 0, 4, 1, 3]

st.set_page_config(page_title="City Hotel booking project", layout="wide")


@st.cache_resource
def artifacts():
    return scoring.load_artifacts()


@st.cache_data
def profile():
    return pd.read_csv(OUTPUTS / "clusters_profile.csv")


def csv_table(name: str, caption: str = None):
    path = OUTPUTS / name
    if not path.exists():
        st.info(f"outputs/{name} is not in the repository yet.")
        return
    if caption:
        st.caption(caption)
    st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)


def figure(name: str, caption: str = None):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"outputs/figures/{name} is not in the repository yet.")


def page_dataset():
    st.header("Dataset and analysis")
    features = REPO_ROOT / "data" / "H2_features.csv"
    if not features.exists():
        st.warning("data/H2_features.csv is missing. Run `python main.py train --task data` first.")
    else:
        frame = pd.read_csv(features)
        left, middle, right, far = st.columns(4)
        left.metric("Bookings", f"{len(frame):,}")
        middle.metric("Cancellation rate", f"{frame['IsCanceled'].mean():.1%}")
        right.metric("Mean ADR", f"{frame['ADR'].mean():.2f}")
        far.metric("Mean lead time", f"{frame['LeadTime'].mean():.0f} days")
        st.caption("City Hotel (H2) after cleaning, deduplication and feature engineering.")
        st.subheader("Market segments")
        st.dataframe(
            frame["MarketSegment"].value_counts().rename_axis("segment").reset_index(name="bookings"),
            use_container_width=True, hide_index=True,
        )
    st.subheader("Exploratory figures")
    first, second = st.columns(2)
    with first:
        figure("leadtime_hist.png", "Lead time")
        figure("corr_matrix.png", "Correlation matrix")
    with second:
        figure("adr_hist.png", "ADR distribution")
        figure("cancel_by_segment.png", "Cancellations by segment")


def page_comparison():
    st.header("Model comparison")
    st.subheader("Clustering: baseline versus tuned, one common 5,000-row sample")
    csv_table("comparison_clustering.csv", "One row per algorithm and version, the same six rows that "
                                            "outputs/results_clustering.csv holds in the shared schema.")
    csv_table("results_clustering.csv")
    st.caption("Every algorithm is scored at its best eligible configuration. The deployed model is "
               "K-Means with k = 5 on all training rows, chosen on the inertia elbow and the 1% rule.")
    st.subheader("Regression: baseline versus tuned")
    csv_table("results_regression.csv", "Chronological 5-fold cross-validation on the training set.")
    st.subheader("Classification")
    csv_table("results_classification.csv")
    st.subheader("Original features versus PCA versus LDA")
    csv_table("comparison_dimred.csv")


def page_tuning():
    st.header("Hyperparameter tuning results")
    tuning_files = sorted((OUTPUTS / "tuning").glob("*.json")) if (OUTPUTS / "tuning").exists() else []
    if tuning_files:
        st.subheader("Supervised searches")
        name = st.selectbox("Search result", [path.name for path in tuning_files])
        payload = json.loads((OUTPUTS / "tuning" / name).read_text(encoding="utf-8"))
        left, middle = st.columns(2)
        left.metric("Best score", f"{payload.get('best_score_', 0):.4f}")
        middle.metric("Best parameters", str(len(payload.get("best_params_", {}))))
        st.json({"best_params_": payload.get("best_params_"), "best_score_": payload.get("best_score_")})
    else:
        st.info("No tuning results in outputs/tuning yet.")
    st.subheader("Clustering searches")
    choice = st.selectbox("Search table", ["clustering_kmeans_search.csv",
                                           "clustering_hierarchical_search.csv",
                                           "clustering_gmm_search.csv"])
    csv_table(choice)
    if choice == "clustering_kmeans_search.csv":
        st.caption("k = 5 is the last k whose inertia drop stays above 10%; from k = 7 the smallest "
                   "cluster falls under the 1% eligibility floor.")
        figure("clusters_elbow.png", "Inertia and silhouette against k")
    elif choice == "clustering_hierarchical_search.csv":
        figure("clusters_dendrogram.png", "Ward dendrogram on the evaluation sample")
    else:
        st.caption("BIC prefers diagonal covariance with 8 components, which is reported as a second "
                   "view and is not the selection rule.")


def page_predict():
    st.header("Predict one booking")
    st.caption("Type the numbers for a single booking. The engineered columns are derived, and the "
               "models are loaded from artifacts, not retrained.")
    defaults = scoring.default_booking()
    with st.form("booking"):
        st.subheader("Booking")
        first, second, third = st.columns(3)
        with first:
            lead_time = st.number_input("Lead time (days)", 0, 730, int(defaults["LeadTime"]))
            arrival = st.date_input("Arrival date", date.fromisoformat(scoring.DEFAULT_ARRIVAL))
            weekend_nights = st.number_input("Weekend nights", 0, 7, int(defaults["StaysInWeekendNights"]))
            week_nights = st.number_input("Week nights", 0, 30, int(defaults["StaysInWeekNights"]))
        with second:
            adults = st.number_input("Adults", 0, 10, int(defaults["Adults"]))
            children = st.number_input("Children", 0, 10, int(defaults["Children"]))
            babies = st.number_input("Babies", 0, 10, int(defaults["Babies"]))
            meal = st.selectbox("Meal", scoring.MEALS, index=scoring.MEALS.index(defaults["Meal"]))
        with third:
            market_segment = st.selectbox("Market segment", scoring.MARKET_SEGMENTS,
                                          index=scoring.MARKET_SEGMENTS.index(defaults["MarketSegment"]))
            channel = st.selectbox("Distribution channel", scoring.DISTRIBUTION_CHANNELS,
                                   index=scoring.DISTRIBUTION_CHANNELS.index(defaults["DistributionChannel"]))
            customer_type = st.selectbox("Customer type", scoring.CUSTOMER_TYPES,
                                         index=scoring.CUSTOMER_TYPES.index(defaults["CustomerType"]))
            country_group = st.selectbox("Country group", scoring.COUNTRY_GROUPS,
                                         index=scoring.COUNTRY_GROUPS.index(defaults["CountryGroup"]))

        st.subheader("History and requests")
        fourth, fifth, sixth = st.columns(3)
        with fourth:
            repeated = st.checkbox("Repeated guest", value=bool(defaults["IsRepeatedGuest"]))
            has_agent = st.checkbox("Booked through an agent", value=bool(defaults["HasAgent"]))
        with fifth:
            previous_cancellations = st.number_input("Previous cancellations", 0, 20,
                                                     int(defaults["PreviousCancellations"]))
            previous_bookings = st.number_input("Previous bookings not cancelled", 0, 50,
                                                int(defaults["PreviousBookingsNotCanceled"]))
        with sixth:
            parking = st.number_input("Car parking spaces", 0, 5, int(defaults["RequiredCarParkingSpaces"]))
            special_requests = st.number_input("Special requests", 0, 10, int(defaults["TotalOfSpecialRequests"]))
            room_type = st.selectbox("Reserved room type", scoring.ROOM_TYPES,
                                     index=scoring.ROOM_TYPES.index(defaults["ReservedRoomType"]))

        st.subheader("Optional")
        adr_override = st.number_input("ADR per night (0 = use the regression prediction)", 0.0, 5000.0, 0.0, 1.0)
        submitted = st.form_submit_button("Predict")

    derived_left, derived_middle, derived_right = st.columns(3)
    derived_left.metric("Total nights", weekend_nights + week_nights)
    derived_middle.metric("Total guests", adults + children + babies)
    derived_right.metric("Family booking", "yes" if children + babies > 0 else "no")

    if not submitted:
        return

    booking = {
        "LeadTime": lead_time,
        "ArrivalDate": arrival.isoformat(),
        "StaysInWeekendNights": weekend_nights,
        "StaysInWeekNights": week_nights,
        "Adults": adults,
        "Children": children,
        "Babies": babies,
        "Meal": meal,
        "MarketSegment": market_segment,
        "DistributionChannel": channel,
        "CustomerType": customer_type,
        "CountryGroup": country_group,
        "ReservedRoomType": room_type,
        "IsRepeatedGuest": int(repeated),
        "HasAgent": int(has_agent),
        "PreviousCancellations": previous_cancellations,
        "PreviousBookingsNotCanceled": previous_bookings,
        "RequiredCarParkingSpaces": parking,
        "TotalOfSpecialRequests": special_requests,
    }
    try:
        result = scoring.predict_all(booking, adr=adr_override if adr_override > 0 else None)
    except scoring.BookingError as error:
        st.error(str(error))
        return

    st.subheader("Result")
    adr_column, cancel_column, segment_column = st.columns(3)
    adr_column.metric("Predicted ADR", f"{result['adr']['adr']:.2f} per night",
                      help=f"cross-validated MAE {result['adr']['mae']:.2f}")
    cancel_column.metric("Cancellation probability", f"{result['cancel']['probability']:.1%}",
                         help=f"threshold {result['cancel']['threshold']}, ROC-AUC {result['cancel']['roc_auc']:.3f}")
    segment_column.metric("Segment", f"cluster {result['segment']['cluster']}",
                          help=result["segment"]["segment"])

    verdict = "likely to cancel" if result["cancel"]["will_cancel"] else "likely to keep the booking"
    st.write(f"This booking is **{verdict}** at the {result['cancel']['threshold']:.2f} threshold.")
    segment = result["segment"]
    st.write(f"It falls in cluster **{segment['cluster']}, {segment['segment']}**: "
             f"{segment['bookings']:,} bookings ({segment['share_pct']:.1f}% of the training data), "
             f"mean lead time {segment['mean_lead_time']:.0f} days, {segment['mean_nights']:.1f} nights, "
             f"{segment['mean_guests']:.1f} guests, mean ADR {segment['mean_adr']:.2f}.")
    st.write(segment["description"])
    st.caption(f"Segment assigned with ADR {segment['adr_for_segment']:.2f} "
               f"({segment['adr_source']}"
               + (", clipped to the training 99th percentile" if segment["adr_clipped"] else "") + ").")

    with st.expander("The exact model row used"):
        st.json(json.loads(scoring.build_row(booking).to_json(orient="records"))[0])


def page_clustering():
    st.header("Clustering analysis")
    st.caption("Deployed model: K-Means with k = 5 on all 40,852 training rows. The comparison of the "
               "three algorithms, the reasoning behind k = 5 and the segment descriptions are in "
               "src/clustering/NOTES.md, section 5.")
    if (OUTPUTS / "clusters_profile.csv").exists():
        table = profile().set_index("cluster").loc[SEGMENT_ORDER]
        st.subheader("The five segments")
        st.dataframe(table[["bookings", "share_pct", "mean_LeadTime", "mean_TotalNights",
                            "mean_TotalGuests", "mean_ADR", "segment_mix"]],
                     use_container_width=True)
        st.subheader("What each segment means")
        for cluster in SEGMENT_ORDER:
            row = profile().set_index("cluster").loc[cluster]
            st.write(f"**Cluster {cluster}, {row['share_pct']:.1f}% of bookings.** {row['interpretation']}")
    st.subheader("Two-dimensional view")
    figure("clusters_pca.png", "The deployed segmentation on the first two principal components")
    figure("clusters_elbow.png", "Inertia and silhouette against k")


def page_selected_model():
    st.header("Selected models and evaluation")
    metadata = artifacts()["metadata"]
    if not metadata:
        st.info("artifacts/metadata.json is missing. Run `python src/inference/fit_artifacts.py`.")
        return
    st.caption(f"Fitted {metadata.get('fitted_at')} on {metadata.get('training_rows', 0):,} training rows, "
               f"scikit-learn {metadata.get('library_versions', {}).get('scikit-learn')}.")
    models = metadata.get("models", {})
    adr = models.get("adr", {})
    cancel = models.get("cancel", {})
    segmenter = models.get("segmenter", {})
    first, second, third = st.columns(3)
    first.metric("ADR model", str(adr.get("selected_model") or "regression model"),
                 f"R2 {adr.get('scores', {}).get('r2', 0):.3f}")
    second.metric("Cancellation model", str(cancel.get("selected_model") or "classification model"),
                  f"ROC-AUC {cancel.get('scores', {}).get('roc_auc', 0):.3f}")
    third.metric("Segmentation", f"K-Means k = {len(segmenter.get('cluster_sizes', []))}",
                 f"smallest {min(segmenter.get('cluster_shares_pct', {}).values() or [0]):.2f}%")
    st.subheader("Cross-validated scores")
    st.write(f"ADR, {adr.get('cv')}: MAE {adr.get('scores', {}).get('mae', 0):.2f}, "
             f"RMSE {adr.get('scores', {}).get('rmse', 0):.2f}, R2 {adr.get('scores', {}).get('r2', 0):.3f}")
    scores = cancel.get("scores", {})
    st.write(f"IsCanceled, {cancel.get('cv')}: accuracy {scores.get('accuracy', 0):.3f}, "
             f"precision {scores.get('precision', 0):.3f}, recall {scores.get('recall', 0):.3f}, "
             f"F1 {scores.get('f1', 0):.3f}, ROC-AUC {scores.get('roc_auc', 0):.3f}, "
             f"average precision {scores.get('average_precision', 0):.3f}")
    st.write(f"Decision threshold for IsCanceled: {metadata.get('cancel_threshold')}")
    st.write(f"Segmentation: {segmenter.get('description')}, sizes {segmenter.get('cluster_sizes')}")
    st.caption("The test set was not used for any of these numbers; they are out-of-fold on the training split.")
    with st.expander("Full metadata"):
        st.json(metadata)


def page_artifacts():
    st.header("Saved artifacts")
    st.caption("Inference loads these files. Nothing is retrained when a prediction is made.")
    paths = ["regression.joblib", "classification.joblib", "kmeans.joblib", "defaults.json", "metadata.json"]
    rows = []
    for name in paths:
        path = REPO_ROOT / "artifacts" / name
        rows.append({"artifact": name, "present": path.exists(),
                     "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else None})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("artifacts/ is gitignored on purpose: the ZIP must not carry fitted pipelines, and the "
               "discussion runs them from a local copy.")
    if st.button("Refit the artifacts now"):
        with st.spinner("Fitting on the training split..."):
            completed = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "inference" / "fit_artifacts.py")],
                                       cwd=REPO_ROOT, capture_output=True, text=True)
        st.code(completed.stdout or completed.stderr)
        st.cache_resource.clear()
        st.success("Refitted. Reload the page to pick up the new files.")


def page_about():
    st.header("Run the project")
    st.code(
        "python src/data/load_data.py\n"
        "python src/data/clean_data.py\n"
        "python src/data/features.py\n"
        "python src/preprocessing/split.py\n"
        "python src/preprocessing/outliers.py\n"
        "python src/inference/fit_artifacts.py\n"
        "python main.py app",
        language="bash",
    )
    st.caption("The full pipeline order is in README.md. fit_artifacts.py must run once before the "
               "application can score a booking.")
    st.subheader("Prediction point")
    st.write("We predict at booking confirmation; anything unknown then is excluded. The three models "
             "only see columns that are known when the booking is made.")
    st.subheader("Command line equivalents")
    st.code(
        "python main.py analyze\n"
        "python main.py cluster\n"
        "python main.py predict --task all\n"
        "python main.py predict --task segment --template\n"
        "python main.py evaluate --task all",
        language="bash",
    )


PAGES = {
    "Dataset and analysis": page_dataset,
    "Model comparison": page_comparison,
    "Tuning results": page_tuning,
    "Predict one booking": page_predict,
    "Clustering analysis": page_clustering,
    "Selected models and evaluation": page_selected_model,
    "Saved artifacts": page_artifacts,
    "Run the project": page_about,
}


def main():
    st.sidebar.title("City Hotel booking project")
    st.sidebar.caption("Regression, classification and clustering on H2")
    requested = st.query_params.get("view")
    default_index = list(PAGES).index(requested) if requested in PAGES else 0
    page = st.sidebar.radio("View", list(PAGES), index=default_index)
    st.sidebar.divider()
    try:
        artifacts()
        st.sidebar.success("Artifacts loaded")
    except scoring.BookingError:
        st.sidebar.error("Artifacts missing: run python src/inference/fit_artifacts.py")
    PAGES[page]()


main()
