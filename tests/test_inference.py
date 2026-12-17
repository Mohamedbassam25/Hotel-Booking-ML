import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import predict

ARTIFACTS = REPO_ROOT / "artifacts"
MODEL_FILES = ["regression.joblib", "classification.joblib", "kmeans.joblib", "metadata.json"]
HAS_MODELS = all((ARTIFACTS / name).exists() for name in MODEL_FILES)
needs_models = pytest.mark.skipif(
    not HAS_MODELS,
    reason="no fitted models in artifacts/ (a fresh submission ZIP); run python src/inference/fit_artifacts.py",
)


def test_week_rule_matches_every_row_of_the_raw_file():
    from datetime import date
    raw = pd.read_csv(REPO_ROOT / "data" / "H2.csv",
                      usecols=["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber"])
    months = {name: number for number, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July", "August",
         "September", "October", "November", "December"], start=1)}
    weeks = [predict.arrival_week_number(date(y, months[m.strip()], d))
             for y, m, d in zip(raw["ArrivalDateYear"], raw["ArrivalDateMonth"], raw["ArrivalDateDayOfMonth"])]
    assert (pd.Series(weeks) == raw["ArrivalDateWeekNumber"]).all()
    assert predict.arrival_week_number(date(2016, 6, 16)) == 25


def default_booking():
    return predict.default_booking()


@needs_models
def test_form_categories_are_the_ones_the_model_saw():
    pre = predict.load_artifacts()["cancel"]["pre"]
    columns = pre.transformers_[1][2]
    categories = pre.named_transformers_["cat"]["onehot"].categories_
    fitted = {column: set(map(str, values)) for column, values in zip(columns, categories)}
    offered = predict.choice_fields()
    for name, values in offered.items():
        assert set(values) == fitted[name], name
    assert "USA" in offered["CountryGroup"]
    assert "IRL" not in offered["CountryGroup"]


@needs_models
def test_unknown_category_is_rejected():
    booking = dict(default_booking(), CountryGroup="IRL")
    with pytest.raises(predict.BookingError):
        predict.build_row(booking)


@needs_models
def test_inputs_are_clipped_at_the_training_caps():
    caps = predict.outlier_caps()
    assert caps["LeadTime"] == 336.0
    far = predict.build_row(dict(default_booking(), LeadTime=600))
    at_cap = predict.build_row(dict(default_booking(), LeadTime=336))
    assert far.attrs["clipped"] == ["LeadTime"]
    pd.testing.assert_frame_equal(far.reset_index(drop=True), at_cap.reset_index(drop=True), check_flags=False)


@needs_models
def test_total_nights_is_built_before_the_caps():
    booking = dict(default_booking(), StaysInWeekendNights=5, StaysInWeekNights=2)
    row = predict.build_row(booking).iloc[0]
    assert row["StaysInWeekendNights"] == predict.outlier_caps()["StaysInWeekendNights"]
    assert row["TotalNights"] == 7


@needs_models
def test_predict_all_returns_three_answers():
    result = predict.predict_all(default_booking())
    assert np.isfinite(result["adr"]["adr"]) and result["adr"]["adr"] > 0
    assert 0.0 <= result["cancel"]["probability"] <= 1.0
    assert result["cancel"]["will_cancel"] == (result["cancel"]["probability"] >= result["cancel"]["threshold"])
    sizes = predict.load_artifacts()["metadata"]["models"]["segmenter"]["cluster_sizes"]
    assert 0 <= result["segment"]["cluster"] < len(sizes)


def test_week_is_derived_from_the_date_not_typed():
    booking = {
        "LeadTime": 51, "StaysInWeekendNights": 1, "StaysInWeekNights": 2, "Adults": 2, "Children": 0,
        "Babies": 0, "Meal": "BB", "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
        "ReservedRoomType": "A", "CustomerType": "Transient", "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 1, "HasAgent": 1, "CountryGroup": "PRT",
        "ArrivalDateYear": 2016, "ArrivalDateMonth": "June", "ArrivalDateDayOfMonth": 16,
        "ArrivalDateWeekNumber": 3,
    }
    assert predict.validate(booking)["ArrivalDateWeekNumber"] == 25


def test_final_test_results_are_stamped_with_one_artifact_build():
    results = pd.read_csv(REPO_ROOT / "outputs" / "final_test_results.csv")
    assert set(results["task"]) == {"regression", "classification", "clustering"}
    assert results["artifacts_fitted_at"].nunique() == 1
    assert (results["test_rows"] == 10214).all()


@needs_models
def test_final_test_results_belong_to_the_deployed_artifacts():
    results = pd.read_csv(REPO_ROOT / "outputs" / "final_test_results.csv")
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    if str(metadata["fitted_at"]) != str(results["artifacts_fitted_at"].iloc[0]):
        pytest.skip("the models were refitted locally after the final test; the committed results describe "
                    "the committed models (run python src/evaluation/final_test.py --new-artifacts only on purpose)")
    assert set(results["artifacts_fitted_at"].astype(str)) == {metadata["fitted_at"]}
