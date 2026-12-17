from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "src" / "app" / "app.py")
HAS_MODELS = all((ROOT / "artifacts" / name).exists()
                 for name in ["regression.joblib", "classification.joblib", "kmeans.joblib", "metadata.json"])
PAGES = [
    "Overview",
    "Dataset and EDA",
    "Leakage audit",
    "Model comparison",
    "Tuning results",
    "Score a booking",
    "Customer segments",
    "Selected models and test",
    "Artifacts and commands",
]


def open_page(page):
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = page
    return app.run()


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_without_an_exception(page):
    app = open_page(page)
    assert not app.exception
    assert not app.error


@pytest.mark.skipif(not HAS_MODELS, reason="no fitted models in artifacts/; run python src/inference/fit_artifacts.py")
def test_every_example_booking_is_scored():
    app = open_page("Score a booking")
    examples = [radio for radio in app.radio if radio.label == "Start from an example"][0].options
    for example in examples:
        app = open_page("Score a booking")
        [radio for radio in app.radio if radio.label == "Start from an example"][0].set_value(example).run()
        [button for button in app.button if button.label == "Score this booking"][0].click().run()
        assert not app.exception, example
        labels = [metric.label for metric in app.metric]
        assert {"Predicted ADR", "Cancellation probability", "Customer segment"} <= set(labels), example
