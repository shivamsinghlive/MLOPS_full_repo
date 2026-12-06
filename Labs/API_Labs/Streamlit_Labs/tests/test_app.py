"""Streamlit UI tests with streamlit.testing.v1.AppTest - no browser, no backend needed.

They point the app at a port where nothing listens, so they also prove the UI
degrades gracefully when the FastAPI backend is down.
"""
import os
from pathlib import Path

import pytest

# Must be set before the app imports common.py (it reads BACKEND_URL at import time).
os.environ["BACKEND_URL"] = "http://127.0.0.1:9"

from streamlit.testing.v1 import AppTest  # noqa: E402

ENTRY = str(Path(__file__).resolve().parents[1] / "src" / "Dashboard.py")


@pytest.fixture
def app():
    return AppTest.from_file(ENTRY, default_timeout=60).run()


def test_predict_page_renders_with_backend_offline(app):
    assert not app.exception
    assert any("Backend offline" in box.value for box in app.sidebar.error)
    assert len(app.slider) == 13
    assert app.title[0].value.startswith("🍷")


def test_preset_button_fills_the_sliders(app):
    next(b for b in app.button if b.label == "Typical Cultivar 3").click().run()
    assert not app.exception
    # Cultivar 3 wines have low flavanoids (median 0.68) and the preset uses the median
    assert app.slider(key="feat_flavanoids").value == pytest.approx(0.68)


def test_predict_without_backend_shows_an_error_not_a_crash(app):
    submit = next(b for b in app.button if b.label == "Predict")
    submit.click().run()
    assert not app.exception
    assert any("Is the FastAPI backend running?" in box.value for box in app.error)


@pytest.mark.parametrize("page", ["views/batch.py", "views/explorer.py", "views/insights.py"])
def test_every_page_renders_without_exceptions(app, page):
    app.switch_page(page).run()
    assert not app.exception


def test_insights_page_explains_that_the_backend_is_needed(app):
    app.switch_page("views/insights.py").run()
    assert any("model insights are read from" in box.value for box in app.error)
