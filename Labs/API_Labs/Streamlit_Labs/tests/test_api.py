"""FastAPI backend tests. Run from the Streamlit_Labs folder:  pytest -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "backend"))

from main import EXAMPLE_WINE, app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:  # runs the lifespan, i.e. loads the model
        yield test_client


def test_health_reports_loaded_model(client):
    body = client.get("/").json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_predict_returns_class_and_probabilities(client):
    body = client.post("/predict", json=EXAMPLE_WINE).json()
    assert body["class_name"] == "Cultivar 1"
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert body["confidence"] == max(body["probabilities"].values())
    assert body["warnings"] == []


def test_out_of_range_input_is_flagged(client):
    body = client.post("/predict", json={**EXAMPLE_WINE, "proline": 5000}).json()
    assert any(w.startswith("proline=5000") for w in body["warnings"])


@pytest.mark.parametrize(
    "payload",
    [
        {k: v for k, v in EXAMPLE_WINE.items() if k != "proline"},  # missing feature
        {**EXAMPLE_WINE, "proline": -1},  # negative measurement
        {**EXAMPLE_WINE, "prolin": 1},  # unknown field (typo)
        {**EXAMPLE_WINE, "alcohol": "strong"},  # not a number
    ],
    ids=["missing", "negative", "unknown-field", "not-a-number"],
)
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_scores_the_labelled_sample(client):
    sample = pd.read_csv(LAB / "data" / "wine_batch_sample.csv")
    rows = sample.drop(columns="target").to_dict(orient="records")
    body = client.post("/predict/batch", json={"instances": rows}).json()
    assert body["n_instances"] == len(rows) == 45
    predicted = pd.Series([p["class_id"] for p in body["predictions"]])
    assert (predicted == sample["target"]).mean() >= 0.95
    # batch and single endpoints must agree
    assert client.post("/predict", json=rows[0]).json() == body["predictions"][0]


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"instances": []}).status_code == 422


def test_model_info_is_a_complete_model_card(client):
    info = client.get("/model/info").json()
    expected = {"model_name", "model_version", "leaderboard", "test_metrics", "confusion_matrix",
                "per_class_metrics", "permutation_importance", "feature_stats"}
    assert expected <= info.keys()
    assert sum(map(sum, info["confusion_matrix"])) == info["n_test"]
    assert sum(row["selected"] for row in info["leaderboard"]) == 1
    assert len(info["feature_stats"]) == 13


def test_latency_header_is_set(client):
    assert float(client.get("/").headers["x-process-time-ms"]) >= 0
