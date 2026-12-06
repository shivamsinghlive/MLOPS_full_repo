"""Shared helpers for every page: backend client, dataset loader, chart colours."""
from __future__ import annotations

import os
import time
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st
from sklearn.datasets import load_wine
from streamlit.logger import get_logger

LOGGER = get_logger(__name__)

# Override with:  BACKEND_URL=http://host:port streamlit run src/Dashboard.py
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

CLASS_NAMES = ["Cultivar 1", "Cultivar 2", "Cultivar 3"]

# API field name -> label shown in the UI (same order the model was trained on)
FEATURE_LABELS = {
    "alcohol": "Alcohol",
    "malic_acid": "Malic acid",
    "ash": "Ash",
    "alcalinity_of_ash": "Alcalinity of ash",
    "magnesium": "Magnesium",
    "total_phenols": "Total phenols",
    "flavanoids": "Flavanoids",
    "nonflavanoid_phenols": "Non-flavanoid phenols",
    "proanthocyanins": "Proanthocyanins",
    "color_intensity": "Color intensity",
    "hue": "Hue",
    "od280_od315_of_diluted_wines": "OD280/OD315",
    "proline": "Proline",
}
FEATURES = list(FEATURE_LABELS)

# Categorical slots validated for colour-blind safety (all pairs, light + dark).
_CLASS_COLORS = {
    "light": ["#257de0", "#f47230", "#00b894"],
    "dark": ["#338ced", "#e76624", "#00a888"],
}
ACCENT = {"light": "#191919", "dark": "#efefef"}  # ink for the "your wine" marker
SURFACE = {"light": "#ffffff", "dark": "#0e1117"}  # Streamlit's page background
MUTED = {"light": "#9c9c9c", "dark": "#666666"}  # de-emphasised marks / reference lines
# One-hue sequential ramps (near-surface -> strong) for counts in heatmaps.
SEQUENTIAL = {"light": ["#eaf3fe", "#0e3d7e"], "dark": ["#16212e", "#6aabf1"]}
# Diverging blue <-> red with a neutral grey midpoint (for correlations).
DIVERGING = {"light": ["#1757ac", "#efefef", "#c62f30"], "dark": ["#519ced", "#383838", "#eb6263"]}


class BackendError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error."""


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_wine_frame() -> pd.DataFrame:
    """The full Wine dataset with API column names and a readable label column."""
    wine = load_wine(as_frame=True)
    frame = wine.frame.rename(columns=lambda name: name.replace("/", "_"))
    frame["cultivar"] = frame["target"].map(dict(enumerate(CLASS_NAMES)))
    return frame


# --------------------------------------------------------------------------- API
def _request(method: str, path: str, **kwargs) -> requests.Response:
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", timeout=15, **kwargs)
    except requests.RequestException as exc:
        LOGGER.error("Backend unreachable: %s", exc)
        raise BackendError(f"Backend unreachable at {BACKEND_URL}") from exc
    if response.status_code == 422:  # FastAPI/Pydantic validation error
        details = response.json().get("detail", [])
        messages = [f"{'.'.join(str(p) for p in d.get('loc', [])[1:])}: {d.get('msg')}" for d in details]
        raise BackendError("Invalid input - " + "; ".join(messages[:5]))
    if not response.ok:
        raise BackendError(f"Backend returned HTTP {response.status_code}: {response.text[:200]}")
    return response


@st.cache_data(ttl=5, show_spinner=False)
def backend_health() -> dict[str, Any] | None:
    """Health payload + round-trip latency, or None when the backend is down."""
    start = time.perf_counter()
    try:
        payload = _request("GET", "/").json()
    except BackendError:
        return None
    payload["latency_ms"] = (time.perf_counter() - start) * 1000
    return payload


@st.cache_data(ttl=60, show_spinner=False)
def get_model_info() -> dict[str, Any] | None:
    try:
        return _request("GET", "/model/info").json()
    except BackendError:
        return None


def predict_one(features: dict[str, float]) -> dict[str, Any]:
    start = time.perf_counter()
    result = _request("POST", "/predict", json=features).json()
    result["latency_ms"] = (time.perf_counter() - start) * 1000
    return result


def predict_batch(rows: list[dict[str, float]]) -> dict[str, Any]:
    return _request("POST", "/predict/batch", json={"instances": rows}).json()


# --------------------------------------------------------------------------- charts
def theme_mode() -> str:
    theme = getattr(st.context, "theme", None)
    return "dark" if getattr(theme, "type", None) == "dark" else "light"


def class_palette() -> list[str]:
    return list(_CLASS_COLORS[theme_mode()])


def class_color_scale() -> alt.Scale:
    """Cultivar -> colour mapping used by EVERY chart (colour follows the entity)."""
    return alt.Scale(domain=CLASS_NAMES, range=class_palette())


def ink_color() -> str:
    return ACCENT[theme_mode()]


def surface_color() -> str:
    return SURFACE[theme_mode()]


def muted_color() -> str:
    return MUTED[theme_mode()]


def diverging_range() -> list[str]:
    return DIVERGING[theme_mode()]


def confusion_matrix_chart(matrix: list[list[int]], class_names: list[str]) -> alt.LayerChart:
    """Heatmap of true (rows) vs predicted (columns) counts, every cell labelled."""
    cells = pd.DataFrame(
        [
            {"true": true_name, "predicted": pred_name, "count": int(matrix[i][j])}
            for i, true_name in enumerate(class_names)
            for j, pred_name in enumerate(class_names)
        ]
    )
    peak = max(int(cells["count"].max()), 1)
    base = alt.Chart(cells).encode(
        x=alt.X("predicted:N", sort=class_names, title="Predicted cultivar", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("true:N", sort=class_names, title="True cultivar"),
        tooltip=[
            alt.Tooltip("true:N", title="True"),
            alt.Tooltip("predicted:N", title="Predicted"),
            alt.Tooltip("count:Q", title="Wines"),
        ],
    )
    heat = base.mark_rect(cornerRadius=4, stroke=surface_color(), strokeWidth=2).encode(
        color=alt.Color(
            "count:Q",
            scale=alt.Scale(domain=[0, peak], range=SEQUENTIAL[theme_mode()]),
            legend=alt.Legend(title="Wines"),
        )
    )
    strong = peak / 2
    labels = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text="count:Q",
        color=alt.condition(
            f"datum.count > {strong}",
            alt.value("#ffffff" if theme_mode() == "light" else "#0b0b0b"),
            alt.value(ink_color()),
        ),
    )
    return (heat + labels).properties(height=260)
