"""Entry point of the multi-page Wine dashboard.

Run from the Streamlit_Labs folder (with the FastAPI backend already running)::

    streamlit run src/Dashboard.py

This file only does the work shared by every page - page config, navigation and
the backend-status sidebar. The pages themselves live in ``views/``. (The folder
is deliberately not called ``pages/``: ``st.navigation`` replaces Streamlit's
automatic pages-folder routing.)
"""
import streamlit as st

from common import BACKEND_URL, backend_health

st.set_page_config(page_title="Wine Cultivar Classifier", page_icon="🍷", layout="wide")

navigation = st.navigation(
    [
        st.Page("views/predict.py", title="Predict", icon="🍷", url_path="predict", default=True),
        st.Page("views/batch.py", title="Batch Prediction", icon="📦", url_path="batch"),
        st.Page("views/explorer.py", title="Data Explorer", icon="📊", url_path="explorer"),
        st.Page("views/insights.py", title="Model Insights", icon="🧠", url_path="insights"),
    ]
)

with st.sidebar:
    st.subheader("Backend")
    health = backend_health()
    if health and health.get("model_loaded"):
        st.success(f"Backend online ✅ · {health['latency_ms']:.0f} ms")
        st.caption(f"Model: **{health['model_name']}**  \nVersion: `{health['model_version']}`")
    elif health:
        st.warning("Backend is up but no model is loaded 😭")
    else:
        st.error("Backend offline 😱")
        st.caption("Start it with:  \n`cd backend && uvicorn main:app --reload`")
    if st.button("Re-check backend", icon="🔄", width="stretch"):
        backend_health.clear()
        st.rerun()
    st.caption(f"API: `{BACKEND_URL}`")

navigation.run()

# Rendered after the page ran, so a prediction made in this run is already counted.
if history := st.session_state.get("history"):
    st.sidebar.caption(f"Predictions this session: **{len(history)}**")
