"""Batch scoring - upload a CSV/JSON of wines, score them in ONE API call, evaluate, download."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from common import (
    CLASS_NAMES,
    FEATURES,
    BackendError,
    class_color_scale,
    confusion_matrix_chart,
    ink_color,
    predict_batch,
)

SAMPLE_CSV = Path(__file__).resolve().parents[2] / "data" / "wine_batch_sample.csv"
LOW_CONFIDENCE = 0.6


def _read_upload(uploaded) -> pd.DataFrame:
    if uploaded.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded)
    payload = json.load(uploaded)
    if isinstance(payload, dict):  # {"instances": [...]} - same shape as the API request
        payload = payload.get("instances", payload)
    return pd.DataFrame(payload if isinstance(payload, list) else [payload])


def _validate(frame: pd.DataFrame) -> list[str]:
    problems = []
    missing = [f for f in FEATURES if f not in frame.columns]
    if missing:
        problems.append("Missing columns: " + ", ".join(f"`{f}`" for f in missing))
        return problems
    numeric = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad_rows = numeric.index[numeric.isna().any(axis=1)].tolist()
    if bad_rows:
        problems.append(f"Empty or non-numeric values in rows {bad_rows[:10]}")
    if (numeric < 0).any().any():
        problems.append("Negative values found - chemical measurements must be >= 0")
    if len(frame) > 5000:
        problems.append("The API accepts at most 5,000 rows per request")
    return problems


def _true_labels(frame: pd.DataFrame) -> pd.Series | None:
    """Optional `target` column: 0/1/2 or the cultivar name."""
    if "target" not in frame.columns:
        return None
    labels = frame["target"].map(lambda v: CLASS_NAMES[int(v)] if str(v).isdigit() and int(v) < 3 else v)
    return labels if labels.isin(CLASS_NAMES).all() else None


def _distribution_chart(results: pd.DataFrame) -> alt.LayerChart:
    counts = results["predicted"].value_counts().reindex(CLASS_NAMES, fill_value=0).rename_axis("cultivar")
    data = counts.reset_index(name="wines")
    base = alt.Chart(data).encode(
        x=alt.X("cultivar:N", sort=CLASS_NAMES, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("wines:Q", title="Wines"),
        tooltip=[alt.Tooltip("cultivar:N", title="Predicted"), alt.Tooltip("wines:Q", title="Wines")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=48).encode(
        color=alt.Color("cultivar:N", scale=class_color_scale(), legend=None)
    )
    labels = base.mark_text(dy=-8, fontWeight="bold", color=ink_color()).encode(text="wines:Q")
    return (bars + labels).properties(height=260)


# =========================================================================== page
st.title("📦 Batch Prediction")
st.caption(
    "Score a whole file of wines with a single `POST /predict/batch` request. "
    "If the file has a `target` column, the page also evaluates the model on it."
)

with st.expander("Expected file format"):
    st.markdown(
        "- **CSV**: one row per wine, one column per feature (extra columns are ignored).\n"
        '- **JSON**: a list of objects, or `{"instances": [...]}` exactly like the API request.\n'
        "- Optional **`target`** column (0, 1, 2 or the cultivar name) to measure accuracy.\n\n"
        "Required columns: " + ", ".join(f"`{f}`" for f in FEATURES)
    )
    st.download_button(
        "Download sample CSV (45 labelled test wines)",
        SAMPLE_CSV.read_bytes(),
        file_name="wine_batch_sample.csv",
        mime="text/csv",
        icon="⬇️",
    )

uploaded = st.file_uploader("Upload wines to score", type=["csv", "json"])
if uploaded is None:
    st.info("Upload a CSV/JSON file to begin - or download the sample above.", icon="👆")
    st.stop()

try:
    frame = _read_upload(uploaded)
except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
    st.error(f"Could not read `{uploaded.name}`: {exc}", icon="🚫")
    st.stop()

problems = _validate(frame)
if problems:
    for problem in problems:
        st.error(problem, icon="🚫")
    st.stop()

labels = _true_labels(frame)
extra = [c for c in frame.columns if c not in FEATURES and c != "target"]
c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(frame), border=True)
c2.metric("Ground-truth labels", "Yes" if labels is not None else "No", border=True)
c3.metric("Ignored columns", len(extra), border=True, help=", ".join(extra) or None)
with st.expander("Preview uploaded data"):
    st.dataframe(frame.head(20), width="stretch")

file_key = (uploaded.name, uploaded.size)
if st.button("Run batch prediction", type="primary", icon="🚀"):
    rows = frame[FEATURES].astype(float).to_dict(orient="records")
    try:
        with st.spinner(f"Scoring {len(rows)} wines..."):
            response = predict_batch(rows)
    except BackendError as exc:
        st.toast(f":red[{exc}]", icon="🔴")
        st.error(f"{exc}. Is the FastAPI backend running?", icon="🔥")
        st.stop()
    st.session_state["batch_result"] = {"file_key": file_key, "response": response}
    st.toast(f"Scored {response['n_instances']} wines", icon="✅")

stored = st.session_state.get("batch_result")
if not stored or stored["file_key"] != file_key:
    st.stop()

# --------------------------------------------------------------------------- results
predictions = pd.DataFrame(stored["response"]["predictions"])
results = frame.copy()
results["predicted"] = predictions["class_name"]
results["confidence"] = predictions["confidence"]
for name in CLASS_NAMES:
    results[f"P({name})"] = predictions["probabilities"].map(lambda p, n=name: p[n])
results["out_of_range"] = predictions["warnings"].map(lambda w: "; ".join(w))
if labels is not None:
    results["true_label"] = labels
    results["correct"] = results["predicted"] == results["true_label"]

st.divider()
st.subheader("Results")
st.caption(
    f"Model **{stored['response']['model_name']}** · version `{stored['response']['model_version']}`"
)
low_confidence = int((results["confidence"] < LOW_CONFIDENCE).sum())
out_of_range = int((results["out_of_range"] != "").sum())
cols = st.columns(5 if labels is not None else 4)
cols[0].metric("Wines scored", len(results), border=True)
cols[1].metric("Mean confidence", f"{results['confidence'].mean():.1%}", border=True)
cols[2].metric(
    "Low confidence", low_confidence, border=True,
    help=f"Predictions below {LOW_CONFIDENCE:.0%} confidence - worth a human review.",
)
cols[3].metric(
    "Out-of-range rows", out_of_range, border=True,
    help="Rows with at least one feature outside the range seen in training.",
)
if labels is not None:
    accuracy = results["correct"].mean()
    cols[4].metric(
        "Accuracy vs. labels", f"{accuracy:.1%}", border=True,
        help=f"{int(results['correct'].sum())} of {len(results)} predictions match the `target` column",
    )

left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Predicted cultivar distribution**")
    st.altair_chart(_distribution_chart(results), width="stretch")
with right:
    if labels is not None:
        st.markdown("**Confusion matrix (uploaded labels)**")
        matrix = (
            pd.crosstab(results["true_label"], results["predicted"])
            .reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
            .values.tolist()
        )
        st.altair_chart(confusion_matrix_chart(matrix, CLASS_NAMES), width="stretch")
    else:
        st.info("Add a `target` column to see accuracy and a confusion matrix.", icon="ℹ️")

if labels is not None and not results["correct"].all():
    st.markdown("**Misclassified wines**")
    st.dataframe(
        results.loc[~results["correct"], ["true_label", "predicted", "confidence", *FEATURES]],
        width="stretch",
    )
if out_of_range:
    with st.expander(f"⚠️ {out_of_range} row(s) contain values outside the training range"):
        st.dataframe(results.loc[results["out_of_range"] != "", ["predicted", "out_of_range"]], width="stretch")

st.markdown("**All predictions**")
lead = ["predicted", "confidence"] + (["true_label", "correct"] if labels is not None else [])
ordered = lead + [f"P({n})" for n in CLASS_NAMES] + ["out_of_range"] + FEATURES
st.dataframe(
    results[ordered],
    width="stretch",
    column_config={
        "confidence": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0,
                                                      format="percent"),
        **{f"P({n})": st.column_config.NumberColumn(format="%.3f") for n in CLASS_NAMES},
    },
)
st.download_button(
    "Download predictions (CSV)",
    results.to_csv(index=False).encode(),
    file_name=f"predictions_{Path(uploaded.name).stem}.csv",
    mime="text/csv",
    icon="⬇️",
    type="primary",
)
