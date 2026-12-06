"""Predict one wine - sliders with presets, or the original lab's JSON-file upload."""
from __future__ import annotations

import json
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import (
    CLASS_NAMES,
    FEATURE_LABELS,
    FEATURES,
    BackendError,
    class_color_scale,
    class_palette,
    ink_color,
    load_wine_frame,
    muted_color,
    predict_one,
    surface_color,
)

wine = load_wine_frame()
STATS = wine[FEATURES].agg(["min", "max", "mean", "std"]).T


# --------------------------------------------------------------------------- slider maths
def _step(feature: str) -> float:
    high = STATS.loc[feature, "max"]
    return 5.0 if high >= 500 else 1.0 if high >= 50 else 0.1 if high >= 10 else 0.01


def _decimals(feature: str) -> int:
    step = _step(feature)
    return 0 if step >= 1 else 1 if step >= 0.1 else 2


def _bounds(feature: str) -> tuple[float, float]:
    """Observed range widened by 25% on each side, so the out-of-range guard can be tried."""
    low, high = STATS.loc[feature, "min"], STATS.loc[feature, "max"]
    pad, step, digits = 0.25 * (high - low), _step(feature), _decimals(feature)
    return (
        round(max(0.0, np.floor((low - pad) / step) * step), digits),
        round(np.ceil((high + pad) / step) * step, digits),
    )


def _snap(feature: str, value: float) -> float:
    low, high = _bounds(feature)
    snapped = round(round(value / _step(feature)) * _step(feature), _decimals(feature))
    return float(min(max(snapped, low), high))


# --------------------------------------------------------------------------- presets (callbacks)
def _set_inputs(values, source: str, truth: str | None = None) -> None:
    snapped = {f: _snap(f, float(values[f])) for f in FEATURES}
    for feature, value in snapped.items():
        st.session_state[f"feat_{feature}"] = value
    # Widget keys are dropped when the user visits another page, so keep a copy.
    st.session_state["inputs"] = snapped
    st.session_state["preset"] = {"source": source, "truth": truth, "values": snapped}


def _preset_average() -> None:
    _set_inputs(wine[FEATURES].mean(), "Dataset average")


def _preset_cultivar(name: str) -> None:
    _set_inputs(wine.loc[wine["cultivar"] == name, FEATURES].median(), f"Typical {name}")


def _preset_random() -> None:
    index = int(np.random.default_rng().integers(len(wine)))
    row = wine.iloc[index]
    _set_inputs(row[FEATURES], f"Dataset wine #{index}", truth=row["cultivar"])


def _clear_history() -> None:
    st.session_state["history"] = []
    st.session_state.pop("last_result", None)


if "feat_alcohol" not in st.session_state:
    if "inputs" in st.session_state:  # coming back from another page
        _set_inputs(st.session_state["inputs"], st.session_state["preset"]["source"],
                    st.session_state["preset"]["truth"])
    else:
        _preset_average()


# --------------------------------------------------------------------------- JSON upload
def _parse_json_sample(uploaded) -> tuple[dict[str, float] | None, dict | None, str | None]:
    """Accept the original lab format {"input_test": {...}} or a flat {...} object."""
    try:
        payload = json.load(uploaded)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, None, f"Not a valid JSON file: {exc}"
    sample = payload.get("input_test", payload) if isinstance(payload, dict) else None
    if not isinstance(sample, dict):
        return None, payload, 'Expected an object such as {"input_test": {"alcohol": 13.2, ...}}'
    missing = [f for f in FEATURES if f not in sample]
    if missing:
        return None, payload, "Missing features: " + ", ".join(f"`{f}`" for f in missing)
    try:
        return {f: float(sample[f]) for f in FEATURES}, payload, None
    except (TypeError, ValueError):
        return None, payload, "Every feature value must be a number."


# --------------------------------------------------------------------------- prediction
def _run_prediction(features: dict[str, float], source: str, truth: str | None) -> None:
    try:
        with st.spinner("Asking the model..."):
            result = predict_one(features)
    except BackendError as exc:
        st.toast(f":red[{exc}]", icon="🔴")
        st.error(f"{exc}. Is the FastAPI backend running?", icon="🔥")
        return
    st.session_state["last_result"] = {
        "features": features, "result": result, "source": source, "truth": truth,
    }
    st.session_state.setdefault("history", []).append(
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "input": source,
            "predicted": result["class_name"],
            "confidence": result["confidence"],
            "true_label": truth,
            "out_of_range_features": len(result["warnings"]),
            **features,
        }
    )
    st.toast(f"Predicted **{result['class_name']}**", icon="🍷")


def _probability_chart(probabilities: dict[str, float]) -> alt.LayerChart:
    data = pd.DataFrame({"cultivar": list(probabilities), "probability": list(probabilities.values())})
    base = alt.Chart(data).encode(
        y=alt.Y("cultivar:N", sort=CLASS_NAMES, title=None, axis=alt.Axis(labelFontSize=13)),
        x=alt.X(
            "probability:Q",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%", tickCount=5),
            title="Predicted probability",
        ),
        tooltip=[
            alt.Tooltip("cultivar:N", title="Cultivar"),
            alt.Tooltip("probability:Q", title="Probability", format=".2%"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=28).encode(
        color=alt.Color("cultivar:N", scale=class_color_scale(), legend=None)
    )
    # Label inside the bar when it fits, otherwise just past its end.
    inside = base.transform_filter("datum.probability >= 0.2").mark_text(
        align="right", dx=-8, color="#ffffff", fontWeight="bold"
    ).encode(text=alt.Text("probability:Q", format=".1%"))
    outside = base.transform_filter("datum.probability < 0.2").mark_text(
        align="left", dx=6, color=ink_color()
    ).encode(
        text=alt.Text("probability:Q", format=".1%")
    )
    return (bars + inside + outside).properties(height=180)


def _profile_frame(features: dict[str, float]) -> tuple[pd.DataFrame, list[str]]:
    """z-scores of the user's wine and of each cultivar's average wine."""
    mean, std = STATS["mean"], STATS["std"]
    class_means = wine.groupby("cultivar")[FEATURES].mean().loc[CLASS_NAMES]
    class_z = (class_means - mean) / std
    # Most class-separating features first.
    order = [FEATURE_LABELS[f] for f in class_z.var().sort_values(ascending=False).index]
    rows = [
        {"feature": FEATURE_LABELS[f], "series": f"{name} average", "value": class_means.loc[name, f],
         "z": class_z.loc[name, f]}
        for name in CLASS_NAMES
        for f in FEATURES
    ]
    rows += [
        {"feature": FEATURE_LABELS[f], "series": "Your wine", "value": features[f],
         "z": (features[f] - mean[f]) / std[f]}
        for f in FEATURES
    ]
    return pd.DataFrame(rows), order


def _profile_chart(features: dict[str, float]) -> alt.LayerChart:
    data, order = _profile_frame(features)
    domain = [f"{name} average" for name in CLASS_NAMES] + ["Your wine"]
    legend = alt.Legend(title=None, orient="bottom", columns=2, labelLimit=0)
    zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(color=muted_color(), strokeWidth=1).encode(x="z:Q")
    points = alt.Chart(data).mark_point(
        filled=True, opacity=1, stroke=surface_color(), strokeWidth=1.5
    ).encode(
        x=alt.X(
            "z:Q",
            title="Standard deviations from the dataset average",
            scale=alt.Scale(domain=[-4, 4], clamp=True),
        ),
        y=alt.Y("feature:N", sort=order, title=None),
        color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=class_palette() + [ink_color()]),
                        legend=legend),
        shape=alt.Shape("series:N", scale=alt.Scale(domain=domain, range=["circle"] * 3 + ["diamond"]),
                        legend=legend),
        size=alt.condition("datum.series == 'Your wine'", alt.value(190), alt.value(100)),
        tooltip=[
            alt.Tooltip("feature:N", title="Feature"),
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("value:Q", title="Value", format=".3~f"),
            alt.Tooltip("z:Q", title="z-score", format="+.2f"),
        ],
    )
    return (zero + points).properties(height=430)


# =========================================================================== page
st.title("🍷 Wine Cultivar Prediction")
st.caption(
    "Describe a wine by its 13 chemical measurements and the FastAPI model predicts which of "
    "three cultivars (grape varieties) it comes from."
)

mode = st.segmented_control(
    "Input method", ["Sliders", "Upload JSON"], default="Sliders", required=True, key="input_mode"
)

features: dict[str, float] | None = None
source, truth = "Sliders", None

if mode == "Sliders":
    st.markdown("**Start from a preset, then fine-tune the sliders**")
    presets = st.columns(5)
    presets[0].button("Dataset average", on_click=_preset_average, width="stretch")
    for column, name in zip(presets[1:4], CLASS_NAMES):
        column.button(f"Typical {name}", on_click=_preset_cultivar, args=(name,), width="stretch")
    presets[4].button("Random wine", icon="🎲", on_click=_preset_random, width="stretch")

    with st.form("wine_form"):
        columns = st.columns(3, gap="large")
        for i, feature in enumerate(FEATURES):
            low, high = _bounds(feature)
            digits = _decimals(feature)
            columns[i % 3].slider(
                FEATURE_LABELS[feature],
                min_value=low,
                max_value=high,
                step=_step(feature),
                format=f"%.{digits}f",
                key=f"feat_{feature}",
                help=f"Seen in training data: {STATS.loc[feature, 'min']:g} - {STATS.loc[feature, 'max']:g}",
            )
        submitted = st.form_submit_button("Predict", type="primary", icon="🔮")

    if submitted:
        features = {f: float(st.session_state[f"feat_{f}"]) for f in FEATURES}
        st.session_state["inputs"] = features
        preset = st.session_state["preset"]
        unchanged = all(np.isclose(features[f], preset["values"][f]) for f in FEATURES)
        source = preset["source"] if unchanged else f"{preset['source']} (edited)"
        truth = preset["truth"] if unchanged else None
        _run_prediction(features, source, truth)

else:
    uploaded = st.file_uploader(
        "Upload a wine sample",
        type=["json"],
        help='Original lab format {"input_test": {...}} or a flat object with the 13 features.',
    )
    if uploaded:
        features, payload, problem = _parse_json_sample(uploaded)
        with st.expander("Preview file", expanded=features is None):
            st.json(payload if payload is not None else {})
        if problem:
            st.error(problem, icon="🚫")
        else:
            st.success(f"`{uploaded.name}` contains all 13 features.", icon="✅")
    else:
        st.info("Upload a JSON file - try `data/test.json` or `data/test_out_of_range.json`.", icon="👆")
    if st.button("Predict", type="primary", icon="🔮", disabled=features is None):
        _run_prediction(features, f"File: {uploaded.name}", None)

# --------------------------------------------------------------------------- result
last = st.session_state.get("last_result")
if last:
    result = last["result"]
    st.divider()
    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted cultivar", result["class_name"], border=True)
    c2.metric("Confidence", f"{result['confidence']:.1%}", border=True)
    c3.metric("Round-trip latency", f"{result['latency_ms']:.0f} ms", border=True)
    st.caption(f"Input: {last['source']}")
    if last["truth"]:
        verdict = "✅ correct" if last["truth"] == result["class_name"] else "❌ wrong"
        st.caption(f"True label of this dataset wine: **{last['truth']}** - {verdict}")

    if result["warnings"]:
        st.warning(
            "**Out-of-range input.** The model never saw values like these during training, "
            "so treat this prediction with caution:\n\n"
            + "\n".join(f"- `{w}`" for w in result["warnings"]),
            icon="⚠️",
        )
    elif result["confidence"] < 0.6:
        st.info("Low confidence - this wine sits between cultivars.", icon="ℹ️")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Class probabilities**")
        st.altair_chart(_probability_chart(result["probabilities"]), width="stretch")
    with right:
        st.markdown("**How your wine compares with each cultivar's average**")
        st.altair_chart(_profile_chart(last["features"]), width="stretch")

    with st.expander("View the comparison as a table"):
        profile, order = _profile_frame(last["features"])
        label_to_feature = {label: feature for feature, label in FEATURE_LABELS.items()}
        table = profile.pivot(index="feature", columns="series", values="value").loc[order]
        table = table[["Your wine"] + [f"{name} average" for name in CLASS_NAMES]]
        table["Training range"] = [
            f"{STATS.loc[label_to_feature[label], 'min']:g} - {STATS.loc[label_to_feature[label], 'max']:g}"
            for label in order
        ]
        st.dataframe(table.round(3), width="stretch")

# --------------------------------------------------------------------------- history
history = st.session_state.get("history", [])
if history:
    st.divider()
    st.subheader("Prediction history (this session)")
    history_df = pd.DataFrame(history)
    st.dataframe(
        history_df,
        hide_index=True,
        width="stretch",
        column_config={
            "confidence": st.column_config.ProgressColumn(
                "confidence", min_value=0.0, max_value=1.0, format="percent"
            ),
        },
    )
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button(
        "Download CSV",
        history_df.to_csv(index=False).encode(),
        file_name="wine_prediction_history.csv",
        mime="text/csv",
        icon="⬇️",
        width="stretch",
    )
    c2.button("Clear history", icon="🗑️", on_click=_clear_history, width="stretch")
