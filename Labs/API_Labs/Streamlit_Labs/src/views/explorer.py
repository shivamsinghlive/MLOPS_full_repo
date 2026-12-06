"""Explore the training data - scatter, distributions, correlations, raw table."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from common import (
    CLASS_NAMES,
    FEATURE_LABELS,
    FEATURES,
    class_color_scale,
    diverging_range,
    ink_color,
    load_wine_frame,
    surface_color,
)

wine = load_wine_frame()
last = st.session_state.get("last_result")
your_wine = last["features"] if last else None


def _label(feature: str) -> str:
    return FEATURE_LABELS[feature]


def _your_wine_layer(x: str, y: str | None = None) -> alt.LayerChart | None:
    """Diamond (scatter) or vertical rule (1-D) marking the last wine sent to the model."""
    if your_wine is None:
        return None
    point = pd.DataFrame([{**your_wine, "label": "Your wine"}])
    if y is None:
        rule = alt.Chart(point).mark_rule(color=ink_color(), strokeWidth=2).encode(x=f"{x}:Q")
        text = alt.Chart(point).mark_text(align="left", dx=5, dy=-6, fontWeight="bold", color=ink_color()).encode(
            x=f"{x}:Q", y=alt.value(0), text="label:N"
        )
        return rule + text
    marker = alt.Chart(point).mark_point(
        shape="diamond", filled=True, size=260, color=ink_color(), stroke=surface_color(), strokeWidth=1.5
    ).encode(x=f"{x}:Q", y=f"{y}:Q", tooltip=[alt.Tooltip("label:N", title=""), f"{x}:Q", f"{y}:Q"])
    text = alt.Chart(point).mark_text(align="left", dx=14, dy=-14, fontWeight="bold", color=ink_color()).encode(
        x=f"{x}:Q", y=f"{y}:Q", text="label:N"
    )
    return marker + text


# =========================================================================== page
st.title("📊 Data Explorer")
st.caption(
    "The UCI Wine dataset the model was trained on: chemical analyses of 178 wines grown in the "
    "same region of Italy from three different cultivars."
)
counts = wine["cultivar"].value_counts().reindex(CLASS_NAMES)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Wines", len(wine), border=True)
c2.metric("Features", len(FEATURES), border=True)
c3.metric("Class balance", " / ".join(str(n) for n in counts), border=True,
          help=", ".join(f"{name}: {n}" for name, n in counts.items()))
c4.metric("Missing values", int(wine[FEATURES].isna().sum().sum()), border=True)
if your_wine is not None:
    st.caption("◆ marks the wine from your last prediction on the **Predict** page.")

scatter_tab, distribution_tab, correlation_tab, raw_tab = st.tabs(
    ["Scatter", "Distributions", "Correlations", "Raw data"]
)

with scatter_tab:
    left, right = st.columns(2)
    x = left.selectbox("X axis", FEATURES, index=FEATURES.index("flavanoids"), format_func=_label)
    y = right.selectbox("Y axis", FEATURES, index=FEATURES.index("proline"), format_func=_label)
    highlight = alt.selection_point(fields=["cultivar"], bind="legend")
    scatter = (
        alt.Chart(wine)
        .mark_circle(size=90, stroke=surface_color(), strokeWidth=1)
        .encode(
            x=alt.X(f"{x}:Q", title=_label(x), scale=alt.Scale(zero=False)),
            y=alt.Y(f"{y}:Q", title=_label(y), scale=alt.Scale(zero=False)),
            color=alt.Color(
                "cultivar:N",
                scale=class_color_scale(),
                legend=alt.Legend(title="Cultivar (click to highlight)", orient="top"),
            ),
            opacity=alt.condition(highlight, alt.value(0.9), alt.value(0.12)),
            tooltip=[
                alt.Tooltip("cultivar:N", title="Cultivar"),
                alt.Tooltip(f"{x}:Q", title=_label(x)),
                alt.Tooltip(f"{y}:Q", title=_label(y)),
            ],
        )
        .add_params(highlight)
    )
    overlay = _your_wine_layer(x, y)
    st.altair_chart((scatter if overlay is None else scatter + overlay).properties(height=480), width="stretch")
    st.caption("Tip: flavanoids vs proline separates the three cultivars almost perfectly.")

with distribution_tab:
    feature = st.selectbox("Feature", FEATURES, index=FEATURES.index("color_intensity"), format_func=_label)
    box = (
        alt.Chart(wine)
        .mark_boxplot(size=34, extent=1.5, median={"color": surface_color()})
        .encode(
            x=alt.X(f"{feature}:Q", title=_label(feature), scale=alt.Scale(zero=False)),
            y=alt.Y("cultivar:N", sort=CLASS_NAMES, title=None, axis=alt.Axis(labelFontSize=13)),
            color=alt.Color("cultivar:N", scale=class_color_scale(), legend=None),
        )
    )
    overlay = _your_wine_layer(feature)
    st.altair_chart((box if overlay is None else box + overlay).properties(height=260), width="stretch")
    summary = wine.groupby("cultivar")[feature].describe().loc[CLASS_NAMES]
    st.dataframe(summary.round(3), width="stretch")

with correlation_tab:
    labels = [_label(f) for f in FEATURES]
    corr = wine[FEATURES].corr().rename(index=FEATURE_LABELS, columns=FEATURE_LABELS)
    long = corr.rename_axis(index="feature_a", columns="feature_b").stack().reset_index(name="r")
    heatmap = (
        alt.Chart(long)
        .mark_rect(stroke=surface_color(), strokeWidth=1)
        .encode(
            x=alt.X("feature_a:N", sort=labels, title=None,
                    axis=alt.Axis(labelAngle=-45, labelOverlap=False, labelLimit=200)),
            y=alt.Y("feature_b:N", sort=labels, title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color(
                "r:Q",
                scale=alt.Scale(domain=[-1, 0, 1], range=diverging_range()),
                legend=alt.Legend(title="Pearson r"),
            ),
            tooltip=[
                alt.Tooltip("feature_a:N", title="Feature A"),
                alt.Tooltip("feature_b:N", title="Feature B"),
                alt.Tooltip("r:Q", title="Correlation", format="+.2f"),
            ],
        )
        .properties(height=520)
    )
    left, right = st.columns([3, 2], gap="large")
    left.altair_chart(heatmap, width="stretch")
    pairs = long[long["feature_a"] < long["feature_b"]].copy()
    pairs["|r|"] = pairs["r"].abs()
    right.markdown("**Strongest correlations**")
    right.dataframe(
        pairs.sort_values("|r|", ascending=False).head(10)[["feature_a", "feature_b", "r"]].round(3),
        hide_index=True,
        width="stretch",
    )

with raw_tab:
    st.dataframe(wine.drop(columns="target"), width="stretch", height=420)
    st.download_button(
        "Download dataset (CSV)",
        wine.to_csv(index=False).encode(),
        file_name="wine_dataset.csv",
        mime="text/csv",
        icon="⬇️",
    )
