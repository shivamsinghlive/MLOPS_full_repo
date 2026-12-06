"""Model card - everything comes from the backend's GET /model/info endpoint."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from common import (
    FEATURE_LABELS,
    class_palette,
    confusion_matrix_chart,
    get_model_info,
    muted_color,
    surface_color,
)

st.title("🧠 Model Insights")
st.caption(
    "A live model card served by the API (`GET /model/info`). It is written by `train.py`, "
    "so retraining updates this page automatically."
)

info = get_model_info()
if info is None:
    st.error("Backend offline - model insights are read from the FastAPI `/model/info` endpoint.", icon="😱")
    if st.button("Retry", icon="🔄"):
        get_model_info.clear()
        st.rerun()
    st.stop()

metrics = info["test_metrics"]
winner = next(row for row in info["leaderboard"] if row["selected"])
c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1])
c1.metric("Selected model", info["model_name"], border=True)
c2.metric("Test accuracy", f"{metrics['accuracy']:.1%}", border=True,
          help=f"Held-out test split of {info['n_test']} wines")
c3.metric("Test macro-F1", f"{metrics['f1_macro']:.3f}", border=True)
c4.metric(
    f"{info['cv_folds']}-fold CV accuracy",
    f"{winner['cv_accuracy_mean']:.1%}",
    border=True,
    help=f"± {winner['cv_accuracy_std']:.1%} (std across folds, training split)",
)
st.caption(
    f"Version `{info['model_version']}` · trained {info['trained_at']} · scikit-learn "
    f"{info['sklearn_version']} · {info['n_train']} train / {info['n_test']} test wines · "
    f"pipeline: {' → '.join(info['pipeline_steps'])}"
)

# --------------------------------------------------------------------------- leaderboard + confusion
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Model selection: cross-validated accuracy (mean ± std)**")
    board = pd.DataFrame(info["leaderboard"])
    board["low"] = (board["cv_accuracy_mean"] - board["cv_accuracy_std"]).clip(upper=1)
    board["high"] = (board["cv_accuracy_mean"] + board["cv_accuracy_std"]).clip(upper=1)
    board["status"] = board["selected"].map({True: "Selected", False: "Candidate"})
    order = board.sort_values("cv_accuracy_mean", ascending=False)["model"].tolist()
    domain_low = max(0.0, (board["low"].min() // 0.05) * 0.05)
    y = alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelFontSize=13, labelLimit=200))
    emphasis = alt.Color(
        "status:N",
        scale=alt.Scale(domain=["Selected", "Candidate"], range=[class_palette()[0], muted_color()]),
        legend=alt.Legend(title=None, orient="bottom"),
    )
    x_scale = alt.Scale(domain=[domain_low, 1.0])
    whiskers = alt.Chart(board).mark_rule(strokeWidth=2).encode(
        y=y, x=alt.X("low:Q", scale=x_scale, title="Accuracy", axis=alt.Axis(format="%")), x2="high:Q",
        color=emphasis,
    )
    dots = alt.Chart(board).mark_circle(size=170, opacity=1, stroke=surface_color(), strokeWidth=2).encode(
        y=y,
        x=alt.X("cv_accuracy_mean:Q", scale=x_scale),
        color=emphasis,
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("cv_accuracy_mean:Q", title="Mean CV accuracy", format=".2%"),
            alt.Tooltip("cv_accuracy_std:Q", title="Std", format=".2%"),
        ],
    )
    st.altair_chart((whiskers + dots).properties(height=260), width="stretch")
with right:
    st.markdown("**Confusion matrix (held-out test split)**")
    st.altair_chart(confusion_matrix_chart(info["confusion_matrix"], info["class_names"]), width="stretch")

# --------------------------------------------------------------------------- importance + per class
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("**Permutation importance: what the model relies on**")
    importance = pd.DataFrame(info["permutation_importance"])
    importance["label"] = importance["feature"].map(FEATURE_LABELS)
    importance["low"] = importance["importance_mean"] - importance["importance_std"]
    importance["high"] = importance["importance_mean"] + importance["importance_std"]
    y = alt.Y("label:N", sort=importance["label"].tolist(), title=None)
    bars = alt.Chart(importance).mark_bar(cornerRadiusEnd=4, size=16, color=class_palette()[0]).encode(
        y=y,
        x=alt.X("importance_mean:Q", title="Increase in test log-loss when the feature is shuffled"),
        tooltip=[
            alt.Tooltip("label:N", title="Feature"),
            alt.Tooltip("importance_mean:Q", title="Mean importance", format=".4f"),
            alt.Tooltip("importance_std:Q", title="Std (30 shuffles)", format=".4f"),
        ],
    )
    errors = alt.Chart(importance).mark_rule(color=muted_color(), strokeWidth=1.5).encode(
        y=y, x="low:Q", x2="high:Q"
    )
    st.altair_chart((bars + errors).properties(height=420), width="stretch")
with right:
    st.markdown("**Per-class metrics (test split)**")
    st.dataframe(
        pd.DataFrame(info["per_class_metrics"]).set_index("class_name").round(3),
        width="stretch",
    )
    st.markdown("**CV leaderboard**")
    st.dataframe(
        board[["model", "cv_accuracy_mean", "cv_accuracy_std", "selected"]],
        hide_index=True,
        width="stretch",
        column_config={
            "cv_accuracy_mean": st.column_config.NumberColumn("CV mean", format="percent"),
            "cv_accuracy_std": st.column_config.NumberColumn("CV std", format="percent"),
        },
    )
    with st.expander("Hyperparameters"):
        st.json(info["hyperparameters"])
