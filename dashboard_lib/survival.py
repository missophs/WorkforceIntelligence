"""Survival Curves tab.

Shows Kaplan-Meier survival curves stratified by a user-selected attribute
and annotates the plot with the log-rank test statistic so the viewer can
tell whether the gap between curves is statistically meaningful.

Alongside the plot we show the log-rank summary table produced by the
notebook — a quick reference for every stratification we studied, including
flags for protected attributes.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

from .config import CHART_GRID, PALETTE
from .ui import (
    ANIMATION_BOTTOM_MARGIN,
    ANIMATION_TOP_MARGIN,
    autoplay_chart,
    frame_annotation,
    plotly_animation_controls,
)


def _km_timing(n_frames: int) -> tuple[int, int]:
    """(frame_ms, transition_ms) for the survival draw (v8 autoplay).

    Paced so the whole draw — however many event-time frames the
    chosen split has — takes about six seconds: each frame gets an
    equal share, with the tween at three-quarters of the frame time
    so the lines keep moving smoothly.
    """
    frame_ms = max(60, round(6000 / max(1, n_frames)))
    return frame_ms, round(frame_ms * 0.75)


# Each entry: display label → (column in the processed df, encoded→label map).
# Kept in one place so adding a new stratification is a one-line change.
_GROUP_OPTIONS: dict[str, tuple[str, dict | None]] = {
    "Overtime": ("OverTime", {0: "No Overtime", 1: "Overtime"}),
    "Satisfaction level": (
        "SatisfactionLevel",
        {0: "Satisfied (≥2)", 1: "Unsatisfied (<2)"},
    ),
    "Job level": ("JobLevelGroup", None),
    "Gender (⚠ protected)": ("GenderLabel", None),
    "Age bracket (⚠ protected)": ("AgeBracket", None),
}


def render_survival_curves(frames: dict) -> None:
    """Render the Survival Curves tab."""
    df = frames["df"]
    lr = frames["logrank"]

    st.markdown(
        "**Survival curves** (the technical name for the lines on this "
        "chart, from a method called Kaplan-Meier) show the share of "
        "employees still with the company as the years pass. A line that "
        "drops faster means people in that group leave sooner. The "
        "**log-rank test** is a check that asks whether the gap between "
        "two lines is big enough to be real rather than just chance — "
        "*p < 0.05* is the usual cut-off for \"yes, this gap is real.\""
    )

    choice = st.selectbox("Split people by", list(_GROUP_OPTIONS.keys()))
    group_col, label_map = _GROUP_OPTIONS[choice]

    left, right = st.columns([2, 1])

    with left:
        _render_km_panel(df, group_col, label_map, choice)

    with right:
        _render_logrank_summary(lr)


# ---------------------------------------------------------------------------
# Curve data (the same Kaplan-Meier fits the static chart drew)
# ---------------------------------------------------------------------------

def km_curves(df, group_col: str, label_map: dict | None = None) -> list[dict]:
    """Kaplan-Meier survival curves as plain data, one dict per group.

    The same fits the previous static chart drew: for each group, the
    survival function's time points and values, its 95% confidence
    band, and the display label and colour. Kept separate from
    rendering so the animation's final frame can be checked against
    the fitted curves directly.
    """
    label_map = label_map or {}
    curves = []
    groups = sorted(df[group_col].dropna().unique())
    for i, g in enumerate(groups):
        sub = df[df[group_col] == g]
        label = f"{label_map.get(g, g)} (n={len(sub)})"
        kmf = KaplanMeierFitter(label=label)
        kmf.fit(
            sub["SurvivalTime"].to_numpy(),
            event_observed=sub["EventObserved"].to_numpy(),
        )
        sf = kmf.survival_function_[label]
        ci = kmf.confidence_interval_
        lower_col = [c for c in ci.columns if "lower" in c][0]
        upper_col = [c for c in ci.columns if "upper" in c][0]
        curves.append({
            "label": label,
            "color": PALETTE[i % len(PALETTE)],
            "x": sf.index.to_numpy(dtype=float),
            "y": sf.to_numpy(dtype=float),
            "lower": ci[lower_col].to_numpy(dtype=float),
            "upper": ci[upper_col].to_numpy(dtype=float),
        })
    return curves


def _revealed(x: np.ndarray, y: np.ndarray, t: float):
    """The part of a step curve visible by time ``t``.

    The curve's own points up to ``t``, plus one extra point at ``t``
    carrying the last value forward — a step curve's value at ``t`` is
    its value at the most recent event time.
    """
    k = int(np.searchsorted(x, t, side="right"))
    xs = [float(v) for v in x[:k]]
    ys = [float(v) for v in y[:k]]
    if not xs:
        return [0.0], [float(y[0])]
    if xs[-1] < t:
        xs.append(float(t))
        ys.append(ys[-1])
    return xs, ys


def _km_frame_traces(curves: list[dict], t: float) -> list:
    """Plotly traces (confidence band + line per curve) revealed to ``t``."""
    traces = []
    for c in curves:
        xs, lo = _revealed(c["x"], c["lower"], t)
        _, hi = _revealed(c["x"], c["upper"], t)
        traces.append(go.Scatter(
            x=xs + xs[::-1], y=lo + hi[::-1],
            fill="toself", fillcolor=c["color"], opacity=0.12,
            line=dict(width=0), hoverinfo="skip", showlegend=False,
            name=f"{c['label']} range",
        ))
        xs, ys = _revealed(c["x"], c["y"], t)
        traces.append(go.Scatter(
            x=xs, y=ys, mode="lines", name=c["label"],
            line=dict(color=c["color"], width=3, shape="hv"),
            hovertemplate=("Year %{x}<br>Share still here: %{y:.0%}"
                           "<extra></extra>"),
        ))
    return traces


def _time_label(t: float) -> str:
    """Plain-words label for how far the draw has got: "After 3 years"."""
    if t <= 0:
        return "Year 0 — the start"
    if t == 1:
        return "After 1 year"
    return f"After {t:g} years"


def _animated_km_figure(curves: list[dict], title: str) -> go.Figure:
    """Animated draw of the survival curves (Plotly).

    One frame per event time on the shared timeline: each frame
    reveals the curves up to that year, so the draw is progressive.
    The figure opens on the final frame — the complete curves,
    identical to what the static chart plotted — and the autoplay
    component rendered after it rewinds and redraws them on a loop
    (v8; there are no Play/Pause buttons). ``title`` (the log-rank
    summary) is *not* drawn inside the figure — the panel renders it
    as text above the chart. Instead each frame carries "After N
    years" in large type above the plot, and the slider sits below
    the plot area.
    """
    all_x = np.unique(np.concatenate([c["x"] for c in curves]))
    thresholds = [float(v) for v in all_x]
    xmax = thresholds[-1]
    plot_height = 300
    frame_ms, transition_ms = _km_timing(len(thresholds))

    fig = go.Figure(data=_km_frame_traces(curves, xmax))
    fig.frames = [
        go.Frame(
            data=_km_frame_traces(curves, t), name=f"{t:g}",
            layout=go.Layout(
                annotations=[frame_annotation(_time_label(t))]),
        )
        for t in thresholds
    ]
    menus, sliders = plotly_animation_controls(
        [f"{t:g}" for t in thresholds],
        step_labels=[f"{t:.0f}" for t in thresholds],
        prefix="After ",
        suffix=" years",
        plot_height=plot_height,
        frame_ms=frame_ms,
        transition_ms=transition_ms,
    )
    fig.update_layout(
        annotations=[frame_annotation(_time_label(xmax))],
        xaxis=dict(title="Years at Company", range=[0, xmax],
                   tickfont=dict(size=12), title_font=dict(size=14),
                   showgrid=False),
        yaxis=dict(title="Share still at the company", range=[0, 1.05],
                   tickfont=dict(size=12), title_font=dict(size=14),
                   gridcolor=CHART_GRID),
        shapes=[dict(type="line", x0=0, x1=xmax, y0=0.5, y1=0.5,
                     line=dict(color="gray", width=1, dash="dash"),
                     opacity=0.5)],
        updatemenus=menus, sliders=sliders,
        margin=dict(t=ANIMATION_TOP_MARGIN, b=ANIMATION_BOTTOM_MARGIN),
        height=(ANIMATION_TOP_MARGIN + plot_height
                + ANIMATION_BOTTOM_MARGIN),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=13),
        transition=dict(duration=transition_ms, easing="cubic-in-out"),
        legend=dict(font=dict(size=11)),
    )
    return fig


# ---------------------------------------------------------------------------
# Sub-sections
# ---------------------------------------------------------------------------

def _render_km_panel(df, group_col: str, label_map: dict | None, choice: str) -> None:
    """Draw the animated stratified KM plot and the log-rank χ² / p-value."""
    # Compute the log-rank statistic live so the displayed number always matches
    # the plot — even when a custom stratification is added.
    groups = sorted(df[group_col].dropna().unique())
    if len(groups) == 2:
        res = logrank_test(
            df[df[group_col] == groups[0]]["SurvivalTime"],
            df[df[group_col] == groups[1]]["SurvivalTime"],
            event_observed_A=df[df[group_col] == groups[0]]["EventObserved"],
            event_observed_B=df[df[group_col] == groups[1]]["EventObserved"],
        )
        p, chi2 = res.p_value, res.test_statistic
    else:
        # Multivariate path for 3+ groups (e.g. Age brackets, Job levels).
        res = multivariate_logrank_test(
            df["SurvivalTime"].to_numpy(),
            df[group_col].to_numpy(),
            event_observed=df["EventObserved"].to_numpy(),
        )
        p, chi2 = res.p_value, res.test_statistic

    # Conventional significance stars for a quick visual read.
    sig = (
        "***" if p < 0.001
        else "**" if p < 0.01
        else "*" if p < 0.05
        else "ns"
    )
    title = (
        f"Split by {choice} — is the gap real? (log-rank test) "
        f"χ²={chi2:.1f}, p={p:.4f} {sig}"
    )
    curves = km_curves(df, group_col, label_map)
    # The log-rank summary used to be the chart's in-figure title; it
    # now sits as text above the chart so the slider (below the plot)
    # and the big "After N years" label never cover it.
    st.markdown(f"**{title}**")
    fig = _animated_km_figure(curves, title)
    st.plotly_chart(fig, use_container_width=True)
    frame_ms, transition_ms = _km_timing(len(fig.frames))
    autoplay_chart(
        [f.name for f in fig.frames],
        frame_ms, transition_ms,
    )
    st.caption(
        "The lines draw themselves, year by year, and keep replaying "
        "— drag the slider to hold a moment."
    )


def _render_logrank_summary(lr) -> None:
    """Static table of every log-rank test we ran in the notebook."""
    st.markdown("#### Is each gap real? (log-rank test results)")
    st.caption(
        "One row for each way of splitting people that was studied in the "
        "underlying analysis. *Protected = True* means the split uses a "
        "legally protected characteristic, such as gender or age."
    )
    st.dataframe(
        lr.style.format({"chi2": "{:.2f}", "p": "{:.4f}"}),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "A real gap on a protected characteristic is not automatically "
        "discrimination — it is a warning that the *data itself* already "
        "contains a group gap, and the model will learn that gap unless "
        "we act on it."
    )
