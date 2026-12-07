"""Board View tab — the one-page summary for the top of the company.

Everything a board asks first, on one page, in plain English and in
dollars:

  * What did people leaving cost us? (replacement cost of everyone who
    left, and of last year's leavers on their own)
  * What is coming next? (the fair model's expected leavers over the
    next 12 months, and the replacement money at risk)
  * Are we losing our best people? (top performers among the leavers)
  * Is it getting better or worse? (an approximate yearly trend)
  * What should we watch? (three automatically computed watch-outs)

The page also writes its own summary paragraph from those numbers —
template-generated at run time from the computed figures, with no
language model involved, so every sentence can be traced back to a
number on this page.

Cost assumption, stated wherever the dollars appear: replacing a
person who leaves costs about one year of their pay (a replacement
multiplier of 1.0 × annual salary). That is a deliberately middle-of-
the-road planning figure; the ROI Calculator tab lets you test other
multipliers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .config import CHART_ACCENT, CHART_GRID
from .ui import (
    ANIMATION_BOTTOM_MARGIN,
    ANIMATION_TOP_MARGIN,
    animated_chart_component,
    count_up_metric,
    frame_annotation,
    plotly_animation_controls,
)

REPLACEMENT_MULTIPLIER = 1.0
TREND_YEARS = [2021, 2022, 2023, 2024, 2025]
LATEST_YEAR = 2025

# How slowly the trend chart plays itself (v8.1 self-contained
# component): slow enough to read each year as the line grows.
TREND_FRAME_MS = 900
TREND_TRANSITION_MS = 550


# ---------------------------------------------------------------------------
# Number-crunching (kept separate from rendering so it stays testable)
# ---------------------------------------------------------------------------

def _department_labels(df: pd.DataFrame) -> pd.Series:
    """Reconstruct each employee's department from the one-hot columns."""
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    return df[dept_cols].idxmax(axis=1).str.replace(
        "Department_", "", regex=False)


def yearly_turnover(df: pd.DataFrame,
                    dept: pd.Series | None = None) -> pd.DataFrame:
    """Approximate turnover by calendar year, 2021–2025.

    The data is a snapshot, not dated HR records, so each year is
    rebuilt from it: a person counts as employed during year Y if
    their time at the company spans Y — for people still here, they
    started in 2025 − YearsAtCompany; for leavers, they started in
    ExitYear − YearsAtCompany and left in ExitYear. Turnover for Y is
    the people with ExitYear == Y over everyone employed during Y.
    """
    yac = df["YearsAtCompany"].to_numpy(dtype=float)
    is_leaver = (df["Attrition"] == 1).to_numpy()
    exit_year = df["ExitYear"].to_numpy(dtype=float)

    if dept is not None:
        labels = dept.to_numpy()
        frames = []
        for name in sorted(pd.unique(labels)):
            mask = labels == name
            sub = yearly_turnover(df.loc[mask])
            sub["Department"] = name
            frames.append(sub)
        return pd.concat(frames, ignore_index=True)

    rows = []
    for year in TREND_YEARS:
        employed = (
            (~is_leaver & (LATEST_YEAR - yac <= year))
            | (is_leaver & (exit_year >= year)
               & (exit_year - yac <= year))
        )
        left = is_leaver & (exit_year == year)
        n_emp = int(employed.sum())
        n_left = int(left.sum())
        rows.append({
            "Year": year,
            "Employed during the year": n_emp,
            "Left during the year": n_left,
            "Turnover": (n_left / n_emp * 100) if n_emp else np.nan,
        })
    return pd.DataFrame(rows)


def board_numbers(df: pd.DataFrame, risk: pd.DataFrame) -> dict:
    """Every figure the Board View shows, computed from the frames."""
    dept = _department_labels(df)
    annual = df["MonthlyIncome"].to_numpy(dtype=float) * 12
    is_leaver = (df["Attrition"] == 1).to_numpy()
    exit_year = df["ExitYear"].to_numpy(dtype=float)
    prob = risk["AttritionProb1Yr"].to_numpy(dtype=float)
    tier = risk["RiskTier"].to_numpy()
    rating = df["PerformanceRating"].to_numpy()

    total_cost = float((annual[is_leaver] * REPLACEMENT_MULTIPLIER).sum())
    latest_mask = is_leaver & (exit_year == LATEST_YEAR)
    latest_cost = float(
        (annual[latest_mask] * REPLACEMENT_MULTIPLIER).sum())

    forecast_leavers = float(prob.sum())
    dollars_at_risk = float(
        (prob * annual * REPLACEMENT_MULTIPLIER).sum())
    risk_by_dept = (
        pd.DataFrame({"Department": dept,
                      "at_risk": prob * annual * REPLACEMENT_MULTIPLIER})
        .groupby("Department")["at_risk"].sum()
        .sort_values(ascending=False)
    )

    strong = rating == 4
    strong_share_all = float(strong.mean() * 100)
    strong_share_leavers = float(strong[is_leaver].mean() * 100)
    strong_high_risk = int((strong & (tier == "High Risk")).sum())
    strong_leavers_by_dept = (
        pd.DataFrame({"Department": dept[is_leaver & strong]})
        .value_counts("Department")
    )

    trend = yearly_turnover(df)

    below = (df["BandPosition"] == "Below band").to_numpy()
    pct_below_by_dept = (
        pd.DataFrame({"Department": dept, "below": below.astype(int)})
        .groupby("Department")["below"].mean() * 100
    )

    # Fastest-rising department: biggest rise in yearly turnover from
    # the first to the last trend year, among departments with at
    # least ~25 people employed in both years (smaller bases swing too
    # wildly to flag fairly).
    dept_trend = yearly_turnover(df, dept)
    rising_dept, rising_rise = None, None
    for name, sub in dept_trend.groupby("Department"):
        first = sub[sub["Year"] == TREND_YEARS[0]]
        last = sub[sub["Year"] == TREND_YEARS[-1]]
        if (len(first) and len(last)
                and first["Employed during the year"].iloc[0] >= 25
                and last["Employed during the year"].iloc[0] >= 25):
            rise = float(last["Turnover"].iloc[0]
                         - first["Turnover"].iloc[0])
            if rising_rise is None or rise > rising_rise:
                rising_dept, rising_rise = name, rise

    return {
        "total_cost": total_cost,
        "n_leavers": int(is_leaver.sum()),
        "latest_year_cost": latest_cost,
        "n_latest_year": int(latest_mask.sum()),
        "forecast_leavers": forecast_leavers,
        "dollars_at_risk": dollars_at_risk,
        "top_risk_departments": risk_by_dept.head(3),
        "strong_share_all": strong_share_all,
        "strong_share_leavers": strong_share_leavers,
        "strong_leavers_n": int((is_leaver & strong).sum()),
        "strong_high_risk": strong_high_risk,
        "strong_leavers_by_dept": strong_leavers_by_dept,
        "trend": trend,
        "worst_below_dept": str(pct_below_by_dept.idxmax()),
        "worst_below_pct": float(pct_below_by_dept.max()),
        "rising_dept": rising_dept,
        "rising_rise": rising_rise,
        "most_strong_losses_dept": (
            str(strong_leavers_by_dept.index[0])
            if len(strong_leavers_by_dept) else None
        ),
        "most_strong_losses_n": (
            int(strong_leavers_by_dept.iloc[0])
            if len(strong_leavers_by_dept) else 0
        ),
    }


def _summary_paragraph(n: dict, short_name: str = "Meridian") -> str:
    """The app-written board summary — template text, computed numbers."""
    trend = n["trend"]
    first = float(trend.loc[trend["Year"] == TREND_YEARS[0],
                            "Turnover"].iloc[0])
    last = float(trend.loc[trend["Year"] == TREND_YEARS[-1],
                           "Turnover"].iloc[0])
    if last - first > 0.5:
        trend_words = (f"turnover is **rising** — about {first:.1f}% in "
                       f"{TREND_YEARS[0]} against {last:.1f}% in "
                       f"{TREND_YEARS[-1]}")
    elif first - last > 0.5:
        trend_words = (f"turnover is **falling** — about {first:.1f}% in "
                       f"{TREND_YEARS[0]} against {last:.1f}% in "
                       f"{TREND_YEARS[-1]}")
    else:
        trend_words = (f"turnover is **broadly flat** — about "
                       f"{first:.1f}% in {TREND_YEARS[0]} and {last:.1f}% "
                       f"in {TREND_YEARS[-1]}")
    if n["strong_share_leavers"] > n["strong_share_all"]:
        regretted_words = (
            f"**the company is losing its best people faster than "
            f"everyone else**: {n['strong_share_leavers']:.0f}% of the "
            f"people who left were top performers (rated 4 of 4), "
            f"against {n['strong_share_all']:.0f}% of the whole "
            f"workforce")
    else:
        regretted_words = (
            f"top performers are **not** leaving faster than everyone "
            f"else: {n['strong_share_leavers']:.0f}% of the people who "
            f"left were rated 4 of 4, against "
            f"{n['strong_share_all']:.0f}% of the whole workforce")
    top_dept = str(n["top_risk_departments"].index[0])
    top_money = float(n["top_risk_departments"].iloc[0])
    return (
        f"**The board summary — written by the app from the numbers on "
        f"this page.** People leaving has cost {short_name} about "
        f"**${n['total_cost']:,.0f}** in replacement costs across all "
        f"the exits in this data, including **${n['latest_year_cost']:,.0f}** "
        f"for the {n['n_latest_year']} people who left in {LATEST_YEAR} "
        f"alone. On trend, {trend_words}. On quality, {regretted_words}. "
        f"Looking ahead, the fair model expects about "
        f"**{n['forecast_leavers']:.0f} leavers in the next 12 months**, "
        f"putting about **${n['dollars_at_risk']:,.0f}** of replacement "
        f"cost at risk. The single biggest watch-out is **{top_dept}**, "
        f"where ${top_money:,.0f} of that risk sits."
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_board_view(frames: dict) -> None:
    """Render the Board View tab into the current Streamlit container."""
    df = frames["df"]
    risk = frames["risk"]
    n = board_numbers(df, risk)

    st.markdown(
        "The one-page summary for the top of the company: what people "
        "leaving costs, what is coming next, whether the company is "
        "losing its best people, and what to watch. Every number is "
        f"worked out live from {frames['tenant']['name']}'s (fictional) "
        "data."
    )
    st.caption(
        "**How the money figures work:** replacing a person who leaves "
        "is costed at one year of their pay (a replacement multiplier "
        "of 1.0 × annual salary) — a middle-of-the-road planning "
        "figure covering hiring, cover, and lost output while the new "
        "person gets up to speed. The ROI Calculator tab lets you test "
        "other multipliers."
    )

    # Headline numbers roll up from zero (v8) — same labels, values
    # and sub-lines as the st.metric cards they replaced.
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        count_up_metric(
            "Cost of everyone who left",
            n["total_cost"], "money",
            f"{n['n_leavers']} people",
        )
    with c2:
        count_up_metric(
            f"Cost of {LATEST_YEAR}'s leavers alone",
            n["latest_year_cost"], "money",
            f"{n['n_latest_year']} people",
        )
    with c3:
        count_up_metric(
            "Expected leavers, next 12 months",
            n["forecast_leavers"], "int",
            "from the fair model's chances",
        )
    with c4:
        count_up_metric(
            "Replacement money at risk",
            n["dollars_at_risk"], "money",
            "next 12 months",
        )

    st.info(_summary_paragraph(n, frames["tenant"]["short_name"]))

    st.divider()
    _render_forecast(n)

    st.divider()
    _render_regretted_loss(n)

    st.divider()
    _render_trend(n)

    st.divider()
    _render_watchouts(n)

    st.info(
        "**Example benchmark, for scale only:** similar large "
        "companies often see yearly turnover somewhere around 13–18%. "
        "This line is an illustrative example to give the numbers "
        "scale — it is not a sourced statistic, and a real board pack "
        "would use a named benchmark study."
    )


def _render_forecast(n: dict) -> None:
    """Expected leavers and dollars at risk, with the top departments."""
    st.subheader("What is coming next — the next 12 months")
    st.caption(
        "The fair model gives every current employee a chance of "
        "leaving within a year. Adding those chances up gives the "
        "expected number of leavers; weighting each chance by that "
        "person's pay gives the replacement money at risk."
    )
    top = n["top_risk_departments"]
    table = pd.DataFrame(
        {
            "Department": top.index,
            "Replacement money at risk": [
                f"${v:,.0f}" for v in top.to_numpy()
            ],
        }
    )
    st.markdown(
        f"The company should expect about "
        f"**{n['forecast_leavers']:.0f} leavers** in the next 12 "
        f"months if nothing changes, putting about "
        f"**${n['dollars_at_risk']:,.0f}** at risk. The risk is "
        f"concentrated — the three departments below hold the largest "
        f"shares:"
    )
    st.dataframe(table, hide_index=True, use_container_width=True)


def _render_regretted_loss(n: dict) -> None:
    """Are we losing our best people? Top performers (rating 4)."""
    st.subheader("Are we losing our best people?")
    st.caption(
        "\"Strong performers\" here means a performance rating of 4 "
        "out of 4 — the top rating. Losing them hurts most: they are "
        "the hardest to replace and the easiest for other employers "
        "to poach."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Top performers in the workforce",
        f"{n['strong_share_all']:.0f}%",
        "of everyone",
    )
    c2.metric(
        "Top performers among the leavers",
        f"{n['strong_share_leavers']:.0f}%",
        f"{n['strong_leavers_n']} people left",
    )
    c3.metric(
        "Top performers at High Risk now",
        f"{n['strong_high_risk']}",
        "still here, but flagged",
    )
    if len(n["strong_leavers_by_dept"]):
        top = n["strong_leavers_by_dept"].head(5)
        table = pd.DataFrame(
            {
                "Department": top.index,
                "Top performers who left": [
                    f"{v:,}" for v in top.to_numpy()
                ],
            }
        )
        st.markdown("**Where the top performers were lost:**")
        st.dataframe(table, hide_index=True, use_container_width=True)


def _animated_trend_figure(trend: pd.DataFrame) -> go.Figure:
    """Animated line chart of the yearly turnover trend (Plotly).

    One frame per year: frame *k* shows the line drawn up to year *k*,
    so the build-up is progressive. The figure opens on the final
    frame — the complete series, with exactly the values the previous
    static chart plotted — and the self-contained component that
    renders it (chart + driver script in one document) rewinds and
    replays the build-up on a loop (v8.1; there are no Play/Pause
    buttons). There is deliberately no in-figure title
    (the subheader above the chart names it); instead each frame
    carries the year in large type above the plot, and the slider
    sits below the plot area.
    """
    years = [int(y) for y in trend["Year"]]
    values = [float(v) for v in trend["Turnover"]]
    plot_height = 300

    def _trace(k: int) -> go.Scatter:
        return go.Scatter(
            x=years[:k], y=values[:k],
            mode="lines+markers",
            line=dict(color=CHART_ACCENT, width=4),
            marker=dict(color=CHART_ACCENT, size=9,
                        line=dict(color="white", width=1)),
            hovertemplate="Year %{x}<br>Turnover %{y:.1f}%<extra></extra>",
            name="Turnover",
        )

    fig = go.Figure(data=[_trace(len(years))])
    fig.frames = [
        go.Frame(
            data=[_trace(k)], name=str(years[k - 1]),
            layout=go.Layout(
                annotations=[frame_annotation(str(years[k - 1]))]),
        )
        for k in range(1, len(years) + 1)
    ]
    menus, sliders = plotly_animation_controls(
        [str(y) for y in years], prefix="Year: ", plot_height=plot_height,
        frame_ms=TREND_FRAME_MS, transition_ms=TREND_TRANSITION_MS)
    fig.update_layout(
        annotations=[frame_annotation(str(years[-1]))],
        xaxis=dict(title="Year", tickvals=years,
                   range=[years[0] - 0.2, years[-1] + 0.2],
                   tickfont=dict(size=12), title_font=dict(size=14),
                   showgrid=False),
        yaxis=dict(title="Turnover (%)", range=[0, max(values) * 1.15],
                   tickfont=dict(size=12), title_font=dict(size=14),
                   gridcolor=CHART_GRID),
        updatemenus=menus, sliders=sliders,
        margin=dict(t=ANIMATION_TOP_MARGIN, b=ANIMATION_BOTTOM_MARGIN),
        height=(ANIMATION_TOP_MARGIN + plot_height
                + ANIMATION_BOTTOM_MARGIN),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=13),
        transition=dict(duration=TREND_TRANSITION_MS,
                        easing="cubic-in-out"),
        showlegend=False,
    )
    return fig


def _render_trend(n: dict) -> None:
    """The approximate 2021–2025 yearly turnover series."""
    st.subheader("Is it getting better or worse?")
    trend = n["trend"]
    table = pd.DataFrame(
        {
            "Year": trend["Year"].astype(int).map(str),
            "People employed during the year": trend[
                "Employed during the year"].astype(int).map("{:,}".format),
            "People who left": trend[
                "Left during the year"].astype(int).map("{:,}".format),
            "Turnover": trend["Turnover"].map("{:.1f}%".format),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)

    animated_chart_component(
        _animated_trend_figure(trend), "anim-board-trend",
        TREND_FRAME_MS, TREND_TRANSITION_MS,
    )
    st.caption(
        "It builds itself, year by year, and keeps replaying — drag "
        "the slider to hold a single year."
    )

    st.caption(
        "Approximation, stated plainly: this demo's data is a snapshot, "
        "not dated HR records. Each year is rebuilt from the snapshot — "
        "a person counts as employed in a year if their time at the "
        "company spans it (people still here started in 2025 minus "
        "their years at the company; leavers started in their exit "
        "year minus their years at the company). A real board pack "
        "would take this line from dated HR records instead."
    )


def _render_watchouts(n: dict) -> None:
    """Three automatically computed flags for the board's attention."""
    st.subheader("Watch-outs — picked automatically from the data")
    if n["rising_dept"] is not None:
        st.markdown(
            f"- **Fastest-rising turnover:** {n['rising_dept']} — its "
            f"yearly turnover rose by {n['rising_rise']:.1f} points "
            f"between {TREND_YEARS[0]} and {TREND_YEARS[-1]}, the "
            f"biggest rise of any department with enough people to "
            f"judge fairly."
        )
    if n["most_strong_losses_dept"] is not None:
        st.markdown(
            f"- **Losing the most top performers:** "
            f"{n['most_strong_losses_dept']} — "
            f"{n['most_strong_losses_n']} people rated 4 of 4 left "
            f"from this department."
        )
    st.markdown(
        f"- **Pay furthest below band:** {n['worst_below_dept']} — "
        f"{n['worst_below_pct']:.1f}% of its people are paid below "
        f"their pay band, the worst share in the company (see the "
        f"Pay & Equity page for what fixing pay would cost)."
    )
