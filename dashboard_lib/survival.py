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
import pandas as pd
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

from .config import CHART_ACCENT, CHART_GRID, PALETTE, SURVIVAL_XMAX_YEARS
from .ui import direction_line, echarts_html, echarts_timeline, js_fn

# How the survival draw plays itself (v9: an ECharts timeline native
# to the chart — see dashboard_lib.ui.echarts_timeline): a new
# year-mark every ~0.9s. The steps cut instantly (no easing, no
# fade — see the animation settings in _km_echarts_options).
KM_PLAY_INTERVAL_MS = 900


# Each entry: display label → (column in the processed df, encoded→label map).
# Kept in one place so adding a new stratification is a one-line change.
_GROUP_OPTIONS: dict[str, tuple[str, dict | None]] = {
    "Overtime": ("OverTime", {0: "No overtime", 1: "Works overtime"}),
    "Manager leaving rate": ("ManagerBand", None),
    "Pay against the band middle": ("PayBand", None),
    "Department": ("DepartmentLabel", None),
    "Job level": ("JobLevelGroup", None),
    "Gender": ("GenderLabel", None),
    "Age group": ("AgeBracket", None),
    "Race": ("RaceLabel", None),
}

_SPLIT_EXPLAINERS = {
    "Overtime": "One line follows people who work regular overtime and the other follows people who do not.",
    "Manager leaving rate": "One line follows people whose manager had already lost many people (counted from the records) and the other follows people whose manager had lost few.",
    "Pay against the band middle": "One line follows people paid below the middle of their pay band and the other follows people paid at or above it.",
    "Department": "Each line follows one department.",
    "Job level": "Each line follows one job level.",
    "Gender": "One line follows women and the other follows men. Gender is never part of a person's percentage; this checks the records themselves.",
    "Age group": "Each line follows one age group. Age is never part of a person's percentage; this checks the records themselves.",
    "Race": "Each line follows one race group. Race is never part of a person's percentage; this checks the records themselves.",
}


def _with_split_columns(df):
    """Derived hard-fact split columns, added only when the
    records support them."""
    out = df.copy()
    if "ManagerLeaveRate" in out and "ManagerTeamSize" in out:
        big = out["ManagerTeamSize"] - 1 >= 5
        if big.sum() >= 20:
            med = float(out.loc[big, "ManagerLeaveRate"].median())
            out["ManagerBand"] = np.where(
                big & (out["ManagerLeaveRate"] > med),
                "Manager had lost many people",
                "Manager had lost few people")
    if "CompaRatio" in out:
        out["PayBand"] = np.where(
            out["CompaRatio"] < 1.0,
            "Paid below the band middle",
            "Paid at or above the band middle")
    dept_cols = [c for c in out.columns
                 if c.startswith("Department_")]
    if dept_cols:
        out["DepartmentLabel"] = out[dept_cols].idxmax(
            axis=1).str.replace("Department_", "", regex=False)
    return out


def survival_takeaway(df) -> str:
    df = _with_split_columns(df)
    """The app-written takeaway at the top of the Survival Curves tab.

    Template text, computed numbers — from the page's default
    comparison (overtime): how much of each group is still here
    five years in, and whether the page's own log-rank check calls
    the gap real.

    An uploaded file may carry no overtime column: the
    takeaway then comes from the first split the file DOES
    support, in the same shape — and when the file supports
    no split at all, it says so plainly.
    """
    if "OverTime" not in df.columns:
        splits = _available_splits(df)
        if not splits:
            return (
                "This file doesn't include any of the columns "
                "this page splits people by — overtime, "
                "manager, pay, department, job level, gender, "
                "age or race — so no comparison can be drawn "
                "from it.")
        label = splits[0]
        col, label_map = _GROUP_OPTIONS[label]
        curves = km_curves(df, col, label_map)
        vals = [
            (c["label"].split(" (n=")[0],
             _step_value(c["x"], c["y"], 5) * 100)
            for c in curves
        ]
        hi = max(vals, key=lambda t: t[1])
        lo = min(vals, key=lambda t: t[1])
        groups = sorted(df[col].dropna().unique())
        if len(groups) == 2:
            res = logrank_test(
                df[df[col] == groups[0]]["SurvivalTime"],
                df[df[col] == groups[1]]["SurvivalTime"],
                event_observed_A=df[df[col] == groups[0]][
                    "EventObserved"],
                event_observed_B=df[df[col] == groups[1]][
                    "EventObserved"],
            )
            p = float(res.p_value)
        else:
            res = multivariate_logrank_test(
                df["SurvivalTime"].to_numpy(),
                df[col].to_numpy(),
                df["EventObserved"].to_numpy(),
            )
            p = float(res.p_value)
        verdict = (
            "that gap is real, not chance"
            if p < 0.05
            else "a gap that size could be down to chance"
        )
        return (
            f"Split by {label.lower()}: five years in, about "
            f"{lo[1]:.0f}% of {lo[0]} are still here, against "
            f"{hi[1]:.0f}% of {hi[0]} — and {verdict}. Use the "
            f"comparison below to split people other ways."
        )
    curves = km_curves(df, "OverTime", {0: "No overtime", 1: "Works overtime"})
    no_ot = next(c for c in curves
                 if c["label"].startswith("No overtime"))
    ot = next(c for c in curves
              if not c["label"].startswith("No overtime"))
    no5 = _step_value(no_ot["x"], no_ot["y"], 5) * 100
    ot5 = _step_value(ot["x"], ot["y"], 5) * 100
    res = logrank_test(
        df[df["OverTime"] == 0]["SurvivalTime"],
        df[df["OverTime"] == 1]["SurvivalTime"],
        event_observed_A=df[df["OverTime"] == 0]["EventObserved"],
        event_observed_B=df[df["OverTime"] == 1]["EventObserved"],
    )
    verdict = (
        "that gap is real, not chance"
        if res.p_value < 0.05
        else "a gap that size could be down to chance"
    )
    return (
        f"People who work overtime leave sooner: five years in, "
        f"about {ot5:.0f}% of them are still here, against "
        f"{no5:.0f}% of people who do not work overtime — and "
        f"{verdict}. Use the comparison below to split people "
        f"other ways."
    )


def _available_splits(df) -> list[str]:
    """The split choices that can actually be drawn (Dec 9 fix
    round, F2): a split is offered only when every group it
    would draw has people in it — an empty group would draw a
    meaningless line, so the split is not offered at all."""
    df = _with_split_columns(df)
    available = []
    for label, (col, _map) in _GROUP_OPTIONS.items():
        # A split that rests on a column the data doesn't hold
        # at all (a ratings column, say, at a company that
        # collects no ratings) is not offered — same rule as
        # an empty group.
        if col not in df.columns:
            continue
        counts = df[col].dropna().value_counts()
        if len(counts) >= 2 and int(counts.min()) >= 1:
            available.append(label)
    return available


def render_survival_curves(frames: dict) -> None:
    """When do groups tend to leave voluntarily? Hard-fact
    splits only; plain words throughout."""
    df = _with_split_columns(frames["df"])
    lr = frames.get("logrank")
    st.markdown(
        "Each line shows the percentage of a group still "
        "here as the years pass. A line that drops faster "
        "means that group leaves voluntarily sooner. The "
        "events counted are people leaving voluntarily.")
    st.info(survival_takeaway(df))
    if not _available_splits(df):
        return
    choice = st.selectbox(
        "Compare groups of people", _available_splits(df))
    st.markdown(_SPLIT_EXPLAINERS[choice]
                + " The line that drops faster belongs to the "
                  "group that leaves sooner.")
    group_col, label_map = _GROUP_OPTIONS[choice]
    _render_km_panel(df, group_col, label_map, choice)
    if lr is not None and len(lr):
        _render_gap_summary(lr)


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
    df = _with_split_columns(df)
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


def _time_label(t: float) -> str:
    """Plain-words label for how far the draw has got: "After 3 years"."""
    if t <= 0:
        return "Year 0 — the start"
    if t == 1:
        return "After 1 year"
    return f"After {t:g} years"


def _step_value(x: np.ndarray, y: np.ndarray, t: float) -> float:
    """A step curve's value at ``t``: its value at the last event ≤ t."""
    k = int(np.searchsorted(x, t, side="right")) - 1
    return float(y[max(k, 0)])


def _km_marks(xmax: float) -> list[float]:
    """The timeline's year-marks for the survival draw.

    Every five years up to ``xmax`` (already capped at
    ``SURVIVAL_XMAX_YEARS`` by the caller), plus ``xmax`` itself if it
    isn't already a mark. Stepping mark to mark keeps the draw to a
    handful of readable stages instead of one per event time.
    """
    marks = [float(t) for t in range(0, int(xmax) + 1, 5)]
    if marks[-1] != float(xmax):
        marks.append(float(xmax))
    return marks


def _km_option_series(curves: list[dict], t: float) -> list[dict]:
    """ECharts series for every curve, revealed only up to year ``t``.

    Per group: an invisible base series carrying the confidence
    band's lower edge, a fill series stacked on it carrying the
    band's thickness (upper − lower) with a translucent fill — the
    standard ECharts way to draw a band — and the stepped survival
    line itself (width 3). The first group's line also carries the
    dashed 50% reference line.
    """
    series: list[dict] = []
    for i, c in enumerate(curves):
        xs, lo = _revealed(c["x"], c["lower"], t)
        hi = [_step_value(c["x"], c["upper"], x) for x in xs]
        band = {
            "type": "line",
            "step": "end",
            "symbol": "none",
            "silent": True,
            "stack": f"band{i}",
            "name": f"{c['label']} range",
            "tooltip": {"show": False},
            "lineStyle": {"width": 0, "opacity": 0},
        }
        series.append({**band, "data": [[x, v] for x, v in zip(xs, lo)],
                       "areaStyle": {"opacity": 0}})
        series.append({**band, "data": [[x, h - l] for x, h, l
                                        in zip(xs, hi, lo)],
                       "areaStyle": {"color": c["color"], "opacity": 0.12}})
        xs, ys = _revealed(c["x"], c["y"], t)
        line = {
            "type": "line",
            "step": "end",
            "symbol": "none",
            "name": c["label"],
            "data": [[x, v] for x, v in zip(xs, ys)],
            "lineStyle": {"width": 3, "color": c["color"]},
            "itemStyle": {"color": c["color"]},
            "emphasis": {"focus": "series",
                         "lineStyle": {"width": 4}},
            "tooltip": {
                "formatter": js_fn(
                    "function (p) { return p.seriesName + "
                    "'<br/>Year ' + p.value[0] + "
                    "'<br/>Percentage still here: ' + "
                    "Math.round(p.value[1] * 100) + '%'; }"
                ),
            },
        }
        if i == 0:
            line["markLine"] = {
                "silent": True,
                "symbol": "none",
                "label": {"show": False},
                "lineStyle": {"color": "gray", "type": "dashed",
                              "width": 1},
                "data": [{"yAxis": 0.5}],
            }
        series.append(line)
    return series


def _km_echarts_options(curves: list[dict]) -> dict:
    """ECharts options for the animated Kaplan-Meier draw (v9).

    A timeline chart: one option per year-mark (0, 5, 10, 15, 20),
    each option revealing the curves only up to that year, and the
    ECharts timeline (autoPlay + loop, no buttons) stepping through
    them on its own. The timeline opens on the final option — the
    complete curves as far as the chart goes, identical to what the
    static chart plotted — and cycles from there. Each option
    carries "After N years" as a big title. The log-rank summary is
    *not* part of the chart: the panel renders it as text above.
    Kept separate from rendering so the options can be unit-checked
    directly.

    The x-axis stops at ``SURVIVAL_XMAX_YEARS`` (20), however long
    the longest tenure in the data is: the fits are computed on the
    full data, but no point past 20 years is displayed — by then the
    groups still being tracked are tiny and the extra axis mostly
    squashed the readable part of the chart.
    """
    xmax = min(
        float(max(c["x"].max() for c in curves)),
        float(SURVIVAL_XMAX_YEARS),
    )
    marks = _km_marks(xmax)
    labels = [c["label"] for c in curves]

    options = []
    for t in marks:
        options.append({
            "title": {
                "text": _time_label(t),
                "left": "3%",
                "top": 0,
                "textStyle": {
                    "color": CHART_ACCENT,
                    "fontSize": 20,
                    "fontWeight": "bold",
                },
            },
            "series": _km_option_series(curves, t),
        })

    return {
        "baseOption": {
            "timeline": echarts_timeline(
                [f"{t:g}" for t in marks], KM_PLAY_INTERVAL_MS),
            # No fade, ever: when the reader changes "Split people
            # by", the new curves must simply be there — the old
            # 650ms ease made the chart fade out and come back, and
            # the timeline steps now cut instantly too.
            "animationDuration": 0,
            "animationDurationUpdate": 0,
            "grid": {
                "left": "3%",
                "right": "4%",
                "top": 110,
                "bottom": 88,
                "containLabel": True,
            },
            "tooltip": {"trigger": "item"},
            "legend": {
                "data": labels,
                "top": 36,
                "right": "3%",
                # Full words, never cut off (Dec 9 fix round,
                # F3): a long group label wraps onto a second
                # line instead of ending in an ellipsis.
                "textStyle": {
                    "fontSize": 11, "width": 280,
                    "overflow": "break",
                },
            },
            "xAxis": {
                "type": "value",
                "min": 0,
                "max": xmax,
                "name": "Years here",
                # The axis name sits centred under the tick labels
                # with a clear gap (nameGap) — at the axis end with
                # the default gap it ran into the last tick label
                # and the timeline wording below.
                "nameLocation": "middle",
                "nameGap": 30,
                "axisLabel": {"fontSize": 12},
                "nameTextStyle": {"fontSize": 14},
                "splitLine": {"show": False},
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "name": "Percentage still here",
                "axisLabel": {
                    "fontSize": 12,
                    "formatter": js_fn(
                        "function (v) { return Math.round(v * 100) "
                        "+ '%'; }"
                    ),
                },
                "nameTextStyle": {"fontSize": 14},
                "splitLine": {"lineStyle": {"color": CHART_GRID}},
            },
        },
        "options": options,
    }


# ---------------------------------------------------------------------------
# Sub-sections
# ---------------------------------------------------------------------------

def _render_km_panel(df, group_col, label_map, choice) -> None:
    groups = sorted(df[group_col].dropna().unique())
    if len(groups) == 2:
        res = logrank_test(
            df[df[group_col] == groups[0]]["SurvivalTime"],
            df[df[group_col] == groups[1]]["SurvivalTime"],
            event_observed_A=df[df[group_col] == groups[0]]["EventObserved"],
            event_observed_B=df[df[group_col] == groups[1]]["EventObserved"])
        p = float(res.p_value)
    else:
        res = multivariate_logrank_test(
            df["SurvivalTime"].to_numpy(), df[group_col].to_numpy(),
            event_observed=df["EventObserved"].to_numpy())
        p = float(res.p_value)
    st.markdown(f"**Split by {choice.lower()}**")
    direction_line(
        "Hover over a line to find out the percentage still "
        "here at each year.")
    curves = km_curves(df, group_col, label_map)
    echarts_html(_km_echarts_options(curves), 520)
    if p < 0.05:
        st.markdown(
            "The gap between these groups is real — it is "
            "very unlikely to be down to chance.")
    else:
        st.markdown(
            "The gap between these groups is small enough "
            "that it could be down to chance.")


_FACTOR_PLAIN = {
    "Overtime": "Overtime vs no overtime",
    "Manager leaving rate": "Manager had lost many vs few people",
    "Pay against band middle": "Pay below vs at or above the band middle",
    "Gender": "Women vs men",
    "Job level": "Job level",
    "Age group": "Age group",
    "Race": "Race",
}


def _render_gap_summary(lr) -> None:
    st.markdown("#### Is each gap real?")
    st.markdown(
        "One row for each way of splitting people. A real "
        "gap for gender, age or race is a warning about the "
        "records themselves — those facts are never part of "
        "a person's percentage.")
    rows = []
    for _, r in lr.iterrows():
        factor = str(r.get("Factor", ""))
        rows.append({
            "Split": _FACTOR_PLAIN.get(factor, factor),
            "Gap": ("Real" if float(r.get("p", 1)) < 0.05
                    else "Could be chance"),
        })
    if rows:
        st.table(pd.DataFrame(rows))
