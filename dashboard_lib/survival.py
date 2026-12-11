"""Survival Curves tab (Dec 10 evening review, items 22-24).

Each line is counted from the people records: for one group of
people, the percentage still here as the years pass, where the
leaving counted is leaving voluntarily. Every split says, where
it is chosen, which column in the records it comes from and how
the groups were formed — a reader never has to ask where a line
came from. The five-year figures sit directly under the chart
they describe, with how they were got.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

from .config import CHART_GRID, PALETTE, SURVIVAL_XMAX_YEARS
from .ui import direction_line, echarts_html, echarts_timeline, js_fn, table_style

# How the survival draw plays itself (v9: an ECharts timeline native
# to the chart — see dashboard_lib.ui.echarts_timeline): a new
# year-mark every ~0.9s. The steps cut instantly (no easing, no
# fade — see the animation settings in _km_echarts_options).
KM_PLAY_INTERVAL_MS = 900

# Plain split names (Dec 10 evening): salary, never pay bands,
# outside Pay & Equity; managers described by what happened to
# their people, not by a "leaving rate" label.
_OVERTIME = "Overtime"
_MANAGER = "Managers whose people leave or stay"
_SALARY = "Salary compared with typical pay for their job level"

# Each entry: display label → (column in the processed df, encoded→label map).
_GROUP_OPTIONS: dict[str, tuple[str, dict | None]] = {
    _OVERTIME: ("OverTime", {
        0: "Does not work regular overtime",
        1: "Works regular overtime"}),
    _MANAGER: ("ManagerBand", None),
    _SALARY: ("PayBand", None),
    "Department": ("DepartmentLabel", None),
    "Job level": ("JobLevelGroup", None),
    "Gender": ("GenderLabel", {"Female": "Women", "Male": "Men"}),
    "Age group": ("AgeBracket", {
        "Young (<35)": "Under 35",
        "Mid (35-49)": "35 to 49",
        "Senior (50+)": "50 and over"}),
    "Race": ("RaceLabel", None),
}


def _manager_cut(df) -> tuple[float, int, int] | None:
    """The counted manager split's cut, from the records.

    For each person the manager figure is counted, not rated:
    of their manager's OTHER people (not counting the person
    themselves), the percentage who left voluntarily. It is
    only counted where the manager has at least 5 other people
    in the records. The two lines split at the middle value of
    that percentage across those people. Returns
    (middle percentage, people counted, people left out).
    """
    if "ManagerLeaveRate" not in df or "ManagerTeamSize" not in df:
        return None
    big = df["ManagerTeamSize"] - 1 >= 5
    if int(big.sum()) < 20:
        return None
    med = float(df.loc[big, "ManagerLeaveRate"].median())
    return med, int(big.sum()), int((~big).sum())


def _salary_basis(df) -> str:
    """What "typical pay" is the middle salary OF, for this data:
    the job level when the records carry one, otherwise (an
    uploaded file with no job level column) the department."""
    if "JobLevel" in df or "JobLevelGroup" in df:
        return "job level"
    return "department"


def _with_split_columns(df):
    """Derived hard-fact split columns, added only when the
    records support them."""
    out = df.copy()
    cut = _manager_cut(out)
    if cut is not None:
        med, _counted, _left_out = cut
        big = out["ManagerTeamSize"] - 1 >= 5
        # People whose manager has too few other people to count
        # are left OUT of this comparison (no line), rather than
        # being folded into the "people stay" line as before —
        # that put people in a group the records never counted.
        out["ManagerBand"] = np.where(
            big & (out["ManagerLeaveRate"] > med),
            "Manager whose people leave more often",
            np.where(
                big,
                "Manager whose people stay more often",
                None))
    # Salary against typical pay (Dec 10 evening, item 3):
    # typical pay is the middle (median) salary at the person's
    # job level, worked out from the salaries in these records
    # themselves — not a pay band. (The stored CompaRatio divides
    # by a band midpoint, which is not the middle salary in the
    # built-in records, so the split is counted here from the
    # salary column; an uploaded file's CompaRatio already is
    # salary over the middle salary, and is the fallback when no
    # salary/level columns are present.)
    basis = _salary_basis(out)
    ratio = None
    if "MonthlyIncome" in out and "JobLevel" in out:
        typical = out.groupby("JobLevel")["MonthlyIncome"].transform("median")
        ratio = np.where(typical > 0, out["MonthlyIncome"] / typical, np.nan)
    elif "MonthlyIncome" in out and "JobLevelGroup" in out:
        typical = out.groupby("JobLevelGroup")["MonthlyIncome"].transform("median")
        ratio = np.where(typical > 0, out["MonthlyIncome"] / typical, np.nan)
    elif "CompaRatio" in out:
        ratio = out["CompaRatio"].to_numpy(dtype=float)
    if ratio is not None:
        out["PayBand"] = np.where(
            ratio < 1.0,
            f"Salary below typical pay for their {basis}",
            f"Salary at or above typical pay for their {basis}")
    dept_cols = [c for c in out.columns
                 if c.startswith("Department_")]
    if dept_cols:
        out["DepartmentLabel"] = out[dept_cols].idxmax(
            axis=1).str.replace("Department_", "", regex=False)
    return out


def _split_explainer(choice: str, df) -> str:
    """One plain line, where the split is chosen, saying what
    each line follows and which column in the records it comes
    from (Dec 10 evening, items 23-24)."""
    if choice == _OVERTIME:
        return (
            "The records say for each person whether they work "
            "regular overtime (the overtime column in the file; "
            "in an uploaded file, the \"Works overtime\" column). "
            "One line follows the people who work regular "
            "overtime and the other follows the people who do not.")
    if choice == _MANAGER:
        cut = _manager_cut(df)
        if cut is None:
            return ""
        med, counted, left_out = cut
        text = (
            "Counted from the records, not rated: for each "
            "person, we counted what percentage of their "
            "manager's other people left voluntarily (the "
            "manager column says who reports to whom). One line "
            "follows people whose manager's other people left "
            f"more often — above the middle value, {med * 100:.0f}% "
            "of the manager's other people — and the other line "
            "follows people whose manager's other people stayed "
            f"more often, at or below {med * 100:.0f}%.")
        if left_out:
            text += (
                f" {left_out:,} people are left out of this one "
                "comparison because their manager has fewer than "
                "5 other people in the records, too few to count "
                f"fairly; the lines cover the other {counted:,} "
                "people.")
        return text
    if choice == _SALARY:
        basis = _salary_basis(df)
        extra = (
            "" if basis == "job level" else
            " This file has no job level column, so typical pay "
            "is worked out within each department instead.")
        return (
            "Typical pay is the middle salary for a "
            f"{basis} — half the people at that {basis} in "
            "these records earn more and half earn less — "
            "worked out from the salary column in the records. "
            "One line follows people whose salary is below "
            f"typical pay for their {basis} and the other "
            "follows people whose salary is at or above it."
            + extra)
    if choice == "Department":
        return (
            "Each line follows one department, from the "
            "department column in the records.")
    if choice == "Job level":
        return (
            "Each line follows one job level, from the job "
            "level column in the records.")
    if choice == "Gender":
        return (
            "One line follows women and the other follows men, "
            "from the gender column in the records file (an "
            "uploaded file only has this comparison if it "
            "includes a gender column). Gender is never part of "
            "a person's percentage; this checks the records "
            "themselves.")
    if choice == "Age group":
        return (
            "Each line follows one age group — under 35, "
            "35 to 49, and 50 and over — worked out from the "
            "age column in the records file (an uploaded file "
            "only has this comparison if it includes an age "
            "column). Age is never part of a person's "
            "percentage; this checks the records themselves.")
    if choice == "Race":
        return (
            "Each line follows one race group, from the race "
            "column in the records file, using the groups as "
            "recorded there (an uploaded file only has this "
            "comparison if it includes a race column). Race is "
            "never part of a person's percentage; this checks "
            "the records themselves.")
    return ""


def _gap_p_value(df, group_col: str) -> float:
    """Is the gap between this split's lines real, or could it
    be chance? The check compares the whole lines year by year:
    if the groups really left voluntarily at the same rate, how
    often would chance alone produce a gap at least this big?
    Under 5 times in 100 is called real on this page."""
    groups = sorted(df[group_col].dropna().unique())
    if len(groups) == 2:
        res = logrank_test(
            df[df[group_col] == groups[0]]["SurvivalTime"],
            df[df[group_col] == groups[1]]["SurvivalTime"],
            event_observed_A=df[df[group_col] == groups[0]]["EventObserved"],
            event_observed_B=df[df[group_col] == groups[1]]["EventObserved"])
    else:
        sub = df[df[group_col].notna()]
        res = multivariate_logrank_test(
            sub["SurvivalTime"].to_numpy(),
            sub[group_col].to_numpy(),
            event_observed=sub["EventObserved"].to_numpy())
    return float(res.p_value)


def _five_year_lines(curves: list[dict]) -> list[tuple[str, float]]:
    return [
        (c["label"].split(" (")[0],
         _step_value(c["x"], c["y"], 5) * 100)
        for c in curves
    ]


def survival_takeaway(df) -> str:
    df = _with_split_columns(df)
    """The overtime headline, with how the figures were got.

    Rendered directly under the overtime chart (the page's
    default comparison), so the paragraph and the lines it
    describes sit together. An uploaded file may carry no
    overtime column: the takeaway then comes from the first
    split the file DOES support, in the same shape — and when
    the file supports no split at all, it says so plainly.
    """
    if "OverTime" not in df.columns:
        splits = _available_splits(df)
        if not splits:
            return (
                "This file doesn't include any of the columns "
                "this page splits people by — overtime, "
                "manager, salary, department, job level, gender, "
                "age or race — so no comparison can be drawn "
                "from it.")
        label = splits[0]
        col, label_map = _GROUP_OPTIONS[label]
        curves = km_curves(df, col, label_map)
        vals = _five_year_lines(curves)
        hi = max(vals, key=lambda t: t[1])
        lo = min(vals, key=lambda t: t[1])
        p = _gap_p_value(df, col)
        verdict = (
            "that gap is real, not chance"
            if p < 0.05
            else "a gap that size could be down to chance"
        )
        return (
            f"Reading the chart above, split by {label.lower()}: "
            f"five years in, about {lo[1]:.0f}% of the group "
            f"\"{lo[0]}\" are still here, against {hi[1]:.0f}% "
            f"of \"{hi[0]}\" — and {verdict}. Those percentages "
            "are counted from the records: each person's years "
            "here, and whether they left voluntarily."
        )
    curves = km_curves(df, "OverTime", _GROUP_OPTIONS[_OVERTIME][1])
    vals = dict(_five_year_lines(curves))
    no5 = vals["Does not work regular overtime"]
    ot5 = vals["Works regular overtime"]
    p = _gap_p_value(df, "OverTime")
    verdict = (
        "that gap is real, not chance"
        if p < 0.05
        else "a gap that size could be down to chance"
    )
    return (
        "Reading the two lines above: people who work regular "
        f"overtime leave voluntarily sooner. Five years in, "
        f"about {ot5:.0f}% of them are still here, against "
        f"{no5:.0f}% of people who do not work regular "
        f"overtime — and {verdict}. Those percentages are "
        "counted from the records: of the people in each "
        "overtime group, the percentage still here five years "
        "in, following each person's years here and whether "
        "they left voluntarily. The overtime column in the "
        "records says who is in which group."
    )


def _available_splits(df) -> list[str]:
    """The split choices that can actually be drawn: a split is
    offered only when every group it would draw has people in
    it — an empty group would draw a meaningless line, so the
    split is not offered at all."""
    df = _with_split_columns(df)
    available = []
    for label, (col, _map) in _GROUP_OPTIONS.items():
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
    st.markdown(
        "Each line shows the percentage of a group still "
        "here as the years pass. A line that drops faster "
        "means that group leaves voluntarily sooner. The "
        "lines are counted from the people records: each "
        "person's years here, and whether they left "
        "voluntarily. People who are still here, and people "
        "who left involuntarily, count as still here up to "
        "the years recorded for them and then stop being "
        "counted — only leaving voluntarily makes a line "
        "drop. People may be asked why they are leaving, "
        "but most don't say and no reason is in these "
        "records, so this page works from patterns in the "
        "records themselves.")
    if not _available_splits(df):
        st.info(survival_takeaway(df))
        return
    choice = st.selectbox(
        "Compare groups of people", _available_splits(df))
    st.markdown(_split_explainer(choice, df))
    group_col, label_map = _GROUP_OPTIONS[choice]
    _render_km_panel(df, group_col, label_map, choice)
    _render_gap_summary(df)


# ---------------------------------------------------------------------------
# Curve data
# ---------------------------------------------------------------------------

def km_curves(df, group_col: str, label_map: dict | None = None) -> list[dict]:
    """One still-here line per group, as plain data.

    For each group: the line's year points and values, the
    range of uncertainty around it, and the display label and
    colour. Kept separate from rendering so the animation's
    final frame can be checked against the lines directly.
    """
    df = _with_split_columns(df)
    label_map = label_map or {}
    curves = []
    groups = sorted(df[group_col].dropna().unique())
    for i, g in enumerate(groups):
        sub = df[df[group_col] == g]
        label = f"{label_map.get(g, g)} ({len(sub):,} people)"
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
    """The part of a step curve visible by time ``t``."""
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
    """Plain-words label for how far the draw has got."""
    if t <= 0:
        return "At the start (year 0)"
    if t == 1:
        return "After 1 year here"
    return f"After {t:g} years here"


def _step_value(x: np.ndarray, y: np.ndarray, t: float) -> float:
    """A step curve's value at ``t``: its value at the last event ≤ t."""
    k = int(np.searchsorted(x, t, side="right")) - 1
    return float(y[max(k, 0)])


def _km_marks(xmax: float) -> list[float]:
    """The timeline's year-marks for the survival draw: every
    five years up to ``xmax``, plus ``xmax`` itself."""
    marks = [float(t) for t in range(0, int(xmax) + 1, 5)]
    if marks[-1] != float(xmax):
        marks.append(float(xmax))
    return marks


def _km_option_series(curves: list[dict], t: float) -> list[dict]:
    """ECharts series for every curve, revealed only up to year
    ``t``: the shaded range of uncertainty around each line and
    the stepped line itself. The first group's line also
    carries the dashed half-still-here reference line."""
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
                    "'<br/>After ' + p.value[0] + "
                    " + (p.value[0] == 1 ? ' year' : ' years') + "
                    "' here<br/>Percentage still here: ' + "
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
    """ECharts options for the animated still-here draw.

    A timeline chart: one option per year-mark, each revealing
    the lines only up to that year, opening on the complete
    lines and cycling from there. Each option carries "After N
    years here" as its title. The x-axis stops at
    ``SURVIVAL_XMAX_YEARS`` (20): past that the groups still
    being tracked are tiny.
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
                    "color": "#31333F",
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
            # No fade, ever: when the reader changes the
            # comparison, the new lines must simply be there.
            "animationDuration": 0,
            "animationDurationUpdate": 0,
            "grid": {
                "left": "3%",
                "right": "4%",
                "top": 96,
                "bottom": 84,
                "containLabel": True,
            },
            "tooltip": {"trigger": "item"},
            "legend": {
                "data": labels,
                "top": 32,
                "right": "3%",
                # Full words, never cut off: a long group label
                # wraps onto a second line instead of ending in
                # an ellipsis.
                "textStyle": {
                    "fontSize": 11, "width": 300,
                    "overflow": "break", "color": "#31333F",
                },
            },
            "xAxis": {
                "type": "value",
                "min": 0,
                "max": xmax,
                "name": "Years here",
                "nameLocation": "middle",
                "nameGap": 30,
                "axisLabel": {"fontSize": 12, "color": "#31333F"},
                "nameTextStyle": {"fontSize": 14, "color": "#31333F"},
                "splitLine": {"show": False},
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "name": "Percentage still here",
                "axisLabel": {
                    "fontSize": 12,
                    "color": "#31333F",
                    "formatter": js_fn(
                        "function (v) { return Math.round(v * 100) "
                        "+ '%'; }"
                    ),
                },
                "nameTextStyle": {"fontSize": 14, "color": "#31333F"},
                "splitLine": {"lineStyle": {"color": CHART_GRID}},
            },
        },
        "options": options,
    }


# ---------------------------------------------------------------------------
# Sub-sections
# ---------------------------------------------------------------------------

def _render_km_panel(df, group_col, label_map, choice) -> None:
    p = _gap_p_value(df, group_col)
    curves = km_curves(df, group_col, label_map)
    st.markdown(f"**Split by {choice.lower()}**")
    direction_line(
        "Hover over a line to find out the percentage still "
        "here at each year. The shaded area around a line is "
        "the range the true percentage is likely to sit in.")
    echarts_html(_km_echarts_options(curves), 480)
    # The figures sit directly under the chart they describe,
    # tied to its lines in words, with how they were got
    # (Dec 10 evening, item 22 — the overtime paragraph was
    # floating away from its chart).
    if choice == _OVERTIME:
        st.markdown(survival_takeaway(df))
    else:
        vals = _five_year_lines(curves)
        listing = "; ".join(
            f"{name}: {value:.0f}% still here"
            for name, value in vals)
        verdict = (
            "that gap is real, not chance"
            if p < 0.05
            else "a gap that size could be down to chance")
        st.markdown(
            "Reading the lines above at five years in — "
            + listing
            + f" — and {verdict}. Those percentages are "
            "counted from the records: of the people in each "
            "group, the percentage still here five years in, "
            "following each person's years here and whether "
            "they left voluntarily.")
    st.markdown(
        "\"Real\" and \"could be chance\" are decided by "
        "comparing the whole lines year by year: if the "
        "groups really left voluntarily at the same rate, "
        "chance alone would produce a gap at least this big "
        "fewer than 5 times in 100 for a real gap.")


# Plain row labels for the gap table, one per split offered.
_GAP_ROWS = {
    _OVERTIME: "Works regular overtime vs does not",
    _MANAGER: ("Manager whose people leave more often vs "
               "manager whose people stay more often"),
    "Department": "Department (one line for each department)",
    "Job level": "Job level (one line for each level)",
    "Gender": "Women vs men",
    "Age group": "Age group (under 35, 35 to 49, 50 and over)",
    "Race": "Race (one line for each group as recorded)",
}


def _render_gap_summary(df) -> None:
    """Every split's gap verdict, counted live from the same
    records and the same groupings as the chart above, so the
    table can never disagree with the lines."""
    st.markdown("#### Is each gap real?")
    st.markdown(
        "One row for each way of splitting people on this "
        "page. The check behind each row compares the whole "
        "lines year by year and asks: if these groups really "
        "left voluntarily at the same rate, how often would "
        "chance alone produce a gap at least this big? "
        "**Real** means fewer than 5 times in 100 — too "
        "unlikely to be chance. **Could be chance** means "
        "chance alone could produce a gap that size more "
        "often than that, so the lines should not be read "
        "as a real difference. A real gap for gender, age "
        "or race is a warning about the records themselves "
        "— those facts are never part of a person's "
        "percentage.")
    basis = _salary_basis(df)
    rows = []
    for choice in _available_splits(df):
        group_col, _label_map = _GROUP_OPTIONS[choice]
        if choice == _SALARY:
            label = (
                f"Salary below typical pay for their {basis} "
                f"vs at or above it")
        else:
            label = _GAP_ROWS.get(choice, choice)
        rows.append({
            "People split by": label,
            "Is the gap real?": (
                "Real" if _gap_p_value(df, group_col) < 0.05
                else "Could be chance"),
        })
    if rows:
        table_style()
        st.table(pd.DataFrame(rows).style.hide(axis="index"))
