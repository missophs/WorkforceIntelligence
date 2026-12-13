"""Survival Curves tab (Dec 10 evening review, items 22-24).

Each line is from the rows in the file, one row per person: for one
group of people, the percentage still here as the years pass.
What makes a line drop depends on the data on screen, and the
page says which: in the data loaded in the app only leaving
voluntarily drops a line; in an uploaded file the lines count
everyone who left — voluntary and involuntary together — even
when the file carries a How they left column. Every split
says, where it is chosen, which column in the file it comes
from and how the groups were formed. The reading-year figures
sit directly under the chart they describe, with how they
were got.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

from .config import CHART_GRID, PALETTE, SURVIVAL_XMAX_YEARS
from .ui import (
    direction_line, echarts_html, echarts_timeline, js_fn,
    page_intro, sortable_table,
)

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

_BLANK_LABEL = "Not written in the file"


def _is_blank(value) -> bool:
    return (
        value is None
        or (isinstance(value, float) and np.isnan(value))
        or str(value).strip().lower() in ("", "nan", "none"))


def _blank_labelled(series):
    """A grouping column with blank cells named in plain
    words, so a blank group never shows as an empty label.
    The people in the group do not change — only its name."""
    return series.map(
        lambda v: _BLANK_LABEL if _is_blank(v) else v)


def _mode(df, upload_mode=None) -> dict:
    """What the lines on this page count, for the data on
    screen.

    The data loaded in the app counts leaving voluntarily:
    only a voluntary leaving drops a line. An uploaded file's
    lines count everyone who left — voluntary and involuntary
    together — because the uploaded frame's event column is
    the Left column itself, even when the file also carries a
    How they left column. The manager figure and each
    person's percentage chance of leaving follow a different
    basis in an upload: when the file says how people left,
    those count voluntary leavers only.

    ``upload_mode`` comes from the frames when the page
    renders; called without it, the basis is read from the
    frame's own columns (the event column against the Left
    column and the voluntary-exit column)."""
    has_how = "VoluntaryExit" in df.columns
    if upload_mode is None:
        # No voluntary-exit column at all: an uploaded file
        # with no How they left column, whose lines count
        # everyone who left. Lines including everyone who
        # left in a file that also says how they left are
        # likewise an upload. Anything else is the loaded
        # data, including voluntary leaving.
        upload = not has_how
        if has_how and "EventObserved" in df.columns \
                and "Attrition" in df.columns:
            event = df["EventObserved"].astype(float)
            left = df["Attrition"].astype(float)
            voluntary = df["VoluntaryExit"].astype(float)
            upload = bool(
                (event == left).all()
                and not (event == voluntary).all())
        lines_voluntary = not upload
    else:
        upload = bool(upload_mode)
        lines_voluntary = not upload
    return {
        "upload": upload,
        "has_how": has_how or not upload,
        "lines_voluntary": lines_voluntary,
        # The manager figure and the percentage chance
        # of leaving: voluntary in the loaded data, and in an
        # upload only when the file says how people left.
        "percentage_voluntary": (not upload) or has_how,
    }


def _years_line(df) -> str:
    """The years in this file, named from the Year left
    column — or a plain line saying the file does not say."""
    years = []
    if "ExitYear" in df.columns:
        values = pd.to_numeric(df["ExitYear"], errors="coerce")
        if "Attrition" in df.columns:
            values = values[df["Attrition"] == 1]
        years = sorted({int(y) for y in values.dropna()})
    if not years:
        return (
            "This file doesn't say which years people left "
            "in — there are no years written in a Year left "
            "column — so this page names no years.")
    if len(years) == 1:
        return (
            f"The people who left in this file left in "
            f"{years[0]}, from the Year left column in the "
            "file.")
    listed = ", ".join(str(y) for y in years[:-1])
    return (
        f"The people who left in this file left in "
        f"{listed} and {years[-1]}, from the Year left "
        "column in the file.")


def _salary_label(df) -> str:
    """The salary split's name, naming what typical pay is
    worked out within: the job level when the file carries
    one, otherwise the department."""
    return (f"Salary compared with typical pay for their "
            f"{_salary_basis(df)}")


def _manager_cut(df) -> tuple[float, int, int] | None:
    """The manager split's cut, from the file.

    For each person the manager figure is worked out: of their
    manager's OTHER people (not counting the person
    themselves), the percentage who left — voluntarily where
    the file says how people left, everyone who left where it
    does not. It is only shown where the manager has at
    least 5 other people in the file. The two lines split at
    the middle value of that percentage across those people.
    Returns (middle percentage, people included, people left
    out).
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
    the job level when the file carries one, otherwise (an
    uploaded file with no job level column) the department."""
    if "JobLevel" in df or "JobLevelGroup" in df:
        return "job level"
    return "department"


def _with_split_columns(df):
    """Derived hard-fact split columns, added only when the
    file support them."""
    out = df.copy()
    cut = _manager_cut(out)
    if cut is not None:
        med, _counted, _left_out = cut
        big = out["ManagerTeamSize"] - 1 >= 5
        # People whose manager has too few other people to count
        # are left OUT of this comparison (no line), rather than
        # being folded into the "people stay" line as before —
        # that put people in a group the file does not support.
        out["ManagerBand"] = np.where(
            big & (out["ManagerLeaveRate"] > med),
            "Manager whose people leave more often",
            np.where(
                big,
                "Manager whose people stay more often",
                None))
    # Salary against typical pay (Dec 10 evening, item 3):
    # typical pay is the middle (median) salary at the person's
    # job level, worked out from the salaries in this file
    # themselves — not a pay band. (The stored CompaRatio divides
    # by a band midpoint, which is not the middle salary in the
    # built-in file, so the split is worked out here from the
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
        out["DepartmentLabel"] = _blank_labelled(
            out[dept_cols].idxmax(axis=1).str.replace(
                "Department_", "", regex=False))
    # Blank gender or race cells keep their people and gain a
    # plain name, instead of showing as an empty group.
    for col in ("GenderLabel", "RaceLabel"):
        if col in out.columns:
            out[col] = _blank_labelled(out[col])
    return out


def _split_explainer(choice: str, df, upload_mode=None) -> str:
    """Plain pieces, where the split is chosen, saying what
    each line follows and which column in the file it comes
    from (Dec 10 evening, items 23-24)."""
    mode = _mode(df, upload_mode)
    upload = mode["upload"]
    if choice == _OVERTIME:
        return (
            "The Works overtime column in the file says, for "
            "each person, whether they work regular overtime."
            "\n\nOne line follows the people who work regular "
            "overtime.\n\nThe other line follows the people "
            "who do not.")
    if choice == _MANAGER:
        cut = _manager_cut(df)
        if cut is None:
            return ""
        med, counted, left_out = cut
        if mode["percentage_voluntary"]:
            left_words = "left voluntarily"
            basis_note = (
                "\n\nThat manager figure counts voluntary "
                "leaving only, from the How they left column "
                "in the file.")
            if upload:
                basis_note += (
                    " The lines themselves still count "
                    "everyone who left, voluntary and "
                    "involuntary together, as said above.")
        else:
            left_words = "left"
            basis_note = (
                "\n\nThis file has no How they left column, "
                "so that manager figure counts everyone who "
                "left.")
        text = (
            "The Manager column in the file says who "
            "reports to whom.\n\n"
            "For each person, we worked out what percentage of "
            f"their manager's other people {left_words}. The "
            "person themselves is not included in their own "
            "manager figure.\n\n"
            "One line follows people whose manager's other "
            "people left more often — above the middle "
            f"value, {med * 100:.0f}% of the manager's other "
            "people.\n\n"
            "The other line follows people whose manager's "
            "other people stayed more often — at or below "
            f"{med * 100:.0f}%."
            + basis_note)
        if left_out:
            text += (
                f"\n\n{left_out:,} people are left out of "
                "this one comparison because their manager "
                "has fewer than 5 other people in the file, "
                "too few to count fairly. The lines cover "
                f"the other {counted:,} people.")
        if upload and "ManagerName" in df.columns and \
                df["ManagerName"].astype(str).str.strip().eq("").any():
            text += (
                "\n\nPeople with no manager written in the "
                "Manager column are worked out together as one "
                "manager group in that figure, because the "
                "file does not say who their manager is.")
        return text
    if choice in (_SALARY, _salary_label(df)):
        basis = _salary_basis(df)
        basis_column = ("Job level" if basis == "job level"
                        else "Department")
        pieces = [
            "The Monthly pay column in the file holds each "
            "person's salary a year (the column times 12)."
            + (" Where the file has a Bonus column, "
               "salary plus bonus is compared with "
               "typical pay."
               if "Bonus" in df.columns else ""),
            f"The {basis_column} column in the file says "
            f"each person's {basis}.",
            f"Typical pay is the middle salary a year for "
            f"a {basis}: "
            f"half the people at that {basis} earn more and "
            "half earn less.",
            f"Everyone in the file at that {basis} is worked out "
            "in that middle salary — people still here and "
            "people who left together.",
            "One line follows people whose salary is below "
            f"typical pay for their {basis}.",
            "The other line follows people whose salary is "
            "at or above it.",
        ]
        if basis != "job level":
            pieces.append(
                "This file has no Job level column, so "
                "typical pay is worked out within each "
                "department instead.")
        if upload and basis == "job level":
            pieces.append(
                "Where Job level was blank for someone, the "
                "middle job level in the file was used for "
                "them.")
        if upload:
            pieces.append(
                "Where Monthly pay was blank for someone, it "
                "is worked out as 0 in these workings.")
        return "\n\n".join(pieces)
    if choice == "Department":
        text = (
            "Each line follows one department, from the "
            "Department column in the file.")
        if upload:
            text += (
                "\n\nPeople with no department written are "
                f"grouped as \"{_BLANK_LABEL}\".")
        return text
    if choice == "Job level":
        text = (
            "Each line follows one job level, from the Job "
            "level column in the file.")
        if upload:
            text += (
                "\n\nWhere Job level was blank for someone, "
                "the middle job level in the file was used "
                "for them, so they sit in that job level's "
                "line.")
        return text
    if choice in ("Gender", "Age group", "Race"):
        voluntary = (
            " voluntarily" if mode["percentage_voluntary"]
            else "")
        percentage_note = (
            "A person's percentage chance of leaving"
            f"{voluntary} within one year is the app's "
            "estimate for that one person over the next "
            "year, worked out elsewhere in the app. "
            f"{choice.split()[0]} is never part of that "
            "percentage. This comparison only checks the "
            "file itself: whether the groups in the file "
            "left at different rates.")
        if choice == "Gender":
            pieces = [
                "One line follows women and the other "
                "follows men, from the Gender column in the "
                "file. Any other words written in that "
                "column keep their own line, as written.",
            ]
            if upload:
                pieces.append(
                    "People with no gender written are "
                    f"grouped as \"{_BLANK_LABEL}\".")
            pieces.append(percentage_note)
            return "\n\n".join(pieces)
        if choice == "Age group":
            pieces = [
                "Each line follows one age group — under "
                "35, 35 to 49, and 50 and over — worked out "
                "from the Age column in the file.",
            ]
            if upload:
                pieces.append(
                    "Where Age was blank for someone, the "
                    "middle age in the file was used for "
                    "them, so they sit in the age group "
                    "that middle age falls in.")
            pieces.append(percentage_note)
            return "\n\n".join(pieces)
        pieces = [
            "Each line follows one race group, from the "
            "Race column in the file, using the groups as "
            "written there.",
        ]
        if upload:
            pieces.append(
                "People with no race written are grouped "
                f"as \"{_BLANK_LABEL}\".")
        pieces.append(percentage_note)
        return "\n\n".join(pieces)
    return ""


def _gap_p_value(df, group_col: str) -> float:
    """Is the gap between this split's lines real, or could it
    be chance? The check compares the whole lines year by year:
    if the groups really left at the same rate — in whichever
    basis the lines count — how often would chance alone
    produce a gap at least this big? Under 5 times in 100 is
    called real on this page."""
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


def _reading_year(curves: list[dict]) -> float:
    """The year the figures under the chart are read at: five
    years in, capped at the longest time shown for these
    groups in this file, so the page never reads a line past
    the years the file actually covers."""
    longest = max(float(c["x"].max()) for c in curves)
    return min(5.0, longest)


def _reading_lines(curves: list[dict],
                   year: float) -> list[tuple[str, float]]:
    return [
        (c["label"].split(" (")[0],
         _step_value(c["x"], c["y"], year) * 100)
        for c in curves
    ]


def _year_words(year: float) -> str:
    if year == 1:
        return "one year"
    if year == int(year):
        return f"{int(year)} years"
    return f"{year:g} years"


def _counted_words(mode: dict) -> str:
    """How the reading-year percentages were worked out, in the
    basis the lines actually use."""
    if mode["lines_voluntary"]:
        return (
            "Those percentages are worked out year by year "
            "from the file.\n\nEach person's years here come "
            "from the Years at company column. Whether they "
            "left voluntarily comes from the Left and How "
            "they left columns.\n\nAt each year, the people "
            "counted as leaving voluntarily at that many "
            "years drop out of the still-here percentage. "
            "People still here, and people who left "
            "involuntarily, stop being included after the "
            "years written in the file for them.")
    return (
        "Those percentages are worked out year by year from "
        "the file.\n\nEach person's years here come from "
        "the Years at company column. Whether they left "
        "comes from the Left column, and the lines count "
        "everyone who left, voluntary and involuntary "
        "together.\n\nAt each year, the people included as "
        "leaving at that many years drop out of the "
        "still-here percentage. People still here stop "
        "being included after the years written in the "
        "file for them.")


def _verdict_words(p: float, groups: int) -> str:
    if groups > 2:
        return (
            "those gaps are real, not chance"
            if p < 0.05
            else "gaps that size could be down to chance")
    return (
        "that gap is real, not chance"
        if p < 0.05
        else "a gap that size could be down to chance")


def survival_takeaway(df, upload_mode=None) -> str:
    """The overtime headline, with how the figures were got.

    Rendered directly under the overtime chart (the page's
    default comparison), so the paragraph and the lines it
    describes sit together. An uploaded file may carry no
    overtime column: the takeaway then comes from the first
    split the file DOES support, in the same shape — and when
    the file supports no split at all, it says so plainly.
    The direction of the overtime reading is built from the
    counted values, never assumed.
    """
    mode = _mode(df, upload_mode)
    df = _with_split_columns(df)
    if "OverTime" not in df.columns:
        splits = _available_splits(df)
        if not splits:
            return (
                "This file doesn't include any of the columns "
                "this page splits people by — Works overtime, "
                "Manager, Monthly pay, Department, Job level, "
                "Gender, Age or Race — so no comparison can "
                "be drawn from it.")
        label = splits[0]
        key = _SALARY if label == _salary_label(df) else label
        col, label_map = _GROUP_OPTIONS[key]
        curves = km_curves(df, col, label_map)
        year = _reading_year(curves)
        vals = _reading_lines(curves, year)
        listing = "\n\n".join(
            f"{name}: {value:.0f}% still here"
            for name, value in vals)
        p = _gap_p_value(df, col)
        capped = (
            f" That is the longest time shown for these "
            "groups in this file, so the lines are read "
            "there instead of at five years."
            if year < 5 else "")
        return (
            f"Reading the lines above at {_year_words(year)} "
            f"in, split by {label.lower()}:\n\n{listing}\n\n"
            f"And {_verdict_words(p, len(vals))}.{capped}\n\n"
            + _counted_words(mode))
    curves = km_curves(df, "OverTime", _GROUP_OPTIONS[_OVERTIME][1])
    year = _reading_year(curves)
    vals = dict(_reading_lines(curves, year))
    no_val = vals["Does not work regular overtime"]
    ot_val = vals["Works regular overtime"]
    p = _gap_p_value(df, "OverTime")
    if round(ot_val) < round(no_val):
        direction = (
            "a smaller share of the people who work regular "
            "overtime is still here")
    elif round(ot_val) > round(no_val):
        direction = (
            "a larger share of the people who work regular "
            "overtime is still here")
    else:
        direction = (
            "the same share of each overtime group is "
            "still here")
    capped = (
        f" That is the longest time shown for these "
        "groups in this file, so the lines are read there "
        "instead of at five years."
        if year < 5 else "")
    return (
        f"Reading the two lines above at {_year_words(year)} "
        f"in: {direction}.\n\n"
        f"Works regular overtime: {ot_val:.0f}% still here."
        f"\n\nDoes not work regular overtime: {no_val:.0f}% "
        f"still here.\n\n"
        f"And {_verdict_words(p, 2)}.{capped}\n\n"
        + _counted_words(mode)
        + "\n\nThe Works overtime column in the file says "
        "who is in which group.")


def _available_splits(df) -> list[str]:
    """The split choices that can actually be drawn: a split is
    offered only when every group it would draw has people in
    it — an empty group would draw a meaningless line, so the
    split is not offered at all. The salary choice names what
    typical pay is worked out within in this file."""
    df = _with_split_columns(df)
    available = []
    for label, (col, _map) in _GROUP_OPTIONS.items():
        if col not in df.columns:
            continue
        counts = df[col].dropna().value_counts()
        if len(counts) >= 2 and int(counts.min()) >= 1:
            available.append(
                _salary_label(df) if label == _SALARY else label)
    return available


def render_survival_curves(frames: dict) -> None:
    """When do groups tend to leave? Plain words throughout,
    with what the lines count stated for the data on screen."""
    # The frames say whether a file is dropped in; no flag
    # means the data loaded in the app.
    upload_mode = bool(frames.get("upload_mode"))
    mode = _mode(frames["df"], upload_mode)
    df = _with_split_columns(frames["df"])
    if mode["lines_voluntary"]:
        page_intro(
            "Each line shows the percentage of a group "
            "still here as the years pass.\n\n"
            "A line that drops faster means that group "
            "leaves voluntarily sooner.")
        intro_pieces = [
            _years_line(df),
            "The statistics point to why people leave: "
            "these lines are patterns across the "
            "file, group by group.",
            "Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion.",
            "Applying a group pattern to one person is an "
            "assumption about that person, not a known "
            "reason they would leave.",
            "The lines are from the rows in the file, one row "
            "per person.",
            "Each person's years here come from the Years "
            "at company column in the file.",
            "Whether they left comes from the Left column "
            "in the file.",
            "How they left comes from the How they left "
            "column in the file: voluntary means they "
            "decided to go, and involuntary means the "
            "company ended it.",
            "Only leaving voluntarily makes a line drop.",
            "People who are still here, and people who "
            "left involuntarily, count as still here up "
            "to the years written in the file for them. "
            "Then they stop being included.",
        ]
    else:
        page_intro(
            "Each line shows the percentage of a group "
            "still here as the years pass.\n\n"
            "A line that drops faster means that group "
            "leaves sooner.")
        intro_pieces = [
            _years_line(df),
            "The statistics point to why people leave: "
            "these lines are patterns across the "
            "file, group by group.",
            "Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion.",
            "Applying a group pattern to one person is an "
            "assumption about that person, not a known "
            "reason they would leave.",
            "The lines are from the rows in the file you "
            "dropped in, one row per person.",
            "Each person's years here come from the Years "
            "at company column in the file.",
            "Whether they left comes from the Left column "
            "in the file.",
        ]
        if mode["has_how"]:
            intro_pieces.append(
                "This file also has a How they left column, "
                "but these lines do not split by it: they "
                "count everyone who left, voluntary and "
                "involuntary together, including anyone "
                "whose How they left cell is blank.")
        else:
            intro_pieces.append(
                "This file has no How they left column, so "
                "the lines count everyone who left, with "
                "no voluntary and involuntary split.")
        intro_pieces += [
            "Anyone the Left column marks as left makes "
            "their group's line drop at the years written "
            "in the file for them.",
            "People who are still here count as still "
            "here up to the years written in the file for "
            "them. Then they stop being included.",
        ]
    st.markdown("\n\n".join(intro_pieces))
    if not _available_splits(df):
        st.info(survival_takeaway(df, upload_mode))
        return
    choice = st.selectbox(
        "Compare groups of people", _available_splits(df))
    st.markdown(_split_explainer(choice, df, upload_mode))
    key = _SALARY if choice == _salary_label(df) else choice
    group_col, label_map = _GROUP_OPTIONS[key]
    _render_km_panel(df, group_col, label_map, choice, upload_mode)
    _render_gap_summary(df, upload_mode)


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

def _render_km_panel(df, group_col, label_map, choice,
                     upload_mode=None) -> None:
    mode = _mode(df, upload_mode)
    p = _gap_p_value(df, group_col)
    curves = km_curves(df, group_col, label_map)
    st.markdown(f"**Split by {choice.lower()}**")
    direction = (
        "Hover over a line to find out the percentage "
        "still here at each year. The shaded area around "
        "a line is its 95% range: the range the true "
        "percentage is likely to sit in. That range gets "
        "wider where fewer people are still being "
        "included. The dashed line across the middle is "
        "where half the group is still here.")
    longest = max(float(c["x"].max()) for c in curves)
    if longest > SURVIVAL_XMAX_YEARS:
        direction += (
            f" The chart stops at {SURVIVAL_XMAX_YEARS} "
            "years here, even though some people in the "
            "file have more years written than that, "
            "because very few people are still being "
            "included past that point.")
    counts = [
        (c["label"].split(" (")[0],
         int(c["label"].rsplit("(", 1)[1].split()[0]
             .replace(",", "")))
        for c in curves]
    tiny = [(name, n) for name, n in counts if n < 20]
    for name, n in tiny:
        direction += (
            f" One group, {name}, has only {n:,} "
            f"{'person' if n == 1 else 'people'}, so its "
            "line can jump a long way when one person "
            "leaves — read it with care.")
    direction_line(direction)
    echarts_html(_km_echarts_options(curves), 480)
    # The figures sit directly under the chart they describe,
    # tied to its lines in words, with how they were got
    # (Dec 10 evening, item 22 — the overtime paragraph was
    # floating away from its chart).
    if choice == _OVERTIME:
        st.markdown(survival_takeaway(df, upload_mode))
    else:
        year = _reading_year(curves)
        vals = _reading_lines(curves, year)
        listing = "\n\n".join(
            f"{name}: {value:.0f}% still here"
            for name, value in vals)
        capped = (
            f" That is the longest time shown for these "
            "groups in this file, so the lines are read "
            "there instead of at five years."
            if year < 5 else "")
        st.markdown(
            f"Reading the lines above at {_year_words(year)} "
            f"in:\n\n{listing}\n\n"
            f"And {_verdict_words(p, len(vals))}.{capped}\n\n"
            + _counted_words(mode))
    # The one plain explanation of real versus chance, here
    # under the chart; the gap summary below uses the same
    # words without explaining them again.
    left_words = (
        "left voluntarily" if mode["lines_voluntary"]
        else "left")
    st.markdown(
        "\"Real\" means this: if the groups really "
        f"{left_words} at the same rate, chance alone "
        "would produce a gap at least this big fewer "
        "than 5 times in 100.\n\n"
        "\"Could be chance\" means chance alone could "
        "produce a gap that size more often than that, "
        "so the lines should not be read as a real "
        "difference.")


# Plain row labels for the gap table, one per split offered.
_GAP_ROWS = {
    _OVERTIME: "Works regular overtime vs does not",
    _MANAGER: ("Manager whose people leave more often vs "
               "manager whose people stay more often"),
    "Department": "Department (one line for each department)",
    "Job level": "Job level (one line for each level)",
    "Gender": "Gender (one line for each group as written in the file)",
    "Age group": "Age group (under 35, 35 to 49, 50 and over)",
    "Race": "Race (one line for each group as written in the file)",
}


def _render_gap_summary(df, upload_mode=None) -> None:
    """Every split's gap verdict, worked out live from the same
    file and the same groupings as the chart above, so the
    table can never disagree with the lines."""
    mode = _mode(df, upload_mode)
    st.markdown("#### Is each gap real?")
    left_words = (
        "left voluntarily" if mode["lines_voluntary"]
        else "left")
    voluntary = (
        " voluntarily" if mode["percentage_voluntary"]
        else "")
    pieces = [
        "One row for each way of splitting people on this "
        "page.",
        "\"Real\" and \"Could be chance\" mean the same "
        "here as under the chart above.",
        f"Each row checks the lines for that split: "
        f"whether its groups {left_words} at different "
        "rates, or whether a gap that size could be "
        "chance.",
        "The \"People split by\" column names the split. "
        "The \"Is the gap real?\" column gives the "
        "verdict for that split.",
        "If the gender, age or race lines show a real "
        "gap, that means those groups left at different "
        "rates in this file, and it is flagged here so "
        "someone looks closer at why.",
        "Gender, age and race are never used in a "
        f"person's percentage chance of leaving{voluntary} "
        "within one year.",
    ]
    st.markdown("\n\n".join(pieces))
    basis = _salary_basis(df)
    rows = []
    for choice in _available_splits(df):
        key = _SALARY if choice == _salary_label(df) else choice
        group_col, _label_map = _GROUP_OPTIONS[key]
        if key == _SALARY:
            label = (
                f"Salary below typical pay for their {basis} "
                f"vs at or above it")
        else:
            label = _GAP_ROWS.get(key, choice)
        rows.append({
            "People split by": label,
            "Is the gap real?": (
                "Real" if _gap_p_value(df, group_col) < 0.05
                else "Could be chance"),
        })
    if rows:
        sortable_table(pd.DataFrame(rows))

