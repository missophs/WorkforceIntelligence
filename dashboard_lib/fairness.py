"""Fairness Audit tab (Dec 10 evening review, items 25-27).

Gender, age and race are never part of a person's percentage.
This page still checks the predictions group by group, because
other facts — salary, job level, years here — can quietly
rebuild group patterns. The top of the page says, in plain
words, what data the audit runs on, where the gender, age and
race groups come from, what each of the three checks compares,
and how the "times" numbers, the "points" gaps and the
pass/flag limits are worked out, with a worked example using
the actual numbers on the page. Every table repeats what it
needs where it sits, with plain headings and nothing cut off.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from lifelines.utils import concordance_index

from .config import (
    CALIBRATION_GAP_FLAG_PP,
    CHART_HIGHLIGHT,
    C_INDEX_GAP_FLAG,
    DISPARITY_FLAG,
    HIGH_RISK_THRESHOLD,
    MODERATE_RISK_THRESHOLD,
    PALETTE,
)
from .ui import (
    direction_line, echarts_multi_html, group_heading, js_fn,
    page_intro, table_style,
)

_HIGH_PCT = int(round(HIGH_RISK_THRESHOLD * 100))
_MOD_PCT = int(round(MODERATE_RISK_THRESHOLD * 100))

# The groupings we audit: (column in the data, the groups in
# display order, the plain name shown on the page). The column
# names themselves never render.
_GROUPINGS = [
    ("GenderLabel", ["Female", "Male"], "Gender"),
    ("AgeBracket", ["Young (<35)", "Mid (35-49)", "Senior (50+)"], "Age group"),
    ("RaceLabel", ["White", "Black", "Hispanic or Latino", "Asian",
                   "Other or multiracial"], "Race"),
]

_TIER_ORDER = ["High Risk", "Moderate Risk", "Low Risk"]

# The plain line for a grouping an uploaded file doesn't carry:
# the check isn't run, and the page says so where the check
# would go.
_MISSING_LINES = {
    "GenderLabel": (
        "Gender — the file doesn't include a gender column, "
        "so that check isn't run."),
    "AgeBracket": (
        "Age group — the file doesn't include an age "
        "column, so that check isn't run."),
    "RaceLabel": (
        "Race — the file doesn't include a race column, so "
        "that check isn't run."),
}


_DISPLAY_GROUPS = {
    "Female": "Women",
    "Male": "Men",
    "Young (<35)": "Under 35",
    "Mid (35-49)": "35 to 49",
    "Senior (50+)": "50 and over",
}


def _display_group(value) -> str:
    """A group value as printed on the page, in plain words."""
    return _DISPLAY_GROUPS.get(str(value), str(value))


def _actual_col(risk):
    return "VoluntaryExit" if "VoluntaryExit" in risk else "EventObserved" if "EventObserved" in risk else "Attrition"


def _present_groupings(risk: pd.DataFrame) -> list[tuple]:
    """The groupings this risk frame can actually audit: the
    fixed list, minus any whose column the data doesn't hold
    (an uploaded file may carry only some of them)."""
    return [g for g in _GROUPINGS if g[0] in risk.columns]


def _missing_groupings(risk: pd.DataFrame) -> list[tuple]:
    return [g for g in _GROUPINGS if g[0] not in risk.columns]


def _group_values(risk: pd.DataFrame, group_col: str,
                  fixed: list[str]) -> list[str]:
    """The group values to audit, in the fixed list's order —
    plus any value the data itself carries beyond the fixed
    list (an uploaded file's own labels), appended in sorted
    order."""
    present = [v for v in fixed if (risk[group_col] == v).any()]
    extras = sorted(
        set(risk[group_col].dropna().unique()) - set(fixed))
    return present + [str(v) for v in extras]


def audit_summary_rows(risk: pd.DataFrame) -> list[dict]:
    """The audit scorecard as data: one row per group checked
    (gender, age group, race), with the three checks' values
    and Pass/Flag verdicts. The scorecard table and the
    page-top takeaway both read from here, so they can never
    disagree.

    The three checks, and the flag lines this page uses
    (config: DISPARITY_FLAG, CALIBRATION_GAP_FLAG_PP,
    C_INDEX_GAP_FLAG):
    1. Equal treatment — each group's average predicted chance
       of leaving voluntarily within one year; the highest
       group's average divided by the lowest group's. Flagged
       above 1.25 times.
    2. Predictions match reality — inside each risk group,
       the percentage who actually left voluntarily against
       the average predicted chance; the biggest difference,
       in percentage points. Flagged above 10 points.
    3. Equal accuracy — how well people are put in the right
       order by risk within each group (0.5 is guessing, 1.0
       is perfect); the gap between the best and worst group.
       Flagged above 0.05.
    """
    rows = []
    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        # --- Highest average predicted chance / lowest ---
        means = [
            risk.loc[risk[group_col] == v, "AttritionProb1Yr"].mean()
            for v in values
            if (risk[group_col] == v).sum() > 0
        ]
        disparity = (max(means) / min(means)) if means else float("nan")
        disparity_status = (
            "Flag" if disparity > DISPARITY_FLAG else "Pass"
        )

        # --- Biggest predicted-vs-actual gap inside a risk group ---
        max_gap = 0.0
        for v in values:
            sub = risk[risk[group_col] == v]
            for tier in _TIER_ORDER:
                t = sub[sub["RiskTier"] == tier]
                if t.empty:
                    continue
                max_gap = max(
                    max_gap,
                    abs(t[_actual_col(risk)].mean() - t["AttritionProb1Yr"].mean()) * 100,
                )
        calibration_status = (
            "Flag" if max_gap > CALIBRATION_GAP_FLAG_PP else "Pass"
        )

        # --- Accuracy-score gap between groups ---
        c_values = []
        for v in values:
            sub = risk[risk[group_col] == v]
            if len(sub) < 20:
                continue
            c_values.append(
                concordance_index(
                    sub["SurvivalTime"].to_numpy(),
                    -sub["CoxHazardScore"].to_numpy(),
                    sub["EventObserved"].to_numpy(),
                )
            )
        c_gap = (max(c_values) - min(c_values)) if len(c_values) >= 2 else 0.0
        c_status = "Flag" if c_gap > C_INDEX_GAP_FLAG else "Pass"

        rows.append(
            {
                "Group checked": label,
                "Highest average compared with lowest": f"{disparity:.2f} times",
                "Unequal treatment": disparity_status,
                "Biggest prediction gap": f"{max_gap:.1f} points",
                "Predictions match reality": calibration_status,
                "Accuracy gap": f"{c_gap:.3f}",
                "Accuracy is equal": c_status,
            }
        )
    return rows


# The three checks, as (scorecard column, plain name) — the order
# the takeaway names them in.
_CHECK_NAMES = [
    ("Unequal treatment", "equal treatment"),
    ("Predictions match reality", "predictions match reality"),
    ("Accuracy is equal", "equal accuracy"),
]


def fairness_takeaway(risk: pd.DataFrame) -> str:
    """The app-written takeaway at the top of the Fairness
    Audit tab: how many checks pass, which are flagged, and
    what a flag means for using the percentages — read from
    the same scorecard rows the table below shows."""
    rows = audit_summary_rows(risk)
    total = len(_CHECK_NAMES) * len(rows)
    flagged = [
        (row["Group checked"], plain)
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "Flag"
    ]
    passed = total - len(flagged)
    char_names = [row["Group checked"].lower() for row in rows]
    if len(char_names) > 1:
        chars_txt = (", ".join(char_names[:-1])
                     + f" and {char_names[-1]}")
    else:
        chars_txt = char_names[0] if char_names else ""
    head = (
        f"Of the {total} checks below — three each for "
        f"{chars_txt} — {passed} pass and {len(flagged)} "
        f"{'is' if len(flagged) == 1 else 'are'} flagged."
    )
    if not flagged:
        return (
            head + " No check is flagged: on this page's evidence "
            "the predictions treat every group fairly."
        )
    flag_checks = sorted({plain for _, plain in flagged})
    flag_chars = sorted({char.lower() for char, _ in flagged})
    if len(flag_checks) == 1 and flag_checks[0] == (
            "predictions match reality"):
        gap = max(
            float(row["Biggest prediction gap"].split()[0])
            for row in rows
        )
        return (
            head + f" Every flag is on the same check — "
            f"**predictions match reality**, for "
            f"{' and '.join(flag_chars)} — which means that "
            f"inside a risk group, the percentage predicted "
            f"for a group and the percentage who actually "
            f"left voluntarily are far apart (biggest gap "
            f"{gap:.0f} points; the detail is in the charts "
            f"further down). The other two checks pass for "
            f"every group: no group is singled out with "
            f"higher percentages, and people are put in the "
            f"right order by risk equally well for every "
            f"group. A flag is the audit doing its job — it "
            f"marks where a group's percentages should not be "
            f"taken at face value until someone has looked "
            f"closely."
        )
    listing = "; ".join(
        f"{plain} (for {char.lower()})" for char, plain in flagged)
    return (
        head + f" The flags are on: {listing}. A flag marks "
        "where the percentages should not be taken at face "
        "value for that group until someone has looked "
        "closely — the tables below show the numbers behind "
        "each flag."
    )


def _worked_example(risk: pd.DataFrame) -> str:
    """A worked example in plain words, using this page's
    actual numbers, so "times" and "points" are never just
    labels."""
    rows = audit_summary_rows(risk)
    if not rows:
        return ""
    first = rows[0]
    times = float(first["Highest average compared with lowest"].split()[0])
    pct_higher = (times - 1) * 100
    # The single biggest predicted-vs-actual gap on the page,
    # with the two percentages it came from.
    worst = None
    for grouping in calibration_data(risk):
        for g in grouping["groups"]:
            for tier, actual, predicted in zip(
                    _TIER_ORDER, g["actual"], g["predicted"]):
                gap = abs(actual - predicted)
                if worst is None or gap > worst[0]:
                    worst = (gap, grouping["label"], g["group"],
                             tier, actual, predicted)
    example = (
        f"**A worked example, from the numbers below.** "
        f"For {first['Group checked'].lower()}, the highest "
        f"group's average predicted chance is "
        f"{times:.2f} times the lowest group's — that is, "
        f"about {pct_higher:.0f}% higher, not "
        f"{times:.2f} percentage points higher. The flag "
        f"line is {DISPARITY_FLAG:.2f} times: a highest "
        f"average more than 25% above the lowest average "
        f"gets flagged.")
    if worst is not None:
        gap, label, group, tier, actual, predicted = worst
        example += (
            f" The biggest \"points\" gap on the page is for "
            f"{_display_group(group)} ({label.lower()}) in the {tier} group: "
            f"{actual:.1f}% actually left voluntarily "
            f"against an average predicted chance of "
            f"{predicted:.1f}% — a difference of "
            f"{gap:.1f} percentage points, written as "
            f"\"{gap:.1f} points\". The flag line there is "
            f"{CALIBRATION_GAP_FLAG_PP:.0f} points.")
    return example


def render_fairness_audit(frames: dict) -> None:
    """Render the Fairness Audit tab."""
    risk = frames["risk"]
    present = _present_groupings(risk)

    page_intro(
        "Gender, age and race are never part of a "
        "person's percentage.")
    st.markdown(
        "This page still checks the predictions group by "
        "group.\n\n"
        "Other columns in the file — salary, job level, "
        "years here — can quietly rebuild group patterns. "
        "A percentage that is fair on average can still "
        "be wrong for one group.")
    if not present:
        # An uploaded file with no gender, age or race column:
        # no check can run. Say so, once per grouping, and stop.
        for group_col, _values, _label in _missing_groupings(risk):
            st.markdown(_MISSING_LINES[group_col])
        return

    # How this audit works (Dec 10 evening, items 25-26):
    # what data it runs on, where the groups come from, what
    # each check compares, and how the numbers and the
    # pass/flag limits are worked out — before any table.
    _names = [label.lower() for _c, _v, label in present]
    _groups_txt = (", ".join(_names[:-1]) + f" and {_names[-1]}"
                   if len(_names) > 1 else _names[0])
    _source_bits = []
    if any(c == "AgeBracket" for c, _v, _l in present):
        _source_bits.append(
            "age is grouped as under 35, 35 to 49, and 50 "
            "and over, worked out from the age column")
    if any(c == "RaceLabel" for c, _v, _l in present):
        _source_bits.append(
            "race uses the groups exactly as they are written in "
            "the race column")
    _source_txt = (
        " " + "; ".join(_source_bits).capitalize() + "."
        if _source_bits else "")
    _missing_txt = ""
    if _missing_groupings(risk):
        _missing_txt = (
            " In an uploaded file these columns are optional: "
            "a check whose column the file doesn't include "
            "isn't run, and the page says so where that check "
            "would go.")
    st.subheader("How this audit works")
    st.markdown(
        "The audit runs on the same file as every other "
        "page: one row per person.\n\n"
        "It uses each person's percentage chance of "
        "leaving voluntarily within one year, whether "
        "they actually left voluntarily, and their years "
        "here.\n\n"
        f"The groups come from columns in that file: "
        f"the {_groups_txt} column"
        f"{'s' if len(present) > 1 else ''} in the file."
        f"{_source_txt}{_missing_txt}\n\n"
        "The risk groups used below are the same High, "
        "Moderate and Low Risk groups as on Risk Explorer, "
        "and they come from each person's percentage alone: "
        f"**High Risk** is a chance of leaving voluntarily "
        f"within one year above {_HIGH_PCT}%, **Moderate "
        f"Risk** is above {_MOD_PCT}% up to {_HIGH_PCT}%, "
        f"and **Low Risk** is at or below {_MOD_PCT}%. "
        "Gender, age and race play no part in putting "
        "anyone in a risk group.\n\n"
        "Three checks are run for each grouping:\n\n"
        "- **Equal treatment** — is any group singled out? "
        "Each group's percentages are averaged, and the "
        "highest group's average is divided by the lowest "
        "group's average, giving a \"times\" number. "
        f"**Flag** if it is above {DISPARITY_FLAG:.2f} "
        "times, **Pass** otherwise.\n"
        "- **Predictions match reality** — inside each risk "
        "group, does the average predicted chance match "
        "the percentage who actually left voluntarily? The "
        "biggest difference for the grouping, in "
        "percentage points (\"points\"), is the number "
        f"shown. **Flag** if it is above "
        f"{CALIBRATION_GAP_FLAG_PP:.0f} points.\n"
        "- **Equal accuracy** — are people put in the right "
        "order by risk equally well for every group? Each "
        "group gets an accuracy score (0.5 is guessing, "
        "1.0 is perfect) and the gap between the best and "
        f"worst group is shown. **Flag** if the gap is "
        f"above {C_INDEX_GAP_FLAG:.2f}.\n\n"
        "Those flag lines are the lines this page uses to "
        "decide when someone should look closer. They are "
        "a prompt to look, not a legal test and not proof "
        "of unfairness on their own."
    )
    example = _worked_example(risk)
    if example:
        st.markdown(example)
    st.markdown(
        "This page checks whether the predictions treat "
        "groups fairly. Whether pay itself is fair is "
        "checked in Pay Equity & Compensation Intelligence.")

    st.info(fairness_takeaway(risk))

    _render_audit_summary(risk)
    _render_parity_section(risk)
    _render_calibration_section(risk)
    _render_c_index_section(risk)


# ---------------------------------------------------------------------------
# Audit Summary (the "headline report" view)
# ---------------------------------------------------------------------------

# What the summary table's headings say on the page. The
# scorecard's internal column names stay as they were (the Ask
# Chat answer reads them); only the printed headings change.
_SUMMARY_HEADINGS = {
    "Group checked": "Group checked",
    "Highest average compared with lowest":
        "Highest average chance vs lowest",
    "Unequal treatment": "Treats groups alike?",
    "Biggest prediction gap": "Biggest predicted-vs-actual gap",
    "Predictions match reality": "Predictions match reality?",
    "Accuracy gap": "Accuracy gap",
    "Accuracy is equal": "Equally accurate?",
}


def _render_audit_summary(risk: pd.DataFrame) -> None:
    """Top-of-page scorecard: one row per grouping, the three
    checks side by side, every column fully visible."""
    st.subheader("Audit summary")
    st.markdown(
        "Each row is one grouping — gender, age group or "
        "race, from the columns in the file — with the "
        "three checks on it, in the same order as \"How "
        "this audit works\" above. **Pass** means inside "
        "this page's flag line; **Flag** means someone "
        "should look closely before acting on individual "
        "percentages for that group. The tables further "
        "down show the numbers behind each row.")
    summary_df = pd.DataFrame(audit_summary_rows(risk))[
        list(_SUMMARY_HEADINGS)].rename(columns=_SUMMARY_HEADINGS)

    # Tint the verdict cells so Pass/Flag jump out; the words
    # carry the meaning and the text stays the one colour
    # (never colour alone).
    def _tint(val: str) -> str:
        if val == "Flag":
            return "background-color: #FFEBEE; color: #31333F; font-weight: 700"
        if val == "Pass":
            return "background-color: #E8F5E9; color: #31333F; font-weight: 700"
        return "color: #31333F"

    styled = summary_df.style.map(
        _tint,
        subset=[
            "Treats groups alike?",
            "Predictions match reality?",
            "Equally accurate?",
        ],
    )
    table_style()
    st.table(styled.hide(axis="index"))

    # A grouping the file doesn't carry gets its plain line
    # here, where its row would have gone.
    for group_col, _values, _label in _missing_groupings(risk):
        st.markdown(_MISSING_LINES[group_col])


# ---------------------------------------------------------------------------
# Equal treatment, group by group
# ---------------------------------------------------------------------------

def _render_parity_section(risk: pd.DataFrame) -> None:
    """Per-group average predicted chance, percentage who left
    voluntarily, and share in the High Risk group."""
    st.subheader("Does the prediction treat every group alike?")
    st.markdown(
        "One table for each grouping, one row for each "
        "group in it. \"People\" is how many rows in "
        "the file are in the group — one row per person. "
        "\"Percentage who left "
        "voluntarily\" is counted from the file. "
        "\"Average predicted chance of leaving\" is the "
        "average of each person's percentage chance of "
        "leaving voluntarily within one year. \"Percentage "
        f"in High Risk group\" is the share of the group "
        f"whose percentage is above {_HIGH_PCT}%. The "
        "average predicted chance should be similar across "
        "groups: if the highest group's average is more "
        f"than {DISPARITY_FLAG:.2f} times the lowest "
        "group's, that is flagged for a closer look.")
    for group_col, fixed_values, label in _present_groupings(risk):
        agg = (
            risk.groupby(group_col)
            .agg(
                n=("Attrition", "size"),
                ActualAttrRate=(_actual_col(risk), "mean"),
                MeanPredProb=("AttritionProb1Yr", "mean"),
                HighRiskRate=("RiskTier", lambda s: (s == "High Risk").mean()),
            )
            .reset_index()
        )
        # Fixed display order (women then men, youngest age
        # group first, and so on), not alphabetical.
        order = {v: i for i, v in enumerate(
            _group_values(risk, group_col, fixed_values))}
        agg = agg.sort_values(
            group_col, key=lambda s: s.map(order)).reset_index(drop=True)
        disparity = agg["MeanPredProb"].max() / agg["MeanPredProb"].min()
        verdict = (
            f"— flagged, above {DISPARITY_FLAG:.2f} times"
            if disparity > DISPARITY_FLAG
            else "— within the limit")

        group_heading(label)
        st.markdown(
            f"The highest group's average predicted chance "
            f"is {disparity:.2f} times the lowest group's "
            f"{verdict}."
        )

        display = agg.copy()
        display["ActualAttrRate"] = (
            (display["ActualAttrRate"] * 100).round(1).astype(str) + "%"
        )
        display["MeanPredProb"] = (display["MeanPredProb"] * 100).round(1).astype(str) + "%"
        display["HighRiskRate"] = (
            (display["HighRiskRate"] * 100).round(1).astype(str) + "%"
        )
        # The first column is headed with the plain grouping
        # name — never the raw column name from the data.
        display[group_col] = display[group_col].map(_display_group)
        display = display.rename(
            columns={
                group_col: label,
                "n": "People",
                "ActualAttrRate": "Percentage who left voluntarily",
                "MeanPredProb": "Average predicted chance of leaving",
                "HighRiskRate": "Percentage in High Risk group",
            }
        )
        table_style()
        st.table(display.style.hide(axis="index"))


# ---------------------------------------------------------------------------
# Predictions match reality, group by group
# ---------------------------------------------------------------------------

def calibration_data(risk: pd.DataFrame) -> list[dict]:
    """The predicted-vs-actual figures as data, one entry per
    grouping: for every group, the percentage who actually
    left voluntarily and the average predicted chance, inside
    each risk group, the headcount, and the largest gap in
    percentage points."""
    out = []
    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        groups = []
        for gval in values:
            sub = risk[risk[group_col] == gval]
            actual, predicted = [], []
            for tier in _TIER_ORDER:
                t = sub[sub["RiskTier"] == tier]
                if t.empty:
                    actual.append(0.0)
                    predicted.append(0.0)
                else:
                    actual.append(float(t[_actual_col(risk)].mean()) * 100)
                    predicted.append(
                        float(t["AttritionProb1Yr"].mean()) * 100)
            max_gap = max(
                abs(a - p) for a, p in zip(actual, predicted))
            groups.append({
                "group": str(gval),
                "n": int(len(sub)),
                "actual": actual,
                "predicted": predicted,
                "max_gap_pp": float(max_gap),
            })
        out.append({"label": label, "groups": groups})
    return out


def _calibration_echarts_options(group: dict) -> dict:
    """One group's predicted-vs-actual mini-chart.

    Actual vs predicted bars for the three risk groups, on
    the same fixed 0-100% scale for every group so they can
    be compared directly. Values sit on the bars; the biggest
    gap is printed under the title with the flag line named,
    so the meaning never rests on colour alone."""
    gap = group["max_gap_pp"]
    flagged = gap > CALIBRATION_GAP_FLAG_PP
    pct_label = js_fn(
        "function (p) { return p.value == null ? '' : "
        "Number(p.value).toFixed(1) + '%'; }")
    return {
        "title": {
            "text": (f"{_display_group(group['group'])} "
                     f"({group['n']:,} people)"),
            "subtext": (
                f"Biggest gap: {gap:.1f} points"
                + (f" — over the {CALIBRATION_GAP_FLAG_PP:.0f}-point "
                   "flag line" if flagged else
                   f" — under the {CALIBRATION_GAP_FLAG_PP:.0f}-point "
                   "flag line")),
            "left": "center",
            "textStyle": {"fontSize": 13, "color": "#31333F"},
            "subtextStyle": {"fontSize": 12, "color": "#31333F"},
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": js_fn(
                "function (ps) { var out = ps[0].name + ' Risk group'; "
                "ps.forEach(function (p) { out += '<br/>' + "
                "p.seriesName + ': ' + Number(p.value).toFixed(1) "
                "+ '%'; }); return out; }"),
        },
        "legend": {
            "data": ["Actually left voluntarily",
                     "Predicted to leave"],
            "bottom": 0,
            "textStyle": {"fontSize": 11, "color": "#31333F"},
        },
        "grid": {
            "left": "3%", "right": "4%", "top": 54, "bottom": 44,
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "data": ["High", "Moderate", "Low"],
            "axisLabel": {"fontSize": 11, "color": "#31333F"},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "axisLabel": {
                "fontSize": 11,
                "color": "#31333F",
                "formatter": js_fn(
                    "function (v) { return v + '%'; }"),
            },
            "name": "Percentage who left voluntarily",
            "nameTextStyle": {"fontSize": 11, "color": "#31333F"},
        },
        "series": [
            {
                "name": "Actually left voluntarily",
                "type": "bar",
                "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
                "data": [round(v, 1) for v in group["actual"]],
                "itemStyle": {"color": PALETTE[0]},
                "label": {
                    "show": True, "position": "top",
                    "fontSize": 10, "color": "#31333F",
                    "formatter": pct_label,
                },
            },
            {
                "name": "Predicted to leave",
                "type": "bar",
                "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
                "data": [round(v, 1) for v in group["predicted"]],
                "itemStyle": {"color": "#607D8B"},
                "label": {
                    "show": True, "position": "top",
                    "fontSize": 10, "color": "#31333F",
                    "formatter": pct_label,
                },
            },
        ],
    }


def _render_calibration_section(risk: pd.DataFrame) -> None:
    """Actual vs predicted, inside each risk group, per group."""
    st.subheader("Do the predictions match what happened, group by group?")
    st.markdown(
        "Each small chart is one group from the file — "
        "the grouping is named above its charts — and "
        "inside it, the three risk groups (High Risk is a "
        f"predicted chance above {_HIGH_PCT}%, Moderate "
        f"Risk above {_MOD_PCT}% up to {_HIGH_PCT}%, Low "
        f"Risk at or below {_MOD_PCT}%). For each risk "
        "group, one bar is the percentage who actually "
        "left voluntarily, counted from the file, and "
        "the other is the average predicted chance. The "
        "two bars should be close: a large gap for one "
        "group means the percentage cannot be trusted for "
        "that group, even if it looks right for everyone "
        "overall. The gap is measured in percentage "
        f"points, and over {CALIBRATION_GAP_FLAG_PP:.0f} "
        "points is flagged.")
    direction_line(
        "Hover over a bar to find out the percentage who "
        "left voluntarily and the percentage predicted.")
    for grouping in calibration_data(risk):
        group_heading(grouping["label"])
        echarts_multi_html(
            [{"options": _calibration_echarts_options(g)}
             for g in grouping["groups"]],
            chart_height_px=280,
            per_row=min(2, len(grouping["groups"])),
        )
        worst = max(grouping["groups"],
                    key=lambda g: g["max_gap_pp"])
        verdict = (
            f"over the {CALIBRATION_GAP_FLAG_PP:.0f}-point flag "
            "line, so this grouping needs a closer look"
            if worst["max_gap_pp"] > CALIBRATION_GAP_FLAG_PP
            else f"under the {CALIBRATION_GAP_FLAG_PP:.0f}-point "
                 "flag line")
        st.markdown(
            f"In words — {grouping['label']}: the biggest gap "
            f"between what was predicted and what actually "
            f"happened is {worst['max_gap_pp']:.1f} points, "
            f"for {_display_group(worst['group'])}, {verdict}."
        )


# ---------------------------------------------------------------------------
# Equal accuracy, group by group
# ---------------------------------------------------------------------------

def _render_c_index_section(risk: pd.DataFrame) -> None:
    """Are people put in the right order by risk equally well
    for every group?"""
    st.subheader("Is the prediction equally accurate for every group?")
    st.markdown(
        "The accuracy score says how well people are put "
        "in the right order by risk. In plain terms: take "
        "pairs of people in the file where one left "
        "voluntarily sooner than the other, and ask how "
        "often the person who left sooner was the one "
        "given the higher percentage. Half (0.5) is "
        "guessing; 1.0 is perfect, every pair in the right "
        "order. One table for each grouping, one row for "
        "each group in it, with how many people the score "
        "is worked out from. A gap bigger than "
        f"{C_INDEX_GAP_FLAG:.2f} between the best and "
        "worst group in a grouping is flagged, because "
        "that group would be missed more often.")
    # Overall accuracy score as a reference point.
    c_all = concordance_index(
        risk["SurvivalTime"].to_numpy(),
        -risk["CoxHazardScore"].to_numpy(),
        risk["EventObserved"].to_numpy(),
    )

    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        rows = []
        for gval in values:
            sub = risk[risk[group_col] == gval]
            # Require a meaningful sample to report a score.
            if len(sub) < 20:
                rows.append(
                    {label: _display_group(gval), "People": len(sub),
                     "Accuracy score": "—",
                     "How well it ranks": "Too few people to tell"}
                )
                continue
            c = concordance_index(
                sub["SurvivalTime"].to_numpy(),
                -sub["CoxHazardScore"].to_numpy(),
                sub["EventObserved"].to_numpy(),
            )
            rating = (
                "Very well" if c >= 0.80
                else "Well" if c >= 0.70
                else "Fairly well" if c >= 0.60
                else "Poorly")
            rows.append(
                {label: _display_group(gval), "People": len(sub),
                 "Accuracy score": f"{c:.3f}",
                 "How well it ranks": rating}
            )

        numeric = [float(r["Accuracy score"]) for r in rows if r["Accuracy score"] != "—"]
        gap = (max(numeric) - min(numeric)) if len(numeric) >= 2 else 0.0
        verdict = (
            f"— flagged, above {C_INDEX_GAP_FLAG:.2f}"
            if gap > C_INDEX_GAP_FLAG
            else "— within the limit")

        group_heading(label)
        st.markdown(
            f"Accuracy score for everyone: {c_all:.3f}. "
            f"Gap between groups: {gap:.3f} {verdict}."
        )
        table_style()
        st.table(pd.DataFrame(rows).style.hide(axis="index"))
