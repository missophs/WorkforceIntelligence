"""Fairness Audit tab.

Structured as a formal audit report:
  1. **Audit Summary** — traffic-light verdict on each of the three checks
     (disparity, calibration, C-index gap) for each protected attribute.
  2. **Demographic parity** — mean predicted risk and High-Risk flagging rate
     by group, with the disparity ratio.
  3. **Calibration within risk tiers** — actual vs predicted attrition rate
     within each risk tier, per group.
  4. **Discrimination (C-index per group)** — does the model rank equally
     well for each group?

All metrics are computed against the *fair* Cox model (gender, age
and race excluded as inputs). We still audit because other features
correlate with protected attributes — the "proxy discrimination"
problem.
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
    PALETTE,
)
from .ui import direction_line, echarts_multi_html, group_heading, js_fn


# Protected groupings we audit. Kept at module level so the summary section
# and the detail sections stay in sync without a global variable.
_GROUPINGS = [
    ("GenderLabel", ["Female", "Male"], "Gender"),
    ("AgeBracket", ["Young (<35)", "Mid (35-49)", "Senior (50+)"], "Age bracket"),
    ("RaceLabel", ["White", "Black", "Hispanic or Latino", "Asian",
                   "Other or multiracial"], "Race"),
]

_TIER_ORDER = ["High Risk", "Moderate Risk", "Low Risk"]

# The plain line for a characteristic an uploaded file doesn't
# carry (Dec 9, the upload-drives-everything build): the check
# isn't run, and the page says so where the check would go.
_MISSING_LINES = {
    "GenderLabel": (
        "Gender — the file doesn't include a gender column, "
        "so that check isn't run."),
    "AgeBracket": (
        "Age bracket — the file doesn't include an age "
        "column, so that check isn't run."),
    "RaceLabel": (
        "Race — the file doesn't include a race column, so "
        "that check isn't run."),
}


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
    order. For the built-in frames the data's values are
    exactly the fixed list, so nothing changes there."""
    present = [v for v in fixed if (risk[group_col] == v).any()]
    extras = sorted(
        set(risk[group_col].dropna().unique()) - set(fixed))
    return present + [str(v) for v in extras]


def audit_summary_rows(risk: pd.DataFrame) -> list[dict]:
    """The audit scorecard as data: one row per protected
    characteristic, with the three checks' values and PASS/FLAG
    verdicts. The scorecard table and the page-top takeaway both
    read from here, so they can never disagree.
    """
    rows = []
    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        # --- Disparity ratio (mean predicted risk max/min across groups) ---
        means = [
            risk.loc[risk[group_col] == v, "AttritionProb1Yr"].mean()
            for v in values
            if (risk[group_col] == v).sum() > 0
        ]
        disparity = (max(means) / min(means)) if means else float("nan")
        disparity_status = (
            "Flag" if disparity > DISPARITY_FLAG else "Pass"
        )

        # --- Calibration gap (largest within-tier miscalibration in pp) ---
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

        # --- C-index gap between subgroups ---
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
                "Protected characteristic": label,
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
    """The app-written takeaway at the top of the Fairness Audit tab.

    Template text, computed verdicts — read from the same scorecard
    rows the table below shows: how many of the six checks pass,
    which check is flagged and for which characteristics, and the
    biggest prediction gap behind a calibration flag.
    """
    rows = audit_summary_rows(risk)
    total = len(_CHECK_NAMES) * len(rows)
    flagged = [
        (row["Protected characteristic"], plain)
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "Flag"
    ]
    passed = total - len(flagged)
    char_names = [row["Protected characteristic"].lower()
                  for row in rows]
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
            "the model's predictions treat every group fairly."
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
            head + f" The flags are all on the same check — "
            f"**predictions match reality**, for "
            f"{' and '.join(flag_chars)}: inside a risk group, "
            f"what the model predicted for a group and what "
            f"actually happened are far apart (biggest gap "
            f"{gap:.0f} points). The equal-treatment and "
            f"equal-accuracy checks pass for every characteristic. "
            f"The flag is the audit doing its job — it marks where "
            f"the model's numbers should not be trusted group by "
            f"group."
        )
    listing = "; ".join(
        f"{plain} (for {char.lower()})" for char, plain in flagged)
    return (
        head + f" The flags are on: {listing}. A flag marks where "
        "the model's numbers should not be trusted group by group "
        "until someone has looked closely."
    )


def render_fairness_audit(frames: dict) -> None:
    """Render the Fairness Audit tab."""
    risk = frames["risk"]

    st.markdown(
        "Gender, age and race are never part of a person's "
        "percentage. This page still checks the predictions "
        "group by group, because other facts — pay, job "
        "level, years here — can quietly rebuild group "
        "patterns. The risk groups here are the same High, "
        "Moderate and Low Risk groups as on Why People "
        "Leave and Risk Explorer.")
    st.markdown(
        "This page checks whether the predictions treat "
        "groups fairly. Whether pay itself is fair is "
        "checked in Pay Equity & Compensation Intelligence.")
    present = _present_groupings(risk)
    if not present:
        # An uploaded file with no gender, age or race column:
        # no check can run. Say so, once per characteristic,
        # and stop — the sections below would have nothing to
        # audit.
        for group_col, _values, _label in _missing_groupings(risk):
            st.markdown(_MISSING_LINES[group_col])
        return

    # How this audit works (Dec 9 fix round, G): where the
    # groups come from and what each of the three checks
    # compares, in plain words, before any numbers. The group
    # list names only the columns this data actually carries
    # (all three in the built-in frames).
    _names = [label.lower() for _c, _v, label in present]
    _groups_txt = (", ".join(_names[:-1]) + f" and {_names[-1]}"
                   if len(_names) > 1 else _names[0])
    st.subheader("How this audit works")
    st.markdown(
        f"The groups come from columns in the people data: "
        f"{_groups_txt}. The audit runs three "
        "checks on each one:\n\n"
        "- **Equal treatment** — the model gives every group a "
        "similar average chance of leaving, so no group is "
        "singled out.\n"
        "- **Predictions match reality** — inside each risk "
        "group, what the model predicted for a group matches "
        "the percentage of its people who left voluntarily.\n"
        "- **Equal accuracy** — the model ranks people by risk "
        "just as well for one group as for another."
    )

    st.info(fairness_takeaway(risk))

    _render_audit_summary(risk)

    st.divider()
    _render_parity_section(risk)

    st.divider()
    _render_calibration_section(risk)

    st.divider()
    _render_c_index_section(risk)


# ---------------------------------------------------------------------------
# Audit Summary (the "headline report" view)
# ---------------------------------------------------------------------------

def _render_audit_summary(risk: pd.DataFrame) -> None:
    """Top-of-tab scorecard: one row per protected attribute × three checks.

    Gives a decision-maker a single-screen verdict before they dive into the
    detail sections below.
    """
    st.subheader("Audit summary")
    st.markdown(
        "Each row is one characteristic — gender, age group "
        "or race — with the three checks on it. **Pass** "
        "means inside the usual fairness limit; **Flag** "
        "means someone should look closely before acting on "
        "individual percentages.")
    summary_df = pd.DataFrame(audit_summary_rows(risk))

    # Colour the verdict cells so PASS/FLAG jump out.
    def _colour(val: str) -> str:
        if val == "Flag":
            return "background-color: #FFEBEE; color: #B71C1C; font-weight: 600"
        if val == "Pass":
            return "background-color: #E8F5E9; color: #1B5E20; font-weight: 600"
        return ""

    styled = summary_df.style.map(
        _colour,
        subset=[
            "Unequal treatment",
            "Predictions match reality",
            "Accuracy is equal",
        ],
    )
    st.dataframe(styled, hide_index=True, use_container_width=True)

    # A characteristic the file doesn't carry gets its plain
    # line here, where its row would have gone.
    for group_col, _values, _label in _missing_groupings(risk):
        st.markdown(_MISSING_LINES[group_col])


# ---------------------------------------------------------------------------
# Demographic parity
# ---------------------------------------------------------------------------

def _render_parity_section(risk: pd.DataFrame) -> None:
    """Per-group mean predicted risk, actual attrition rate, and High-Risk share."""
    st.subheader("Does the prediction treat every group alike?")
    st.markdown(
        "The average predicted chance should be similar "
        "across groups. If the highest group's average is "
        "more than 1.25 times the lowest group's, that is "
        "flagged for a closer look.")
    for group_col, _values, label in _present_groupings(risk):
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
        disparity = agg["MeanPredProb"].max() / agg["MeanPredProb"].min()
        verdict = (
            "— flagged, above 1.25 times"
            if disparity > DISPARITY_FLAG
            else "— within the limit")

        group_heading(label)
        st.markdown(
            f"The highest group's average predicted chance "
            f"is {disparity:.2f} times the lowest group's "
            f"{verdict}."
        )

        # Format as strings so we can round to the precision the reader cares
        # about without losing sortability inside a single session.
        display = agg.copy()
        display["ActualAttrRate"] = (
            (display["ActualAttrRate"] * 100).round(1).astype(str) + "%"
        )
        display["MeanPredProb"] = (display["MeanPredProb"] * 100).round(1).astype(str) + "%"
        display["HighRiskRate"] = (
            (display["HighRiskRate"] * 100).round(1).astype(str) + "%"
        )
        display = display.rename(
            columns={
                "n": "People",
                "ActualAttrRate": "Percentage who left voluntarily",
                "MeanPredProb": "Average predicted chance of leaving",
                "HighRiskRate": "Percentage in High Risk group",
            }
        )
        st.dataframe(display, hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibration_data(risk: pd.DataFrame) -> list[dict]:
    """The calibration figures as data, one entry per grouping.

    For every protected group: the share who actually left and
    the model's average predicted chance, within each risk tier
    (High / Moderate / Low), the group's headcount, and the
    largest actual-vs-predicted gap in percentage points. The
    charts and the in-words caption both read from here, and
    the figures tests pin these numbers against the frames
    directly — the same values the old static figure plotted.
    """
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
    """One group's calibration mini-chart (ECharts).

    Actual vs predicted bars for the three risk tiers, on the
    same fixed 0–80% scale the static figure used (an honest
    scale: every group, every grouping, directly comparable).
    Values sit on the bars (D3 skill: direct labels, no
    legend-hunting — the two series are also in the legend and
    the hover tooltip spells out both numbers). The biggest
    gap rides as the chart's subtitle, green under the flag
    line, red over it — the same annotation the static figure
    carried, and the colour never carries the meaning alone:
    the number is printed.
    """
    gap = group["max_gap_pp"]
    flagged = gap > CALIBRATION_GAP_FLAG_PP
    pct_label = js_fn(
        "function (p) { return p.value == null ? '' : "
        "Number(p.value).toFixed(1) + '%'; }")
    return {
        "title": {
            "text": (f"{group['group']} "
                     f"(number of people: {group['n']:,})"),
            "subtext": f"Biggest gap: {gap:.1f} points",
            "left": "center",
            "textStyle": {"fontSize": 13, "color": "#31333F"},
            "subtextStyle": {
                "fontSize": 12,
                "color": "#B71C1C" if flagged else "#1B5E20",
            },
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": js_fn(
                "function (ps) { var out = ps[0].name + ' Risk'; "
                "ps.forEach(function (p) { out += '<br/>' + "
                "p.seriesName + ': ' + Number(p.value).toFixed(1) "
                "+ '%'; }); return out; }"),
        },
        "legend": {
            "data": ["Actual", "Predicted"],
            "bottom": 0,
            "textStyle": {"fontSize": 11},
        },
        "grid": {
            "left": "3%", "right": "4%", "top": 58, "bottom": 46,
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "data": ["High", "Mod.", "Low"],
            "axisLabel": {"fontSize": 11},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "axisLabel": {
                "fontSize": 11,
                "formatter": js_fn(
                    "function (v) { return v + '%'; }"),
            },
            "name": "Percentage who left",
            "nameTextStyle": {"fontSize": 11},
        },
        "series": [
            {
                "name": "Actual",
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
                "name": "Predicted",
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
    """Actual vs predicted attrition rate within each risk tier, per group."""
    st.subheader("Do the predictions match what happened, group by group?")
    st.markdown(
        "Inside each risk group, the predicted chance "
        "should match the percentage who left voluntarily. A "
        "large gap for one group means the percentage "
        "cannot be trusted for that group, even if it looks "
        "right for everyone overall.")
    direction_line(
        "Hover over a bar to find out the percentage who "
        "left voluntarily and the percentage predicted.")
    # Interactive ECharts small multiples (one mini-chart per
    # group value, hover for exact figures, values on the bars)
    # — these replaced static figures, which the reader could
    # neither hover nor question.
    for grouping in calibration_data(risk):
        echarts_multi_html(
            [{"options": _calibration_echarts_options(g)}
             for g in grouping["groups"]],
            chart_height_px=300,
            per_row=min(2, len(grouping["groups"])),
        )
        worst = max(grouping["groups"],
                    key=lambda g: g["max_gap_pp"])
        verdict = (
            "over the 10-point flag line, so this grouping needs "
            "a closer look"
            if worst["max_gap_pp"] > CALIBRATION_GAP_FLAG_PP
            else "under the 10-point flag line")
        st.markdown(
            f"In words — {grouping['label']}: the biggest gap "
            f"between what the model predicted and what actually "
            f"happened is {worst['max_gap_pp']:.1f} points, for "
            f"{worst['group']}, {verdict}."
        )


# ---------------------------------------------------------------------------
# C-index per group
# ---------------------------------------------------------------------------

def _render_c_index_section(risk: pd.DataFrame) -> None:
    """Does the model rank employees equally well for every demographic group?"""
    st.subheader("Is the prediction equally accurate for every group?")
    st.markdown(
        "The accuracy score says how well people are put "
        "in the right order by risk — most likely to leave "
        "voluntarily at the top. Half is guessing; 1.0 is "
        "perfect. A gap bigger than 0.05 between groups "
        "means one group would be missed more often.")
    # Overall C-index as a reference point for the per-group values.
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
            # Require a meaningful sample to report a C-index.
            if len(sub) < 20:
                rows.append(
                    {"Group": gval, "People": len(sub), "Accuracy score": "—", "How well it ranks": "Too few people"}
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
                {"Group": gval, "People": len(sub), "Accuracy score": f"{c:.3f}", "How well it ranks": rating}
            )

        numeric = [float(r["Accuracy score"]) for r in rows if r["Accuracy score"] != "—"]
        gap = (max(numeric) - min(numeric)) if len(numeric) >= 2 else 0.0
        verdict = (
            "— flagged, above 0.05" if gap > C_INDEX_GAP_FLAG
            else "— within the limit")

        group_heading(label)
        st.markdown(
            f"Accuracy score for everyone: {c_all:.3f}. "
            f"Gap between groups: {gap:.3f} {verdict}."
        )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
