"""Fairness Audit tab (Dec 10 evening review, items 25-27).

Gender, age and race are never part of a person's percentage
chance of leaving. This page still checks the predictions
group by group, because other columns in the file can quietly
rebuild group patterns. The top of the page says, in plain
words, who the audit covers, which columns sit behind the
percentage, where the gender, age and race groups come from,
what each of the three checks compares, and how the "times"
numbers, the "points" gaps and the pass/flag limits are
worked out, with a worked example using the actual numbers
on the page.

Wording follows the data on screen: where the file says how
people left, the percentage and the actual leaving included
are voluntary leaving; an uploaded file with no How they
left column is checked on leaving at all. The predicted
chance is always within one year, while actually leaving is
included at any point in the file — that difference in span
is stated wherever a predicted-vs-actual gap is shown. A
check that could not run is labelled Not checked and left
out of the pass/flag counts.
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
    page_intro, sortable_table,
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
        "Gender — the file doesn't include a Gender column, "
        "so that check isn't run."),
    "AgeBracket": (
        "Age group — the file doesn't include an Age "
        "column, so that check isn't run."),
    "RaceLabel": (
        "Race — the file doesn't include a Race column, so "
        "that check isn't run."),
}


_DISPLAY_GROUPS = {
    "Female": "Women",
    "Male": "Men",
    "Young (<35)": "Under 35",
    "Mid (35-49)": "35 to 49",
    "Senior (50+)": "50 and over",
}


_BLANK_LABEL = "Not written in the file"


def _is_blank(value) -> bool:
    return (
        value is None
        or (not isinstance(value, str) and pd.isna(value))
        or str(value).strip().lower() in ("", "nan", "none"))


def _display_group(value) -> str:
    """A group value as printed on the page, in plain words.
    A blank cell is named, never shown as an empty group."""
    if _is_blank(value):
        return _BLANK_LABEL
    return _DISPLAY_GROUPS.get(str(value), str(value))


def _with_blank_groups(risk: pd.DataFrame) -> pd.DataFrame:
    """The risk frame with blank grouping cells gathered
    under one blank value, so people with no gender, age
    group or race written are checked as their own group
    instead of dropping out of the tables. Nobody moves
    between the named groups."""
    out = risk.copy()
    for group_col, _values, _label in _GROUPINGS:
        if group_col in out.columns:
            out[group_col] = out[group_col].map(
                lambda v: "" if _is_blank(v) else v)
    return out


def _infer_voluntary(risk: pd.DataFrame) -> bool:
    """Whether the actual leaving included in this risk frame
    is voluntary leaving, read from the frame itself: a
    voluntary-exit column, or an event column that counts
    fewer people than the Left column, means voluntary."""
    if "VoluntaryExit" in risk.columns:
        return True
    if "EventObserved" in risk.columns and "Attrition" in risk.columns:
        return bool(
            (risk["EventObserved"].astype(float)
             != risk["Attrition"].astype(float)).any())
    return False


def _years_line(df) -> str:
    """The years in this file, named from the Year left
    column — or a plain line saying the file does not say.
    Empty when there is no frame to read years from."""
    if df is None:
        return ""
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


# The columns that can sit behind a person's percentage, in
# plain words. Gender, age and race are never among them.
_COLUMN_WORDS = {
    "OverTime": "Works overtime",
    "MonthlyIncome": "Monthly pay",
    "JobLevel": "Job level",
    "BenefitsCost": "Benefits cost",
}


def _columns_behind(frames: dict, risk: pd.DataFrame,
                    voluntary: bool) -> list[str]:
    """The columns behind each person's percentage, named
    from what this file actually carries: the fair model's
    own columns when the frames carry them, otherwise the
    known percentage columns present in the frame."""
    df = frames.get("df") if frames else None
    names = []
    cox_fair = frames.get("cox_fair") if frames else None
    if cox_fair is not None and len(getattr(cox_fair, "columns", [])):
        names = [c for c in cox_fair.columns
                 if c not in ("SurvivalTime", "EventObserved")]
    if not names:
        source = df if df is not None else risk
        names = [c for c in (
            "OverTime", "MonthlyIncome", "JobLevel",
            "BenefitsCost", "ManagerLeaveRate", "CompaRatio")
            if c in source.columns]
    words = []
    for name in names:
        if name in _COLUMN_WORDS:
            words.append(_COLUMN_WORDS[name])
        elif name == "ManagerLeaveRate":
            left = "left voluntarily" if voluntary else "left"
            words.append(
                "Manager, counted as how many of a person's "
                f"manager's other people {left}")
        elif name == "CompaRatio":
            basis = "job level"
            if df is not None and "JobLevel" not in df.columns:
                basis = "department"
            words.append(
                "Monthly pay compared with typical pay for "
                f"their {basis}, worked out from the "
                "Monthly pay column")
        elif name.startswith("Department_"):
            if "Department" not in words:
                words.append("Department")
        elif name.startswith("JobRole_"):
            if "Job role" not in words:
                words.append("Job role")
        # Anything else is left unnamed rather than guessed
        # at; gender, age and race columns never reach here
        # because the fair model leaves them out.
    return words


def _context(frames: dict, risk: pd.DataFrame) -> dict:
    """How this page should word leaving, for the data on
    screen: uploaded or loaded, and voluntary or leaving at
    all."""
    upload = bool(frames.get("upload_mode")) if frames else False
    if frames and "voluntary_basis" in frames:
        voluntary = bool(frames["voluntary_basis"])
    elif upload:
        voluntary = "VoluntaryExit" in risk.columns
    elif frames and "df" in frames:
        voluntary = True
    else:
        voluntary = _infer_voluntary(risk)
    return {
        "upload": upload,
        "voluntary": voluntary,
        "years_line": _years_line(
            frames.get("df") if frames else None),
        "columns_behind": _columns_behind(frames, risk, voluntary),
    }


def _left_words(voluntary: bool) -> str:
    return "left voluntarily" if voluntary else "left"


def _leaving_words(voluntary: bool) -> str:
    return "leaving voluntarily" if voluntary else "leaving"


def _span_words(voluntary: bool) -> str:
    """The span difference behind every predicted-vs-actual
    gap on this page, stated plainly."""
    return (
        "The predicted chance is a chance of "
        f"{_leaving_words(voluntary)} within one year. "
        f"The percentage who actually "
        f"{_left_words(voluntary)} is worked out at any "
        "point in the file, over a longer span than one "
        "year. So a gap between the two is a prompt to "
        "look closer, not proof on its own that the "
        "percentages are wrong for that group.")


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
        set(risk[group_col].dropna().unique()) - set(fixed),
        key=lambda v: (_is_blank(v), str(v)))
    return present + [str(v) for v in extras]


def _accuracy_values(risk: pd.DataFrame, group_col: str,
                     values: list[str]) -> dict:
    """Each group's accuracy score, or None where the score
    could not be worked out: fewer than 20 people in the
    group, or no score the working out can produce. The score
    itself is worked out exactly as before."""
    out = {}
    for v in values:
        sub = risk[risk[group_col] == v]
        if len(sub) < 20:
            out[v] = None
            continue
        try:
            c = float(concordance_index(
                sub["SurvivalTime"].to_numpy(),
                -sub["CoxHazardScore"].to_numpy(),
                sub["EventObserved"].to_numpy(),
            ))
        except Exception:
            c = float("nan")
        out[v] = c if c == c else None
    return out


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
       of leaving within one year (voluntarily, where the
       file says how people left); the highest group's
       average divided by the lowest group's. Flagged above
       1.25 times.
    2. Predictions match reality — inside each risk group,
       the percentage who actually left at any point in the
       file against the average predicted chance of leaving
       within one year; the biggest difference, in
       percentage points. Flagged above 10 points.
    3. Equal accuracy — how well people are put in the right
       order by risk within each group (0.5 is guessing, 1.0
       is perfect); the gap between the best and worst group.
       Flagged above 0.05.

    A check that could not run — too few groups to compare,
    no risk-group figures to compare, or fewer than two
    groups with an accuracy score — is labelled Not checked,
    with no value claimed for it.
    """
    risk = _with_blank_groups(risk)
    rows = []
    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        # --- Highest average predicted chance / lowest ---
        means = [
            float(risk.loc[risk[group_col] == v,
                           "AttritionProb1Yr"].mean())
            for v in values
            if (risk[group_col] == v).sum() > 0
        ]
        means = [m for m in means if m == m]
        if len(means) >= 2 and min(means) > 0:
            disparity = max(means) / min(means)
            disparity_text = f"{disparity:.2f} times"
            disparity_status = (
                "Flag" if disparity > DISPARITY_FLAG else "Pass")
        else:
            disparity_text = "Not checked"
            disparity_status = "Not checked"

        # --- Biggest predicted-vs-actual gap inside a risk group ---
        max_gap = None
        for v in values:
            sub = risk[risk[group_col] == v]
            for tier in _TIER_ORDER:
                t = sub[sub["RiskTier"] == tier]
                if t.empty:
                    continue
                gap = abs(
                    t[_actual_col(risk)].mean()
                    - t["AttritionProb1Yr"].mean()) * 100
                if gap == gap:
                    max_gap = (gap if max_gap is None
                               else max(max_gap, gap))
        if max_gap is None:
            gap_text = "Not checked"
            calibration_status = "Not checked"
        else:
            gap_text = f"{max_gap:.1f} points"
            calibration_status = (
                "Flag" if max_gap > CALIBRATION_GAP_FLAG_PP
                else "Pass")

        # --- Accuracy-score gap between groups ---
        c_values = [c for c in _accuracy_values(
            risk, group_col, values).values() if c is not None]
        if len(c_values) >= 2:
            c_gap = max(c_values) - min(c_values)
            c_text = f"{c_gap:.3f}"
            c_status = (
                "Flag" if c_gap > C_INDEX_GAP_FLAG else "Pass")
        else:
            c_text = "Not checked"
            c_status = "Not checked"

        rows.append(
            {
                "Group checked": label,
                "Highest average compared with lowest": disparity_text,
                "Unequal treatment": disparity_status,
                "Biggest prediction gap": gap_text,
                "Predictions match reality": calibration_status,
                "Accuracy gap": c_text,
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


def fairness_takeaway(risk: pd.DataFrame,
                      voluntary: bool | None = None) -> str:
    """The app-written takeaway at the top of the Fairness
    Audit tab: how many checks pass, which are flagged, which
    could not run, and what a flag means for using the
    percentages — read from the same scorecard rows the
    table below shows. Pass means inside this page's flag
    line, never proof on its own."""
    if voluntary is None:
        voluntary = _infer_voluntary(risk)
    rows = audit_summary_rows(risk)
    total = len(_CHECK_NAMES) * len(rows)
    flagged = [
        (row["Group checked"], plain)
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "Flag"
    ]
    not_checked = [
        (row["Group checked"], plain)
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "Not checked"
    ]
    passed = total - len(flagged) - len(not_checked)
    char_names = [row["Group checked"].lower() for row in rows]
    if len(char_names) > 1:
        chars_txt = (", ".join(char_names[:-1])
                     + f" and {char_names[-1]}")
    else:
        chars_txt = char_names[0] if char_names else ""
    counts = [f"{passed} pass"]
    if flagged:
        counts.append(
            f"{len(flagged)} "
            f"{'is' if len(flagged) == 1 else 'are'} flagged")
    if not_checked:
        counts.append(
            f"{len(not_checked)} "
            f"{'was' if len(not_checked) == 1 else 'were'} "
            "not checked, because that check could not run "
            "on this file")
    if len(counts) > 1:
        counts_txt = ", ".join(counts[:-1]) + f" and {counts[-1]}"
    else:
        counts_txt = counts[0]
    head = (
        f"Of the {total} checks below — three each for "
        f"{chars_txt} — {counts_txt}.")
    pass_words = (
        "Pass means inside this page's flag line. It is "
        "not proof on its own that the percentages treat "
        "every group fairly.")
    if not flagged:
        pieces = [head]
        if passed:
            pieces.append(
                "No check that ran is flagged: every "
                "average predicted chance, every "
                "predicted-vs-actual gap and every accuracy "
                "gap that could be worked out sits inside its "
                "flag line.")
        pieces.append(pass_words)
        return "\n\n".join(pieces)
    pieces = [head]
    flag_checks = sorted({plain for _, plain in flagged})
    flag_chars = sorted({char.lower() for char, _ in flagged})
    if len(flag_checks) == 1 and flag_checks[0] == (
            "predictions match reality"):
        gaps = [
            float(row["Biggest prediction gap"].split()[0])
            for row in rows
            if row["Biggest prediction gap"] != "Not checked"
        ]
        gap = max(gaps) if gaps else 0.0
        pieces.append(
            f"Every flag is on the same check — "
            f"**predictions match reality**, for "
            f"{' and '.join(flag_chars)}.")
        pieces.append(
            f"Inside a risk group, a group's average "
            f"predicted chance of {_leaving_words(voluntary)} "
            f"within one year and the percentage who "
            f"actually {_left_words(voluntary)} are far "
            f"apart. The biggest gap is {gap:.1f} "
            "percentage points. The detail is in the "
            "charts further down.")
        pieces.append(_span_words(voluntary))
        pieces.append(
            "The other checks that ran pass for every "
            "group: no group's average predicted chance is "
            "singled out as far above another group's, and "
            "people are put in the right order by risk "
            "about equally well for every group.")
    else:
        listing = "; ".join(
            f"{plain} (for {char.lower()})"
            for char, plain in flagged)
        pieces.append(f"The flags are on: {listing}.")
        if "equal treatment" in flag_checks:
            pieces.append(
                "An equal-treatment flag means one group's "
                "average predicted chance of "
                f"{_leaving_words(voluntary)} within one "
                "year is far above another group's average.")
        if "predictions match reality" in flag_checks:
            pieces.append(
                "A predictions-match-reality flag means "
                "that inside a risk group, a group's "
                "average predicted chance and the "
                f"percentage who actually "
                f"{_left_words(voluntary)} are far apart.")
            pieces.append(_span_words(voluntary))
        if "equal accuracy" in flag_checks:
            pieces.append(
                "An equal-accuracy flag means people are "
                "put in the right order by risk noticeably "
                "better for one group than for another.")
        pieces.append(
            "The tables below show the numbers behind "
            "each flag.")
    pieces.append(
        "A flag is the audit doing its job. It marks "
        "where a group's percentages should not be taken "
        "at face value until someone has looked closely. "
        "It is not proof on its own that the percentages "
        "are unfair.")
    pieces.append(pass_words)
    return "\n\n".join(pieces)


def _worked_example(risk: pd.DataFrame,
                    voluntary: bool | None = None) -> str:
    """A worked example in plain words, using this page's
    actual numbers, so "times" and "points" are never just
    labels. The groups and their averages are named."""
    if voluntary is None:
        voluntary = _infer_voluntary(risk)
    risk = _with_blank_groups(risk)
    pieces = ["**A worked example, from the numbers below.**"]
    # The first grouping whose equal-treatment check ran,
    # with the highest and lowest groups named.
    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        means = {
            v: float(risk.loc[risk[group_col] == v,
                              "AttritionProb1Yr"].mean()) * 100
            for v in values
            if (risk[group_col] == v).sum() > 0
        }
        means = {v: m for v, m in means.items() if m == m}
        if len(means) < 2 or min(means.values()) <= 0:
            continue
        high_group = max(means, key=means.get)
        low_group = min(means, key=means.get)
        times = means[high_group] / means[low_group]
        pct_higher = (times - 1) * 100
        pieces.append(
            f"For {label.lower()}, the highest average "
            f"predicted chance of {_leaving_words(voluntary)} "
            f"within one year is for "
            f"{_display_group(high_group)}: "
            f"{means[high_group]:.1f}%.")
        pieces.append(
            f"The lowest average predicted chance is for "
            f"{_display_group(low_group)}: "
            f"{means[low_group]:.1f}%.")
        pieces.append(
            f"{means[high_group]:.1f}% divided by "
            f"{means[low_group]:.1f}% is {times:.2f} "
            f"times — about {pct_higher:.1f}% higher, not "
            f"{times:.2f} percentage points higher.")
        pieces.append(
            f"The flag line is {DISPARITY_FLAG:.2f} times: "
            "a highest average more than 25% above the "
            "lowest average gets flagged.")
        break
    # The single biggest predicted-vs-actual gap on the page,
    # with the two percentages and the people behind it.
    worst = None
    for grouping in calibration_data(risk):
        for g in grouping["groups"]:
            for tier, actual, predicted, count in zip(
                    _TIER_ORDER, g["actual"], g["predicted"],
                    g["counts"]):
                if actual is None or predicted is None:
                    continue
                gap = abs(actual - predicted)
                if worst is None or gap > worst[0]:
                    worst = (gap, grouping["label"], g["group"],
                             tier, actual, predicted, count)
    if worst is not None:
        gap, label, group, tier, actual, predicted, count = worst
        pieces.append(
            f"The biggest \"points\" gap on the page is for "
            f"{_display_group(group)} ({label.lower()}) in "
            f"the {tier} group, worked out from {count:,} "
            f"{'person' if count == 1 else 'people'} in "
            "that group and risk group.")
        pieces.append(
            f"{actual:.1f}% actually "
            f"{_left_words(voluntary)}, against an average "
            f"predicted chance of {predicted:.1f}%.")
        pieces.append(
            f"That is a difference of {gap:.1f} percentage "
            f"points, written as \"{gap:.1f} points\". The "
            f"flag line there is "
            f"{CALIBRATION_GAP_FLAG_PP:.1f} points.")
        pieces.append(_span_words(voluntary))
    if len(pieces) == 1:
        return ""
    return "\n\n".join(pieces)


def render_fairness_audit(frames: dict) -> None:
    """Render the Fairness Audit tab."""
    risk = _with_blank_groups(frames["risk"])
    context = _context(frames, risk)
    voluntary = context["voluntary"]
    upload = context["upload"]
    present = _present_groupings(risk)
    missing = _missing_groupings(risk)

    page_intro(
        "Gender, age and race are never part of a "
        f"person's percentage chance of "
        f"{_leaving_words(voluntary)} within one year.")
    intro_pieces = []
    if context["years_line"]:
        intro_pieces.append(context["years_line"])
    intro_pieces += [
        "This page checks, group by group, that the "
        "prediction does not treat any group unfairly: "
        "for each group it compares the predicted "
        "chance of leaving with how many people in "
        "that group actually left.",
        "Other columns in the file can quietly rebuild "
        "group patterns, even when gender, age and race "
        "themselves are left out.",
        "A percentage that looks fair for everyone "
        "together can still be wrong for one group.",
    ]
    st.markdown("\n\n".join(intro_pieces))
    if not present:
        # An uploaded file with no gender, age or race column:
        # no check can run. Say so, once per grouping, and stop.
        for group_col, _values, _label in missing:
            st.markdown(_MISSING_LINES[group_col])
        return

    # How this audit works: who is checked, which columns sit
    # behind the percentage, where the groups come from, what
    # each check compares, and how the numbers and the
    # pass/flag limits are worked out — before any table.
    st.subheader("How this audit works")

    who_pieces = [
        "**Who is checked.**",
        f"The audit covers everyone in the file — all "
        f"{len(risk):,} people, one row per person, "
        "including people who have already left.",
        "It uses each person's percentage chance of "
        f"{_leaving_words(voluntary)} within one year.",
        f"It uses whether they actually "
        f"{_left_words(voluntary)}.",
        "It uses their years here, from the Years at "
        "company column in the file.",
    ]
    if upload and voluntary:
        who_pieces.append(
            "How they left comes from the How they left "
            "column in the file. A person who left with "
            "that cell blank is worked out as not having "
            "left voluntarily, because the file does not "
            "say they decided to go.")
    elif upload:
        who_pieces.append(
            "This file has no How they left column, so "
            "leaving here means leaving at all: the "
            "percentage is a chance of leaving within "
            "one year, and actually leaving is worked out "
            "from the Left column in the file.")
    st.markdown("\n\n".join(who_pieces))

    behind = context["columns_behind"]
    behind_pieces = ["**Columns behind the percentage.**"]
    if behind:
        listed = "; ".join(behind)
        behind_pieces.append(
            "The columns behind each person's percentage "
            f"in this file are: {listed}.")
    else:
        behind_pieces.append(
            "The percentage is worked out from columns in "
            "each person's row in the file.")
    behind_pieces.append(
        "Gender, age and race are never among those "
        "columns. They are only used on this page to "
        "check the percentages group by group.")
    st.markdown("\n\n".join(behind_pieces))

    source_pieces = ["**Where the groups come from.**"]
    for group_col, _values, _label in present:
        if group_col == "GenderLabel":
            source_pieces.append(
                "Gender comes from the Gender column in "
                "the file: women and men, and any other "
                "words written there keep their own group, "
                "as written.")
            if upload:
                source_pieces.append(
                    "People with no gender written are "
                    f"grouped as \"{_BLANK_LABEL}\".")
        elif group_col == "AgeBracket":
            source_pieces.append(
                "Age group is worked out from the Age "
                "column in the file, grouped as under 35, "
                "35 to 49, and 50 and over.")
            if upload:
                source_pieces.append(
                    "Where Age was blank for someone, the "
                    "middle age in the file was used for "
                    "them, so they sit in the age group "
                    "that middle age falls in.")
        elif group_col == "RaceLabel":
            source_pieces.append(
                "Race comes from the Race column in the "
                "file, using the groups exactly as they "
                "are written there.")
            if upload:
                source_pieces.append(
                    "People with no race written are "
                    f"grouped as \"{_BLANK_LABEL}\".")
    for group_col, _values, _label in missing:
        source_pieces.append(_MISSING_LINES[group_col])
    st.markdown("\n\n".join(source_pieces))

    st.markdown("\n\n".join([
        "**Risk groups.**",
        "The risk groups used below are the same High, "
        "Moderate and Low Risk groups as on Risk "
        "Explorer.",
        "They come from each person's percentage alone.",
        f"**High Risk** is a percentage chance of "
        f"{_leaving_words(voluntary)} within one year "
        f"above {_HIGH_PCT}%.",
        f"**Moderate Risk** is above {_MOD_PCT}% up to "
        f"{_HIGH_PCT}%.",
        f"**Low Risk** is at or below {_MOD_PCT}%.",
        "Gender, age and race play no part in putting "
        "anyone in a risk group.",
    ]))

    st.markdown("\n\n".join([
        "**The three checks.**",
        "Three checks are run for each grouping.",
        "- **Equal treatment** — is any group singled "
        "out? Each group's average predicted chance of "
        f"{_leaving_words(voluntary)} within one year "
        "is worked out. The highest group's average is "
        "divided by the lowest group's average, giving "
        "a \"times\" number. "
        f"**Flag** if it is above {DISPARITY_FLAG:.2f} "
        "times, **Pass** otherwise.",
        "- **Predictions match reality** — inside each "
        "risk group, does a group's average predicted "
        "chance match the percentage who actually "
        f"{_left_words(voluntary)}? The biggest "
        "difference for the grouping, in percentage "
        "points (\"points\"), is the number shown. "
        f"**Flag** if it is above "
        f"{CALIBRATION_GAP_FLAG_PP:.1f} points.",
        _span_words(voluntary),
        "- **Equal accuracy** — are people put in the "
        "right order by risk equally well for every "
        "group? Each group with at least 20 people gets "
        "an accuracy score, on a scale where 0.5 is "
        "guessing and 1.0 is perfect. The gap between "
        "the best and worst group is shown. **Flag** "
        f"if the gap is above {C_INDEX_GAP_FLAG:.2f}.",
    ]))

    st.markdown("\n\n".join([
        "**Flag lines.**",
        "Those flag lines are the lines this page uses "
        "to decide when someone should look closer.",
        "They are a prompt to look, not a legal test.",
        "**Pass** means inside the flag line. It is not "
        "proof on its own that the percentages treat "
        "every group fairly.",
        "**Flag** means outside the flag line. It is "
        "not proof on its own that the percentages are "
        "unfair.",
        "**Not checked** means that check could not run "
        "on this file. It is left out of the pass and "
        "flag counts.",
    ]))

    example = _worked_example(risk, voluntary)
    if example:
        st.markdown(example)
    st.markdown(
        "This page checks whether the predictions treat "
        "groups fairly.\n\n"
        "Whether pay itself is fair is checked in Pay "
        "Equity & Compensation Intelligence.")

    st.info(fairness_takeaway(risk, voluntary))

    _render_audit_summary(risk, context)
    _render_parity_section(risk, context)
    _render_calibration_section(risk, context)
    _render_c_index_section(risk, context)


# ---------------------------------------------------------------------------
# Audit Summary (the "headline report" view)
# ---------------------------------------------------------------------------

# What the summary table's headings say on the page, units
# included. The scorecard's internal column names stay as
# they were (the Ask Chat answer reads them); only the
# printed headings change.
_SUMMARY_HEADINGS = {
    "Group checked": "Group checked",
    "Highest average compared with lowest":
        "Highest average predicted chance compared with "
        "lowest (times)",
    "Unequal treatment": "Treats groups alike?",
    "Biggest prediction gap":
        "Biggest predicted-vs-actual gap (percentage points)",
    "Predictions match reality": "Predictions match reality?",
    "Accuracy gap":
        "Accuracy gap (score, where 0.5 is guessing and "
        "1.0 is perfect)",
    "Accuracy is equal": "Equally accurate?",
}


def _render_audit_summary(risk: pd.DataFrame,
                          context: dict) -> None:
    """Top-of-page scorecard: one row per grouping, the three
    checks side by side, every column fully visible."""
    voluntary = context["voluntary"]
    st.subheader("Audit summary")
    st.markdown("\n\n".join([
        "Each row is one grouping — gender, age group or "
        "race, from the columns in the file.",
        "Each row carries the three checks, in the same "
        "order as \"How this audit works\" above.",
        f"The average predicted chance is a chance of "
        f"{_leaving_words(voluntary)} within one year.",
        "**Pass** means inside this page's flag line, "
        "not proof on its own that the percentages are "
        "fair.",
        "**Flag** means someone should look closely "
        "before acting on individual percentages for "
        "that group.",
        "**Not checked** means that check could not run "
        "on this file.",
        _span_words(voluntary),
        "The tables further down show the numbers behind "
        "each row.",
    ]))
    summary_df = pd.DataFrame(audit_summary_rows(risk))[
        list(_SUMMARY_HEADINGS)].rename(columns=_SUMMARY_HEADINGS)
    sortable_table(summary_df)

    # A grouping the file doesn't carry gets its plain line
    # here, where its row would have gone.
    for group_col, _values, _label in _missing_groupings(risk):
        st.markdown(_MISSING_LINES[group_col])


# ---------------------------------------------------------------------------
# Equal treatment, group by group
# ---------------------------------------------------------------------------

def _render_parity_section(risk: pd.DataFrame,
                           context: dict) -> None:
    """Per-group average predicted chance, percentage who
    left, and share in the High Risk group."""
    voluntary = context["voluntary"]
    actual_heading = (
        f"Percentage who {_left_words(voluntary)} at any "
        "point in the file")
    predicted_heading = (
        f"Average predicted chance of "
        f"{_leaving_words(voluntary)} within one year")
    st.subheader("Does the prediction treat every group alike?")
    st.markdown("\n\n".join([
        "One table for each grouping, one row for each "
        "group in it.",
        "**People** is how many people in the file are "
        "in the group, one row per person, including "
        "people who have already left.",
        f"**{actual_heading}** is worked out from the "
        "file."
        + (" **Left voluntarily** and **left "
           "involuntarily** are the counts behind it, "
           "split by how people left, and the "
           "involuntary percentage beside them is that "
           "count divided by everyone in the group."
           if voluntary else
           " This file has no How they left column, "
           "so leavers cannot be split into voluntary "
           "and involuntary here."),
        f"**{predicted_heading}** is the average of "
        "each person's percentage chance of "
        f"{_leaving_words(voluntary)} within one year.",
        "**Percentage in High Risk group** is the share "
        f"of the group whose percentage is above "
        f"{_HIGH_PCT}%.",
        _span_words(voluntary),
        "The average predicted chance should be similar "
        "across groups.",
        f"If the highest group's average is more than "
        f"{DISPARITY_FLAG:.2f} times the lowest group's, "
        "that is flagged for a closer look.",
    ]))
    _has_kind = voluntary and (
        ("LeftKind" in risk.columns and bool(
            ((risk["Attrition"] == 1)
             & (risk["LeftKind"].astype(str) != "")).any()))
        or int(risk["Attrition"].sum())
        > int(risk[_actual_col(risk)].sum()))
    _work = risk.copy()
    _work["_vol"] = _work[_actual_col(risk)].astype(float)
    if "LeftKind" in risk.columns and _has_kind:
        _work["_invol"] = (
            (_work["Attrition"] == 1)
            & (_work["LeftKind"] == "Involuntary")
        ).astype(float)
    else:
        _work["_invol"] = (
            _work["Attrition"].astype(float) - _work["_vol"])
    for group_col, fixed_values, label in _present_groupings(risk):
        agg = (
            _work.groupby(group_col)
            .agg(
                n=("Attrition", "size"),
                ActualAttrRate=("_vol", "mean"),
                vol_left=("_vol", "sum"),
                invol_rate=("_invol", "mean"),
                invol_left=("_invol", "sum"),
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
        group_heading(label)
        means = agg.set_index(group_col)["MeanPredProb"]
        means = means[means.notna()]
        if len(means) >= 2 and float(means.min()) > 0:
            disparity = float(means.max() / means.min())
            high_group = means.idxmax()
            low_group = means.idxmin()
            verdict = (
                f"flagged, above {DISPARITY_FLAG:.2f} times"
                if disparity > DISPARITY_FLAG
                else f"within the {DISPARITY_FLAG:.2f}-times "
                     "flag line")
            st.markdown("\n\n".join([
                f"The highest average predicted chance is "
                f"for {_display_group(high_group)}: "
                f"{float(means.max()) * 100:.1f}%.",
                f"The lowest average predicted chance is "
                f"for {_display_group(low_group)}: "
                f"{float(means.min()) * 100:.1f}%.",
                f"The highest is {disparity:.2f} times "
                f"the lowest — {verdict}.",
            ]))
        else:
            st.markdown(
                "Not checked: this file does not carry "
                "enough groups with an average predicted "
                "chance to compare a highest against a "
                "lowest.")
        display = pd.DataFrame({
            label: agg[group_col].map(_display_group),
            "People": agg["n"].astype(int),
            **({
                "Left voluntarily":
                    agg["vol_left"].astype(int),
                "Left involuntarily":
                    agg["invol_left"].astype(int),
            } if _has_kind else {}),
            actual_heading: agg["ActualAttrRate"] * 100,
            **({
                "Percentage who left involuntarily at "
                "any point in the file":
                    agg["invol_rate"] * 100,
            } if _has_kind else {}),
            predicted_heading: agg["MeanPredProb"] * 100,
            "Percentage in High Risk group":
                agg["HighRiskRate"] * 100,
        })
        sortable_table(display)


# ---------------------------------------------------------------------------
# Predictions match reality, group by group
# ---------------------------------------------------------------------------

def calibration_data(risk: pd.DataFrame) -> list[dict]:
    """The predicted-vs-actual figures as data, one entry per
    grouping: for every group, the percentage who actually
    left at any point in the file and the average predicted
    chance of leaving within one year, inside each risk
    group, the people included in each risk group, and the
    largest gap in percentage points. A risk group with no
    people in it carries no percentage at all — never 0%."""
    risk = _with_blank_groups(risk)
    out = []
    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        groups = []
        for gval in values:
            sub = risk[risk[group_col] == gval]
            actual, predicted, counts = [], [], []
            for tier in _TIER_ORDER:
                t = sub[sub["RiskTier"] == tier]
                counts.append(int(len(t)))
                if t.empty:
                    actual.append(None)
                    predicted.append(None)
                else:
                    actual.append(float(t[_actual_col(risk)].mean()) * 100)
                    predicted.append(
                        float(t["AttritionProb1Yr"].mean()) * 100)
            gaps = [abs(a - p) for a, p in zip(actual, predicted)
                    if a is not None and p is not None]
            groups.append({
                "group": str(gval),
                "n": int(len(sub)),
                "actual": actual,
                "predicted": predicted,
                "counts": counts,
                "max_gap_pp": float(max(gaps)) if gaps else None,
            })
        out.append({"label": label, "groups": groups})
    return out


def _calibration_echarts_options(group: dict,
                                 voluntary: bool = True) -> dict:
    """One group's predicted-vs-actual mini-chart.

    Actually-left vs average-predicted-chance bars for the
    three risk groups, on the same fixed 0-100% scale for
    every group so they can be compared directly. Values sit
    on the bars; the biggest gap is printed under the title
    with the flag line named, so the meaning never rests on
    colour alone. A risk group with no people draws no bar
    and says so on hover, with the people included named."""
    gap = group["max_gap_pp"]
    flagged = gap is not None and gap > CALIBRATION_GAP_FLAG_PP
    group_name = _display_group(group["group"])
    actual_name = f"Actually {_left_words(voluntary)}"
    predicted_name = (
        f"Average predicted chance of "
        f"{_leaving_words(voluntary)} within one year")
    if gap is None:
        subtext = "Not checked — no risk-group figures to compare"
    else:
        subtext = (
            f"Biggest gap: {gap:.1f} percentage points"
            + (f" — over the {CALIBRATION_GAP_FLAG_PP:.1f}-point "
               "flag line" if flagged else
               f" — under the {CALIBRATION_GAP_FLAG_PP:.1f}-point "
               "flag line"))
    counts_js = "[" + ", ".join(
        str(int(c)) for c in group["counts"]) + "]"
    pct_label = js_fn(
        "function (p) { return p.value == null ? '' : "
        "Number(p.value).toFixed(1) + '%'; }")
    return {
        "title": {
            "text": (f"{group_name} "
                     f"({group['n']:,} people)"),
            "subtext": subtext,
            "left": "center",
            "textStyle": {"fontSize": 13, "color": "#31333F"},
            "subtextStyle": {"fontSize": 12, "color": "#31333F"},
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": js_fn(
                "function (ps) { var counts = " + counts_js + "; "
                "var idx = ['High', 'Moderate', 'Low']"
                ".indexOf(ps[0].name); "
                "var out = '" + group_name.replace("'", "\\'") +
                ", ' + ps[0].name + ' Risk group: ' + "
                "counts[idx] + (counts[idx] == 1 ? ' person' "
                ": ' people') + ' included'; "
                "if (counts[idx] == 0) { return out + "
                "'<br/>No people in this risk group, so "
                "there is no percentage to show.'; } "
                "ps.forEach(function (p) { out += '<br/>' + "
                "p.seriesName + ': ' + (p.value == null ? "
                "'no people' : Number(p.value).toFixed(1) "
                "+ '%'); }); return out; }"),
        },
        "legend": {
            "data": [actual_name, predicted_name],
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
            "name": "Percentage",
            "nameTextStyle": {"fontSize": 11, "color": "#31333F"},
        },
        "series": [
            {
                "name": actual_name,
                "type": "bar",
                "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
                "data": [None if v is None else round(v, 1)
                         for v in group["actual"]],
                "itemStyle": {"color": PALETTE[0]},
                "label": {
                    "show": True, "position": "top",
                    "fontSize": 10, "color": "#31333F",
                    "formatter": pct_label,
                },
            },
            {
                "name": predicted_name,
                "type": "bar",
                "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
                "data": [None if v is None else round(v, 1)
                         for v in group["predicted"]],
                "itemStyle": {"color": "#607D8B"},
                "label": {
                    "show": True, "position": "top",
                    "fontSize": 10, "color": "#31333F",
                    "formatter": pct_label,
                },
            },
        ],
    }


def _render_calibration_section(risk: pd.DataFrame,
                                context: dict) -> None:
    """Actual vs predicted, inside each risk group, per group."""
    voluntary = context["voluntary"]
    st.subheader("Do the predictions match what happened, group by group?")
    st.markdown("\n\n".join([
        "Each small chart is one group from the file. "
        "The grouping is named above its charts.",
        "Inside each chart are the three risk groups.",
        f"High Risk is a predicted chance above "
        f"{_HIGH_PCT}%.",
        f"Moderate Risk is above {_MOD_PCT}% up to "
        f"{_HIGH_PCT}%.",
        f"Low Risk is at or below {_MOD_PCT}%.",
        "For each risk group, one bar is the percentage "
        f"who actually {_left_words(voluntary)} at any "
        "point in the file, from the rows in the file.",
        "The other bar is that risk group's average "
        f"predicted chance of {_leaving_words(voluntary)} "
        "within one year.",
        _span_words(voluntary),
        "The two bars should be close. A large gap for "
        "one group means the percentage cannot be "
        "trusted for that group at face value, even if "
        "it looks right for everyone together.",
        "The gap is measured in percentage points. Over "
        f"{CALIBRATION_GAP_FLAG_PP:.1f} points is flagged.",
        "A risk group with no people in it has no bar, "
        "because there is no percentage to show.",
    ]))
    for grouping in calibration_data(risk):
        group_heading(grouping["label"])
        direction_line(
            "Hover over a bar to find out the percentage "
            f"who actually {_left_words(voluntary)}, the "
            "average predicted chance, and how many "
            "people in that group and risk group were "
            "included.")
        echarts_multi_html(
            [{"options": _calibration_echarts_options(g, voluntary)}
             for g in grouping["groups"]],
            chart_height_px=280,
            per_row=min(2, len(grouping["groups"])),
        )
        checked = [g for g in grouping["groups"]
                   if g["max_gap_pp"] is not None]
        if not checked:
            st.markdown(
                f"In words — {grouping['label']}: not "
                "checked. There are no risk-group figures "
                "to compare in this file.")
            continue
        worst = max(checked, key=lambda g: g["max_gap_pp"])
        worst_tier = max(
            (i for i, (a, p) in enumerate(
                zip(worst["actual"], worst["predicted"]))
             if a is not None and p is not None),
            key=lambda i: abs(worst["actual"][i]
                              - worst["predicted"][i]))
        verdict = (
            f"over the {CALIBRATION_GAP_FLAG_PP:.1f}-point "
            "flag line, so this grouping needs a closer "
            "look"
            if worst["max_gap_pp"] > CALIBRATION_GAP_FLAG_PP
            else f"under the {CALIBRATION_GAP_FLAG_PP:.1f}-point "
                 "flag line")
        st.markdown("\n\n".join([
            f"In words — {grouping['label']}: the biggest "
            "gap between the average predicted chance and "
            f"what actually happened is "
            f"{worst['max_gap_pp']:.1f} percentage points.",
            f"It is for {_display_group(worst['group'])} "
            f"in the {_TIER_ORDER[worst_tier]} group, "
            f"worked out from "
            f"{worst['counts'][worst_tier]:,} "
            f"{'person' if worst['counts'][worst_tier] == 1 else 'people'}.",
            f"That gap is {verdict}.",
            _span_words(voluntary),
        ]))


# ---------------------------------------------------------------------------
# Equal accuracy, group by group
# ---------------------------------------------------------------------------

def _render_c_index_section(risk: pd.DataFrame,
                            context: dict) -> None:
    """Are people put in the right order by risk equally well
    for every group?"""
    voluntary = context["voluntary"]
    st.subheader("Is the prediction equally accurate for every group?")
    st.markdown("\n\n".join([
        "The accuracy score says how well people are "
        "put in the right order by risk.",
        "In plain terms, take pairs of people in the "
        f"file where one {_left_words(voluntary)} sooner "
        "than the other. The score asks how often the "
        "person who left sooner was the one given the "
        "higher percentage.",
        "The score is about pairs of people. The "
        "\"People\" column in each table is people in "
        "the group, not pairs.",
        "The scale runs from 0.5 to 1.0. Half (0.5) is "
        "guessing. 1.0 is perfect: every pair in the "
        "right order.",
        "The words in the tables mean: **Very well** is "
        "a score of 0.80 or above. **Well** is 0.70 to "
        "below 0.80. **Fairly well** is 0.60 to below "
        "0.70. **Poorly** is below 0.60.",
        "A group needs at least 20 people in the file "
        "before its score is worked out. A smaller "
        "group is shown as not checked, because too "
        "few people would make the score jump around.",
        "One table for each grouping, one row for each "
        "group in it, with how many people the score is "
        "worked out from.",
        f"A gap bigger than {C_INDEX_GAP_FLAG:.2f} "
        "between the best and worst group in a grouping "
        "is flagged, because people in the worse-scored "
        "group would be missed more often.",
        "If fewer than two groups in a grouping have a "
        "score, that gap is not checked.",
    ]))
    # Overall accuracy score as a reference point, stated
    # once, with the people it is worked out from.
    try:
        c_all = float(concordance_index(
            risk["SurvivalTime"].to_numpy(),
            -risk["CoxHazardScore"].to_numpy(),
            risk["EventObserved"].to_numpy(),
        ))
    except Exception:
        c_all = float("nan")
    if c_all == c_all:
        st.markdown(
            f"Accuracy score for everyone: {c_all:.3f}, "
            f"worked out from pairs of the {len(risk):,} "
            "people in the file, on the scale where 0.5 "
            "is guessing and 1.0 is perfect.")
    else:
        st.markdown(
            "Accuracy score for everyone: not checked. "
            "This file does not carry enough pairs to "
            "work it out.")

    for group_col, fixed_values, label in _present_groupings(risk):
        values = _group_values(risk, group_col, fixed_values)
        scores = _accuracy_values(risk, group_col, values)
        rows = []
        for gval in values:
            sub = risk[risk[group_col] == gval]
            c = scores[gval]
            if c is None:
                rows.append(
                    {label: _display_group(gval),
                     "People": int(len(sub)),
                     "Accuracy score": "Not checked",
                     "How well it ranks": (
                         "Too few people to tell "
                         "(under 20)"
                         if len(sub) < 20 else
                         "Not checked")}
                )
                continue
            rating = (
                "Very well" if c >= 0.80
                else "Well" if c >= 0.70
                else "Fairly well" if c >= 0.60
                else "Poorly")
            rows.append(
                {label: _display_group(gval),
                 "People": int(len(sub)),
                 "Accuracy score": f"{c:.3f}",
                 "How well it ranks": rating}
            )

        group_heading(label)
        valid = {v: c for v, c in scores.items() if c is not None}
        if len(valid) >= 2:
            gap = max(valid.values()) - min(valid.values())
            best = max(valid, key=valid.get)
            worst = min(valid, key=valid.get)
            verdict = (
                f"flagged, above {C_INDEX_GAP_FLAG:.2f}"
                if gap > C_INDEX_GAP_FLAG
                else f"within the {C_INDEX_GAP_FLAG:.2f} "
                     "flag line")
            st.markdown("\n\n".join([
                f"The best accuracy score is for "
                f"{_display_group(best)}: "
                f"{valid[best]:.3f}.",
                f"The worst is for "
                f"{_display_group(worst)}: "
                f"{valid[worst]:.3f}.",
                f"The gap between groups is {gap:.3f} — "
                f"{verdict}.",
            ]))
        else:
            st.markdown(
                "Not checked: fewer than two groups here "
                "have an accuracy score, so there is no "
                "gap to compare.")
        sortable_table(pd.DataFrame(rows))
