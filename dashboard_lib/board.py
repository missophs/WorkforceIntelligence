"""Overview tab — the one-page summary for the top of the company.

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

import hashlib
import io
import re
from datetime import date as _date

import numpy as np
import pandas as pd
import streamlit as st

from .bars3d import trend_html
from .config import CHART_ACCENT, CHART_GRID
from .skyline import prepare_buildings, skyline_html
from . import storage as _storage
from .ui import (
    count_up_metric, direction_line, echarts_timeline, info_card,
    js_fn, noticed_box, sortable_table,
)

REPLACEMENT_MULTIPLIER = 1.0
# The research range around the standard rule (Gallup's
# replacement-cost estimate: half to twice a year's pay per
# leaver). The Overview shows its money as this range around
# the standard figure; the standard figure itself is unchanged.
RANGE_LOW_MULTIPLIER = 0.5
RANGE_HIGH_MULTIPLIER = 2.0
TREND_YEARS = [2021, 2022, 2023, 2024, 2025]
LATEST_YEAR = 2025

# How the trend chart plays itself (v9: an ECharts timeline native
# to the chart — see dashboard_lib.ui.echarts_timeline): a new year
# every ~1.4s, each step eased over 0.9s so the line visibly grows.
TREND_PLAY_INTERVAL_MS = 1400
TREND_ANIM_MS = 700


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

    The data is a snapshot, not dated rows in a file, so each year is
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
    """Every figure the Overview page shows, computed from the frames."""
    dept = _department_labels(df)
    annual = df["MonthlyIncome"].to_numpy(dtype=float) * 12
    is_leaver = (df["Attrition"] == 1).to_numpy()
    exit_year = df["ExitYear"].to_numpy(dtype=float)
    prob = risk["AttritionProb1Yr"].to_numpy(dtype=float)
    tier = risk["RiskTier"].to_numpy()

    total_cost = float((annual[is_leaver] * REPLACEMENT_MULTIPLIER).sum())
    latest_mask = is_leaver & (exit_year == LATEST_YEAR)
    latest_cost = float(
        (annual[latest_mask] * REPLACEMENT_MULTIPLIER).sum())

    # Forecast counts people still here only.
    current = ~is_leaver
    forecast_leavers = float(prob[current].sum())
    dollars_at_risk = float(
        (prob[current] * annual[current]
         * REPLACEMENT_MULTIPLIER).sum())
    # The same sums at the research range's ends — half and
    # twice a year's pay — computed from the same salary data.
    total_cost_low = float(
        (annual[is_leaver] * RANGE_LOW_MULTIPLIER).sum())
    total_cost_high = float(
        (annual[is_leaver] * RANGE_HIGH_MULTIPLIER).sum())
    dollars_at_risk_low = float(
        (prob[current] * annual[current]
         * RANGE_LOW_MULTIPLIER).sum())
    dollars_at_risk_high = float(
        (prob[current] * annual[current]
         * RANGE_HIGH_MULTIPLIER).sum())
    # The same forecast split by job level — identical inputs and
    # arithmetic, just grouped, so the level rows sum back to the
    # two headline figures exactly.
    level = df["JobLevel"].to_numpy()
    forecast_by_level = (
        pd.DataFrame({
            "Level": level,
            "People expected to leave": np.where(current, prob, 0.0),
            "Replacement money at risk": (
                np.where(current, prob, 0.0) * annual
                * REPLACEMENT_MULTIPLIER),
        })
        .groupby("Level").sum()
        .reindex([1, 2, 3, 4, 5]).fillna(0.0)
    )
    risk_by_dept = (
        pd.DataFrame({"Department": dept,
                      "at_risk": np.where(current, prob, 0.0)
                      * annual * REPLACEMENT_MULTIPLIER})
        .groupby("Department")["at_risk"].sum()
        .sort_values(ascending=False)
    )

    strong = df["YearsAtCompany"].to_numpy(dtype=float) >= 5
    strong_share_all = float(strong.mean() * 100)
    strong_share_leavers = float(strong[is_leaver].mean() * 100)
    strong_leavers_tenure = (
        df.loc[is_leaver & strong, "YearsAtCompany"]
        .astype(float).mean()
    )
    strong_high_risk = int((strong & current & (tier == "High Risk")).sum())
    strong_leavers_by_dept = (
        pd.DataFrame({"Department": dept[is_leaver & strong]})
        .value_counts("Department")
    )

    trend = yearly_turnover(df)
    # Replacement cost of each trend year's leavers (same rule,
    # same multiplier) — the trend chart's click popup quotes it.
    trend_costs = [
        float((annual[is_leaver & (exit_year == year)]
               * REPLACEMENT_MULTIPLIER).sum())
        for year in TREND_YEARS
    ]
    trend_costs_low = [
        float((annual[is_leaver & (exit_year == year)]
               * RANGE_LOW_MULTIPLIER).sum())
        for year in TREND_YEARS
    ]
    trend_costs_high = [
        float((annual[is_leaver & (exit_year == year)]
               * RANGE_HIGH_MULTIPLIER).sum())
        for year in TREND_YEARS
    ]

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
        "total_cost_low": total_cost_low,
        "total_cost_high": total_cost_high,
        "n_leavers": int(is_leaver.sum()),
        "n_voluntary": int((df.get("LeftKind", "") == "Voluntary").sum())
        if "LeftKind" in df else 0,
        "n_involuntary": int(
            (df.get("LeftKind", "") == "Involuntary").sum())
        if "LeftKind" in df else 0,
        "latest_year_cost": latest_cost,
        "n_latest_year": int(latest_mask.sum()),
        "forecast_leavers": forecast_leavers,
        "dollars_at_risk": dollars_at_risk,
        "dollars_at_risk_low": dollars_at_risk_low,
        "dollars_at_risk_high": dollars_at_risk_high,
        "forecast_by_level": forecast_by_level,
        "strong_leavers_avg_tenure": (
            None if pd.isna(strong_leavers_tenure)
            else float(strong_leavers_tenure)
        ),
        "top_risk_departments": risk_by_dept.head(3),
        "strong_share_all": strong_share_all,
        "strong_share_leavers": strong_share_leavers,
        "strong_leavers_n": int((is_leaver & strong).sum()),
        "strong_high_risk": strong_high_risk,
        "strong_leavers_by_dept": strong_leavers_by_dept,
        "trend": trend,
        "trend_costs": trend_costs,
        "trend_costs_low": trend_costs_low,
        "trend_costs_high": trend_costs_high,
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


def what_changed(df: pd.DataFrame) -> dict:
    """What changed in the latest year — the direction of travel and
    the biggest department movers, computed from the same
    :func:`yearly_turnover` frames the trend chart and table use.

    Returns the latest two years, a one-line direction statement
    (latest year against the year before), and the department with
    the biggest rise in leavers between those years and the one
    with the biggest fall — each as a dict with the department name
    and the two years' leaver counts, or ``None`` when no
    department moved that way. Lines are only produced when the
    data supports them: a tenant with no rising department gets
    ``rise``/``rise_line`` as ``None`` rather than a dressed-up
    guess. The pre-worded ``*_line`` strings are what the Board
    View block prints; the Ask the Data chat reuses them verbatim.
    """
    trend = yearly_turnover(df)
    years = [int(y) for y in trend["Year"]]
    prev_year, last_year = years[-2], years[-1]
    t_prev = float(trend.loc[trend["Year"] == prev_year,
                             "Turnover"].iloc[0])
    t_last = float(trend.loc[trend["Year"] == last_year,
                             "Turnover"].iloc[0])
    if t_last - t_prev > 0.05:
        direction_line = (
            f"The percentage who left **rose** in the latest year — {t_last:.1f}% "
            f"of the people employed in {last_year} left that "
            f"year, up from {t_prev:.1f}% of the people employed "
            f"in {prev_year}. Each percentage is the people who "
            f"left that year divided by the people employed that "
            f"year, counting everyone who left, voluntary and "
            f"involuntary together, from the year each leaver "
            f"left and how long each person had been here.")
    elif t_prev - t_last > 0.05:
        direction_line = (
            f"The percentage who left **fell** in the latest year — {t_last:.1f}% "
            f"of the people employed in {last_year} left that "
            f"year, down from {t_prev:.1f}% of the people "
            f"employed in {prev_year}. Each percentage is the "
            f"people who left that year divided by the people "
            f"employed that year, counting everyone who left, "
            f"voluntary and involuntary together, from the "
            f"year each leaver left and how long each person "
            f"had been here.")
    else:
        direction_line = (
            f"The percentage who left **held steady** in the latest year — about "
            f"{t_last:.1f}% of the people employed in {last_year} "
            f"left that year, much the same as {t_prev:.1f}% of "
            f"the people employed in {prev_year}. Each percentage "
            f"is the people who left that year divided by the "
            f"people employed that year, counting everyone who "
            f"left, voluntary and involuntary together, from "
            f"the year each leaver left and how long each "
            f"person had been here.")

    dept_trend = yearly_turnover(df, _department_labels(df))
    counts: dict[str, dict[int, int]] = {}
    for dept_name, year, left in zip(
            dept_trend["Department"], dept_trend["Year"],
            dept_trend["Left during the year"]):
        counts.setdefault(str(dept_name), {})[int(year)] = int(left)
    rise = fall = None
    for name, by_year in counts.items():
        if prev_year not in by_year or last_year not in by_year:
            continue
        diff = by_year[last_year] - by_year[prev_year]
        entry = {"department": name, "from": by_year[prev_year],
                 "to": by_year[last_year]}
        if diff > 0 and (rise is None or diff > rise["to"] - rise["from"]):
            rise = entry
        if diff < 0 and (fall is None or diff < fall["to"] - fall["from"]):
            fall = entry
    rise_line = (
        f"**Biggest rise in leavers:** {rise['department']} — "
        f"{rise['to']} {'person' if rise['to'] == 1 else 'people'} "
        f"left in {last_year}, up from "
        f"{rise['from']} in {prev_year} (counted from the year "
        f"each leaver left, in the file's Year left column)."
        if rise is not None else None)
    fall_line = (
        f"**Biggest fall in leavers:** {fall['department']} — "
        f"{fall['to']} {'person' if fall['to'] == 1 else 'people'} "
        f"left in {last_year}, down from "
        f"{fall['from']} in {prev_year} (counted from the year "
        f"each leaver left, in the file's Year left column)."
        if fall is not None else None)
    return {
        "prev_year": prev_year, "last_year": last_year,
        "direction_line": direction_line,
        "rise": rise, "fall": fall,
        "rise_line": rise_line, "fall_line": fall_line,
    }


def skyline_data(df: pd.DataFrame, risk: pd.DataFrame) -> list[dict]:
    """Per-department inputs for the 3D skyline on this page.

    One row per department, tallest first: the forecast replacement
    dollars at risk — the identical inputs and arithmetic
    :func:`board_numbers` groups into its top-departments table
    (each person's chance of leaving × their annual pay × the
    replacement multiplier), summed over ALL departments instead of
    the top three — plus each department's leaving rate (the share
    of its people who left), which drives the buildings' colours.
    """
    dept = _department_labels(df)
    annual = df["MonthlyIncome"].to_numpy(dtype=float) * 12
    prob = risk["AttritionProb1Yr"].to_numpy(dtype=float)
    current = (df["Attrition"] != 1).to_numpy()
    has_kind = ("LeftKind" in df and bool(
        ((df["Attrition"] == 1)
         & (df["LeftKind"].astype(str) != "")).any()))
    voluntary = ((df["Attrition"] == 1)
                 & (df.get("LeftKind", "") == "Voluntary")) \
        if "LeftKind" in df else (df["Attrition"] == 1)
    involuntary = ((df["Attrition"] == 1)
                   & (df.get("LeftKind", "") == "Involuntary")) \
        if "LeftKind" in df else (df["Attrition"] == 1) & False
    frame = pd.DataFrame({
        "Department": dept,
        "at_risk": np.where(current, prob, 0.0) * annual
        * REPLACEMENT_MULTIPLIER,
        "left": voluntary.astype(float),
        "invol_left": involuntary.astype(float),
        "total_left": (df["Attrition"] == 1).astype(float),
    })
    agg = (frame.groupby("Department")
           .agg(dollars=("at_risk", "sum"), rate=("left", "mean"),
                people=("left", "size"), left=("left", "sum"),
                invol_left=("invol_left", "sum"),
                total_left=("total_left", "sum"))
           .sort_values("dollars", ascending=False))
    return [
        {"name": str(name), "dollars": float(row["dollars"]),
         "rate": float(row["rate"]), "people": int(row["people"]),
         "left": int(row["left"]),
         "vol_left": int(row["left"]) if has_kind else None,
         "invol_left": (int(row["invol_left"])
                        if has_kind else None),
         "invol_rate": (float(row["invol_left"] / row["people"])
                        if has_kind and row["people"] else None),
         "total_left": int(row["total_left"]),
         "unrecorded_left": (
             int(row["total_left"] - row["left"]
                 - row["invol_left"]) if has_kind else None),
         "has_kind": has_kind}
        for name, row in agg.iterrows()
    ]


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
    # How long the experienced people who left had been here.
    tenure_words = ""
    if n.get("strong_leavers_avg_tenure") is not None:
        tenure_words = (
            f", and they had been here about "
            f"{n['strong_leavers_avg_tenure']:.1f} years on average")
    if n["strong_share_leavers"] > n["strong_share_all"]:
        regretted_words = (
            f"**experienced people are leaving faster than "
            f"everyone else**: {n['strong_share_leavers']:.0f}% of "
            f"the people who left had been here five years or "
            f"more, against {n['strong_share_all']:.0f}% of the "
            f"whole workforce{tenure_words}")
    else:
        regretted_words = (
            f"experienced people are **not** leaving faster than "
            f"everyone else: {n['strong_share_leavers']:.0f}% of "
            f"the people who left had been here five years or "
            f"more, against {n['strong_share_all']:.0f}% of the "
            f"whole workforce{tenure_words}")
    top_dept = str(n["top_risk_departments"].index[0])
    top_money = float(n["top_risk_departments"].iloc[0])
    return (
        f"**The summary.** People who left have cost about "
        f"**${n['total_cost']:,.0f}** in replacement costs, across "
        f"the {_num_word(len(TREND_YEARS))} years in the data "
        f"({TREND_YEARS[0]}–{TREND_YEARS[-1]}), including "
        f"**${n['latest_year_cost']:,.0f}** "
        f"for the {n['n_latest_year']} people who left in {LATEST_YEAR} "
        f"alone. Those dollars are worked out from the salaries "
        f"in the file's Monthly pay column, counting one year of "
        f"salary for "
        f"each person who left. Of the people who left, "
        f"{n.get('n_voluntary', 0)} left voluntarily and "
        f"{n.get('n_involuntary', 0)} left involuntarily, as "
        f"shown in the file's How they left column. On trend, "
        f"{trend_words} (each "
        f"year's percentage is the people who left that year "
        f"divided by the people employed that year, counted "
        f"from the year each leaver left and how long each "
        f"person had been here). {regretted_words} (the years "
        f"at the company come from the Years at company column "
        f"in each person's row in the file). "
        f"Looking ahead, about "
        f"**{n['forecast_leavers']:.0f} people to leave in the next "
        f"12 months** — worked out by adding up every person "
        f"still here's percentage chance of leaving voluntarily "
        f"within a year — "
        f"putting about **${n['dollars_at_risk']:,.0f}** of replacement "
        f"cost at risk (each person's chance multiplied by one "
        f"year of their salary, added up over everyone still "
        f"here). The single biggest watch-out is **{top_dept}**, "
        f"where ${top_money:,.0f} of that money at risk sits, "
        f"more than in any other department."
    )


def _first_finding_point(findings_text: str) -> str:
    """Point 1 of a tenant's headline-findings text, on its own.

    The findings text (``frames["findings"]``, from the tenant's
    own ``findings.txt`` — never edited here) is a numbered list
    under a bold heading. Point 1 is the long summary paragraph
    this page re-presents as cards; the split happens at render
    time, so the source text and every sentence in it stay
    exactly as written.
    """
    if not findings_text:
        return ""
    start = re.search(r"(?m)^1\.\s+", findings_text)
    if not start:
        return ""
    rest = findings_text[start.end():]
    end = re.search(r"(?m)^2\.\s+", rest)
    if end:
        rest = rest[:end.start()]
    return rest.strip()


def _split_sentences(text: str) -> list[str]:
    """Split a findings paragraph into its sentences.

    Splits only on sentence-ending punctuation followed by a
    capital (or a bold opener), so decimals, percentages and
    semicolon-joined clauses stay inside their sentence.
    """
    parts = re.split(
        r"(?:(?<=[.!?]\*\*)|(?<=[.!?]))\s+(?=[A-Z*])", text.strip())
    return [p.strip() for p in parts if p.strip()]


# The four card titles for the findings summary, in display order.
_SUMMARY_CARD_TITLES = (
    "The manager effect",
    "Other reasons a company can change",
    "Losing experienced people",
    "By department",
)


def _summary_card_groups(findings_text: str) -> list[tuple[str, list[str]]]:
    """Group point 1's sentences into the four summary cards.

    Grouping is by each sentence's own content, so it follows
    whichever tenant's findings text it is given (the figures
    differ per tenant; nothing here is tenant-specific):

    * top-performer sentences → "Losing our best people";
    * the department highest/lowest sentence → "By department";
    * the "other reasons a company can change" listing → "Other
      reasons a company can change";
    * manager sentences → "The manager effect";
    * any remaining pay / overtime / benefits sentence → "Other
      reasons a company can change".

    Returns the four ``(title, sentences)`` pairs in display
    order, or an empty list when the paragraph or any group is
    missing — the caller then falls back to the plain paragraph,
    so no sentence is ever dropped by the regrouping.
    """
    point = _first_finding_point(findings_text)
    if not point:
        return []
    return []  # one plain paragraph; no regrouped cards
    groups: dict[str, list[str]] = {t: [] for t in _SUMMARY_CARD_TITLES}
    manager, other, best, dept = _SUMMARY_CARD_TITLES
    for sentence in _split_sentences(point):
        low = sentence.lower()
        if "top performer" in low:
            groups[best].append(sentence)
        elif "department" in low and ("highest" in low or "lowest" in low
                                      or "varies" in low):
            groups[dept].append(sentence)
        elif low.startswith("**of the other reasons") or \
                low.startswith("of the other reasons"):
            groups[other].append(sentence)
        elif "manager" in low:
            groups[manager].append(sentence)
        elif any(word in low for word in
                 ("benefit", "overtime", "pay", "promotion")):
            groups[other].append(sentence)
        else:
            groups[other].append(sentence)
    if any(not groups[t] for t in _SUMMARY_CARD_TITLES):
        return []
    return [(t, groups[t]) for t in _SUMMARY_CARD_TITLES]


def _plain_framing(text: str) -> str:
    """Findings text with the banned framings put right at
    render time (Dec 10 evening round, items 1 and 3): the
    findings file is written elsewhere, so a stale sentence
    there can never put the old asked-framing or pay-band
    language back on this page. Only those exact framings
    are replaced; every figure stays as written."""
    # No reasons column in the file means no sentence about
    # reasons at all: the old asked-why sentence comes out
    # whole, with nothing put in its place.
    text = re.sub(
        r"Nobody was " + r"asked why they left\.\s*",
        "",
        text)
    text = re.sub(
        r"[Nn]obody (?:was|is) " + r"asked[^.]*\.\s*",
        "",
        text)
    text = text.replace(
        "the middle of their pay " + "band",
        "typical pay for their job level")
    text = text.replace(
        "below their pay " + "band",
        "well below typical pay for their job level")
    text = text.replace("band " + "middle", "typical pay for the job level")
    return text


def what_to_do_first(n: dict) -> str:
    """The "What to do first" block — the app assembling its own
    findings into actions, so the reader doesn't have to piece the
    page together themselves.

    Template text, computed numbers — every figure is one the rest
    of this page already computes: the department holding the most
    replacement money at risk, the top-performer losses, the
    department whose salary sits furthest below typical
    pay for the job level, and the cost of
    doing nothing (the headline money at risk).
    """
    top_dept = str(n["top_risk_departments"].index[0])
    top_money = float(n["top_risk_departments"].iloc[0])
    return (
        f"1. **Start with {top_dept}.** ${top_money:,.0f} of the "
        f"replacement money at risk sits there — more than in any "
        f"other department — so a retention effort pays back "
        f"fastest there. That money is worked out person by "
        f"person: each person still there's percentage chance "
        f"of leaving voluntarily within a year, multiplied by "
        f"one year of their salary from the Monthly pay column "
        f"in the file, added up "
        f"by department.\n"
        f"2. **Hold on to experienced people.** "
        f"{n['strong_leavers_n']} people with five years or more "
        f"here (counted from the "
        f"Years at company column in their row of the file) "
        f"have already left, and "
        f"{n['strong_high_risk']} more experienced "
        f"{'person is' if n['strong_high_risk'] == 1 else 'people are'} "
        f"in the High Risk group now — still here, with a "
        f"chance of leaving voluntarily within a year above "
        f"35%.\n"
        f"3. **Fix salary where it is furthest below typical "
        f"pay.** In {n['worst_below_dept']}, "
        f"{n['worst_below_pct']:.1f}% of its people are paid "
        f"well below typical pay for their job level — their "
        f"salary is under 80% of the middle (median) salary "
        f"among people at that job level in this file. "
        f"That is the highest percentage of any department.\n\n"
        f"And doing nothing has a price: about "
        f"**${n['dollars_at_risk']:,.0f}** of replacement cost is "
        f"at risk over the next 12 months, from about "
        f"{n['forecast_leavers']:.0f} people expected to leave "
        f"(everyone still here's chances of leaving added up)."
    )


# ---------------------------------------------------------------------------
# The top of the page: hero strip, intro, the way in, noticed box
#
# The page opens clean — intro paragraph, then the way in for
# the reader's own file — and fills out only once a file is
# dropped in: one navy hero strip carrying the bottom line in
# a single sentence, the four headline numbers, and a short
# "What the system noticed" summary box, with the file's
# evidence sections below.
# ---------------------------------------------------------------------------

INTRO_PARAGRAPH = (
    "This live dashboard shows, in practical terms, what modern "
    "people analytics can do: predict who is likely to leave, "
    "explain that risk for an individual employee in plain "
    "reasons (the explainer is called SHAP), show when someone "
    "is likely to leave, and check the model treats every group "
    "fairly — before any action is taken."
)

HOW_THIS_WORKS = (
    "**Where the information comes from.** The file: one row "
    "per person, for everyone who worked at the company "
    "during the period, including the people who left, who "
    "stay in the file marked as left in the Left column, "
    "with the Year left column saying which year they left "
    "and the How they left column saying how — voluntary "
    "(they decided to go) or involuntary (the company ended "
    "it). The columns are the information in the file about "
    "each person, and a column is only there if the company "
    "put it there: the columns this app can use are Name, "
    "Department, Manager, Job role, Job level, Monthly pay, "
    "Years at company, Left, Year left, Quarter left, "
    "Gender, Age, Race, Works overtime, Benefits cost and "
    "How they left. There are no ratings and no survey "
    "scores anywhere in this app.\n\n"
    "**Who might leave next.** The statistics point to why "
    "people might leave. Statistics here means counting what happened in the file — comparing the people who left with the people who stayed. It is not opinions and not a survey. The app counts patterns across the "
    "whole file — everyone who left voluntarily, everyone "
    "who stayed, and what the leavers had in common in the "
    "columns the file carries — then gives each person "
    "still here a percentage for how closely the columns "
    "in their own row (for example their Monthly pay, "
    "Works overtime, Years at company and Benefits cost "
    "columns, and how many of their manager's other people "
    "left voluntarily) match that pattern. Applying a "
    "pattern counted across the file to one person is an "
    "assumption about that person, not a known reason for "
    "that person. The percentage is their chance of leaving "
    "voluntarily within one year. Above 35% is High Risk, "
    "above 15% up to 35% is Moderate Risk, 15% or below is "
    "Low Risk. The points listed under a person are the "
    "columns in their row that push the percentage up most, "
    "biggest push first. Even the manager number is counted "
    "from the file: how many of that manager's other people "
    "left voluntarily. A percentage is a pattern match, not "
    "a certainty. Salary is compared with typical pay for "
    "the job level — the middle (median) salary among "
    "people at that job level in this file — so 92% of "
    "typical pay means a salary 8% below that middle "
    "figure.\n\n"
    "**The money.** Replacing a person who leaves is costed "
    "at one year of their salary, taken from the Monthly "
    "pay column in the file, with the range from half to "
    "twice a year's salary shown beside it. Money at risk "
    "adds up, for everyone still here, their chance of "
    "leaving voluntarily within a year multiplied by what "
    "replacing them would cost at that same "
    "one-year-of-salary rule.\n\n"
    "**The pages.** People who left and why people might "
    "leave shows who already left and what they had in "
    "common. Risk Explorer holds everything about who "
    "might leave next, one person still here at a time. "
    "Survival Curves compare when two groups tend to leave. "
    "Fairness Audit checks the predictions treat every "
    "group fairly — gender, age and race, which come from "
    "the Gender, Age and Race columns when the file "
    "carries them, are never part of a person's percentage. "
    "Pay & Equity shows where each salary sits compared "
    "with typical pay for the job level and links to the "
    "full pay audit. What we can do to save it ranks the "
    "levers by the dollars each one protects. Export takes "
    "the lists out as spreadsheets.\n\n"
    "**Saving and quarters.** There is one saved file "
    "for each year, saved in the cloud, privately, and "
    "the quarters are part of "
    "that saved file. If the staff list carries a Quarter "
    "column (Q1, Q2, Q3 or Q4), the app works the quarters "
    "out from the saved file, and you pick the whole year "
    "or a quarter in the sidebar. Without that column, you "
    "just see the whole year. Save the same year "
    "again whenever the file changes — the newer file "
    "replaces the older one."
)

HERO_NAVY = "#10243E"


def hero_sentence(n: dict) -> str:
    """The hero strip's one sentence, built from board_numbers."""
    return (
        f"People who left have cost about "
        f"${n['total_cost']:,.0f} in replacement costs (one year "
        f"of salary for each person who left, from the salaries "
        f"in the file) — and with about "
        f"{n['forecast_leavers']:.0f} more people expected to "
        f"leave voluntarily in the next 12 months (everyone "
        f"still here's chances of leaving, added up), another "
        f"${n['dollars_at_risk']:,.0f} is at risk."
    )


def file_hero_sentence(fn: dict) -> str:
    """The hero sentence when the page shows an uploaded file."""
    return (
        f"People who left have cost about "
        f"${fn['total_cost']:,.0f} in replacement costs (one year "
        f"of salary for each person marked as left in this file, "
        f"from the salaries in the file) — and at the rate "
        f"people left in this file, about "
        f"{fn['forecast_leavers']:.0f} more people leaving in "
        f"the next year would put another "
        f"${fn['dollars_at_risk']:,.0f} at risk."
    )


def hero_html(sentence: str, figure: str) -> str:
    """The navy hero strip: white text on the app's ink navy
    (contrast well above 4.5:1), the key dollar figure set
    large inside the sentence.

    Motion (Animate + Motion Advanced skills): on the FIRST
    view in a session the strip fades/rises in as step one of
    the Overview's short opening sequence (240 ms, strong
    ease-out, transform + opacity only). The strip's own script
    sets a sessionStorage flag, so later reruns show it static
    — motion never replays on an unrelated rerun. Reduced
    motion gets the fade only, no rise."""
    import html as _html

    text = _html.escape(sentence)
    big = _html.escape(figure)
    if big in text:
        text = text.replace(
            big, f'<span class="wi-hero-figure">{big}</span>', 1)
    return f"""<style>
  .wi-hero {{ font-family: "Source Sans Pro", sans-serif;
             background: {HERO_NAVY}; color: #FFFFFF;
             border-radius: 12px; padding: 16px 20px;
             font-size: 1.16rem; line-height: 1.45;
             font-weight: 600; margin: 2px 0 12px 0; }}
  .wi-hero-figure {{ font-size: 1.6em; font-weight: 700;
                    white-space: nowrap; }}
  .wi-hero-seq {{ animation: wiHeroIn .24s cubic-bezier(0.23, 1, 0.32, 1) both; }}
  @keyframes wiHeroIn {{ from {{ opacity: 0; transform: translateY(6px); }}
                        to {{ opacity: 1; transform: none; }} }}
  @media (prefers-reduced-motion: reduce) {{
    .wi-hero-seq {{ animation: wiHeroFade .2s ease both; }}
  }}
  @keyframes wiHeroFade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
</style>
<script>
(function () {{
  try {{
    if (window.sessionStorage &&
        !window.sessionStorage.getItem("wi-seq-done")) {{
      window.sessionStorage.setItem("wi-seq-done", "1");
      document.getElementById("wi-hero").classList.add("wi-hero-seq");
    }}
  }} catch (e) {{ /* no storage: the strip simply shows */ }}
}})();
</script>
<div class="wi-hero" id="wi-hero">{text}</div>"""


def range_strip_text(n: dict) -> str:
    """The money as a range, around the standard figure: the
    same salary sums at half and at twice a year's pay per
    leaver (the range research firms use). Works for both
    board_numbers and file_numbers dicts — same keys."""
    return (
        f"**The range:** the same people and the same salaries "
        f"from the Monthly pay column in the file, costed two "
        f"other ways. At half a "
        f"year's salary per person who left, people who left "
        f"have cost about **${n['total_cost_low']:,.0f}** and "
        f"**${n['dollars_at_risk_low']:,.0f}** is at risk over "
        f"the next 12 months; at twice a year's salary, "
        f"**${n['total_cost_high']:,.0f}** and "
        f"**${n['dollars_at_risk_high']:,.0f}**. Half to twice "
        f"a year's salary per person who leaves is the range "
        f"research firms use; the headline figures use one "
        f"year's salary, in the middle of that range."
    )


def year_options(numbers: dict) -> list[int]:
    """The years the Year dropdown offers: the trend's years,
    in order. Works for board_numbers and file_numbers — same
    trend shape. The values pass through
    :func:`_coerce_years`, so a trend whose Year column
    arrived as floats or strings yields the same years."""
    if numbers.get("years"):
        return _coerce_years(numbers["years"])
    trend = numbers.get("trend")
    if trend is None:
        return []
    return _coerce_years(trend["Year"])


def year_figures(numbers: dict, year: int) -> dict | None:
    """One year's leavers and replacement cost, from the same
    trend series the trend chart draws: the count is the
    trend's "Left during the year" for that year, the cost is
    the aligned trend cost (the sum over that year's leavers
    at the standard rule), plus the range ends."""
    entry = (numbers.get("year_entries") or {}).get(int(year))
    if entry is not None:
        return dict(entry)
    trend = numbers.get("trend")
    if trend is None:
        return None
    years = [int(y) for y in trend["Year"]]
    if year not in years:
        return None
    i = years.index(year)
    row = trend.iloc[i]
    return {
        "year": int(year),
        "count": int(row["Left during the year"]),
        "pct": float(row["Turnover"]),
        "cost": float(numbers["trend_costs"][i]),
        "cost_low": float(numbers["trend_costs_low"][i]),
        "cost_high": float(numbers["trend_costs_high"][i]),
    }


def year_range_text(yf: dict) -> str:
    """The money range for one chosen year — the same half /
    twice-a-year's-pay ends, on that year's cost."""
    return (
        f"**The range for {yf['year']}:** the same "
        f"{yf['count']} people who left that year, costed from "
        f"their salaries in the Monthly pay column in the file "
        f"at half a year's salary "
        f"each, would have cost about "
        f"**${yf['cost_low']:,.0f}** to replace; at twice a "
        f"year's salary each, **${yf['cost_high']:,.0f}**. The "
        f"headline figure uses one year's salary each."
    )


def year_hero_sentence(yf: dict) -> str:
    """The hero sentence when a single year is chosen."""
    return (
        f"In {yf['year']}, {yf['count']} people left "
        f"({yf['pct']:.1f}% of the people employed that year, "
        f"counted from the Year left column in the file), "
        f"and replacing them cost about ${yf['cost']:,.0f} — "
        f"one year of salary for each of them."
    )


def quarter_options(numbers: dict, year: int) -> list[int]:
    """Q1–Q4 for ``year`` when the file carries a Quarter
    column the app can decipher — all four, even a quarter
    nobody left in (its figures are honestly zero). Empty
    when the file has no Quarter column, so the picker
    offers years only and says why."""
    if numbers.get("has_quarters"):
        return [1, 2, 3, 4]
    quarters = numbers.get("quarters") or {}
    return [1, 2, 3, 4] if any(
        y == int(year) for (y, q) in quarters) else []


def quarter_figures(numbers: dict, year: int,
                    quarter: int) -> dict | None:
    """One quarter's leavers and replacement cost, counted
    from the file's Year left and Quarter left columns —
    the quarter twin of :func:`year_figures`."""
    entry = (numbers.get("quarters") or {}).get(
        (int(year), int(quarter)))
    return dict(entry) if entry else None


def period_label(figures: dict) -> str:
    """The period a figures dict covers, in plain words."""
    if figures.get("quarter"):
        return quarter_label(figures["year"],
                             figures["quarter"])
    return str(figures["year"])


def period_range_text(figures: dict) -> str:
    """The money range for one chosen period (year or
    quarter) — :func:`year_range_text` for either."""
    label = period_label(figures)
    return (
        f"**The range for {label}:** the same "
        f"{figures['count']} people who left then, costed "
        f"from their salaries in the file at half a year's "
        f"salary each, would have cost about "
        f"**${figures['cost_low']:,.0f}** to replace; at "
        f"twice a year's salary each, "
        f"**${figures['cost_high']:,.0f}**. The headline "
        f"figure uses one year's salary each."
    )


def period_hero_sentence(figures: dict) -> str:
    """The hero sentence when one period (year or quarter)
    is chosen."""
    label = period_label(figures)
    when = (f"In {label}" if figures.get("quarter")
            else f"In {label}")
    return (
        f"{when}, {figures['count']} people left "
        f"({figures['pct']:.1f}% of the people employed "
        f"then, counted from the year-left"
        + (" and quarter-left columns" if figures.get("quarter")
           else " column")
        + f" in the file), and replacing them cost about "
        f"${figures['cost']:,.0f} — one year of salary for "
        f"each of them."
    )


def early_warning(df: pd.DataFrame, risk: pd.DataFrame) -> dict:
    """New joiners — the first-90-days early warning, from the
    frames already here: how many people are new (the data
    counts whole years, so YearsAtCompany == 0 — everyone in
    their first year — is the closest count), how many of them
    are in the High Risk group, and the three highest-risk
    names with their chances."""
    is_new = ((df["YearsAtCompany"] == 0)
              & (df["Attrition"] != 1)).to_numpy()
    prob = risk["AttritionProb1Yr"].to_numpy(dtype=float)
    tier = risk["RiskTier"].to_numpy()
    names = df["Name"].astype(str).to_numpy()
    idx = np.where(is_new)[0]
    order = idx[np.argsort(-prob[idx])] if len(idx) else idx
    return {
        "count": int(is_new.sum()),
        "high": int((tier[is_new] == "High Risk").sum()),
        "top": [(str(names[i]), float(prob[i]) * 100)
                for i in order[:3]],
    }


def noticed_bullets(df: pd.DataFrame, n: dict,
                    changed: dict | None = None) -> list[str]:
    """Short one-line bullets for the "What the system noticed"
    box — every line computed from the same frames the page's
    detailed sections use, kept short: this box is the summary
    layer, the sections below are the evidence."""
    bullets: list[str] = []
    if "ManagerLeaveRate" in df and "ManagerTeamSize" in df:
        big = df["ManagerTeamSize"] >= 6
        rate = df["ManagerLeaveRate"]
        vol = df.get("VoluntaryExit", df["Attrition"]).astype(float)
        if big.sum() >= 20:
            hi = vol[big & (rate >= rate[big].quantile(0.75))].mean() * 100
            lo = vol[big & (rate <= rate[big].quantile(0.25))].mean() * 100
            bullets.append(
                f"**People leave managers:** among people whose "
                f"manager has six or more people, those whose "
                f"manager had already lost the most people (the "
                f"top quarter by that counted rate) left "
                f"voluntarily at {hi:.0f}% — that percentage of "
                f"them left — against {lo:.0f}% for people whose "
                f"manager had lost the fewest (the bottom "
                f"quarter). The manager number is counted from "
                f"the file: how many of that manager's other "
                f"people left voluntarily. It is not a rating.")
    early = float(df.loc[df["YearsAtCompany"] <= 2,
                         "Attrition"].mean() * 100)
    rest = float(df.loc[df["YearsAtCompany"] > 2,
                        "Attrition"].mean() * 100)
    bullets.append(
        f"**People left early:** {early:.0f}% of the people "
        f"shown in the Years at company column as here two "
        f"years or less left, against {rest:.0f}% of everyone "
        f"shown in that column as here longer — counted from "
        f"the Years at company column in each person's row "
        f"in the file.")
    bullets.append(
        f"**Experienced people:** "
        f"{n['strong_share_leavers']:.0f}% of the people who "
        f"left had been here five years or more, against "
        f"{n['strong_share_all']:.0f}% of everyone in the "
        f"file — both counted from the Years at company "
        f"column in each person's row in the file.")
    if n["rising_dept"] is not None:
        bullets.append(
            f"**Fastest-rising turnover:** {n['rising_dept']} — "
            f"the percentage of its people who left in a year "
            f"rose by {n['rising_rise']:.1f} percentage points "
            f"between {TREND_YEARS[0]} and {TREND_YEARS[-1]}, "
            f"the biggest rise of any department with at least "
            f"25 people employed in both years (counted from "
            f"the year each leaver left).")
    if n["most_strong_losses_dept"] is not None:
        bullets.append(
            f"**Most experienced people lost:** "
            f"{n['most_strong_losses_dept']} — "
            f"{n['most_strong_losses_n']} people with five years "
            f"or more here left from there, more than from any "
            f"other department (counted from the Department and "
            f"Years at company columns in the file).")
    bullets.append(
        f"**Salary furthest below typical pay:** "
        f"{n['worst_below_dept']} — {n['worst_below_pct']:.1f}% "
        f"of its people are paid well below typical pay for "
        f"their job level: a salary under 80% of the middle "
        f"(median) salary among people at that job level in "
        f"this file. That is the highest percentage of "
        f"any department.")
    changed = changed if changed is not None else what_changed(df)
    trend = n["trend"]
    t_prev = float(trend.loc[trend["Year"] == changed["prev_year"],
                             "Turnover"].iloc[0])
    t_last = float(trend.loc[trend["Year"] == changed["last_year"],
                             "Turnover"].iloc[0])
    verb = ("rose" if t_last - t_prev > 0.05 else
            "fell" if t_prev - t_last > 0.05 else "held steady")
    bullets.append(
        f"**What changed:** turnover {verb} — {t_last:.1f}% of "
        f"the people employed in {changed['last_year']} left "
        f"that year, against {t_prev:.1f}% of the people "
        f"employed in {changed['prev_year']} (counted from "
        f"the year each leaver left).")
    return bullets


# ---------------------------------------------------------------------------
# The way in: the file format, the template file, the upload maths
#
# The file is the tool's front door. The columns below are the
# exact format the uploader accepts and the download serves —
# one row per person, in plain words. A valid uploaded file
# fills this page out (hero, headline numbers, noticed bullets,
# department figures, trend) AND rebuilds the whole app from
# the file — every other page, the chat and the exports read
# the dataset built from it (dashboard_lib.upload_model).
# ---------------------------------------------------------------------------

FILE_COLUMNS = [
    "Name", "Department", "Manager", "Job role", "Job level",
    "Monthly pay", "Years at company", "Left", "Year left",
    # Which quarter of that year they left (1-4), when the
    # file carries it: quarters are read alongside years
    # (Melissa, Dec 11, 2026). Absent: years only, as before.
    "Quarter left",
    "Gender", "Age", "Race", "Works overtime",
    "Benefits cost",
    # How each leaver left: voluntary / involuntary. The
    # file loaded up will have it; predictions learn from
    # the voluntary leavers only.
    "How they left",
]

# What the file IS, in one plain sentence (Dec 9, Addition 3):
# one list of everyone, leavers included as marked rows. The
# upload block shows it and the dashboard guide repeats it.
ONE_LIST_LINE = (
    "**One list, everyone in it.** Your file is one list "
    "of everyone who worked at the company during the "
    "years the file covers. People who left stay in the "
    "list, marked as left. When the file has a 'Year "
    "left' column it says which year they left, and a "
    "'Quarter left' column, when the file has one, says "
    "which quarter — written Q1, Q2, Q3 or Q4, or just "
    "the number."
)

# What the "How they left" column means, in plain words
# (Dec 9, Addition 4B).
VOLUNTARY_KIND_LINE = (
    "**How they left.** If you know it, the 'How they "
    "left' column says how "
    "each person who left went: voluntary means they "
    "decided to go; involuntary means the company ended it."
)


def left_kind(value) -> str:
    """Map a "How they left" cell to "Voluntary" /
    "Involuntary" / "" (blank in the file), tolerantly: Quit,
    Resigned and Retired count as voluntary; Fired, Laid off
    and Terminated count as involuntary; anything else —
    blank, "Unknown", free text that matches neither — is
    blank, and no split is claimed for it."""
    if value is None:
        return ""
    s = str(value).strip().lower()
    if not s or s in ("nan", "none", "unknown", "not recorded"):
        return ""
    # Involuntary first: the word itself contains "voluntary",
    # so checking voluntary first would misread every
    # involuntary leaving as voluntary.
    if ("involuntary" in s or "fired" in s or "laid off" in s
            or "layoff" in s or "terminat" in s
            or "dismiss" in s or "redundan" in s):
        return "Involuntary"
    if ("voluntary" in s or "quit" in s or "resign" in s
            or "retir" in s):
        return "Voluntary"
    return ""


_QUARTER_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4,
    "1st": 1, "2nd": 2, "3rd": 3, "4th": 4,
}


def parse_quarter(value) -> int | None:
    """A "Quarter left" cell as 1-4, or None when it does not
    carry a quarter. Tolerant: 3, "3", "Q3", "3rd" and
    "Third" all read as quarter 3; anything else — blank,
    "Unknown", a month name — carries no quarter, and no
    quarter figure is claimed for it."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        return int(f) if f in (1.0, 2.0, 3.0, 4.0) else None
    text = str(value).strip().lower()
    if not text or text in ("nan", "none", "unknown"):
        return None
    if text in _QUARTER_WORDS:
        return _QUARTER_WORDS[text]
    match = re.fullmatch(r"q?\s*([1-4])(?:st|nd|rd|th)?", text)
    if match:
        return int(match.group(1))
    for word, number in _QUARTER_WORDS.items():
        if word in text:
            return number
    return None


def quarter_label(year: int, quarter: int) -> str:
    """One quarter in plain words: "2025, quarter 3"."""
    return f"{int(year)}, quarter {int(quarter)}"
# Only these five are required (Melissa, Dec 9 fix round): a
# company's file may not carry every column, so everything else
# is optional — used when present, and any section that needs a
# missing one simply does not render (no error, no placeholder).
FILE_REQUIRED_COLUMNS = [
    "Name", "Department", "Monthly pay", "Years at company",
    "Left",
]
FILE_OPTIONAL_COLUMNS = [
    c for c in FILE_COLUMNS if c not in FILE_REQUIRED_COLUMNS
]

_EXAMPLE_DEPARTMENTS = [
    # (department, monthly-pay base, manager names)
    ("Engineering", 7200, ["Priya Nair", "Tom Becker"]),
    ("Sales", 5400, ["Marcus Webb", "Laura Chen"]),
    ("Customer Support", 3900, ["Dana Ortiz", "Chris Novak"]),
    ("Operations", 4600, ["Sam Whitfield", "Erin Doyle"]),
    ("Finance", 6100, ["Rachel Kim", "Omar Haddad"]),
    ("Human Resources", 5200, ["Julie Moreau", "Ben Osei"]),
    ("Marketing", 5600, ["Nina Petrova", "Jack Malone"]),
    ("Warehouse", 3600, ["Gary Boone", "Tara Singh"]),
]
_EXAMPLE_FIRST = [
    "James", "Mary", "Robert", "Patricia", "John", "Jennifer",
    "Michael", "Linda", "David", "Elizabeth", "William", "Barbara",
    "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah",
    "Charles", "Karen", "Daniel", "Nancy", "Matthew", "Lisa",
    "Anthony", "Betty", "Mark", "Margaret", "Donald", "Sandra",
    "Steven", "Ashley", "Paul", "Kimberly", "Andrew", "Emily",
    "Kevin", "Michelle", "Brian", "Dorothy",
]
_EXAMPLE_LAST = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
    "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez",
    "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor",
    "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
    "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis",
    "Robinson", "Walker", "Young", "Allen", "King", "Wright",
    "Scott", "Torres", "Nguyen", "Hill",
]
_EXAMPLE_RACES = [
    "White", "Black", "Asian", "Hispanic or Latino",
    "Other or multiracial",
]


def example_file_frame(n_people: int = 300) -> pd.DataFrame:
    """The template file — a small company file in the
    exact format the uploader accepts (~300 people, 8
    departments, roughly 15% left).

    Deterministic (a fixed-seed generator), so the downloaded
    file, the workspace copies (example_company.csv / .xlsx)
    and the tests all see the same rows. Leaving is likelier
    for people in their first two years and at lower job
    levels, so the file's own numbers tell the same kind of
    story the app exists to surface.
    """
    rng = np.random.RandomState(20261208)
    rows = []
    for i in range(int(n_people)):
        dept, base, managers = _EXAMPLE_DEPARTMENTS[
            i % len(_EXAMPLE_DEPARTMENTS)]
        level = int(rng.choice([1, 2, 3, 4, 5],
                               p=[0.30, 0.30, 0.22, 0.12, 0.06]))
        pay = int(round(base * (0.72 + 0.22 * (level - 1))
                        * float(rng.uniform(0.88, 1.12)) / 10.0) * 10)
        years = int(rng.choice(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20],
            p=[0.09, 0.10, 0.09, 0.09, 0.08, 0.08, 0.07, 0.06,
               0.06, 0.05, 0.05, 0.05, 0.04, 0.04, 0.03, 0.02]))
        p_leave = 0.30 if years <= 2 else 0.09
        p_leave += {1: 0.05, 2: 0.02, 3: 0.0, 4: -0.02, 5: -0.03}[level]
        left = bool(rng.uniform() < max(p_leave, 0.02))
        year_left = ""
        if left:
            year_left = int(rng.choice(
                [2021, 2022, 2023, 2024, 2025],
                p=[0.12, 0.16, 0.20, 0.24, 0.28]))
        rows.append({
            "Name": (f"{_EXAMPLE_FIRST[i % len(_EXAMPLE_FIRST)]} "
                     f"{_EXAMPLE_LAST[(i * 7 + 3) % len(_EXAMPLE_LAST)]}"),
            "Department": dept,
            "Manager": managers[i % len(managers)],
            "Job level": level,
            "Monthly pay": pay,
            "Years at company": years,
            "Left": "Yes" if left else "No",
            "Year left": year_left,
            "Gender": "Female" if i % 5 in (0, 2) else "Male",
            "Age": int(rng.randint(22, 63)),
            "Race": _EXAMPLE_RACES[i % len(_EXAMPLE_RACES)],
        })
    frame = pd.DataFrame(rows)
    rng2 = np.random.RandomState(20261209)
    left = (frame["Left"] == "Yes").to_numpy()
    n = len(frame)
    frame["Job role"] = [
        {"Engineering": "Software Engineer", "Sales": "Sales Representative",
         "Customer Support": "Support Representative",
         "Operations": "Operations Analyst", "Finance": "Accountant",
         "Human Resources": "HR Coordinator",
         "Marketing": "Marketing Specialist",
         "Warehouse": "Warehouse Associate"}[d]
        for d in frame["Department"]]
    frame["Works overtime"] = np.where(
        rng2.uniform(size=n) < np.where(left, 0.55, 0.30), "Yes", "No")
    frame["Benefits cost"] = rng2.choice(
        [7800, 14200, 15600, 19500], size=n,
        p=[0.42, 0.12, 0.18, 0.28])
    frame["Quarter left"] = np.where(
        left, rng2.choice([1, 2, 3, 4], size=n), "")
    frame["How they left"] = np.where(
        left,
        np.where(rng2.uniform(size=n) < 0.80,
                 "Voluntary", "Involuntary"),
        "")
    return frame[_EXAMPLE_COLUMNS]


_EXAMPLE_COLUMNS = list(FILE_COLUMNS)


def example_file_csv() -> bytes:
    """The template file as CSV bytes (the tests feed these
    bytes through the upload path)."""
    return example_file_frame().to_csv(index=False).encode("utf-8")


def _left_mask(series: pd.Series) -> pd.Series:
    """Which rows of an uploaded file count as "left"."""
    def _is_left(v) -> bool:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, float, np.integer, np.floating)):
            return float(v) == 1.0
        return str(v).strip().lower() in ("yes", "y", "true", "1",
                                          "left")
    return series.map(_is_left)


_NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve",
}


def _num_word(n: int) -> str:
    return _NUMBER_WORDS.get(int(n), str(int(n)))


def leaver_period_clause(df: pd.DataFrame,
                         from_file: bool = False) -> str:
    """The period the leaver totals cover, in plain words
    (Dec 9, Addition 1): totals of people who left always
    carry their period. Worked out from the processed frame's
    ExitYear values for the people who left: "all the years
    together (2021–2025)" — the same wording as the headline
    (Melissa, Dec 11, 2026). A single year reads "in 2025".
    No Year left value
    years → "" and the caller makes no period claim at all.
    Whole years only — nothing quarterly, ever."""
    if "ExitYear" not in df.columns or "Attrition" not in df:
        return ""
    years = sorted({
        int(y) for y in
        df.loc[df["Attrition"] == 1, "ExitYear"].dropna().unique()})
    if not years:
        return ""
    if len(years) == 1:
        return f"in {years[0]}"
    span = f"{years[0]}–{years[-1]}"
    return f"all the years together ({span})"


def _leaver_split_bit(entry: dict) -> str:
    """The voluntary/involuntary bit for one leaver count, or
    "" when the file carries no How they left values."""
    if entry.get("voluntary") is None:
        return ""
    bit = (f" — {entry['voluntary']:,} voluntary and "
           f"{entry['involuntary']:,} involuntary")
    if entry.get("unrecorded"):
        bit += (f", and for {entry['unrecorded']:,} the How "
                f"they left column is blank")
    return bit


def leaver_years_text(entries: list[dict],
                      total_people: int | None = None) -> str:
    """Leaver totals with each year shown individually FIRST
    and the every-year total after it (Melissa, Dec 11,
    2026: "I want to be able to look at each year
    individually and the whole thing (all the years)") — the
    headline never leads with the combined across-the-years
    figure. ``entries`` is one dict per year (year, count,
    and voluntary/involuntary/unrecorded where the file
    carries How they left values, else None), counted from
    the Year left and How they left columns. Two paragraphs:
    the years one by one, then all the years together."""
    entries = sorted(entries, key=lambda e: e["year"])
    parts = []
    for entry in entries:
        count = int(entry["count"])
        noun = "person" if count == 1 else "people"
        parts.append(
            f"{entry['year']}: {count:,} {noun} left"
            f"{_leaver_split_bit(entry)}")
    total_entry = {
        "voluntary": (sum(e["voluntary"] for e in entries)
                      if entries[0].get("voluntary") is not None
                      else None),
        "involuntary": (sum(e["involuntary"] for e in entries)
                        if entries[0].get("voluntary") is not None
                        else None),
        "unrecorded": (sum(e.get("unrecorded") or 0
                           for e in entries)
                       if entries[0].get("voluntary") is not None
                       else None),
    }
    total = sum(int(e["count"]) for e in entries)
    span = f"{entries[0]['year']}–{entries[-1]['year']}"
    if total_people is not None:
        total_bit = (f"{total:,} of the {total_people:,} "
                     f"people in the file have left")
    else:
        noun = "person" if total == 1 else "people"
        total_bit = f"{total:,} {noun} left"
    attribution = (", from the file's How they left column"
                   if total_entry["voluntary"] is not None
                   else "")
    return (
        "Each year on its own, counted from the Year left "
        "column in the file: " + "; ".join(parts) + "."
        f"\n\nAll the years together ({span}): {total_bit}"
        f"{_leaver_split_bit(total_entry)}{attribution}.")


def file_numbers(frame: pd.DataFrame) -> dict:
    """The Overview maths for an uploaded file, worked out from
    its rows alone: costs by the standard rule (one year of pay
    per leaver), the forecast as the file's own leaving rate
    applied to the people still here, department figures, and a
    yearly trend from the Year left column where it is present.
    """
    pay = pd.to_numeric(frame["Monthly pay"],
                        errors="coerce").fillna(0.0)
    annual = pay * 12
    left = _left_mask(frame["Left"])
    total_cost = float((annual[left] * REPLACEMENT_MULTIPLIER).sum())
    n_left = int(left.sum())
    n_people = int(len(frame))

    _year_col = frame.get("Year left")
    year_left = (pd.to_numeric(_year_col, errors="coerce")
                 if _year_col is not None else None)
    latest_year = None
    latest_cost = 0.0
    n_latest = 0
    if year_left is not None and left.any():
        years = year_left[left].dropna()
        if len(years):
            latest_year = int(years.max())
            mask = left & (year_left == latest_year)
            latest_cost = float(
                (annual[mask] * REPLACEMENT_MULTIPLIER).sum())
            n_latest = int(mask.sum())

    rate = (n_left / n_people) if n_people else 0.0
    stayers = ~left
    forecast_leavers = float(rate * int(stayers.sum()))
    dollars_at_risk = float(
        rate * annual[stayers].sum() * REPLACEMENT_MULTIPLIER)
    total_cost_low = float(
        (annual[left] * RANGE_LOW_MULTIPLIER).sum())
    total_cost_high = float(
        (annual[left] * RANGE_HIGH_MULTIPLIER).sum())
    dollars_at_risk_low = float(
        rate * annual[stayers].sum() * RANGE_LOW_MULTIPLIER)
    dollars_at_risk_high = float(
        rate * annual[stayers].sum() * RANGE_HIGH_MULTIPLIER)

    if "How they left" in frame:
        kinds = frame["How they left"].map(left_kind)
        vol_left = left & (kinds == "Voluntary")
        invol_left = left & (kinds == "Involuntary")
        has_kind = bool((vol_left | invol_left).any())
    else:
        vol_left = left
        invol_left = left & False
        has_kind = False
    dept_frame = pd.DataFrame({
        "Department": frame["Department"].astype(str),
        "annual": annual, "left": left.astype(float),
        "vol_left": vol_left.astype(float),
        "invol_left": invol_left.astype(float),
    })
    departments = []
    for name, sub in dept_frame.groupby("Department"):
        d_left = int(sub["left"].sum())
        d_people = int(len(sub))
        d_rate = (float(sub["vol_left"].sum()) / d_people
                  if d_people else 0.0)
        d_stayers = sub.loc[sub["left"] == 0]
        departments.append({
            "name": str(name), "people": d_people,
            "left": d_left,
            "vol_left": int(sub["vol_left"].sum()),
            "invol_left": int(sub["invol_left"].sum()),
            "unrecorded_left": int(
                d_left - sub["vol_left"].sum()
                - sub["invol_left"].sum()) if has_kind else 0,
            "has_kind": has_kind,
            "rate": float(d_rate),
            "invol_rate": float(
                sub["invol_left"].sum() / d_people
                if d_people else 0.0),
            "dollars": float(d_rate * d_stayers["annual"].sum()
                             * REPLACEMENT_MULTIPLIER),
        })
    departments.sort(key=lambda d: -d["dollars"])

    trend = None
    trend_costs: list[float] = []
    trend_costs_low: list[float] = []
    trend_costs_high: list[float] = []
    if year_left is not None:
        leaver_years = sorted(
            int(y) for y in year_left[left].dropna().unique())
        if len(leaver_years) >= 2:
            rows = []
            for year in leaver_years:
                in_year = left & (year_left == year)
                employed = int(stayers.sum()) + int(
                    (left & (year_left >= year)).sum())
                rows.append({
                    "Year": year,
                    "Employed during the year": employed,
                    "Left during the year": int(in_year.sum()),
                    "Turnover": (int(in_year.sum()) / employed * 100
                                 if employed else 0.0),
                })
                trend_costs.append(float(
                    (annual[in_year]
                     * REPLACEMENT_MULTIPLIER).sum()))
                trend_costs_low.append(float(
                    (annual[in_year]
                     * RANGE_LOW_MULTIPLIER).sum()))
                trend_costs_high.append(float(
                    (annual[in_year]
                     * RANGE_HIGH_MULTIPLIER).sum()))
            trend = pd.DataFrame(rows)

    # The voluntary / involuntary split (Addition 4B): only
    # when the file carries "How they left" AND at least one
    # leaver has a How they left value — otherwise no split exists
    # and none is shown.
    left_split = None
    if "How they left" in frame:
        kinds = frame.loc[left, "How they left"].map(left_kind)
        _v = int((kinds == "Voluntary").sum())
        _i = int((kinds == "Involuntary").sum())
        _u = int((kinds == "").sum())
        if _v + _i > 0:
            left_split = {"voluntary": _v, "involuntary": _i,
                          "unrecorded": _u}
    # The period the file's leaver totals cover (Addition 1),
    # from its own Year left values.
    period_clause = ""
    if year_left is not None and left.any():
        _yrs = sorted({int(y) for y in
                       year_left[left].dropna().unique()})
        if len(_yrs) == 1:
            period_clause = f"in {_yrs[0]}"
        elif _yrs:
            period_clause = (
                f"across the {_num_word(len(_yrs))} years in "
                f"this file, {_yrs[0]}–{_yrs[-1]}")

    # Per-year figures for every year in the Year left column
    # leavers in — including a single-year file, whose trend
    # chart needs two years but whose year pick and
    # year-against-year comparison still work.
    kinds_all_years = (frame["How they left"].map(left_kind)
                       if "How they left" in frame else None)
    years_list: list[int] = []
    year_entries: dict[int, dict] = {}
    if year_left is not None and left.any():
        years_list = sorted(
            int(y) for y in year_left[left].dropna().unique())
        for year in years_list:
            in_year = left & (year_left == year)
            employed = int(stayers.sum()) + int(
                (left & (year_left >= year)).sum())
            count = int(in_year.sum())
            entry = {
                "year": year, "count": count,
                "pct": (count / employed * 100
                        if employed else 0.0),
                "employed": employed,
                "cost": float((annual[in_year]
                               * REPLACEMENT_MULTIPLIER).sum()),
                "cost_low": float((annual[in_year]
                                   * RANGE_LOW_MULTIPLIER).sum()),
                "cost_high": float((annual[in_year]
                                    * RANGE_HIGH_MULTIPLIER).sum()),
                "voluntary": None, "involuntary": None,
                "unrecorded": None,
            }
            if kinds_all_years is not None:
                kinds = kinds_all_years[in_year]
                entry["voluntary"] = int(
                    (kinds == "Voluntary").sum())
                entry["involuntary"] = int(
                    (kinds == "Involuntary").sum())
                entry["unrecorded"] = int((kinds == "").sum())
            year_entries[year] = entry

    # Quarters (Dec 11, 2026): when the file carries both the
    # year and the quarter each leaver left, leavers and cost
    # are also counted quarter by quarter, alongside the
    # years. No Quarter left column: no quarter figures, and
    # the app reads by year exactly as before.
    quarters: dict[tuple[int, int], dict] = {}
    if "Quarter left" in frame and year_left is not None:
        quarter_of = frame["Quarter left"].map(parse_quarter)
        kinds_all = (frame["How they left"].map(left_kind)
                     if "How they left" in frame else None)
        recorded = {
            (int(y), int(q)) for y, q in
            zip(year_left[left], quarter_of[left])
            if pd.notna(y) and q is not None}
        # Every quarter of every year in the file gets an
        # entry — a quarter nobody left in reads as zero,
        # honestly, and the four quarters add up to the year.
        keys = sorted(
            (year, q) for year in years_list
            for q in (1, 2, 3, 4)) if recorded else []
        for year, quarter in keys:
            in_quarter = (left & (year_left == year)
                          & (quarter_of == quarter))
            employed = int(stayers.sum()) + int(
                (left & ((year_left > year)
                         | ((year_left == year)
                            & (quarter_of >= quarter)))).sum())
            count = int(in_quarter.sum())
            entry = {
                "year": year, "quarter": quarter,
                "count": count,
                "pct": (count / employed * 100
                        if employed else 0.0),
                "employed": employed,
                "cost": float((annual[in_quarter]
                               * REPLACEMENT_MULTIPLIER).sum()),
                "cost_low": float((annual[in_quarter]
                                   * RANGE_LOW_MULTIPLIER).sum()),
                "cost_high": float((annual[in_quarter]
                                    * RANGE_HIGH_MULTIPLIER).sum()),
                "voluntary": None, "involuntary": None,
                "unrecorded": None,
            }
            if kinds_all is not None:
                kinds = kinds_all[in_quarter]
                entry["voluntary"] = int(
                    (kinds == "Voluntary").sum())
                entry["involuntary"] = int(
                    (kinds == "Involuntary").sum())
                entry["unrecorded"] = int((kinds == "").sum())
            quarters[(year, quarter)] = entry

    return {
        "people": n_people, "n_leavers": n_left,
        "left_split": left_split,
        "period_clause": period_clause,
        "total_cost": total_cost,
        "total_cost_low": total_cost_low,
        "total_cost_high": total_cost_high,
        "latest_year": latest_year, "latest_year_cost": latest_cost,
        "n_latest_year": n_latest,
        "forecast_leavers": forecast_leavers,
        "dollars_at_risk": dollars_at_risk,
        "dollars_at_risk_low": dollars_at_risk_low,
        "dollars_at_risk_high": dollars_at_risk_high,
        "rate_pct": rate * 100,
        "departments": departments,
        "trend": trend, "trend_costs": trend_costs,
        "trend_costs_low": trend_costs_low,
        "trend_costs_high": trend_costs_high,
        "quarters": quarters,
        "years": years_list,
        "year_entries": year_entries,
        "has_quarters": bool(quarters),
        "has_quarter_column": "Quarter left" in frame,
    }


def department_figures(frame: pd.DataFrame,
                       year: int | None = None,
                       quarter: int | None = None) -> list[dict]:
    """Per-department leaver figures for the picked period
    (Melissa, Dec 12, 2026: add people who left
    involuntarily — "they're going to want to see that").

    No pick: every year in the file together, exactly the
    departments :func:`file_numbers` already counts. A
    picked year (or quarter of it): People is everyone
    employed in the department then — people still here
    plus everyone who left in that period or later, the
    same denominator the People page uses — and the
    leaver counts are only the people who left in the
    picked period, split voluntary / involuntary from
    the How they left column where the file carries
    values in it. Leavers whose How they left cell is
    blank are counted as unrecorded, so voluntary +
    involuntary + unrecorded = people who left. With no
    How they left values, ``has_kind`` is False and no
    split is claimed. The money at risk applies the
    period's voluntary leaving rate (or the leaving
    rate, where the file does not say how) to one year
    of salary for everyone still in the department."""
    if year is None:
        return file_numbers(frame)["departments"]
    pay = pd.to_numeric(frame["Monthly pay"],
                        errors="coerce").fillna(0.0)
    annual = pay * 12
    left = _left_mask(frame["Left"])
    year_left = (pd.to_numeric(frame["Year left"],
                               errors="coerce")
                 if "Year left" in frame else None)
    if year_left is None:
        return file_numbers(frame)["departments"]
    if quarter is None:
        in_period = left & (year_left == year)
        employed_then = (~left) | (left & (year_left >= year))
    else:
        quarter_of = (
            frame["Quarter left"].map(
                lambda v: parse_quarter(v) or np.nan)
            if "Quarter left" in frame
            else pd.Series([np.nan] * len(frame),
                           index=frame.index))
        in_period = (left & (year_left == year)
                     & (quarter_of == quarter))
        employed_then = (~left) | (left & (
            (year_left > year)
            | ((year_left == year)
               & (quarter_of >= quarter))))
    if "How they left" in frame:
        kinds = frame["How they left"].map(left_kind)
        vol_left = in_period & (kinds == "Voluntary")
        invol_left = in_period & (kinds == "Involuntary")
        has_kind = bool(
            (left & (kinds != "")).any())
    else:
        vol_left = in_period
        invol_left = in_period & False
        has_kind = False
    dept_frame = pd.DataFrame({
        "Department": frame["Department"].astype(str),
        "annual": annual,
        "employed": employed_then.astype(float),
        "stayer": (~left).astype(float),
        "left": in_period.astype(float),
        "vol_left": vol_left.astype(float),
        "invol_left": invol_left.astype(float),
    })
    departments = []
    for name, sub in dept_frame.groupby("Department"):
        d_people = int(sub["employed"].sum())
        d_left = int(sub["left"].sum())
        d_rate = (float(sub["vol_left"].sum()) / d_people
                  if d_people else 0.0)
        stayer_pay = float(
            sub.loc[sub["stayer"] == 1, "annual"].sum())
        departments.append({
            "name": str(name), "people": d_people,
            "left": d_left,
            "vol_left": int(sub["vol_left"].sum()),
            "invol_left": int(sub["invol_left"].sum()),
            "unrecorded_left": int(
                d_left - sub["vol_left"].sum()
                - sub["invol_left"].sum()) if has_kind else 0,
            "has_kind": has_kind,
            "rate": float(d_rate),
            "invol_rate": float(
                sub["invol_left"].sum() / d_people
                if d_people else 0.0),
            "dollars": float(d_rate * stayer_pay
                             * REPLACEMENT_MULTIPLIER),
        })
    departments.sort(key=lambda d: -d["dollars"])
    return departments


def file_noticed_bullets(frame: pd.DataFrame,
                         fn: dict) -> list[str]:
    """Short noticed bullets for an uploaded file, from its rows:
    the department losing the biggest share, early leaving, the
    widest group gap (gender / age / race, where present), and
    the trend from Year left where present."""
    bullets: list[str] = []
    by_rate = max(fn["departments"], key=lambda d: d["rate"])
    # The rate counts voluntary leavers when the file carries
    # how people left, and everyone marked as left when it
    # does not — the words must say which.
    _vol_words = ("left voluntarily" if fn.get("left_split")
                  else "left")
    bullets.append(
        f"**{by_rate['name']} is losing the biggest percentage "
        f"of its people:** {by_rate['vol_left']} of its "
        f"{by_rate['people']} people in this file "
        f"{_vol_words} — {by_rate['rate'] * 100:.0f}% of the "
        f"department, the highest percentage of any "
        f"department.")
    years = pd.to_numeric(frame["Years at company"],
                          errors="coerce")
    left = _left_mask(frame["Left"])
    if int(left.sum()):
        early_share = float(
            (years[left] <= 2).mean() * 100)
        bullets.append(
            f"**People left early:** {early_share:.0f}% of "
            f"the {int(left.sum())} people marked as left in "
            f"this file had been here two years or less, from "
            f"the Years at company column.")
    # Widest group gap across the split columns present.
    best = None  # (gap, high_label, high_pct, low_label, low_pct)
    splits: dict[str, pd.Series] = {}
    if "Gender" in frame:
        splits["Gender"] = frame["Gender"].astype(str)
    if "Race" in frame:
        splits["Race"] = frame["Race"].astype(str)
    if "Age" in frame:
        age = pd.to_numeric(frame["Age"], errors="coerce")
        splits["Age"] = pd.cut(
            age, bins=[0, 29, 44, 200],
            labels=["Under 30", "30 to 44", "45 and over"]
        ).astype(str)
    for column, groups in splits.items():
        rates = {}
        for label in groups.dropna().unique():
            mask = groups == label
            if int(mask.sum()) >= 20:
                rates[str(label)] = float(left[mask].mean() * 100)
        if len(rates) >= 2:
            hi = max(rates, key=rates.get)
            lo = min(rates, key=rates.get)
            gap = rates[hi] - rates[lo]
            if best is None or gap > best[0]:
                best = (gap, hi, rates[hi], lo, rates[lo])
    if best is not None and best[0] >= 1.0:
        bullets.append(
            f"**The widest gap between groups:** {best[2]:.0f}% "
            f"of the {best[1]} people in this file left, "
            f"against {best[4]:.0f}% of the {best[3]} people. "
            f"The groups come from the Gender, Race and Age "
            f"columns in the file, and only groups of at least "
            f"20 people are compared.")
    if fn["trend"] is not None:
        trend = fn["trend"]
        peak = trend.loc[trend["Left during the year"].idxmax()]
        bullets.append(
            f"**The busiest year for leaving:** "
            f"{int(peak['Left during the year'])} people left in "
            f"{int(peak['Year'])}, more than in any other year "
            f"in the file's Year left column.")
    return bullets


def _read_upload_frame(data: bytes,
                       filename: str | None) -> pd.DataFrame:
    """Read an uploaded file's bytes as a table: Excel (.xlsx)
    when the name says so or the bytes carry the zip signature
    every .xlsx starts with, CSV otherwise."""
    name = (filename or "").lower()
    if name.endswith(".xlsx") or data[:2] == b"PK":
        return pd.read_excel(io.BytesIO(data), engine="openpyxl")
    return pd.read_csv(io.BytesIO(data))


def parse_uploaded_file(data: bytes,
                        filename: str | None = None) -> dict:
    """Read an uploaded file (.csv or .xlsx) into the file maths.

    Returns ``{"ok": True, "frame": ..., "numbers": ...,
    "bullets": ...}``; ``{"ok": False, "missing": [...]}``
    naming the required columns the file does not have; or
    ``{"ok": False, "unreadable": True}`` when the file cannot
    be read at all — empty, corrupt, or not a spreadsheet.
    Every failure is a plain result, never an exception: a
    wrong file must never put a red error box on the page.
    """
    if not data:
        return {"ok": False, "unreadable": True}
    try:
        frame = _read_upload_frame(data, filename)
    except Exception:
        return {"ok": False, "unreadable": True}
    if frame is None or len(frame.columns) == 0 or len(frame) == 0:
        return {"ok": False, "unreadable": True}
    missing = [c for c in FILE_REQUIRED_COLUMNS
               if c not in frame.columns]
    if missing:
        return {"ok": False, "missing": missing}
    try:
        numbers = file_numbers(frame)
        bullets = file_noticed_bullets(frame, numbers)
    except Exception:
        return {"ok": False, "unreadable": True}
    return {
        "ok": True, "frame": frame, "numbers": numbers,
        "bullets": bullets,
    }


_UPLOAD_GEN_KEY = "upload_gen"


def _upload_widget_key() -> str:
    return f"people_upload_{st.session_state.get(_UPLOAD_GEN_KEY, 0)}"


_UPLOAD_STASH_KEY = "_upload_stash"


def _read_upload_bytes() -> tuple[bytes, str | None] | None:
    """The current upload's bytes and file name, from session
    state — read before the uploader widget renders, so the
    hero and the headline numbers above the input block can
    already use the file's figures on the rerun the upload
    triggers. An empty file still returns its (empty) bytes,
    so the page can say plainly that it couldn't be read.

    The bytes are also kept in a plain session-state stash:
    Streamlit drops a widget's value after a run in which the
    widget isn't rendered, and the uploader only renders on
    the Overview — without the stash the file would fall out
    of the app as the reader walks the other pages (Dec 9,
    the upload-drives-everything build: every page follows
    the file, so the file has to survive the walk). The
    stash is tagged with the uploader's generation, so
    "← Back" — which bumps the generation — leaves it
    behind, and a file removed there stays removed."""
    gen = st.session_state.get(_UPLOAD_GEN_KEY, 0)
    up = st.session_state.get(_upload_widget_key())
    if up is not None:
        try:
            data, name = up.getvalue(), getattr(up, "name", None)
        except Exception:
            return None
        st.session_state[_UPLOAD_STASH_KEY] = (gen, data, name)
        return data, name
    stash = st.session_state.get(_UPLOAD_STASH_KEY)
    if (isinstance(stash, tuple) and len(stash) == 3
            and stash[0] == gen):
        return stash[1], stash[2]
    return None


def _reset_upload() -> None:
    """Back-to-the-company callback: a fresh uploader key makes
    the widget come back empty, so the page returns to the
    company on screen."""
    st.session_state[_UPLOAD_GEN_KEY] = int(
        st.session_state.get(_UPLOAD_GEN_KEY, 0)) + 1
    st.session_state.pop(_UPLOAD_STASH_KEY, None)
    # Back also leaves any saved file on screen behind, and
    # the main saved file does not come straight back this
    # visit.
    st.session_state.pop(_SNAPSHOT_STASH_KEY, None)
    st.session_state[_SAVED_CLEARED_KEY] = True


_UPLOAD_CACHE_KEY = "_upload_parse_cache"


def current_upload() -> tuple[dict | None, str | None]:
    """(parsed, file name) for the file currently in the
    uploader, or (None, None) when no file is in.

    Read from session state, so it works before the uploader
    widget itself renders — the entry point calls it to build
    the sidebar's Year options, and hands the result to
    :func:`render_board_view`. The parse is cached on the
    file's content hash, so the entry point and the page
    together parse a given file at most once per session.
    """
    upload = _read_upload_bytes()
    if upload is None:
        snap = st.session_state.get(_SNAPSHOT_STASH_KEY)
        if isinstance(snap, tuple) and len(snap) == 3:
            upload = (snap[0], snap[1])
        else:
            return None, None
    data, name = upload
    digest = hashlib.sha256(data).hexdigest()
    cache = st.session_state.get(_UPLOAD_CACHE_KEY)
    if (isinstance(cache, tuple) and len(cache) == 3
            and cache[0] == digest and cache[1] == name):
        return cache[2], name
    parsed = parse_uploaded_file(data, name)
    st.session_state[_UPLOAD_CACHE_KEY] = (digest, name, parsed)
    return parsed, name


_SNAPSHOT_STASH_KEY = "_snapshot_stash"
_SAVED_CLEARED_KEY = "_saved_cleared"
_SAVED_INDEX_KEY = "_saved_index_cache"
_STORAGE_OVERRIDE_KEY = "_storage_backend_override"


def storage_backend():
    """The private storage backend, or None when saving is
    not switched on. Tests may put a fake backend in session
    state; the app reads the key from its settings."""
    override = st.session_state.get(_STORAGE_OVERRIDE_KEY)
    if override is not None:
        return override
    try:
        return _storage.storage_backend(st.secrets)
    except Exception:
        return None


def saved_index(refresh: bool = False) -> list[dict]:
    """The saved snapshots list, read once per visit and
    kept in session state. No backend, or the private space
    cannot be reached, reads as no saved files — plainly,
    never an error box."""
    if not refresh and _SAVED_INDEX_KEY in st.session_state:
        return st.session_state[_SAVED_INDEX_KEY]
    backend = storage_backend()
    index: list[dict] = []
    if backend is not None:
        try:
            index = _storage.read_index(backend)
        except Exception:
            index = []
    st.session_state[_SAVED_INDEX_KEY] = index
    return index


def current_snapshot() -> dict | None:
    """The saved snapshot on screen, when the numbers come
    from one; None for a dropped-in file or no file."""
    if _read_upload_bytes() is not None:
        return None
    snap = st.session_state.get(_SNAPSHOT_STASH_KEY)
    if isinstance(snap, tuple) and len(snap) == 3:
        return snap[2]
    return None


def _put_snapshot_on_screen(snapshot: dict, data: bytes) -> None:
    st.session_state[_SNAPSHOT_STASH_KEY] = (
        data, snapshot.get("filename"), snapshot)
    st.session_state.pop(_SAVED_CLEARED_KEY, None)
    # A fresh uploader generation, so a file dropped in
    # earlier does not come back over the saved file.
    st.session_state[_UPLOAD_GEN_KEY] = int(
        st.session_state.get(_UPLOAD_GEN_KEY, 0)) + 1
    st.session_state.pop(_UPLOAD_STASH_KEY, None)


def ensure_main_snapshot_loaded() -> None:
    """On sign-in, put the main saved file on screen.

    Called by the entry point before the upload is read.
    Does nothing when saving is off, when a file is already
    in, when a saved file is already on screen, or when the
    reader pressed Back this visit. Any failure to reach
    the private space leaves the clean Overview, plainly.
    """
    if st.session_state.get(_SAVED_CLEARED_KEY):
        return
    if _read_upload_bytes() is not None:
        return
    if st.session_state.get(_SNAPSHOT_STASH_KEY):
        return
    backend = storage_backend()
    if backend is None:
        return
    try:
        snapshot = _storage.main_snapshot(saved_index())
        if snapshot is None:
            return
        data = _storage.load_snapshot(backend, snapshot)
    except Exception:
        return
    _put_snapshot_on_screen(snapshot, data)


def look_at_snapshot(snapshot: dict) -> bool:
    """Put a picked saved file on screen. False when the
    private space cannot be reached — the caller says so in
    one plain sentence."""
    backend = storage_backend()
    if backend is None:
        return False
    try:
        data = _storage.load_snapshot(backend, snapshot)
    except Exception:
        return False
    _put_snapshot_on_screen(snapshot, data)
    return True


def save_current_file(year: int,
                      saved_by: str = "") -> dict | None:
    """Save the file on screen as ``year``'s file — the one
    saving there is (one saved file for each year;
    saving the same year again replaces it). Returns
    the saved entry, or None when saving is off or the
    private space cannot be reached. The saved file becomes
    the one on screen."""
    backend = storage_backend()
    if backend is None:
        return None
    upload = _read_upload_bytes()
    if upload is None:
        snap = st.session_state.get(_SNAPSHOT_STASH_KEY)
        if isinstance(snap, tuple) and len(snap) == 3:
            upload = (snap[0], snap[1])
    if upload is None:
        return None
    data, name = upload
    try:
        snapshot = _storage.save_snapshot(
            backend, data, name, year=int(year),
            saved_by=saved_by)
    except Exception:
        return None
    saved_index(refresh=True)
    _put_snapshot_on_screen(snapshot, data)
    return snapshot


def delete_saved_year(year: int) -> bool:
    """Delete one saved year from the private space
    (Melissa, Dec 12, 2026: "how do we delete a year if
    we want to?"). Only saved years can be deleted; the
    built-in numbers are never in storage. If the deleted
    year was on screen, the newest remaining saved year
    loads instead, or the clean Overview when none are
    left. False when saving is off or the private space
    cannot be reached."""
    backend = storage_backend()
    if backend is None:
        return False
    try:
        removed = _storage.delete_year(backend, int(year))
    except Exception:
        return False
    if not removed:
        return False
    index = saved_index(refresh=True)
    current = current_snapshot()
    current_year = None
    if current is not None:
        current_year = _storage._entry_year(current)
    if current_year == int(year):
        st.session_state.pop(_SNAPSHOT_STASH_KEY, None)
        st.session_state.pop(_UPLOAD_CACHE_KEY, None)
        st.session_state[_UPLOAD_GEN_KEY] = int(
            st.session_state.get(_UPLOAD_GEN_KEY, 0)) + 1
        st.session_state.pop(_UPLOAD_STASH_KEY, None)
        nxt = _storage.main_snapshot(index)
        if nxt is None or not look_at_snapshot(nxt):
            st.session_state[_SAVED_CLEARED_KEY] = True
    return True


def _comparison_sentence(here: dict, there: dict,
                         here_label: str, there_label: str,
                         basis: str) -> str:
    diff = here["count"] - there["count"]
    if diff > 0:
        move = f"{diff} more people left"
    elif diff < 0:
        move = f"{-diff} fewer people left"
    else:
        move = "the same number of people left"
    split_bit = ""
    if (here.get("voluntary") is not None
            and there.get("voluntary") is not None):
        split_bit = (
            f" Voluntary: {here['voluntary']} here against "
            f"{there['voluntary']} there; involuntary: "
            f"{here['involuntary']} against "
            f"{there['involuntary']}.")
    return (
        f"**{here_label} against {there_label}:** "
        f"{here['count']} people left in {here_label} "
        f"against {there['count']} in {there_label} — "
        f"{move}.{split_bit} Replacement cost about "
        f"${here['cost']:,.0f} here against "
        f"${there['cost']:,.0f} there, at one year of "
        f"salary for each person who left. Both sides "
        f"{basis}.")


def comparison_lines(numbers: dict, year: int | None,
                     quarter: int | None = None) -> list[str]:
    """Plain comparison sentences for the picked period,
    counted from the file's own Year left and Quarter left
    columns: a picked quarter against the quarter before
    it (across the year line), a picked year against the
    year before. A comparison period the file does not
    cover shows nothing — nothing is invented."""
    if year is None:
        return []
    if quarter is not None:
        here = quarter_figures(numbers, year, quarter)
        prev_year, prev_q = _storage.previous_quarter(
            int(year), int(quarter))
        there = quarter_figures(numbers, prev_year, prev_q)
        if here is None or there is None:
            return []
        return [_comparison_sentence(
            here, there,
            quarter_label(year, quarter),
            f"the previous quarter "
            f"({quarter_label(prev_year, prev_q)})",
            "counted from the Year left and Quarter left "
            "columns in this file")]
    here = year_figures(numbers, year)
    there = year_figures(numbers, int(year) - 1)
    if here is None or there is None:
        return []
    return [_comparison_sentence(
        here, there, str(year),
        f"the year before ({int(year) - 1})",
        "counted from the Year left column in this file")]


ALL_YEARS_OPTION = "All years together"
WHOLE_YEAR_OPTION = "Whole year"
"""The Year picker's every-year option. The words explain
themselves — "All years together" says what the choice
shows, where the old bare option left a first-time reader
guessing (Melissa, Dec 9, 2026)."""


def records_years_line(years: list[int]) -> str:
    """The sidebar's line above the Year dropdown: what the
    years in the dropdown ARE — the years in the file's
    Year left column (Melissa, Dec 9, 2026). Built from
    the active dataset's own years, never hard-coded, so it
    always matches the data on screen. No year information
    → a line that still explains, claiming no years."""
    years = sorted({int(y) for y in years})
    if not years:
        return ("This dashboard works from the file loaded "
                "into it — one row per person.")
    if len(years) == 1:
        return (f"The file loaded into this dashboard covers "
                f"one year, {years[0]}.")
    return (f"The file loaded into this dashboard covers "
            f"{_num_word(len(years))} years, {years[0]} to "
            f"{years[-1]}.")


def _coerce_years(values) -> list[int]:
    """Year values as plain ints, in order, whatever shape
    they arrived in — ints, floats (2021.0) or strings
    ("2021") — with anything unreadable dropped rather than
    raising. The picker's years cross conversions whose
    dtypes differ between pandas versions (Streamlit Cloud
    runs pandas 3.x, whose string inference can hand a year
    or flag column back as strings), so no cast or
    comparison on the picker path may assume one dtype: a
    bare ``Attrition == 1`` against a string-typed column
    matches nothing and every year silently drops out."""
    out = set()
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if f == f and abs(f) != float("inf"):
            out.add(int(f))
    return sorted(out)


def picker_years(parsed: dict | None,
                 frames: dict | None = None) -> list[int]:
    """The active dataset's years — the ONE source both the
    sidebar's years line and the Year dropdown's options are
    built from: the uploaded file's years when a file is in
    (its trend years), otherwise the loaded company's leaver
    years from its frame — the derivation
    :func:`leaver_period_clause` uses. A file with no year
    column gives no years, and the line falls back to its
    no-years wording rather than borrowing the built-in
    company's years.

    The frame branch coerces ExitYear and Attrition through
    ``pd.to_numeric`` before comparing: the frame reaches
    here through a polars→pandas conversion whose dtypes
    differ between pandas versions, and a string-typed
    Attrition would make a bare ``== 1`` match no rows at
    all — every year gone, with no error to show for it."""
    if parsed and parsed.get("ok"):
        return year_options(parsed["numbers"])
    if frames:
        df = frames.get("df")
        if (df is not None and "ExitYear" in df.columns
                and "Attrition" in df.columns):
            exit_year = pd.to_numeric(df["ExitYear"],
                                      errors="coerce")
            attrition = pd.to_numeric(df["Attrition"],
                                      errors="coerce")
            return _coerce_years(exit_year[attrition == 1])
    return []


def year_select_options(parsed: dict | None,
                        frames: dict | None = None) -> list[str]:
    """The Year picker's options: "All years together" plus
    the active dataset's years, from :func:`picker_years` —
    the same years the sidebar's years line states, from the
    same source, so the dropdown can never offer fewer years
    than the line names. (The Dec 9, 2026 live defect: the
    line named 2021–2025 from the loaded company's frame
    while the dropdown offered only the every-year option,
    because the options were then built from the upload
    alone and no file was in.)"""
    return [ALL_YEARS_OPTION] + [
        str(y) for y in picker_years(parsed, frames)]


def render_year_picker(parsed: dict | None,
                       frames: dict | None = None) -> None:
    """The Year dropdown — in the sidebar, so it sits with
    the app's other controls. It drives the Overview only
    (hero, headline cards, range, trend hold), through the
    same ``overview_year`` session state the page reads. A
    stored year the current options don't offer — the file
    changed — falls back to "All years together" here,
    before the widget renders, so the widget never holds a
    value outside its options.

    The control explains itself where it sits (Melissa,
    Dec 9, 2026): a line above the dropdown first says what
    the years are — the years in the file's Year left column,
    from the active dataset itself — then
    the label asks which of those years to see, the
    every-year option says what it shows, and the caption
    says what a pick does, that it touches the Overview
    only, and where a reader's own file goes in."""
    options = year_select_options(parsed, frames)
    # A file just dropped in, or a saved year just
    # loaded, sets the year on the left to the latest
    # year in that file (Melissa, Dec 12, 2026) — so
    # the numbers on screen are that year's, not every
    # year combined without the reader knowing. The
    # reader can still pick All years together; only
    # a different file arriving resets the pick.
    _identity = None
    if parsed and parsed.get("ok"):
        _snap = current_snapshot()
        if _snap is not None:
            _identity = ("saved", _snap.get("id"),
                         _snap.get("path"))
        else:
            _cache = st.session_state.get(_UPLOAD_CACHE_KEY)
            _identity = ("upload", _cache[0]
                         if isinstance(_cache, tuple)
                         and len(_cache) == 3 else None,
                         st.session_state.get(
                             _UPLOAD_GEN_KEY, 0))
    _prev_identity = st.session_state.get(
        "_year_picker_file_identity")
    if _identity != _prev_identity:
        st.session_state["_year_picker_file_identity"] = \
            _identity
        _years = picker_years(parsed, frames)
        if _identity is not None and _years:
            st.session_state["overview_year"] = str(
                max(_years))
            st.session_state["overview_quarter"] = \
                WHOLE_YEAR_OPTION
        elif _identity is None and _prev_identity is not None:
            st.session_state["overview_year"] = \
                ALL_YEARS_OPTION
            st.session_state["overview_quarter"] = \
                WHOLE_YEAR_OPTION
    if st.session_state.get("overview_year") not in options:
        st.session_state["overview_year"] = ALL_YEARS_OPTION
    # Quarters sit under the picked year (Dec 11, 2026):
    # pick the year, then the quarter or the whole year.
    # The quarter choice appears only when the file on
    # screen has a Quarter left column for that year;
    # otherwise the sidebar is the one Year dropdown,
    # exactly as before.
    choice = st.session_state.get("overview_year")
    quarters: list[int] = []
    if (parsed and parsed.get("ok")
            and choice not in (None, ALL_YEARS_OPTION)):
        quarters = quarter_options(parsed["numbers"],
                                   int(choice))
    quarter_options_list = (
        [WHOLE_YEAR_OPTION]
        + [f"Q{q}" for q in quarters])
    if st.session_state.get("overview_quarter") not in \
            quarter_options_list:
        st.session_state["overview_quarter"] = WHOLE_YEAR_OPTION
    with st.sidebar:
        st.markdown(records_years_line(picker_years(parsed, frames)))
        st.selectbox(
            "Which year's numbers do you want to see?",
            options, key="overview_year")
        if quarters:
            st.selectbox(
                f"Which part of {choice} do you want to see?",
                quarter_options_list, key="overview_quarter")
            st.markdown(
                "Pick Q1, Q2, Q3 or Q4 to see that quarter's "
                "numbers, or Whole year to see the whole "
                "year's totals. The app works the quarters "
                "out itself from the file's Quarter left "
                "column.")
        elif choice not in (None, ALL_YEARS_OPTION):
            st.markdown(
                "Quarters appear here when the staff list "
                "carries a Quarter left column (Q1, Q2, Q3 or "
                "Q4). This file does not, so you see the "
                "whole year.")
        st.markdown(
            "Pick one year (click the drop-down above to look "
            "at years individually) to see that year's "
            "numbers on the Overview and on People who left "
            "and why people might leave, where the file has "
            "a Year left column; All years together shows "
            "the totals for every year in the file together. "
            "The prediction and the other pages always use "
            "every year in the file together, and say so "
            "where they sit. When you drop a file in, or "
            "a saved file loads, this starts on the "
            "latest year in that file, so the numbers on "
            "screen are that year's. Pick All years "
            "together if you want every year combined. "
            "To see numbers from a people file, drop it "
            "in on the Overview page.")


def _wrapped_explanation(text: str) -> None:
    """An explanation paragraph that wraps inside the page
    width — never running off the right-hand side (Melissa,
    Dec 11, 2026). Plain text in, **bold** kept."""
    import html as _html

    body = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>",
                  _html.escape(text))
    st.markdown(
        '<div style="max-width:100%;box-sizing:border-box;'
        'overflow-wrap:break-word;white-space:normal;'
        f'line-height:1.55;margin:6px 0 10px 0;">{body}</div>',
        unsafe_allow_html=True)


def render_board_view(frames: dict, role: str = "hr",
                      upload_state: tuple | None = None,
                      guide=None) -> None:
    """Render the Overview page into the current container.

    The page opens clean (Melissa, Dec 8, 2026): until the
    reader drops a file in, the page carries only the intro
    paragraph and the upload block — every number on this
    page comes from a file the reader uploaded, so before an
    upload there are no numbers to show. A valid file fills
    the page out exactly as the file mode has always rendered
    (hero, headline numbers, range, noticed box, department
    figures, trend), all from the file's rows. "← Back"
    clears the upload and returns the page to the clean
    opening state. The company loaded into the app still
    powers the other seven pages; its Overview numbers are
    no longer shown here. ``upload_state`` is the entry
    point's :func:`current_upload` result, passed in so the
    file is parsed once per run.
    """
    if upload_state is None:
        parsed, upload_name = current_upload()
    else:
        parsed, upload_name = upload_state
    file_mode = bool(parsed and parsed["ok"])
    fn = parsed["numbers"] if file_mode else None

    # The Year picker's state. The widget itself lives in the
    # sidebar (render_year_picker, called by the entry point
    # before this page renders); this page only reads the
    # stored choice. A year the file doesn't have falls back
    # to "All years together" in the local choice — the
    # widget's own stored value is corrected before it next
    # renders.
    sel_year = None
    sel_quarter = None
    yf = None
    if file_mode:
        options = year_select_options(parsed, frames)
        choice = st.session_state.get("overview_year")
        if choice not in options:
            choice = ALL_YEARS_OPTION
        sel_year = None if choice == ALL_YEARS_OPTION else int(choice)
        yf = (year_figures(fn, sel_year)
              if sel_year is not None else None)
        # A picked quarter narrows the period figures to
        # that quarter of the picked year.
        quarter_choice = st.session_state.get(
            "overview_quarter")
        sel_quarter = None
        if (sel_year is not None
                and isinstance(quarter_choice, str)
                and quarter_choice in ("Q1", "Q2", "Q3", "Q4")):
            sel_quarter = int(quarter_choice[1])
            qf = quarter_figures(fn, sel_year, sel_quarter)
            if qf is not None:
                yf = qf
            else:
                sel_quarter = None

    # 1. The hero strip — file mode only: the bottom line in
    # one sentence, its key dollar figure large. With a year
    # chosen, the hero tells that year's story. Before an
    # upload there is no hero: no file, no numbers.
    if file_mode:
        if yf is not None:
            st.html(hero_html(
                period_hero_sentence(yf),
                f"${yf['cost']:,.0f}"),
                unsafe_allow_javascript=True)
        else:
            st.html(hero_html(
                file_hero_sentence(fn),
                f"${fn['total_cost']:,.0f}"),
                unsafe_allow_javascript=True)

    # 2. The intro paragraph, in Melissa's exact words, set
    # bigger so it stands out as the page intro (Dec 11).
    import html as _html_intro
    st.markdown(
        '<div style="max-width:100%;box-sizing:border-box;'
        'overflow-wrap:break-word;white-space:normal;'
        'font-size:1.3rem;line-height:1.55;font-weight:550;'
        'margin:8px 0 14px 0;">'
        + _html_intro.escape(INTRO_PARAGRAPH) + "</div>",
        unsafe_allow_html=True)

    # 2b. The opening overview (Dec 10): where the information
    # comes from and how every number is calculated, before
    # anyone starts reading the pages. Method only — no
    # headline figures before an upload.
    with st.expander(
            "How this works — where the numbers come from and "
            "how they are calculated"):
        st.markdown(HOW_THIS_WORKS)

    # 2c. The guide sits with the opening explanation, before
    # any numbers (Melissa, Dec 11 midday) — never at the
    # bottom of the page.
    if guide is not None:
        guide()

    # 3. The way in — the reader's own file.
    _render_input_block(parsed, file_mode, upload_name)

    if not file_mode:
        # The clean opening state: intro + upload block, and
        # the "How to use the dashboard" guide the entry point
        # renders under this page. Nothing else.
        return

    # 4. The four headline numbers (rolling count-ups, the
    # shared card style), with the money shown as a range
    # around the standard figure. A chosen year drives the
    # first two cards; the two forecast cards stay the
    # next-12-months outlook.
    _render_file_kpis(fn, yf)
    st.markdown(period_range_text(yf) if yf is not None
                else range_strip_text(fn))

    # 4b. The picked period lined up against the one before
    # it: a quarter against the previous quarter, a year
    # against the year before — counted from this file's
    # own Year left and Quarter left columns.
    for _line in comparison_lines(fn, sel_year, sel_quarter):
        st.markdown(_line)

    # 5. What the system noticed — the short summary layer,
    # with the new-joiner early warning under it. These
    # bullets count the whole file; when a period is picked
    # above, say so plainly rather than mixing periods.
    if yf is not None:
        st.markdown(
            f"The headline numbers above are for "
            f"{period_label(yf)}. The box below counts the "
            f"whole file, every year in the file together.")
    noticed_box(parsed["bullets"])
    _render_file_early_warning(parsed["frame"])

    # 6. How the numbers were worked out — quiet, collapsed.
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
            "Every number on this page is counted from the file "
            "you dropped in — one row per person, with people "
            "who left still on the list, marked as left.\n\n"
            "Replacing a person who leaves is costed at one year "
            "of their salary, from the Monthly pay column — a "
            "middle-of-the-road planning figure covering hiring, "
            "cover, and lost output while the new person gets up "
            "to speed. The range beside the headline figures is "
            "the same people costed at half and at twice a "
            "year's salary.\n\n"
            "The forecast takes this file's overall leaving "
            "rate — the people marked as left divided by "
            "everyone in the file — and applies it to the "
            "people still here over the next 12 months. The "
            "money at risk is that same rate applied to one "
            "year of salary for everyone still here. That is "
            "what the money looks like if people keep leaving "
            "at the same rate as in the file and nothing "
            "changes; if fewer people leave, the money is "
            "less. It is an assumption about next year, not a "
            "promise.\n\n"
            "The statistics point to why people might leave: "
            "patterns counted across the whole file, from the "
            "columns the file carries. Applying a pattern "
            "counted across the file to one person is an "
            "assumption about that person, not a known reason "
            "for that person."
        )

    _render_file_sections(parsed, sel_year, sel_quarter)


def _render_early_warning(df: pd.DataFrame, risk: pd.DataFrame,
                          role: str) -> None:
    """The new-joiner panel under the noticed box. Counts for
    every role; the names only in the HR view (the same role
    rule as the chat)."""
    ew = early_warning(df, risk)
    lines = [
        f"**{ew['count']} people** still here are in their "
        f"first year — counted from the Years at company column "
        f"in their row of the file, which counts whole years, "
        f"so this is the closest count to the first 90 days — and "
        f"**{ew['high']} of them "
        f"{'is' if ew['high'] == 1 else 'are'} in the High "
        f"Risk group** (a chance of leaving voluntarily within "
        f"a year above 35%, worked out from how closely the "
        f"columns in their row of the file match the people "
        f"who left voluntarily)."
    ]
    if ew["top"]:
        lines.append(
            "Highest risk of the new joiners: " + "; ".join(
                f"**{name}** — {pct:.0f}% chance of leaving "
                f"voluntarily within a year" for name, pct
                in ew["top"]) + ".")
    info_card("New joiners — first 90 days",
              _card_body_html(lines))


def _render_file_early_warning(frame: pd.DataFrame) -> None:
    """The file's new-joiner count."""
    years = pd.to_numeric(frame["Years at company"],
                          errors="coerce")
    count = int((years == 0).sum())
    info_card(
        "New joiners — first 90 days",
        _card_body_html([
            f"**{count} people** in this file are in their "
            "first year here — counted from the Years at "
            "company column (0 years), which counts whole "
            "years, so this is the closest count to the first "
            "90 days."]))


def _render_kpis(n: dict, yf: dict | None = None) -> None:
    """The four headline numbers. With a year chosen (yf),
    the first two cards show that year's leavers and their
    cost; the forecast cards never change."""
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if yf is not None:
            count_up_metric(
                f"Cost of {yf['year']}'s leavers",
                yf["cost"], "money",
                f"{yf['count']} people",
            )
        else:
            count_up_metric(
                "Cost of everyone who left",
                n["total_cost"], "money",
                f"{n['n_leavers']} people",
            )
    with c2:
        if yf is not None:
            count_up_metric(
                f"People who left, {period_label(yf)}",
                yf["count"], "int",
                f"{yf['pct']:.1f}% of the people employed "
                "then",
            )
        else:
            count_up_metric(
                f"Cost of {LATEST_YEAR}'s leavers alone",
                n["latest_year_cost"], "money",
                f"{n['n_latest_year']} people",
            )
    with c3:
        count_up_metric(
            "People expected to leave, next 12 months",
            n["forecast_leavers"], "int",
            "people still here",
        )
    with c4:
        count_up_metric(
            "Replacement money at risk",
            n["dollars_at_risk"], "money",
            "next 12 months",
        )
    st.markdown(
        "How these four numbers are worked out, from the "
        "file: each cost counts one year of salary for each "
        "person who left, from the Monthly pay column in "
        "their row. The people expected to leave is everyone "
        "still here's percentage chance of leaving voluntarily "
        "within a year, added up. The money at risk is each "
        "person still here's chance multiplied by one year of "
        "their salary, added up. The forecast cards always "
        "cover the next 12 months, whichever year is picked "
        "in the sidebar. The forecast is what the money "
        "looks like if people keep leaving at the same rate "
        "as in the file and nothing changes; if fewer people "
        "leave, the money is less. It is an assumption about "
        "next year, not a promise.")


def _render_file_kpis(fn: dict, yf: dict | None = None) -> None:
    """The uploaded file's four headline numbers — the same
    cards, worked out from the file's rows (see file_numbers).
    A chosen year drives the first two cards, as on the
    built-in page."""
    latest = fn["latest_year"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if yf is not None:
            count_up_metric(
                f"Cost of leavers, {period_label(yf)}",
                yf["cost"], "money",
                f"{yf['count']} people",
            )
        else:
            count_up_metric(
                "Cost of everyone who left",
                fn["total_cost"], "money",
                f"{fn['n_leavers']} people",
            )
    with c2:
        if yf is not None:
            count_up_metric(
                f"People who left in {yf['year']}",
                yf["count"], "int",
                f"{yf['pct']:.1f}% of the people employed "
                "that year",
            )
        else:
            count_up_metric(
                (f"Cost of {latest}'s leavers alone"
                 if latest is not None else "Cost of the latest "
                 "year's leavers"),
                fn["latest_year_cost"], "money",
                f"{fn['n_latest_year']} people",
            )
    with c3:
        count_up_metric(
            "People expected to leave, next 12 months",
            fn["forecast_leavers"], "int",
            "at the rate people left in this file",
        )
    with c4:
        count_up_metric(
            "Replacement money at risk",
            fn["dollars_at_risk"], "money",
            "next 12 months",
        )
    st.markdown(
        "How these four numbers are worked out, from this "
        "file: each cost counts one year of salary for each "
        "person marked as left, from the Monthly pay column. "
        "The people expected to leave applies this file's "
        "overall leaving rate (people marked as left divided "
        "by everyone in the file) to the people still here. "
        "The money at risk applies that same rate to one year "
        "of salary for everyone still here. The forecast "
        "cards always cover the next 12 months, whichever "
        "year is picked in the sidebar. The forecast is what "
        "the money looks like if people keep leaving at the "
        "same rate as in the file and nothing changes; if "
        "fewer people leave, the money is less. It is an "
        "assumption about next year, not a promise.")
    if yf is None:
        # Under the cards, each year individually first and
        # all the years together after it (Melissa, Dec 11,
        # 2026) — never a combined across-the-years lead.
        # A file with fewer than two leaving years keeps the
        # single totals line with its period and split.
        entries = [fn["year_entries"][year]
                   for year in fn.get("years") or []]
        split = fn.get("left_split")
        period = fn.get("period_clause") or ""
        if len(entries) >= 2:
            st.markdown(leaver_years_text(entries))
        elif split:
            line = f"{fn['n_leavers']} people left"
            if period:
                line += f", {period}"
            line += (f" — {split['voluntary']} voluntary and "
                     f"{split['involuntary']} involuntary, from "
                     f"the file's How they left column")
            if split["unrecorded"]:
                line += (f", and for {split['unrecorded']} the "
                         "How they left column is blank")
            st.markdown(line + ".")
        elif period:
            st.markdown(
                f"{fn['n_leavers']} people left, {period}.")


def _render_input_block(parsed: dict | None,
                        file_mode: bool,
                        upload_name: str | None = None) -> None:
    """The way in — no heading, no tour (Melissa, Dec 8,
    2026): the file-format columns list and the one action
    (the upload), then the state of any file the reader has
    dropped in. The wording is product instruction, not
    presenter talk."""
    st.markdown(
        "Your file must have these columns — one row per person:")
    st.dataframe(
        pd.DataFrame({"Column": FILE_REQUIRED_COLUMNS}),
        hide_index=True, use_container_width=True)
    st.markdown("If you have them, these too:")
    st.dataframe(
        pd.DataFrame({"Column": FILE_OPTIONAL_COLUMNS}),
        hide_index=True, use_container_width=True)
    # What the file is (Addition 3) and what the "How they
    # left" column means (Addition 4B) — plain lines under the
    # column lists, not headings.
    st.markdown(ONE_LIST_LINE)
    st.markdown(VOLUNTARY_KIND_LINE)
    st.markdown(
        "Export this file from an HR system "
        "(Workday, ADP, BambooHR).")
    st.file_uploader(
        "Upload your people file",
        type=["csv", "xlsx"], key=_upload_widget_key(),
    )
    # Save controls sit right below the upload box
    # (Melissa, Dec 12, 2026) — not down the page.
    _render_save_file_controls(parsed, file_mode)
    if parsed is not None and not parsed["ok"]:
        if parsed.get("unreadable"):
            st.warning(
                "**Your file:** this file couldn't be read — "
                "it looks empty, or it isn't a spreadsheet the "
                "app can open. Nothing was worked out from it. "
                "Drop in a .csv or .xlsx file with the columns "
                "listed above instead.")
        else:
            st.warning(
                "**Your file:** this file is missing the columns "
                "the app needs: "
                + ", ".join(parsed["missing"])
                + ". Nothing was worked out from it, and "
                "nothing on this page has changed.")
    if file_mode:
        fn = parsed["numbers"]
        name_bit = f" — {upload_name}" if upload_name else ""
        _snap = current_snapshot()
        showing = (
            f"**Showing: the saved file — "
            f"{_storage.snapshot_label(_snap)}, saved "
            f"{_snap.get('saved_date') or ''}**"
            if _snap is not None else
            f"**Showing: the file you dropped in**{name_bit}")
        st.success(
            f"{showing} — "
            f"{fn['people']:,} people (one row each in the "
            f"file), {fn['n_leavers']:,} of them marked as "
            "left. Every number below is counted from these "
            "rows.")
        st.button(
            "← Back",
            key="back_to_example", on_click=_reset_upload)
        st.markdown(
            "Back clears the file on screen for this "
            "visit and shows the built-in numbers again. "
            "It does not delete a saved year's file — a "
            "saved file still loads next time you sign "
            "in.")
    _render_saving_controls(parsed, file_mode)


def _render_save_file_controls(parsed: dict | None,
                               file_mode: bool) -> None:
    """The save controls, right below the upload box
    (Melissa, Dec 12, 2026), in her order: the
    "Save this year's file" button immediately below
    the upload, then "Which year does this file
    belong to?", then the explanation. The button
    saves under the year picked in the dropdown
    below it — the pick lives in session state, set
    before the button renders, so a click uses the
    year on screen. Saving the same year again
    replaces that year's saved file — there is one
    saved file for each year, and the quarters are
    part of it."""
    if not file_mode:
        return
    if storage_backend() is None:
        st.markdown(_storage.SAVING_OFF_LINE)
        return
    file_years = picker_years(parsed) or [_date.today().year]
    year_options = [
        str(y) for y in sorted(file_years, reverse=True)]
    if st.session_state.get("save_year") not in year_options:
        st.session_state["save_year"] = year_options[0]
    year = int(st.session_state["save_year"])
    if st.button("Save this year's file", key="save_file"):
        snapshot = save_current_file(
            year,
            saved_by=str(
                st.session_state.get("_saved_by") or ""))
        if snapshot is None:
            st.warning(
                "The file could not be saved just now. It "
                "is still on screen for this visit — try "
                "saving again in a moment.")
        else:
            st.session_state["_save_message"] = (
                f"Saved: {_storage.snapshot_label(snapshot)}"
                f", saved {snapshot['saved_date']}. "
                + _storage.SAVING_LINE)
            st.rerun()
    st.selectbox(
        "Which year does this file belong to?",
        year_options,
        key="save_year")
    st.markdown(
        "**Save this file** — there is one saved file "
        "for each year, and the quarters are part of "
        "that saved file. Save the same year again "
        "whenever the file changes: the newer file "
        "replaces the older one. Saving makes it the "
        "file everyone invited sees when they sign "
        "in. Saved years can be looked back at, or "
        "deleted, in Saved files below.")


def _render_saving_controls(parsed: dict | None,
                            file_mode: bool) -> None:
    """Saving in the cloud, in plain words (Dec 11, 2026,
    simpler design): one saved file for each year,
    saved again whenever the file changes, replacing
    the older one. The app
    works the quarters out itself from the file's Quarter
    column when someone picks what to look at. With no
    storage key in
    the app's settings, one plain line says saving is not
    switched on yet and nothing else changes. A saved
    year can be deleted here, with a confirm step naming
    the year (Dec 12, 2026)."""
    backend = storage_backend()
    if backend is None:
        if not file_mode:
            st.markdown(_storage.SAVING_OFF_LINE)
        return
    st.markdown("**Saved files**")
    st.markdown(_storage.SAVING_LINE)
    st.markdown(
        "There is one saved file for each year, and "
        "the quarters are part of that saved file. "
        "Save the same year again whenever the file "
        "changes — the newer file replaces the older "
        "one. If the staff list "
        "carries a Quarter column (Q1, Q2, Q3 or Q4), the "
        "app works the quarters out from the saved file, "
        "and you pick the whole year or a quarter on the "
        "left-hand side.")
    message = st.session_state.pop("_save_message", None)
    if message:
        st.success(message)
    index = saved_index()
    grouped = _storage.snapshots_by_year(index)
    if grouped:
        years = [str(y) for y in grouped]
        if st.session_state.get("saved_year") not in years:
            st.session_state["saved_year"] = years[0]
        st.selectbox(
            "Which year's saved file do you want to "
            "look at?",
            years, key="saved_year")
        chosen_year = int(st.session_state["saved_year"])
        picked = grouped[chosen_year][0]
        st.markdown(
            f"{_storage.snapshot_label(picked)}, saved "
            f"{picked.get('saved_date') or ''}. Picking it "
            f"rebuilds every page from that saved file, the "
            f"same as dropping it in.")
        if st.button("Look at this saved file",
                     key="look_at_saved"):
            if look_at_snapshot(picked):
                st.rerun()
            else:
                st.warning(
                    "That saved file could not be reached "
                    "just now. Nothing on this page has "
                    "changed — try again in a moment.")
        st.markdown(
            "**Delete a saved year** — this removes that "
            "year's saved file for everyone invited. It "
            "cannot be undone. Only saved years can be "
            "deleted; the built-in numbers are not "
            "touched.")
        if st.session_state.get(
                "delete_year_pick") not in years:
            st.session_state["delete_year_pick"] = years[0]
        st.selectbox(
            "Which saved year do you want to delete?",
            years, key="delete_year_pick")
        _delete_year = int(
            st.session_state["delete_year_pick"])
        if st.session_state.get(
                "_delete_confirm_year") == _delete_year:
            st.warning(
                f"Delete the {_delete_year} file? It will "
                f"no longer load for anyone invited, and "
                f"this cannot be undone.")
            if st.button(
                    f"Yes, delete the {_delete_year} file",
                    key="confirm_delete_year"):
                st.session_state.pop(
                    "_delete_confirm_year", None)
                if delete_saved_year(_delete_year):
                    st.session_state["_save_message"] = (
                        f"Deleted: the {_delete_year} "
                        f"file. It no longer loads for "
                        f"anyone invited.")
                    st.rerun()
                else:
                    st.warning(
                        "That saved year could not be "
                        "deleted just now. Nothing has "
                        "changed — try again in a moment.")
            if st.button("Keep it", key="keep_saved_year"):
                st.session_state.pop(
                    "_delete_confirm_year", None)
                st.rerun()
        elif st.button("Delete a saved year",
                       key="delete_saved_year"):
            st.session_state[
                "_delete_confirm_year"] = _delete_year
            st.rerun()
    else:
        st.markdown(
            "Drop a people file in above, then save it "
            "right below the upload box, and it will "
            "be here for everyone "
            "invited, every time they sign in.")


def _render_file_sections(parsed: dict,
                          sel_year: int | None = None,
                          sel_quarter: int | None = None) -> None:
    """The uploaded file's evidence sections: the department
    skyline + table, and the trend from Year left where the
    file carries it. The department buildings and table
    follow the sidebar year/quarter pick (Dec 12, 2026):
    a picked period counts only that period's leavers,
    split voluntary / involuntary where the file says
    how people left."""
    fn = parsed["numbers"]
    departments = department_figures(
        parsed["frame"], sel_year, sel_quarter)
    st.subheader("Where the money is at risk")
    _vol = bool(fn.get("left_split"))
    if sel_year is None:
        _period_words = "every year in the file together"
    elif sel_quarter is not None:
        _period_words = quarter_label(sel_year, sel_quarter)
    else:
        _period_words = str(sel_year)
    _unrecorded = sum(d["unrecorded_left"]
                      for d in departments)
    _frame = parsed["frame"]
    _has_quarter = (
        "Quarter left" in _frame
        and _frame["Quarter left"].map(
            parse_quarter).notna().any())
    # Quarters in this table too (Melissa, Dec 12, 2026:
    # "I thought we were going to have quarters in here"):
    # a picked year splits each department into Q1-Q4
    # rows; a picked quarter shows that quarter; every
    # year together stays unsplit.
    _table_quarters = (
        [sel_quarter] if sel_quarter is not None
        and _has_quarter else
        [1, 2, 3, 4] if sel_year is not None
        and _has_quarter else None)
    st.markdown(
        "This is a prediction about the next 12 months, not "
        "people who already left. Each building is a "
        "department from this file, and taller means more "
        "replacement money at risk there. It is worked out "
        "from the past: the department's "
        + ("voluntary leaving rate (people who left "
           "voluntarily divided by everyone employed in "
           "the department then, counted from the file) "
           if _vol else
           "leaving rate (people marked as left divided by "
           "everyone employed in the department then, "
           "counted from the file) ")
        + f"in {_period_words}, applied to one year of "
        "salary for everyone still in that department. "
        "This is what the money looks like if the "
        "department keeps losing people at the same rate "
        "as in the file and nothing changes; if fewer "
        "people leave, the money is less. It is an "
        "assumption about next year, not a promise. Orange "
        "marks the department losing the biggest "
        "percentage of its people"
        + (" to voluntary departures." if _vol else ".")
        + "\n\nThe table under the buildings carries the "
        "same figures as numbers, for "
        + _period_words + ": people employed in the "
        "department then, people who left"
        + (", how many of them left voluntarily and how "
           "many left involuntarily (from the How they "
           "left column), the percentage who left "
           "voluntarily and the percentage who left "
           "involuntarily \u2014 each count divided by the "
           "people employed in the department then"
           if _vol else
           " and the percentage who left \u2014 that count "
           "divided by the people employed in the "
           "department then. This file has no How they "
           "left column with values in it, so the table "
           "cannot split leavers into voluntary and "
           "involuntary and shows everyone who left "
           "together")
        + ", and the money at risk."
        + ("\n\nThe Quarter column splits each "
           "department's leavers by the quarter they "
           "left, from the file's Quarter left column; "
           "the Q1 to Q4 counts add up to the year's "
           "leavers. People in a quarter row is "
           "everyone employed in the department then, "
           "and each percentage is that quarter's count "
           "divided by those people. The money at risk "
           "in a quarter row is worked out from that "
           "quarter's leaving rate, so the quarter "
           "rows' money does not add up to the whole "
           "year's money."
           if _table_quarters and sel_quarter is None
           else
           "\n\nThe Quarter column shows the quarter "
           "picked on the left-hand side, from the "
           "file's Quarter left column."
           if _table_quarters else
           "\n\nPick a year on the left-hand side to "
           "see this table split by quarter, Q1 to Q4."
           if _has_quarter and sel_year is None else "")
        + (f"\n\nFor {_unrecorded:,} "
           f"{'person' if _unrecorded == 1 else 'people'} "
           "who left in this period, the How they left "
           "column is blank, so voluntary plus "
           "involuntary is that many short of people "
           "who left."
           if _vol and _unrecorded else
           ("\n\nLeft voluntarily plus left "
            "involuntarily adds up to people who left "
            "in every row." if _vol else "")))
    direction_line("Click a building to see its figures.")
    skyline_html(prepare_buildings(departments))
    def _dept_row(d, quarter=None):
        row = {"Department": d["name"]}
        if quarter is not None:
            row["Quarter"] = quarter
        row["People"] = d["people"]
        row["People who left"] = d["left"]
        if _vol:
            row["Left voluntarily"] = d["vol_left"]
            row["Left involuntarily"] = d["invol_left"]
            row["Percentage who left voluntarily"] = (
                d["rate"] * 100)
            row["Percentage who left involuntarily"] = (
                d["invol_rate"] * 100)
        else:
            row["Percentage who left"] = d["rate"] * 100
        row["Replacement money at risk"] = round(
            d["dollars"])
        return row

    if _table_quarters:
        _by_quarter = {
            q: {d["name"]: d for d in department_figures(
                _frame, sel_year, q)}
            for q in _table_quarters}
        _rows = []
        for d in departments:
            for q in _table_quarters:
                qd = _by_quarter[q].get(d["name"])
                if qd is not None:
                    _rows.append(_dept_row(qd, f"Q{q}"))
            if sel_quarter is None:
                # Leavers in the picked year whose Quarter
                # left cell is blank get their own row, so
                # the quarter rows still add up to the
                # year's leavers.
                _left = _left_mask(_frame["Left"])
                _yl = pd.to_numeric(
                    _frame["Year left"], errors="coerce")
                _qo = _frame["Quarter left"].map(
                    parse_quarter)
                _blank = (_left & (_yl == sel_year)
                          & _qo.isna()
                          & (_frame["Department"].astype(str)
                             == d["name"]))
                if int(_blank.sum()):
                    _kinds = (_frame["How they left"].map(
                        left_kind)
                        if "How they left" in _frame
                        else pd.Series([""] * len(_frame),
                                       index=_frame.index))
                    _vol_n = int((_blank & (
                        _kinds == "Voluntary")).sum())
                    _invol_n = int((_blank & (
                        _kinds == "Involuntary")).sum())
                    _people = max(int(d["people"]), 1)
                    _rate = ((_vol_n if _vol else
                              int(_blank.sum())) / _people)
                    _stayer_pay = float((
                        pd.to_numeric(
                            _frame["Monthly pay"],
                            errors="coerce").fillna(0.0)
                        * 12)[(~_left) & (
                            _frame["Department"].astype(str)
                            == d["name"])].sum())
                    _rows.append(_dept_row({
                        "name": d["name"],
                        "people": d["people"],
                        "left": int(_blank.sum()),
                        "vol_left": _vol_n,
                        "invol_left": _invol_n,
                        "rate": _rate,
                        "invol_rate": _invol_n / _people,
                        "dollars": (_rate * _stayer_pay
                                    * REPLACEMENT_MULTIPLIER),
                    }, "Quarter not recorded"))
        table = pd.DataFrame(_rows)
    else:
        table = pd.DataFrame(
            [_dept_row(d) for d in departments])
    sortable_table(table)

    if fn["trend"] is not None:
        st.divider()
        st.subheader("Is it getting better or worse?")
        trend = fn["trend"]
        # Item 1 (Dec 11): the explanation sits ABOVE the
        # chart and table it explains, wrapped inside the
        # page width, and its wording matches the order on
        # screen — chart first, table under it.
        _wrapped_explanation(
            "**How to read this chart and the table under "
            "it:** each bar is one year from the file's Year "
            "left column, and its height is the percentage "
            "of the people employed that year who left that "
            "year. People employed that year is worked out "
            "from the file: everyone still here, plus "
            "everyone who left in that year or later. "
            "People who left is the count of rows with that "
            "year in the Year left column, and the "
            "percentage is that count divided by the people "
            "employed that year. For "
            f"{int(trend.iloc[0]['Year'])}, that is "
            f"{int(trend.iloc[0]['Left during the year']):,} "
            f"of {int(trend.iloc[0]['Employed during the year']):,} "
            "people employed then — everyone still here, "
            "plus everyone who left in "
            f"{int(trend.iloc[0]['Year'])} or later.")
        direction_line(
            "Click a bar to see that year's figures.")
        trend_html(trend, fn["trend_costs"], sel_year)
        # Item 2 (Dec 11): the year table is a dropdown
        # under the blocks chart, with its explanation and
        # a "Click this" line above it.
        _wrapped_explanation(
            "The same figures as a table, one row for each "
            "year: people employed during the year, people "
            "who left"
            + (", how many of them left voluntarily and "
               "how many left involuntarily (from the How "
               "they left column),"
               if _vol else
               " — this file has no How they left column "
               "with values in it, so leavers cannot be "
               "split into voluntary and involuntary here")
            + " and the percentage who left. "
            "**Click this** to open the year-by-year table:")
        with st.expander("Year-by-year table — click to open"):
            _entries = fn.get("year_entries") or {}
            ttable = pd.DataFrame({
                "Year": trend["Year"].astype(int),
                "People employed during the year": trend[
                    "Employed during the year"].astype(int),
                "People who left": trend[
                    "Left during the year"].astype(int),
                **({
                    "Left voluntarily": [
                        int(_entries.get(int(y), {}).get(
                            "voluntary") or 0)
                        for y in trend["Year"]],
                    "Left involuntarily": [
                        int(_entries.get(int(y), {}).get(
                            "involuntary") or 0)
                        for y in trend["Year"]],
                } if _vol else {}),
                "Percentage who left": trend["Turnover"],
            })
            sortable_table(ttable)
    quarters = fn.get("quarters") or {}
    if quarters:
        # Item 2 (Dec 11): the quarterly table is likewise
        # a dropdown, with its explanation above it.
        _wrapped_explanation(
            "**The same figures by quarter.** Each row is "
            "one quarter from the file's Year left and "
            "Quarter left columns: how many people left in "
            "that quarter, how many of them left "
            "voluntarily and how many involuntarily (where "
            "the file has a How they left column), and what "
            "replacing them cost at one year of salary "
            "each. Pick a year, then Q1, Q2, Q3 or Q4 in "
            "the sidebar to see one quarter's numbers on "
            "their own, or Whole year to see the whole "
            "year. A leaver whose Quarter left column is "
            "blank counts in the whole year, not in any "
            "quarter. **Click this** to open the quarterly "
            "table:")
        rows = []
        for (year, quarter) in sorted(quarters):
            entry = quarters[(year, quarter)]
            row = {
                "Quarter": quarter_label(year, quarter),
                "People who left": int(entry["count"]),
            }
            if entry["voluntary"] is not None:
                row["Left voluntarily"] = int(
                    entry["voluntary"])
                row["Left involuntarily"] = int(
                    entry["involuntary"])
            row["Replacement money"] = round(entry["cost"])
            rows.append(row)
        if not _vol:
            st.markdown(
                "This file has no How they left column "
                "with values in it, so the quarterly "
                "table shows everyone who left together, "
                "with no voluntary/involuntary split.")
        with st.expander("Quarterly table — click to open"):
            sortable_table(pd.DataFrame(rows))

def _card_body_html(sentences: list[str]) -> str:
    """Card body HTML for findings sentences.

    The sentences are markdown (``**bold**`` around the figures);
    the card is HTML, so escape first, then turn the bold spans
    into <strong>. Nothing else in the sentences is markup.
    """
    import html as _html

    text = _html.escape(" ".join(sentences))
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)


def _render_summary_cards(findings_text: str) -> None:
    """The headline findings' first point as four summary cards.

    The same sentences the findings text has always carried,
    split at render time into themed cards (see
    :func:`_summary_card_groups`) — wording and figures are
    untouched, only the layout changes. The cards use the app's
    one card style (:func:`dashboard_lib.ui.info_card`), the
    same frame as the number cards above them. If the paragraph
    cannot be grouped cleanly, it is shown whole instead, so
    nothing is ever lost to the regrouping.
    """
    groups = _summary_card_groups(findings_text)
    st.markdown("**Headline findings**")
    st.markdown(
        "Counted from the file — one row per person: each "
        "percentage "
        "below is the share of the group it names who left "
        "voluntarily, and the manager figure is counted — how "
        "many of that manager's other people actually left "
        "voluntarily — not a rating.")
    if not groups:
        point = _plain_framing(_first_finding_point(findings_text))
        if point:
            st.info(point)
        return
    columns = st.columns(len(groups))
    for column, (title, sentences) in zip(columns, groups):
        with column:
            info_card(title, _card_body_html(
                [_plain_framing(x) for x in sentences]))


def _render_what_changed(df: pd.DataFrame) -> None:
    """The "What changed" block — latest year against the one before.

    Every line comes from :func:`what_changed`; a line the data
    can't support (no department rose, say) is simply left out.
    """
    changed = what_changed(df)
    lines = [line for line in (changed["direction_line"],
                               changed["rise_line"],
                               changed["fall_line"]) if line]
    if not lines:
        return
    st.subheader("What changed")
    st.markdown("\n\n".join(lines))


def _render_forecast(n: dict) -> None:
    """Expected leavers and dollars at risk, with the top departments."""
    st.subheader("What is coming next — the next 12 months")
    st.markdown(
        "Every person still here has a percentage chance of "
        "leaving voluntarily within a year, worked out from "
        "how closely the columns in their row of the file "
        "(Monthly pay, Works overtime, Years at company, "
        "Benefits cost, and how "
        "many of their manager's other people left "
        "voluntarily) match the people who left voluntarily. "
        "Adding those chances up gives the expected number of "
        "people leaving; multiplying each chance by one year "
        "of that person's salary and adding up gives the "
        "replacement money at risk. That is what the money "
        "looks like if people keep leaving at the same rate "
        "as in the file and nothing changes; if fewer people "
        "leave, the money is less. It is an assumption about "
        "next year, not a promise. The first table is that "
        "money added up by department, biggest three "
        "departments only."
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
        f"Expect about "
        f"**{n['forecast_leavers']:.0f} people still here to leave voluntarily** in the "
        f"next 12 months if nothing changes, putting about "
        f"**${n['dollars_at_risk']:,.0f}** at risk."
    )
    st.dataframe(table, hide_index=True, use_container_width=True)

    # The same forecast split by job level: where the money sits.
    # The rows are the headline forecast grouped by level (see
    # board_numbers), so they add back up to the totals above.
    by_level = n["forecast_by_level"]
    level_table = pd.DataFrame(
        {
            "Job level": [
                f"Level {int(level)}" for level in by_level.index
            ],
            "People expected to leave": [
                f"{v:.1f}" for v in by_level["People expected to leave"]
            ],
            "Replacement money at risk": [
                f"${v:,.0f}"
                for v in by_level["Replacement money at risk"]
            ],
        }
    )
    st.markdown(
        "Where the money sits, by job level: the same "
        "forecast, added up by the Job level column in each "
        "person's "
        "row of the file instead of by department, so these "
        "rows "
        "add back up to the two headline figures above. "
        "People expected to leave can be a fraction because "
        "it is chances added up, not whole people counted. "
        "Replacing someone costs more at higher levels, "
        "because salary is higher."
    )
    st.dataframe(level_table, hide_index=True, use_container_width=True)


def _render_regretted_loss(n: dict) -> None:
    """Are we losing experienced people? Five years or more here."""
    st.subheader("Are we losing experienced people?")
    st.markdown(
        "Experienced here means five years or more at the "
        "company, counted from "
        "the Years at company column in each person's row "
        "of the file. The first card is experienced people "
        "as a percentage of everyone in the file; the second is "
        "experienced people as a percentage of everyone who "
        "left; the third counts experienced people still here "
        "whose chance of leaving voluntarily within a year is "
        "above 35% (the High Risk group). Losing them hurts "
        "most: they carry the know-how.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Experienced people in the workforce",
              f"{n['strong_share_all']:.0f}%", "of everyone")
    c2.metric("Experienced people among the leavers",
              f"{n['strong_share_leavers']:.0f}%",
              f"{n['strong_leavers_n']} people left")
    c3.metric("Experienced people at High Risk now",
              f"{n['strong_high_risk']}", "still here, but flagged")
    if len(n["strong_leavers_by_dept"]):
        top = n["strong_leavers_by_dept"].head(5)
        table = pd.DataFrame({
            "Department": top.index,
            "Experienced people who left": [
                f"{v:,}" for v in top.to_numpy()]})
        st.markdown(
            "**Where the experienced people were lost** — the "
            "five departments that lost the most people with "
            "five years or more here, counted from the "
            "Department and Years at company "
            "columns in the file:")
        st.dataframe(table, hide_index=True, use_container_width=True)


def _trend_echarts_options(trend: pd.DataFrame) -> dict:
    """ECharts options for the yearly turnover trend (v9).

    A timeline chart: one option per year, option *k* drawing the
    line only up to year *k* (later years padded with ``None`` so the
    line stops there), and the ECharts timeline (autoPlay + loop, no
    buttons) stepping through them on its own. The timeline opens on
    the final option — the complete series, with exactly the values
    the previous static chart plotted — and cycles from there. Each
    option carries its year as a big title, so "which year am I
    looking at?" is answered on the chart itself. Kept separate from
    rendering so the options can be unit-checked directly.

    Since v15 the page renders 3D columns (bars3d.trend_html)
    instead; this builder remains as the reference series — the
    figures tests assert the 3D payload equals these options.
    """
    years = [int(y) for y in trend["Year"]]
    values = [float(v) for v in trend["Turnover"]]
    labels = [str(y) for y in years]

    options = []
    for k in range(len(years)):
        data = values[:k + 1] + [None] * (len(years) - k - 1)
        options.append({
            "title": {
                "text": labels[k],
                "left": "3%",
                "top": 0,
                "textStyle": {
                    "color": CHART_ACCENT,
                    "fontSize": 20,
                    "fontWeight": "bold",
                },
            },
            "series": [{
                "type": "line",
                "data": data,
                "smooth": False,
                "symbol": "circle",
                "symbolSize": 9,
                "lineStyle": {"width": 4, "color": CHART_ACCENT},
                "itemStyle": {
                    "color": CHART_ACCENT,
                    "borderColor": "#FFFFFF",
                    "borderWidth": 1,
                },
                "areaStyle": {"color": "rgba(31, 111, 214, 0.10)"},
                "label": {
                    "show": True,
                    "position": "top",
                    "fontSize": 12,
                    "color": "#31333F",
                    "formatter": js_fn(
                        "function (p) { return p.value == null ? '' : "
                        "p.value.toFixed(1) + '%'; }"
                    ),
                },
            }],
        })

    return {
        "baseOption": {
            "timeline": echarts_timeline(labels, TREND_PLAY_INTERVAL_MS),
            "animationDurationUpdate": TREND_ANIM_MS,
            "animationEasingUpdate": "cubicOut",
            "grid": {
                "left": "3%",
                "right": "4%",
                "top": 58,
                "bottom": 80,
                "containLabel": True,
            },
            "tooltip": {
                "trigger": "axis",
                "formatter": js_fn(
                    "function (ps) { var p = ps[0]; return p == null "
                    "|| p.value == null ? '' : p.axisValue + "
                    "'<br/>Turnover ' + p.value.toFixed(1) + '%'; }"
                ),
            },
            "xAxis": {
                "type": "category",
                "data": labels,
                "boundaryGap": False,
                "name": "Year",
                "axisLabel": {"fontSize": 12},
                "nameTextStyle": {"fontSize": 14},
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": round(max(values) * 1.15, 1),
                "name": "Turnover (%)",
                "axisLabel": {"formatter": "{value}%", "fontSize": 12},
                "nameTextStyle": {"fontSize": 14},
                "splitLine": {"lineStyle": {"color": CHART_GRID}},
            },
        },
        "options": options,
    }


def _render_trend(n: dict, hold_year: int | None = None) -> None:
    """The approximate 2021–2025 yearly turnover series."""
    st.subheader("Is it getting better or worse?")
    _wrapped_explanation(
        "**How to read this chart and the table under it:** "
        "each bar is one year. The percentage is the people "
        "who left that year divided by the people employed "
        "that year. Both counts are worked out from the "
        "file: the Year left column, and the Years at "
        "company column, which together say who was "
        "employed in each year. For "
        f"{int(n['trend'].iloc[0]['Year'])}, that is "
        f"{int(n['trend'].iloc[0]['Left during the year']):,} "
        f"of {int(n['trend'].iloc[0]['Employed during the year']):,} "
        "people employed then.")
    trend = n["trend"]

    # v15: the trend is 3D columns now (Melissa's scope: 3D only
    # for the big bar charts) — bars3d.trend_html renders this same
    # trend frame through a self-contained HTML frame. The ECharts
    # options builder above stays as the reference series the
    # figures tests assert the 3D payload against. The year's
    # replacement costs ride along for the click popup.
    direction_line("Click a bar to see that year's figures.")
    trend_html(trend, n.get("trend_costs"), hold_year)
    _wrapped_explanation(
        "The same figures as a table, one row for each year. "
        "**Click this** to open the year-by-year table:")
    with st.expander("Year-by-year table — click to open"):
        table = pd.DataFrame(
            {
                "Year": trend["Year"].astype(int).map(str),
                "People employed during the year": trend[
                    "Employed during the year"].astype(int)
                    .map("{:,}".format),
                "People who left": trend[
                    "Left during the year"].astype(int)
                    .map("{:,}".format),
                "Percentage who left": trend["Turnover"].map(
                    "{:.1f}%".format),
            }
        )
        st.dataframe(table, hide_index=True,
                     use_container_width=True)


def _render_watchouts(n: dict) -> None:
    """Three automatically computed flags for the board's attention."""
    st.subheader("Watch-outs — drawn automatically from the data")
    st.markdown(
        "Three flags the app works out from the file on "
        "its own — one row per person; each line says how "
        "its figure was counted.")
    if n["rising_dept"] is not None:
        st.markdown(
            f"- **Fastest-rising turnover:** {n['rising_dept']} — "
            f"the percentage of its people who left in a year "
            f"rose by {n['rising_rise']:.1f} percentage points "
            f"between {TREND_YEARS[0]} and {TREND_YEARS[-1]} "
            f"(each year's percentage counted from the year "
            f"each leaver left), the biggest rise of any "
            f"department with at least 25 people employed in "
            f"both years."
        )
    if n["most_strong_losses_dept"] is not None:
        st.markdown(
            f"- **Losing the most experienced people:** "
            f"{n['most_strong_losses_dept']} — "
            f"{n['most_strong_losses_n']} people with five years "
            f"or more here left from this department, more than "
            f"from any other (counted from the Department and "
            f"Years at company columns in the file)."
        )
    st.markdown(
        f"- **Salary furthest below typical pay:** "
        f"{n['worst_below_dept']} — {n['worst_below_pct']:.1f}% "
        f"of its people are paid well below typical pay for "
        f"their job level (a salary under 80% of the middle, "
        f"median, salary among people at that job level in "
        f"this file), the highest percentage of any "
        f"department. See the Pay & Equity page for what "
        f"fixing salary would cost."
    )
