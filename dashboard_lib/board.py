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

import numpy as np
import pandas as pd
import streamlit as st

from .bars3d import trend_html
from .config import CHART_ACCENT, CHART_GRID
from .skyline import prepare_buildings, skyline_html
from .ui import (
    count_up_metric, direction_line, echarts_timeline, info_card,
    js_fn, noticed_box,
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
            f"Turnover **rose** in the latest year — {t_last:.1f}% "
            f"of people left in {last_year}, up from {t_prev:.1f}% "
            f"in {prev_year}.")
    elif t_prev - t_last > 0.05:
        direction_line = (
            f"Turnover **fell** in the latest year — {t_last:.1f}% "
            f"of people left in {last_year}, down from {t_prev:.1f}% "
            f"in {prev_year}.")
    else:
        direction_line = (
            f"Turnover **held steady** in the latest year — about "
            f"{t_last:.1f}% of people left in {last_year}, much the "
            f"same as {t_prev:.1f}% in {prev_year}.")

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
        f"{rise['from']} in {prev_year}."
        if rise is not None else None)
    fall_line = (
        f"**Biggest fall in leavers:** {fall['department']} — "
        f"{fall['to']} {'person' if fall['to'] == 1 else 'people'} "
        f"left in {last_year}, down from "
        f"{fall['from']} in {prev_year}."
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
    voluntary = ((df["Attrition"] == 1)
                 & (df.get("LeftKind", "") == "Voluntary")) \
        if "LeftKind" in df else (df["Attrition"] == 1)
    frame = pd.DataFrame({
        "Department": dept,
        "at_risk": np.where(current, prob, 0.0) * annual
        * REPLACEMENT_MULTIPLIER,
        "left": voluntary.astype(float),
    })
    agg = (frame.groupby("Department")
           .agg(dollars=("at_risk", "sum"), rate=("left", "mean"),
                people=("left", "size"), left=("left", "sum"))
           .sort_values("dollars", ascending=False))
    return [
        {"name": str(name), "dollars": float(row["dollars"]),
         "rate": float(row["rate"]), "people": int(row["people"]),
         "left": int(row["left"])}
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
        f"alone. Of the people who left, {n.get('n_voluntary', 0)} "
        f"voluntary and {n.get('n_involuntary', 0)} involuntary. "
        f"On trend, {trend_words}. {regretted_words}. "
        f"Looking ahead, about "
        f"**{n['forecast_leavers']:.0f} people to leave in the next "
        f"12 months**, "
        f"putting about **${n['dollars_at_risk']:,.0f}** of replacement "
        f"cost at risk. The single biggest watch-out is **{top_dept}**, "
        f"where ${top_money:,.0f} of that risk sits."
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


def what_to_do_first(n: dict) -> str:
    """The "What to do first" block — the app assembling its own
    findings into actions, so the reader doesn't have to piece the
    page together themselves.

    Template text, computed numbers — every figure is one the rest
    of this page already computes: the department holding the most
    replacement money at risk, the top-performer losses, the
    department whose pay sits furthest below band, and the cost of
    doing nothing (the headline money at risk).
    """
    top_dept = str(n["top_risk_departments"].index[0])
    top_money = float(n["top_risk_departments"].iloc[0])
    return (
        f"1. **Start with {top_dept}.** ${top_money:,.0f} of the "
        f"replacement money at risk sits there — more than in any "
        f"other department — so a retention effort pays back "
        f"fastest there.\n"
        f"2. **Hold on to experienced people.** "
        f"{n['strong_leavers_n']} people with five years or more "
        f"here have already left, and {n['strong_high_risk']} "
        f"more experienced "
        f"{'person is' if n['strong_high_risk'] == 1 else 'people are'} "
        f"in the High Risk group now.\n"
        f"3. **Fix pay where it is furthest below the band "
        f"middle.** In {n['worst_below_dept']}, "
        f"{n['worst_below_pct']:.1f}% of people are paid below "
        f"the middle of their pay band — the highest percentage "
        f"in the company.\n\n"
        f"And doing nothing has a price: about "
        f"**${n['dollars_at_risk']:,.0f}** of replacement cost is "
        f"at risk over the next 12 months, from about "
        f"{n['forecast_leavers']:.0f} people expected to leave."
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
    "**Where the information comes from.** One list of people "
    "records: everyone who worked at the company during the "
    "period, including the people who left, who stay on the "
    "list marked as left, with the year they left and how "
    "they left — voluntary (they decided to go) or involuntary "
    "(the company ended it). Each row holds hard records a "
    "company already has: department, job, level, monthly "
    "pay, years at the company, who their manager is, "
    "overtime, and benefits cost in dollars. There are no "
    "ratings and no survey scores anywhere in this app, and "
    "nobody is asked anything.\n\n"
    "**Who might leave next.** The app learns from what "
    "actually happened — everyone who left voluntarily, "
    "everyone who stayed, and what the leavers had in "
    "common — then scores each person still here by how "
    "closely they match that pattern. The percentage is "
    "their chance of leaving voluntarily within one year. "
    "Above 35% is High Risk, above 15% up to 35% is "
    "Moderate, 15% or below is Low. The reasons under a "
    "person are their own facts, biggest push first. Even "
    "the manager number is counted: how many of that "
    "manager's other people left voluntarily. A score is a "
    "pattern match, not a certainty.\n\n"
    "**The money.** Replacing a person who leaves is costed "
    "at one year of their pay, with the range from half to "
    "twice a year's pay shown beside it. Money at risk adds "
    "up, for everyone still here, their chance of leaving "
    "times what replacing them would cost.\n\n"
    "**The pages.** Why People Leave separates who already "
    "left from who might leave next. Risk Explorer looks at "
    "one person still here at a time. Survival Curves "
    "compare when two groups tend to leave. Fairness Audit "
    "checks the model treats every group fairly — gender, "
    "age and race are never part of a person's score. Pay & "
    "Equity shows where pay sits against the band middle "
    "and links to the full pay audit. What we can do to "
    "save it ranks the levers by the dollars each one "
    "protects. Export takes the lists out as spreadsheets."
)

HERO_NAVY = "#10243E"


def hero_sentence(n: dict) -> str:
    """The hero strip's one sentence, built from board_numbers."""
    return (
        f"People who left have cost about "
        f"${n['total_cost']:,.0f} in replacement costs — and with "
        f"about {n['forecast_leavers']:.0f} more people expected "
        f"to leave in the next 12 months, another "
        f"${n['dollars_at_risk']:,.0f} is at risk."
    )


def file_hero_sentence(fn: dict) -> str:
    """The hero sentence when the page shows an uploaded file."""
    return (
        f"People who left have cost about "
        f"${fn['total_cost']:,.0f} in replacement costs — and at "
        f"the rate people left in this file, about "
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
        f"**The range:** at half a year's pay per person who "
        f"left, people who left have cost about "
        f"**${n['total_cost_low']:,.0f}** "
        f"and **${n['dollars_at_risk_low']:,.0f}** is at risk; "
        f"at twice a year's pay, **${n['total_cost_high']:,.0f}** "
        f"and **${n['dollars_at_risk_high']:,.0f}**. Worked out "
        f"at between half and twice a year's pay per person who "
        f"leaves — the range research firms use."
    )


def year_options(numbers: dict) -> list[int]:
    """The years the Year dropdown offers: the trend's years,
    in order. Works for board_numbers and file_numbers — same
    trend shape. The values pass through
    :func:`_coerce_years`, so a trend whose Year column
    arrived as floats or strings yields the same years."""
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
        f"**The range for {yf['year']}:** at half a year's "
        f"pay per leaver, replacing them would have cost about "
        f"**${yf['cost_low']:,.0f}**; at twice a year's pay, "
        f"**${yf['cost_high']:,.0f}**."
    )


def year_hero_sentence(yf: dict) -> str:
    """The hero sentence when a single year is chosen."""
    return (
        f"In {yf['year']}, {yf['count']} people left, and "
        f"replacing them cost about ${yf['cost']:,.0f}."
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
                f"**People leave managers:** people whose manager "
                f"had already lost the most people left voluntarily "
                f"at {hi:.0f}%, against {lo:.0f}% for people whose "
                f"manager had lost the fewest. That manager number "
                f"is counted from the records, not a rating.")
    early = float(df.loc[df["YearsAtCompany"] <= 2,
                         "Attrition"].mean() * 100)
    rest = float(df.loc[df["YearsAtCompany"] > 2,
                        "Attrition"].mean() * 100)
    bullets.append(
        f"**People left early:** {early:.0f}% of people in "
        f"their first two years left, against {rest:.0f}% of "
        f"everyone else.")
    bullets.append(
        f"**Experienced people:** "
        f"{n['strong_share_leavers']:.0f}% of the people who "
        f"left had been here five years or more, against "
        f"{n['strong_share_all']:.0f}% of the workforce.")
    if n["rising_dept"] is not None:
        bullets.append(
            f"**Fastest-rising turnover:** {n['rising_dept']} — "
            f"up {n['rising_rise']:.1f} points since "
            f"{TREND_YEARS[0]}.")
    if n["most_strong_losses_dept"] is not None:
        bullets.append(
            f"**Most experienced people lost:** "
            f"{n['most_strong_losses_dept']} — "
            f"{n['most_strong_losses_n']} people with five years "
            f"or more here left from there.")
    bullets.append(
        f"**Pay furthest below band:** {n['worst_below_dept']} "
        f"— {n['worst_below_pct']:.1f}% of its people are paid "
        f"below their pay band.")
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
        f"people left in {changed['last_year']}, against "
        f"{t_prev:.1f}% in {changed['prev_year']}.")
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
    "Gender", "Age", "Race", "Works overtime",
    "Benefits cost",
    # How each leaver left: voluntary / involuntary. The
    # records loaded up will have it; predictions learn from
    # the voluntary leavers only.
    "How they left",
]

# What the file IS, in one plain sentence (Dec 9, Addition 3):
# one list of everyone, leavers included as marked rows. The
# upload block shows it and the dashboard guide repeats it.
ONE_LIST_LINE = (
    "Your file is one list of everyone who worked at the "
    "company during the period: people who left are still "
    "rows in the list, marked as left, with the year they "
    "left — the app counts the marked rows, and counts them "
    "by that year column for the year-by-year figures."
)

# What the "How they left" column means, in plain words
# (Dec 9, Addition 4B).
VOLUNTARY_KIND_LINE = (
    "If you know it, the 'How they left' column says how "
    "each person who left went: voluntary means they "
    "decided to go; involuntary means the company ended it."
)


def left_kind(value) -> str:
    """Map a "How they left" cell to "Voluntary" /
    "Involuntary" / "" (not recorded), tolerantly: Quit,
    Resigned and Retired count as voluntary; Fired, Laid off
    and Terminated count as involuntary; anything else —
    blank, "Unknown", free text that matches neither — is
    not recorded, and no split is claimed for it."""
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
    ExitYear values for the people who left: "across the five
    years in the data (2021–2025)" for the built-in data,
    "across the three years in this file, 2023–2025" for an
    upload. A single year reads "in 2025". No recorded exit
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
    if from_file:
        return (f"across the {_num_word(len(years))} years in "
                f"this file, {span}")
    return (f"across the {_num_word(len(years))} years in the "
            f"data ({span})")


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
        vol_left = left & (frame["How they left"].map(left_kind)
                           == "Voluntary")
    else:
        vol_left = left
    dept_frame = pd.DataFrame({
        "Department": frame["Department"].astype(str),
        "annual": annual, "left": left.astype(float),
        "vol_left": vol_left.astype(float),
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
            "rate": float(d_rate),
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
    # leaver has a recorded kind — otherwise no split exists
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
    }


def file_noticed_bullets(frame: pd.DataFrame,
                         fn: dict) -> list[str]:
    """Short noticed bullets for an uploaded file, from its rows:
    the department losing the biggest share, early leaving, the
    widest group gap (gender / age / race, where present), and
    the trend from Year left where present."""
    bullets: list[str] = []
    by_rate = max(fn["departments"], key=lambda d: d["rate"])
    bullets.append(
        f"**{by_rate['name']} is losing the biggest percentage "
        f"of its people:** {by_rate['rate'] * 100:.0f}% of its "
        f"{by_rate['people']} people left.")
    years = pd.to_numeric(frame["Years at company"],
                          errors="coerce")
    left = _left_mask(frame["Left"])
    if int(left.sum()):
        early_share = float(
            (years[left] <= 2).mean() * 100)
        bullets.append(
            f"**People left early:** {early_share:.0f}% of "
            f"the people who left had been here two years or "
            f"less.")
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
            f"**The widest gap between groups:** {best[1]} left "
            f"at {best[2]:.0f}%, against {best[4]:.0f}% for "
            f"{best[3]}.")
    if fn["trend"] is not None:
        trend = fn["trend"]
        peak = trend.loc[trend["Left during the year"].idxmax()]
        bullets.append(
            f"**The busiest year for leaving:** "
            f"{int(peak['Left during the year'])} people left in "
            f"{int(peak['Year'])}.")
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


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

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
    st.session_state[_UPLOAD_GEN_KEY] = (
        int(st.session_state.get(_UPLOAD_GEN_KEY, 0)) + 1)
    st.session_state.pop(_UPLOAD_STASH_KEY, None)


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


ALL_YEARS_OPTION = "All years together"
"""The Year picker's whole-period option. The words explain
themselves — "All years together" says what the choice
shows, where the old bare option left a first-time reader
guessing (Melissa, Dec 9, 2026)."""


def records_years_line(years: list[int]) -> str:
    """The sidebar's line above the Year dropdown: what the
    years in the dropdown ARE — the years of people records
    the dashboard holds (Melissa, Dec 9, 2026). Built from
    the active dataset's own years, never hard-coded, so it
    always matches the data on screen. No year information
    → a line that still explains, claiming no years."""
    years = sorted({int(y) for y in years})
    if not years:
        return ("This dashboard holds the people records "
                "loaded into it.")
    if len(years) == 1:
        return (f"This dashboard holds people records for "
                f"one year, {years[0]}.")
    return (f"This dashboard holds people records for "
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
    while the dropdown offered only the whole-period option,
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
    the years are — the years of people records the
    dashboard holds, from the active dataset itself — then
    the label asks which of those years to see, the
    whole-period option says what it shows, and the caption
    says what a pick does, that it touches the Overview
    only, and where a reader's own file goes in."""
    options = year_select_options(parsed, frames)
    if st.session_state.get("overview_year") not in options:
        st.session_state["overview_year"] = ALL_YEARS_OPTION
    with st.sidebar:
        st.markdown(records_years_line(picker_years(parsed, frames)))
        st.selectbox(
            "Which year's numbers do you want to see?",
            options, key="overview_year")
        st.markdown(
            "Pick one year to see that year's numbers on "
            "the Overview; All years together shows the "
            "totals for the whole period. This only changes "
            "the Overview \u2014 the other pages always use all "
            "the years. To see numbers from a people file, "
            "drop it in on the Overview page.")


def render_board_view(frames: dict, role: str = "hr",
                      upload_state: tuple | None = None) -> None:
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
    yf = None
    if file_mode:
        options = year_select_options(parsed, frames)
        choice = st.session_state.get("overview_year")
        if choice not in options:
            choice = ALL_YEARS_OPTION
        sel_year = None if choice == ALL_YEARS_OPTION else int(choice)
        yf = (year_figures(fn, sel_year)
              if sel_year is not None else None)

    # 1. The hero strip — file mode only: the bottom line in
    # one sentence, its key dollar figure large. With a year
    # chosen, the hero tells that year's story. Before an
    # upload there is no hero: no file, no numbers.
    if file_mode:
        if yf is not None:
            st.html(hero_html(
                year_hero_sentence(yf),
                f"${yf['cost']:,.0f}"),
                unsafe_allow_javascript=True)
        else:
            st.html(hero_html(
                file_hero_sentence(fn),
                f"${fn['total_cost']:,.0f}"),
                unsafe_allow_javascript=True)

    # 2. The intro paragraph, in Melissa's exact words.
    st.markdown(INTRO_PARAGRAPH)

    # 2b. The opening overview (Dec 10): where the information
    # comes from and how every number is calculated, before
    # anyone starts reading the pages. Method only — no
    # headline figures before an upload.
    with st.expander(
            "How this works — where the numbers come from and "
            "how they are calculated"):
        st.markdown(HOW_THIS_WORKS)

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
    st.markdown(year_range_text(yf) if yf is not None
                else range_strip_text(fn))

    # 5. What the system noticed — the short summary layer,
    # with the new-joiner early warning under it.
    noticed_box(parsed["bullets"])
    _render_file_early_warning(parsed["frame"])

    # 6. How the numbers were worked out — quiet, collapsed.
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
            "Replacing a person who leaves is costed at one year "
            "of their pay — a middle-of-the-road planning figure "
            "covering hiring, cover, and lost output while the "
            "new person gets up to speed.\n\n"
            "The forecast applies this file's overall leaving "
            "rate to the people still here, over the next "
            "12 months."
        )

    _render_file_sections(parsed, sel_year)


def _render_early_warning(df: pd.DataFrame, risk: pd.DataFrame,
                          role: str) -> None:
    """The new-joiner panel under the noticed box. Counts for
    every role; the names only in the HR view (the same role
    rule as the chat)."""
    ew = early_warning(df, risk)
    lines = [
        f"**{ew['count']} people** are in their first year "
        f"here — the data counts whole years, so this is the "
        f"closest count to the first 90 days — and "
        f"**{ew['high']} of them "
        f"{'is' if ew['high'] == 1 else 'are'} in the High "
        f"Risk group.**"
    ]
    if role == "hr" and ew["top"]:
        lines.append(
            "Highest risk: " + "; ".join(
                f"**{name}** — {pct:.0f}% chance of leaving "
                f"within a year" for name, pct in ew["top"]) + ".")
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
            "first year here."]))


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
                f"People who left in {yf['year']}",
                yf["count"], "int",
                f"{yf['pct']:.1f}% of the people employed "
                "that year",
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
                f"Cost of {yf['year']}'s leavers",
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
    if yf is None:
        # Under the cards, the totals carry their period
        # (Addition 1) and — when the file records how each
        # person left — the voluntary / involuntary split
        # (Addition 4B), in the agreed format.
        split = fn.get("left_split")
        period = fn.get("period_clause") or ""
        if split:
            line = f"{fn['n_leavers']} people left"
            if period:
                line += f", {period}"
            line += (f" — {split['voluntary']} voluntary, "
                     f"{split['involuntary']} involuntary")
            if split["unrecorded"]:
                line += (f", and {split['unrecorded']} have no "
                         "reason recorded")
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
        st.success(
            f"**Showing: the file you dropped in**{name_bit} — "
            f"{fn['people']:,} people, {fn['n_leavers']:,} of "
            "them left.")
        st.button(
            "← Back",
            key="back_to_example", on_click=_reset_upload)


def _render_file_sections(parsed: dict,
                          sel_year: int | None = None) -> None:
    """The uploaded file's evidence sections: the department
    skyline + table, and the trend from Year left where the
    file carries it."""
    fn = parsed["numbers"]
    st.subheader("Where the money is at risk")
    st.markdown(
        "Each building is a department. Taller "
        "means more money at risk if people leave voluntarily. "
        "Orange marks the department losing the biggest "
        "percentage of its people to voluntary departures."
    )
    direction_line("Click a building to see its figures.")
    skyline_html(prepare_buildings(fn["departments"]))
    table = pd.DataFrame({
        "Department": [d["name"] for d in fn["departments"]],
        "People": [f"{d['people']:,}" for d in fn["departments"]],
        "People who left": [
            f"{d['left']:,}" for d in fn["departments"]],
        "Percentage who left voluntarily": [
            f"{d['rate'] * 100:.1f}%" for d in fn["departments"]],
        "Replacement money at risk": [
            f"${d['dollars']:,.0f}" for d in fn["departments"]],
    })
    st.dataframe(table, hide_index=True, use_container_width=True)

    if fn["trend"] is not None:
        st.divider()
        st.subheader("Is it getting better or worse?")
        trend = fn["trend"]
        ttable = pd.DataFrame({
            "Year": trend["Year"].astype(int).map(str),
            "People employed during the year": trend[
                "Employed during the year"].astype(int)
                .map("{:,}".format),
            "People who left": trend[
                "Left during the year"].astype(int)
                .map("{:,}".format),
            "Percentage who left": trend["Turnover"].map("{:.1f}%".format),
        })
        st.dataframe(ttable, hide_index=True,
                     use_container_width=True)
        st.markdown(
            "Worked out from the Year left column: everyone "
            "still here, plus everyone who left in that year or "
            "later, counts as employed that year.")
        direction_line(
            "Click a bar to see that year's figures.")
        trend_html(trend, fn["trend_costs"], sel_year)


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
    if not groups:
        point = _first_finding_point(findings_text)
        if point:
            st.markdown("**Headline findings**")
            st.info(point)
        return
    st.markdown("**Headline findings**")
    columns = st.columns(len(groups))
    for column, (title, sentences) in zip(columns, groups):
        with column:
            info_card(title, _card_body_html(sentences))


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
        "leaving voluntarily within a year. Adding those chances "
        "up gives the expected number of people leaving; "
        "weighting each chance by that person's pay gives the "
        "replacement money at risk."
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
        "Where the money sits, by level — replacing someone costs "
        "more at higher levels, because pay is higher."
    )
    st.dataframe(level_table, hide_index=True, use_container_width=True)


def _render_regretted_loss(n: dict) -> None:
    """Are we losing experienced people? Five years or more here."""
    st.subheader("Are we losing experienced people?")
    st.markdown(
        "Experienced here means five years or more at the "
        "company — a hard record, not a rating. Losing them "
        "hurts most: they carry the know-how.")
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
        st.markdown("**Where the experienced people were lost:**")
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
    trend = n["trend"]
    table = pd.DataFrame(
        {
            "Year": trend["Year"].astype(int).map(str),
            "People employed during the year": trend[
                "Employed during the year"].astype(int).map("{:,}".format),
            "People who left": trend[
                "Left during the year"].astype(int).map("{:,}".format),
            "Percentage who left": trend["Turnover"].map("{:.1f}%".format),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)

    # v15: the trend is 3D columns now (Melissa's scope: 3D only
    # for the big bar charts) — bars3d.trend_html renders this same
    # trend frame through a self-contained HTML frame. The ECharts
    # options builder above stays as the reference series the
    # figures tests assert the 3D payload against. The year's
    # replacement costs ride along for the click popup.
    direction_line("Click a bar to see that year's figures.")
    trend_html(trend, n.get("trend_costs"), hold_year)


def _render_watchouts(n: dict) -> None:
    """Three automatically computed flags for the board's attention."""
    st.subheader("Watch-outs — drawn automatically from the data")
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
            f"- **Losing the most experienced people:** "
            f"{n['most_strong_losses_dept']} — "
            f"{n['most_strong_losses_n']} people with five years "
            f"or more here left from this department."
        )
    st.markdown(
        f"- **Pay furthest below band:** {n['worst_below_dept']} — "
        f"{n['worst_below_pct']:.1f}% of its people are paid below "
        f"their pay band, the worst share in the company (see the "
        f"Pay & Equity page for what fixing pay would cost)."
    )
