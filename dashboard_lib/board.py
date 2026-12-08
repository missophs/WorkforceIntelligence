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

import re

import numpy as np
import pandas as pd
import streamlit as st

from .bars3d import trend_html
from .config import CHART_ACCENT, CHART_GRID
from .skyline import prepare_buildings, skyline_html
from .ui import count_up_metric, echarts_timeline, info_card, js_fn

REPLACEMENT_MULTIPLIER = 1.0
TREND_YEARS = [2021, 2022, 2023, 2024, 2025]
LATEST_YEAR = 2025

# How the trend chart plays itself (v9: an ECharts timeline native
# to the chart — see dashboard_lib.ui.echarts_timeline): a new year
# every ~1.4s, each step eased over 0.9s so the line visibly grows.
TREND_PLAY_INTERVAL_MS = 1400
TREND_ANIM_MS = 900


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
    rating = df["PerformanceRating"].to_numpy()

    total_cost = float((annual[is_leaver] * REPLACEMENT_MULTIPLIER).sum())
    latest_mask = is_leaver & (exit_year == LATEST_YEAR)
    latest_cost = float(
        (annual[latest_mask] * REPLACEMENT_MULTIPLIER).sum())

    forecast_leavers = float(prob.sum())
    dollars_at_risk = float(
        (prob * annual * REPLACEMENT_MULTIPLIER).sum())
    # The same forecast split by job level — identical inputs and
    # arithmetic, just grouped, so the level rows sum back to the
    # two headline figures exactly.
    level = df["JobLevel"].to_numpy()
    forecast_by_level = (
        pd.DataFrame({
            "Level": level,
            "Expected leavers": prob,
            "Replacement money at risk": (
                prob * annual * REPLACEMENT_MULTIPLIER),
        })
        .groupby("Level").sum()
        .reindex([1, 2, 3, 4, 5]).fillna(0.0)
    )
    risk_by_dept = (
        pd.DataFrame({"Department": dept,
                      "at_risk": prob * annual * REPLACEMENT_MULTIPLIER})
        .groupby("Department")["at_risk"].sum()
        .sort_values(ascending=False)
    )

    strong = rating == 4
    strong_share_all = float(strong.mean() * 100)
    strong_share_leavers = float(strong[is_leaver].mean() * 100)
    strong_leavers_tenure = (
        df.loc[is_leaver & strong, "YearsAtCompany"]
        .astype(float).mean()
    )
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
        f"{rise['to']} people left in {last_year}, up from "
        f"{rise['from']} in {prev_year}."
        if rise is not None else None)
    fall_line = (
        f"**Biggest fall in leavers:** {fall['department']} — "
        f"{fall['to']} people left in {last_year}, down from "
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
    frame = pd.DataFrame({
        "Department": dept,
        "at_risk": prob * annual * REPLACEMENT_MULTIPLIER,
        "left": (df["Attrition"] == 1).astype(float),
    })
    agg = (frame.groupby("Department")
           .agg(dollars=("at_risk", "sum"), rate=("left", "mean"))
           .sort_values("dollars", ascending=False))
    return [
        {"name": str(name), "dollars": float(row["dollars"]),
         "rate": float(row["rate"])}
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
    # How long the top performers who left had been at the company —
    # losing someone hurts more when they carried years of know-how.
    tenure_words = ""
    if n.get("strong_leavers_avg_tenure") is not None:
        tenure_words = (
            f", and they had been here about "
            f"{n['strong_leavers_avg_tenure']:.1f} years on average")
    if n["strong_share_leavers"] > n["strong_share_all"]:
        regretted_words = (
            f"**the company is losing its best people faster than "
            f"everyone else**: {n['strong_share_leavers']:.0f}% of the "
            f"people who left were top performers (rated 4 of 4), "
            f"against {n['strong_share_all']:.0f}% of the whole "
            f"workforce{tenure_words}")
    else:
        regretted_words = (
            f"top performers are **not** leaving faster than everyone "
            f"else: {n['strong_share_leavers']:.0f}% of the people who "
            f"left were rated 4 of 4, against "
            f"{n['strong_share_all']:.0f}% of the whole workforce"
            f"{tenure_words}")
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
    "Losing our best people",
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
        f"2. **Hold on to top performers.** "
        f"{n['strong_leavers_n']} people rated 4 of 4 have already "
        f"left, and {n['strong_high_risk']} more are in the High "
        f"Risk group now.\n"
        f"3. **Fix pay where it is furthest below band.** In "
        f"{n['worst_below_dept']}, {n['worst_below_pct']:.1f}% of "
        f"people are paid below their own pay band — the worst "
        f"share in the company.\n\n"
        f"And doing nothing has a price: about "
        f"**${n['dollars_at_risk']:,.0f}** of replacement cost is "
        f"at risk over the next 12 months, from about "
        f"{n['forecast_leavers']:.0f} expected leavers."
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_board_view(frames: dict) -> None:
    """Render the Overview tab into the current Streamlit container."""
    df = frames["df"]
    risk = frames["risk"]
    n = board_numbers(df, risk)

    st.markdown(
        "The one-page summary for the top of the company: what people "
        "leaving costs, what is coming next, whether the company is "
        "losing its best people, and what to watch. Every number is "
        f"worked out live from {frames['tenant']['name']}'s own "
        "numbers."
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

    # The 3D skyline (v14): the same forecast dollars, one building
    # per department — see dashboard_lib.skyline for how and why it
    # is built the way it is.
    st.subheader("Where the money is at risk")
    st.markdown(
        "Each building is a department. Taller means more money at "
        "risk if people leave. Orange marks the department losing "
        "the biggest share of its people."
    )
    skyline_html(prepare_buildings(skyline_data(df, risk)))

    _render_summary_cards(frames.get("findings", ""))

    st.subheader("What to do first")
    st.markdown(what_to_do_first(n))

    _render_what_changed(df)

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
            "Expected leavers": [
                f"{v:.1f}" for v in by_level["Expected leavers"]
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
                    "color": "#333333",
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

    # v15: the trend is 3D columns now (Melissa's scope: 3D only
    # for the big bar charts) — bars3d.trend_html renders this same
    # trend frame through a self-contained HTML frame. The ECharts
    # options builder above stays as the reference series the
    # figures tests assert the 3D payload against.
    trend_html(trend)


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
