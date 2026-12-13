"""Risk Explorer tab — all of the risk material lives here.

Order on the page (Dec 10, 2026 evening round): first the
general material — what the risk percentage is and how it is
worked out, the risk groups explained in full, the honest
test, and what pushes people toward leaving — and only then an
individual employee or a whole department. For one person:
their story in plain words, their forecast, the reasons
behind their percentage, what to do, why employees stay
(published research), and what if one thing changed.

The statistics point to why people leave: counted
patterns across the file, applied to the columns in each
person's row in the file. Applying a pattern to one person
is an assumption about that person, labelled as such.
Only people still here are shown. Age, gender and race are
never reasons and never part of a percentage.
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from .artifacts import build_shap_explainer
from .best_fix import render_best_fix
from .board import skyline_data
from .config import CHART_ACCENT, CHART_GRID, SURVIVAL_XMAX_YEARS
from .exit_story import render_exit_story
from .reasons import (
    PROTECTED_KEYS,
    PUSH_EXCLUDED_KEYS,
    STAY_RESEARCH,
    STAY_RESEARCH_CLOSING,
    _reason_for,  # re-exported for tests/callers
    group_shap_reasons,
    join_plain,
    manager_rate_text,
    missing_columns_sentence,
    panel_reasons,
    present_column_phrases,
    reasons_column_sentence,
    salary_vs_typical_text,
    years_clause,
    years_in_file_text,
)
from .recommendations import build_recommendations
from .ui import (
    decode_onehot,
    direction_line,
    echarts_document,
    echarts_html,
    js_fn,
    page_intro,
    sortable_table,
    tier_badge,
)

# How long this page's ECharts figures take to draw themselves.
# The survival line drawing itself shows the sequence of the
# forecast — the chance of still being here falling year by
# year — and the reasons bars grow to their lengths, strongest
# reason last to settle. Both re-animate when the selected
# person changes (animation on data update), so a new person's
# chart is visibly *theirs*, not a silent swap.
SURVIVAL_ANIM_MS = 1000
REASONS_ANIM_MS = 900

# The "how long they actually stayed" marker on the survival
# chart: the same strong red the static chart used.
STAYED_MARKER_COLOR = "#D62728"

# Re-exported for the test suites (the grouping itself lives in
# dashboard_lib.reasons, shared with the Exit Story).
__all__ = ["render_risk_explorer", "group_shap_reasons"]


def _outcome_text(attrition) -> str:
    """What happened to this person, in plain words."""
    return "Already left the company" if attrition else "Still here"


def _employee_option_label(row: int, name: str, tier: str, prob: float,
                           attrition) -> str:
    """One employee's picker/header line: name, number, risk, outcome.

    e.g. "Margaret Watts (#1565) — High Risk (97.3%) — Already left
    the company". The name comes from the data itself (the build
    gives every employee a unique made-up name). The
    "(#NNNN)" segment carries the row index — the picker parses it
    back out with a regex.
    """
    return (
        f"{name} (#{int(row):04d}) — {tier} "
        f"({prob * 100:.1f}%) — {_outcome_text(attrition)}"
    )


def render_risk_explorer(frames: dict, models: dict) -> None:
    """Render the Risk Explorer tab."""
    df = frames["df"]
    risk = frames["risk"]
    X_full = frames["X_full"]
    cox_fair = frames["cox_fair"]
    cph_fair = models["cph_fair"]

    _render_risk_intro(frames, models)

    st.divider()
    st.subheader("Look at one person, or one department")
    st.markdown(
        "Everything below is about people still here — "
        "people who already left are not shown on this page. "
        "Choose one person to see their percentage, their "
        "reasons and what to do, or one department to see "
        "its people still here together.")
    view = st.radio(
        "Look at", ["One person", "One department"],
        horizontal=True, key="risk_view")

    if view == "One department":
        _render_department_view(frames, models)
        return

    filters = _render_tab_filters(df)

    # Build the selectable cohort given the current filters.
    candidates = _filter_candidates(risk, df, filters)
    _render_match_count(candidates, filters)
    if candidates.empty:
        st.markdown(
            "No people still here match that combination. "
            "Use the button above to show everyone again, or "
            "change one choice at a time.")
        return

    emp_id = _employee_selector(candidates, df)
    emp_row = df.iloc[emp_id]
    emp_risk = risk.loc[emp_id]

    # The person's survival forecast, computed once: the header's
    # "time until they might leave" and the survival chart below
    # both read from this same curve.
    emp_cox = cox_fair.iloc[[emp_id]].drop(
        columns=["SurvivalTime", "EventObserved"])
    sf = cph_fair.predict_survival_function(emp_cox)

    _render_employee_header(frames, emp_id, emp_row, emp_risk, sf)

    # SHAP values are needed twice: to draw the reasons chart
    # *and* to rank the retention actions. Compute once.
    shap_series = _compute_shap(models, X_full, emp_id,
                                frames["tenant"]["id"])

    # Full-width stacked sections in one coherent order:
    # their story in plain words, their forecast, the reasons
    # behind their percentage, what to do, why employees
    # stay, and what if one thing changed.
    st.divider()
    render_exit_story(frames, emp_id, emp_row, emp_risk, shap_series)

    st.divider()
    _render_survival_curve(cph_fair, cox_fair, emp_id, emp_row, sf)

    st.divider()
    _render_shap_panel(shap_series, emp_row, df)

    st.divider()
    _render_recommendations(emp_row, emp_risk, shap_series, df)

    st.divider()
    _render_why_employees_stay()

    st.divider()
    render_best_fix(frames, models, emp_id, emp_row)


def _render_risk_intro(frames: dict, models: dict) -> None:
    """All of the risk material, before any individual: what
    the percentage is, how it is worked out, the risk groups
    in full, the honest test, and what pushes people
    toward leaving in general."""
    # Kept defined in overview (self-contained there); imported
    # here so this page carries the full explanation itself.
    from .overview import (
        _every_year_label,
        _render_classifier_metrics,
        _render_risk_tier_legend,
    )

    df = frames["df"]
    years_text = years_in_file_text(df)
    columns_used = join_plain(present_column_phrases(df))
    missing = missing_columns_sentence(df)
    st.subheader("What the risk percentage is")
    page_intro(
        "Every person still here gets one percentage: "
        "how likely they are to leave voluntarily in "
        "the next 12 months.")
    st.markdown(
        "**Where the pattern comes from.** The statistics "
        "point to why people leave. Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion.\n\n"
        f"The pattern is across the file, over "
        f"{years_clause(df)}: everyone who left "
        f"voluntarily, everyone who stayed, and what the "
        f"voluntary leavers had in common.\n\n"
        "**What a person's information is.** The file has "
        "one row per person. That person's information is "
        "the columns in their row in the file — nothing "
        "else.\n\n"
        f"The columns this file carries, and that the "
        f"percentage is worked out from, are: "
        f"{columns_used}.\n\n"
        + (f"{missing}\n\n" if missing else "")
        + "**How the percentage is worked out.** The "
        "pattern is applied to those columns in "
        "that person's row.\n\n"
        "Applying a pattern across the file to "
        "one person is an assumption about that person, "
        "not a known reason for them.\n\n"
        "**What is never in it.** There are no ratings "
        "and no survey scores. Age, gender and race are "
        "never part of a person's percentage; they are "
        "checked on the Fairness Audit page.\n\n"
        "The percentage tells you how likely someone is "
        "to leave voluntarily in the next 12 months. The "
        "reasons under each person below point to why, "
        "and they differ for every person.")
    _reasons = reasons_column_sentence(frames["df"].columns)
    if _reasons:
        st.markdown(_reasons)

    _render_risk_tier_legend(
        frames["risk"],
        years_label=_every_year_label(frames["df"]))

    st.divider()
    _render_classifier_metrics(frames, models)

    st.divider()
    st.subheader("What pushes people toward leaving — in general")
    pushes = []
    if "ManagerLeaveRate" in df.columns:
        pushes.append(
            "A manager whose other people keep leaving — "
            "worked out from the other people's rows in the "
            "file, not a rating")
    if "OverTime" in df.columns:
        pushes.append("Regular overtime")
    if "CompaRatio" in df.columns:
        basis = ("their job level" if "JobLevel" in df.columns
                 else "their department")
        pushes.append(
            f"A salary below typical pay for {basis} "
            f"(typical pay is the middle, or median, salary "
            f"a year "
            f"among people at that "
            f"{'job level' if basis == 'their job level' else 'department'} "
            f"in this file, people still here and people "
            f"who left alike)")
    if "BenefitsCost" in df.columns:
        pushes.append(
            "A benefits package with a low dollar value")
    pushes.append("Being in the first two years of the job")
    push_lines = "\n\n".join(
        f"- {item}." for item in pushes)
    st.markdown(
        f"Across the file, over {years_clause(df)}, the "
        f"columns this file carries that push people "
        f"toward leaving voluntarily are these:\n\n"
        f"{push_lines}"
        + (f"\n\n{missing}" if missing else ""))
    st.markdown(
        "**Years in the job.** It comes "
        "from the years-at-the-company column in each "
        "person's row in the file.\n\n"
        "0 means they had not finished their first year; "
        "1 means they were in their second year.")
    st.markdown(
        "Salary belongs on this side: it is a reason "
        "people leave, not a reason they stay.\n\n"
        "Simply having been in the job a long time is not "
        "a reason people stay either.")
    if "OverTime" in df.columns:
        st.markdown(
            "Work-life balance cuts both ways. Good "
            "balance is a reason employees stay, and "
            "regular overtime, its opposite in the file, "
            "pushes them out.")
    else:
        st.markdown(
            "Work-life balance is a reason employees stay. "
            "This file has no overtime column, so regular "
            "overtime — its opposite in a file that carries "
            "that column — is not included here.")
    st.markdown(
        "What keeps people here — their manager, feeling "
        "appreciated, culture, benefits, learning and "
        "development, their team, and work-life balance "
        "— is set out with its published research under "
        "each person below.")


# ---------------------------------------------------------------------------
# Sub-sections
# ---------------------------------------------------------------------------

# Filter defaults: every control starts on "everyone", and
# every control always shows its full list of choices — a
# drop-down that opens empty helps nobody.
_FILTER_DEFAULTS = {
    "risk_filter_tier": "All risk groups",
    "risk_filter_dept": "All departments",
    "risk_filter_gender": "Women and men",
    "risk_filter_age": "All age groups",
    "risk_filter_overtime": "Everyone",
    "risk_filter_years": "Any number of years",
    "risk_filter_sort": "Highest risk first",
}
_AGE_CHOICES = {
    "All age groups": None,
    "Under 35": "Young (<35)",
    "35 to 49": "Mid (35-49)",
    "50 and over": "Senior (50+)",
}
_YEARS_CHOICES = {
    "Any number of years": None,
    "First two years": (0, 1),
    "2 to 5 years": (2, 5),
    "More than 5 years": (6, 999),
}


def _reset_filters() -> None:
    for key, value in _FILTER_DEFAULTS.items():
        st.session_state[key] = value


def _filters_narrowed(filters: dict) -> bool:
    return bool(filters.get("narrowed"))


def _render_match_count(candidates: pd.DataFrame,
                        filters: dict) -> None:
    """How many people match, and a clear way back to
    everyone when the list has been narrowed."""
    n = len(candidates)
    counted = ("Still here is worked out from the Left "
               "column in the file: only people whose Left "
               "column shows they have not left are listed.")
    if _filters_narrowed(filters):
        st.markdown(
            f"**{n:,} {'person' if n == 1 else 'people'} "
            f"still here match those choices.** The person "
            f"picker below lists only them.\n\n{counted}")
        st.button("Show everyone again", on_click=_reset_filters)
    else:
        st.markdown(
            f"**Showing all {n:,} people still here.** "
            f"Narrow the list above if you want a shorter "
            f"picker.\n\n{counted}")


def _render_tab_filters(df: pd.DataFrame) -> dict:
    """Narrow-the-list controls for the Risk Explorer.

    Narrowing only shortens the person picker — it never
    changes anyone's percentage or reasons. Every control is
    a drop-down (or a short set of buttons for overtime)
    that always shows all of its choices, starts on
    "everyone", and can be put back with "Show everyone
    again". Returns the same dict shape _filter_candidates
    has always taken, plus whether anything is narrowed.
    """
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    dept_options = sorted(c.replace("Department_", "") for c in dept_cols)
    tenure_min = int(df["YearsAtCompany"].min())
    tenure_max = int(df["YearsAtCompany"].max())

    st.markdown("**Narrow the list**")
    st.markdown(
        "There are too many people still here to scroll "
        "through one long picker, so these choices shorten "
        "it — for example, only High Risk people, or only "
        "one department.\n\n"
        "Narrowing changes who is listed, never anyone's "
        "percentage or reasons.\n\n"
        "Every choice starts on everyone. Change one at a "
        "time, and the count under the choices tells you "
        "how many people are left in the list.")
    if "OverTime" not in df.columns:
        st.markdown(
            "This file has no overtime column, so there is "
            "no overtime choice here.")
    c1, c2, c3 = st.columns(3)
    with c1:
        tier_choice = st.selectbox(
            "Risk group",
            ["All risk groups", "High Risk", "Moderate Risk",
             "Low Risk"],
            key="risk_filter_tier")
        dept_choice = st.selectbox(
            "Department",
            ["All departments"] + dept_options,
            key="risk_filter_dept")
    with c2:
        if "GenderLabel" in df.columns:
            gender_choice = st.selectbox(
                "Gender",
                ["Women and men", "Women only", "Men only"],
                key="risk_filter_gender")
        else:
            gender_choice = "Women and men"
        if "AgeBracket" in df.columns:
            age_choice = st.selectbox(
                "Age group", list(_AGE_CHOICES),
                key="risk_filter_age")
        else:
            age_choice = "All age groups"
    with c3:
        if "OverTime" in df.columns:
            overtime_choice = st.radio(
                "Overtime",
                options=["Everyone", "Overtime only",
                         "No overtime only"],
                horizontal=True, key="risk_filter_overtime")
        else:
            overtime_choice = "Everyone"
        years_choice = st.selectbox(
            "Years at the company", list(_YEARS_CHOICES),
            key="risk_filter_years")
        sort_mode = st.selectbox(
            "Sort people by",
            ["Highest risk first", "Lowest risk first",
             "Name order"],
            key="risk_filter_sort")

    tiers = (["High Risk", "Moderate Risk", "Low Risk"]
             if tier_choice == "All risk groups"
             else [tier_choice])
    departments = (dept_options
                   if dept_choice == "All departments"
                   else [dept_choice])
    if "GenderLabel" not in df.columns:
        genders = None
    elif gender_choice == "Women only":
        genders = ["Female"]
    elif gender_choice == "Men only":
        genders = ["Male"]
    else:
        genders = ["Female", "Male"]
    if "AgeBracket" not in df.columns:
        age_groups = None
    elif _AGE_CHOICES[age_choice] is None:
        age_groups = ["Young (<35)", "Mid (35-49)", "Senior (50+)"]
    else:
        age_groups = [_AGE_CHOICES[age_choice]]
    overtime = {"Everyone": "All"}.get(overtime_choice,
                                       overtime_choice)
    years_range = _YEARS_CHOICES[years_choice]
    tenure_range = ((tenure_min, tenure_max) if years_range is None
                    else (max(tenure_min, years_range[0]),
                          min(tenure_max, years_range[1])))
    narrowed = (
        tier_choice != _FILTER_DEFAULTS["risk_filter_tier"]
        or dept_choice != _FILTER_DEFAULTS["risk_filter_dept"]
        or gender_choice != _FILTER_DEFAULTS["risk_filter_gender"]
        or age_choice != _FILTER_DEFAULTS["risk_filter_age"]
        or overtime_choice != _FILTER_DEFAULTS["risk_filter_overtime"]
        or years_choice != _FILTER_DEFAULTS["risk_filter_years"])
    return {
        "tiers": tiers,
        "departments": departments,
        "genders": genders,
        "age_groups": age_groups,
        "overtime": overtime,
        "tenure_range": tenure_range,
        "sort_mode": sort_mode,
        "narrowed": narrowed,
    }


def _filter_candidates(
    risk: pd.DataFrame, df: pd.DataFrame, filters: dict
) -> pd.DataFrame:
    """Apply tier + department + gender + age + overtime + tenure filters, then sort."""
    # Current employees only (Dec 9 fix round, E1): anyone who
    # has already left is never in the picker, whatever the
    # filters say.
    mask = risk["Attrition"] == 0
    # Then the tier filter on the risk frame.
    mask &= risk["RiskTier"].isin(filters["tiers"])

    # Department is encoded one-hot in df; accept rows where any selected
    # department column is 1.
    if filters["departments"]:
        dept_cols = [f"Department_{d}" for d in filters["departments"]]
        dept_cols = [c for c in dept_cols if c in df.columns]
        if dept_cols:
            dept_mask = (df[dept_cols].sum(axis=1) > 0).reindex(risk.index, fill_value=False)
            mask &= dept_mask
    else:
        # Empty dept list = "no departments selected" = show nothing.
        mask &= pd.Series(False, index=risk.index)

    # Gender filter — same rule as department: an empty selection
    # shows nothing. None means the data has no gender column at
    # all (an uploaded file), so there is nothing to filter by.
    if filters["genders"] is None:
        pass
    elif filters["genders"]:
        mask &= df["GenderLabel"].reindex(risk.index).isin(filters["genders"])
    else:
        mask &= pd.Series(False, index=risk.index)

    # Age group filter — same rule again.
    if filters["age_groups"] is None:
        pass
    elif filters["age_groups"]:
        mask &= df["AgeBracket"].reindex(risk.index).isin(filters["age_groups"])
    else:
        mask &= pd.Series(False, index=risk.index)

    # Overtime filter — radio so it's always one of three states.
    if filters["overtime"] == "Overtime only":
        mask &= df["OverTime"].reindex(risk.index) == 1
    elif filters["overtime"] == "No overtime only":
        mask &= df["OverTime"].reindex(risk.index) == 0

    # Tenure range filter (inclusive on both ends).
    lo, hi = filters["tenure_range"]
    tenure = df["YearsAtCompany"].reindex(risk.index)
    mask &= (tenure >= lo) & (tenure <= hi)

    candidates = risk.loc[mask].copy()
    # Preserve the original row index as an explicit column so we can read it
    # back out of the selectbox label later.
    candidates["row"] = candidates.index

    sort_mode = filters["sort_mode"]
    if sort_mode == "Highest risk first":
        return candidates.sort_values("AttritionProb1Yr", ascending=False)
    if sort_mode == "Lowest risk first":
        return candidates.sort_values("AttritionProb1Yr", ascending=True)
    if sort_mode == "Name order" and "Name" in df.columns:
        order = df["Name"].reindex(candidates.index).sort_values().index
        return candidates.loc[order]
    return candidates.sort_values("row")


def _employee_selector(candidates: pd.DataFrame, df: pd.DataFrame) -> int:
    """Render the employee dropdown and return the selected row index."""
    options = [
        _employee_option_label(
            r.row, str(df.loc[r.row, "Name"]), r.RiskTier,
            r.AttritionProb1Yr, r.Attrition)
        for r in candidates.itertuples()
    ]
    choice = st.selectbox("Select a person still here", options, index=0)
    # The "(#NNNN)" segment carries the row index — parse it back out.
    return int(re.search(r"\(#(\d+)\)", choice).group(1))


def _ordinal(n: int) -> str:
    """1 → "1st", 2 → "2nd", 3 → "3rd", 4 → "4th", …"""
    n = int(n)
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _median_survival_years(sf) -> float | None:
    """When this person's forecast chance of still being here
    first drops to half, read off their survival curve — the
    first curve time (within the app's 20-year window) whose
    value is at or below 0.5, or ``None`` when the curve stays
    above half throughout the window."""
    for x, y in zip(sf.index, sf.iloc[:, 0]):
        x, y = float(x), float(y)
        if x > SURVIVAL_XMAX_YEARS:
            break
        if y <= 0.5:
            return x
    return None


def _median_text(median_years: float | None) -> str:
    """The median survival time in plain words."""
    if median_years is None:
        return "Over 20 years"
    if median_years < 1:
        return "Under 1 year"
    rounded = round(median_years)
    if rounded <= 1:
        return "About 1 year"
    return f"About {rounded:.0f} years"


def person_header_figures(frames: dict, emp_id: int, sf) -> dict:
    """The four headline figures for one person's header (Dec 9
    fix round, E5): risk tier, chance of leaving in the next 12 months,
    time until they might leave (the median of their own
    survival curve), and their risk rank among the people still
    here — ranked by the same 1-year chance, highest first.
    Kept separate from rendering so the figures can be pinned
    directly."""
    risk = frames["risk"]
    emp_risk = risk.loc[emp_id]
    prob = float(emp_risk["AttritionProb1Yr"])
    current = risk[risk["Attrition"] == 0]
    rank = int((current["AttritionProb1Yr"] > prob).sum()) + 1
    median = _median_survival_years(sf)
    return {
        "tier": str(emp_risk["RiskTier"]),
        "prob_pct": prob * 100,
        "median_years": median,
        "median_text": _median_text(median),
        "rank": rank,
        "n_current": int(len(current)),
    }


def _header_card(label: str, value_html: str,
                 sub: str | None = None) -> None:
    """One of the person header's four figures, as a card in the
    app's card language. The value wraps — it is never clipped
    or ellipsised (Dec 9 fix round, E5/L): st.metric cut the
    long values off in these quarter-width columns."""
    import html as _html

    sub_html = (
        f"<div class='re-head-sub'>{_html.escape(sub)}</div>"
        if sub else ""
    )
    st.html(
        f"""<style>
  .re-head {{ font-family: "Source Sans Pro", sans-serif; color: #31333F;
              border: 1px solid #C9D4E4; border-radius: 12px;
              background: #FFFFFF; padding: 12px 14px; }}
  .re-head-label {{ font-size: 0.875rem; color: #31333F;
                    line-height: 1.35; margin-bottom: 0.25rem; }}
  .re-head-value {{ display: block; width: 100%;
                    font-size: clamp(18px, 1.6vw, 26px); font-weight: 600;
                    letter-spacing: -0.01em; line-height: 1.2; }}
  .re-head-sub {{ font-size: 0.875rem; color: #31333F;
                  margin-top: 0.15rem; line-height: 1.35; }}
</style>
<div class="re-head">
  <div class="re-head-label">{_html.escape(label)}</div>
  <div class="re-head-value">{value_html}</div>
  {sub_html}
</div>"""
    )


def _render_employee_header(frames: dict, emp_id: int,
                            emp_row: pd.Series,
                            emp_risk: pd.Series, sf) -> None:
    """Name line, the four headline figures as full-text cards,
    and the one-line attribute summary (Dec 9 fix round, E5:
    nothing truncated, and the detail line no longer carries
    Performance rating)."""
    st.markdown(
        "### " + _employee_option_label(
            emp_id, str(emp_row["Name"]), emp_risk["RiskTier"],
            float(emp_risk["AttritionProb1Yr"]), emp_risk["Attrition"])
    )
    figures = person_header_figures(frames, emp_id, sf)
    df = frames["df"]
    years_text = years_in_file_text(df)
    columns_used = join_plain(present_column_phrases(df))
    header = st.columns([1, 1, 1, 1])
    with header[0]:
        _header_card(
            "Risk group", tier_badge(figures["tier"]),
            sub="from their percentage, using the groups "
                "explained at the top of this page")
    with header[1]:
        _header_card(
            "Chance of leaving voluntarily in the next "
            "12 months",
            f"{figures['prob_pct']:.1f}%",
            sub=f"worked out from the columns this file "
                f"carries in their row — {columns_used} — "
                f"applying a pattern across "
                f"{years_clause(df)} to this one person, "
                f"which is an assumption about them")
    with header[2]:
        _header_card(
            "Time until they might leave", figures["median_text"],
            sub="a forecast: when their chance of still "
                "being here drops to half, assuming the "
                "pattern in this file carries on")
    with header[3]:
        _header_card(
            "Risk rank", _ordinal(figures["rank"]),
            sub=f"of {figures['n_current']:,} people still "
                f"here, ranked by their chance of leaving "
                f"voluntarily in the next 12 months, "
                f"highest first")

    # The detail lines are assembled from the parts this
    # person's row in the file actually has; an uploaded
    # file may have no job role, no job level, no manager,
    # no overtime or no benefits figure — those parts are
    # simply left out, never filled in. Two short lines,
    # not one wall: who they are, then the facts.
    st.markdown(
        "The columns in their row in the file:")
    st.markdown(
        "Their role and their manager's name are shown to "
        "identify the person and their job. The name "
        "itself does not feed the percentage; where a "
        "manager count is shown, it is the number "
        "of that manager's other people who left "
        "voluntarily, from the other people's rows in "
        "the file.")
    first = [f"**Department:** {decode_onehot(emp_row, 'Department')}"]
    if any(str(c).startswith("JobRole_") for c in emp_row.index):
        first.append(f"**Role:** {decode_onehot(emp_row, 'JobRole')}")
    if "JobLevel" in emp_row.index:
        first.append(f"**Job level:** {int(emp_row['JobLevel'])}")
    if "YearsAtCompany" in emp_row.index:
        first.append(
            f"**Years in this job:** "
            f"{int(emp_row['YearsAtCompany'])}")
    st.markdown("  •  ".join(first))
    second = []
    if str(emp_row.get("ManagerName", "")).strip():
        mgr = f"**Manager:** {emp_row['ManagerName']}"
        rate_text = manager_rate_text(
            emp_row, years_text=years_text)
        if rate_text:
            mgr += f" ({rate_text})"
        second.append(mgr)
    else:
        second.append(
            "**Manager:** not in this file — this file has "
            "no manager column, so no manager reason is "
            "shown")
    if "OverTime" in emp_row.index:
        second.append(
            f"**Overtime:** {'Yes' if emp_row['OverTime'] else 'No'}")
    if "BenefitsCost" in emp_row.index:
        second.append(
            f"**Benefits cost:** "
            f"${float(emp_row['BenefitsCost']):,.0f} a year")
    salary = (f"**Salary:** "
              f"${float(emp_row['MonthlyIncome']) * 12:,.0f} a year")
    if "Bonus" in emp_row.index:
        salary += (f"  •  **Bonus:** "
                   f"${float(emp_row['Bonus'] or 0):,.0f} a year")
    vs_typical = salary_vs_typical_text(emp_row, df)
    if vs_typical:
        salary += f" — {vs_typical}"
    second.append(salary)
    st.markdown("  •  ".join(second))


def _compute_shap(models: dict, X_full: pd.DataFrame, emp_id: int,
                  tenant_id: str) -> pd.Series:
    """Compute SHAP values for a single employee and return as an indexed Series.

    LASSO is a linear model, so we use ``shap.LinearExplainer`` (cheap, exact
    contributions). The feature matrix has to be standardised first because
    that's the space the model was fitted in. Scaling is column-wise, so the
    feature ordering in the returned Series still matches ``X_full.columns``.
    """
    scaler = models["scaler"]
    # Standardise the full frame once and use it as the SHAP background
    # distribution. The cached explainer means this only happens once per
    # session even though we rebuild ``X_full_scaled`` per call.
    X_full_scaled = scaler.transform(X_full)
    explainer = build_shap_explainer(tenant_id, models["lasso"],
                                     X_full_scaled)

    # Scale just the selected row and pull its SHAP values. ``shap_values``
    # returns shape (1, n_features) for a single row; take row 0.
    row_scaled = scaler.transform(X_full.iloc[[emp_id]])
    shap_values = explainer.shap_values(row_scaled)[0]
    return pd.Series(shap_values, index=X_full.columns)


def _survival_echarts_options(sf, stayed_years: float) -> dict:
    """ECharts options for one person's Cox survival forecast.

    ``sf`` is the lifelines survival-function frame for this one
    employee (index = years, single column = chance of still
    being here) — the exact values the old static chart plotted,
    from the same ``predict_survival_function`` call; only the
    rendering changed. The line is a step line ("post" steps, as
    before), capped at ``SURVIVAL_XMAX_YEARS`` (20) on the x-axis
    for the same reason as everywhere else in the app: past 20
    years the line is flat for almost everyone and squashes the
    readable part into the left edge. If the model's own times
    step over the cap, one point at exactly 20 years carries the
    last value at or before it, so the drawn line ends on the
    same value the static chart showed at the cap.

    The line draws itself on load and again when the person
    changes (``animationDuration`` + ``animationDurationUpdate``):
    the draw *is* the sequence of the forecast, the chance of
    still being here falling year by year. Colours are strong and
    never the only signal: the app-blue line is labelled by its
    axis and title, the red dashed vertical marker carries its
    own text label ("How long they actually stayed = Ny"), the
    grey dashed line is the 50% reference, and the key values are
    also written out as text under the chart (see
    :func:`_render_survival_curve`). Kept separate from rendering
    so the options can be unit-checked directly.
    """
    stayed = float(stayed_years)
    points: list[list[float]] = []
    for x, y in zip(sf.index, sf.iloc[:, 0]):
        x, y = float(x), float(y)
        if x <= SURVIVAL_XMAX_YEARS:
            points.append([x, y])
        else:
            if points and points[-1][0] < SURVIVAL_XMAX_YEARS:
                points.append(
                    [float(SURVIVAL_XMAX_YEARS), points[-1][1]])
            break
    return {
        "animation": True,
        "animationDuration": SURVIVAL_ANIM_MS,
        "animationEasing": "cubicOut",
        "animationDurationUpdate": SURVIVAL_ANIM_MS,
        "animationEasingUpdate": "cubicOut",
        "title": {
            "text": "Chance of still being here, year by year",
            "left": "3%",
            "top": 0,
            "textStyle": {
                "color": "#31333F",
                "fontSize": 14,
                "fontWeight": "bold",
            },
        },
        "grid": {
            "left": "3%",
            "right": "4%",
            "top": 40,
            "bottom": 44,
            "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { return 'Year ' + p.value[0] + "
                "'<br/>Chance of still being here: ' + "
                "Math.round(p.value[1] * 100) + '%'; }"
            ),
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": SURVIVAL_XMAX_YEARS,
            "name": "Years from today",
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
            "name": "Chance of still being here",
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
        "series": [{
            "type": "line",
            "step": "end",
            "symbol": "none",
            "emphasis": {"focus": "series",
                         "lineStyle": {"width": 4}},
            "name": "Chance of still being here",
            "data": points,
            "lineStyle": {"width": 3, "color": CHART_ACCENT},
            "itemStyle": {"color": CHART_ACCENT},
            "markLine": {
                "silent": True,
                "symbol": "none",
                "data": [
                    {
                        "xAxis": stayed,
                        "lineStyle": {
                            "color": STAYED_MARKER_COLOR,
                            "type": "dashed",
                            "width": 2.5,
                        },
                        "label": {
                            "show": True,
                            "color": STAYED_MARKER_COLOR,
                            "fontSize": 12,
                            "fontWeight": "bold",
                            "formatter": (
                                "Time here so far "
                                f"= {stayed:.0f}y"
                            ),
                        },
                    },
                    {
                        "yAxis": 0.5,
                        "lineStyle": {
                            "color": "gray",
                            "type": "dashed",
                            "width": 1,
                        },
                        "label": {"show": False},
                    },
                ],
            },
        }],
    }


# Shorter alias, following the "<thing>_echarts_options" naming
# used across the app for these builders.
_person_survival_echarts_options = _survival_echarts_options


def _survival_chance_at(sf, years: float) -> float:
    """The forecast chance of still being here at ``years``: the
    step curve's value at the last model time at or before it."""
    xs = [float(x) for x in sf.index]
    ys = [float(v) for v in sf.iloc[:, 0]]
    value = ys[0]
    for x, y in zip(xs, ys):
        if x <= years:
            value = y
        else:
            break
    return value


def _render_survival_curve(cph_fair, cox_fair, emp_id, emp_row,
                           sf=None) -> None:
    """One person's forecast, explained where the chart sits:
    how it was worked out, where it came from, and what each
    line means — said once, above the chart."""
    st.subheader("How likely is this person to still be here, year by year?")
    # The method list names only the columns the forecast
    # model actually carries for this file.
    cox_cols = [str(c) for c in getattr(cox_fair, "columns", [])]
    method_bits = []
    if "MonthlyIncome" in cox_cols:
        method_bits.append("similar salary")
    if "CompaRatio" in cox_cols:
        method_bits.append("similar salary compared with typical pay")
    if "OverTime" in cox_cols:
        method_bits.append("similar overtime")
    if "BenefitsCost" in cox_cols:
        method_bits.append("similar benefits cost")
    if "JobLevel" in cox_cols:
        method_bits.append("similar job level")
    if "ManagerLeaveRate" in cox_cols:
        method_bits.append(
            "a similar manager count — how many of their "
            "manager's other people left voluntarily, "
            "worked out from the other people's rows in the "
            "file")
    if any(c.startswith("Department_") for c in cox_cols):
        method_bits.append("the same department")
    if not method_bits:
        method_bits = ["similar columns in their row in the file"]
    if sf is None:
        emp_cox = cox_fair.iloc[[emp_id]].drop(
            columns=["SurvivalTime", "EventObserved"])
        sf = cph_fair.predict_survival_function(emp_cox)
    median = _median_survival_years(sf)
    if median is None:
        crossing = (
            "The blue line does not cross the dashed "
            "halfway line within the 20 years shown, so "
            "the \u201ctime until they might leave\u201d "
            "figure above says over 20 years.")
    else:
        crossing = (
            "Where the blue line crosses the dashed "
            "halfway line is the \u201ctime until they "
            "might leave\u201d figure above.")
    st.markdown(
        "This forecast is worked out from the file.\n\n"
        f"It counts how long people whose rows in the "
        f"file look similar — {join_plain(method_bits)} — "
        f"stayed before leaving voluntarily, set against "
        f"the people who stayed.\n\n"
        "It assumes the pattern in this file "
        "carries on into the years ahead. Applying that "
        "pattern to this one person is an assumption "
        "about them, not a known future for them.\n\n"
        "The blue line is this person's chance of still "
        "being here as the years pass. It starts at 100% "
        f"today and falls as the years go by. {crossing}\n\n"
        "The red dashed line marks how long they have "
        "already been here, from the "
        "years-at-the-company column in their row in "
        "the file.")
    direction_line(
        "Hover over the blue line to find out the chance of "
        "still being here at each year.")
    # Animated ECharts through the app's self-sizing document
    # helper (ui.echarts_html — the established pattern from the
    # Survival Curves tab): this tab's content can mount while
    # hidden, and the helper's explicit pixel height is what
    # guarantees the chart measures a real container and draws.
    echarts_html(
        _survival_echarts_options(sf, emp_row["SurvivalTime"]), 360)
    # The same forecast in words, so the chart's key values are
    # on the page as text, not only as a drawn line: the chances
    # at 1, 5 and 10 years, read off the same line the chart
    # draws.
    st.markdown(
        f"In words, read off the blue line: about a "
        f"**{_survival_chance_at(sf, 1) * 100:.0f}%** chance of "
        f"still being here after 1 year, "
        f"**{_survival_chance_at(sf, 5) * 100:.0f}%** after 5 years "
        f"and **{_survival_chance_at(sf, 10) * 100:.0f}%** after "
        f"10 years."
    )


# ---------------------------------------------------------------------------
# Reasons chart: what's pushing them out
#
# The grouping itself lives in dashboard_lib.reasons (shared
# with the Exit Story): raw model columns are summed into
# real-world reasons and labelled in plain English with the
# person's value from their row in the file. Age, gender and race
# are never reasons; job level appears only as a push toward
# leaving; salary and years in the job are leave-side only.
# The chart is an animated ECharts vertical bar chart.
# ---------------------------------------------------------------------------

# Plain one-line definitions of the reasons, for the detail
# line a bar click pins under the vertical reasons charts
# (Dec 9 fix round, E7): what the reason is, in words anyone
# can follow. Keyed by the group keys of dashboard_lib.reasons.
_REASON_DEFINITIONS = {
    "Their manager": (
        "That is worked out from the other people's rows in "
        "the file, not from this person's row: of all the "
        "other people who report to the same manager, not "
        "including this person, that many left "
        "voluntarily. It is a count of people leaving, "
        "not a rating of the manager. A count is shown "
        "only where the manager had at least five other "
        "people."),
    "MonthlyIncome": (
        "Their salary each month, from their row in the "
        "file. Salary is a leave-side fact: in the "
        "pattern, people with a salary like theirs left "
        "voluntarily more often."),
    "CompaRatio": (
        "Typical pay is the middle (median) salary among "
        "people at their job level in this file — or, "
        "where this file has no job level column, among "
        "people in their department — so this says how "
        "their salary compares with that typical figure."),
    "OverTime": (
        "Whether they regularly work overtime, from their "
        "row in the file. Good work-life balance is a reason "
        "employees stay; regular overtime is its opposite "
        "in the file."),
    "BenefitsCost": (
        "The dollar value of their benefits package each "
        "year, from the Benefits cost column — a higher "
        "figure means richer cover. The file carries the "
        "dollar value only; it does not say what the "
        "package contains."),
    "YearsAtCompany": (
        "How long they have been in this job, from the "
        "years-at-the-company column in their row in "
        "the file: 0 means they had not finished their "
        "first year, 1 means they were in their second "
        "year. The first two years are when people are "
        "most likely to leave voluntarily."),
    "JobLevel": (
        "Their job level — how senior their job is. In "
        "the pattern, people at a job level like "
        "theirs left voluntarily more often."),
    "Department": (
        "The department they work in. In the "
        "pattern, people in that department left "
        "voluntarily more often."),
    "JobRole": (
        "The job they do. In the pattern, people "
        "in that kind of job left voluntarily more "
        "often."),
}

# What each push means, in plain words, for the "in words"
# line under the chart — meaning the chart labels alone do
# not carry.
_REASON_MEANINGS = {
    "Their manager": (
        "that many of the people who report to the same "
        "manager have already left voluntarily, worked out "
        "from the other people's rows in the file, and "
        "people leave managers"),
    "MonthlyIncome": (
        "in the pattern, people with a salary "
        "like theirs left voluntarily more often, and "
        "salary is a reason people leave"),
    "CompaRatio": (
        "they are paid below typical pay — typical pay "
        "is the middle (median) salary among people at "
        "their job level in this file, or in their "
        "department where the file has no job level "
        "column"),
    "OverTime": (
        "regular overtime is the opposite of the "
        "work-life balance that keeps employees here"),
    "BenefitsCost": (
        "in the pattern, people with a benefits "
        "dollar value like theirs left voluntarily more "
        "often, and benefits are one of the things people "
        "compare when another employer calls"),
    "YearsAtCompany": (
        "they are in the early years, when voluntary "
        "leaving is most common in the pattern"),
    "JobLevel": (
        "in the pattern, people at a job level "
        "like theirs left voluntarily more often"),
    "Department": (
        "in the pattern, people in their "
        "department left voluntarily more often"),
    "JobRole": (
        "in the pattern, people in their kind of "
        "job left voluntarily more often"),
}

# Shorter names for the chart's axis, where the full plain
# label would not fit; the full wording sits on top of the
# bar and in the line under the chart.
_AXIS_NAMES = {
    "CompaRatio": "Salary compared with typical pay",
}


def _reason_detail(name: str, value: str, key: str,
                   years_text: str = "",
                   department_level: bool = False) -> str:
    """The line a reasons-bar click pins: the reason, this
    person's own value for it, what the reason is, and how
    the push was worked out — patterns across the file over
    the years in the file, applied to one person as an
    assumption (or, in the department view, averaged
    across the department's people still here)."""
    definition = _REASON_DEFINITIONS.get(
        key, "One of the columns in their row in the file.")
    head = f"{name} — {value}" if str(value) else str(name)
    years = (f" over the years in this file, {years_text}"
             if years_text else "")
    if department_level:
        counted = (
            f"This is a department-level figure: the push "
            f"is worked out from patterns across the file"
            f"{years} — everyone who left voluntarily "
            f"against everyone who stayed — then averaged "
            f"across this department's people still here. "
            f"It is not one person's reason.")
    else:
        counted = (
            f"The push is worked out from patterns across "
            f"the file{years}: everyone who left "
            f"voluntarily against everyone who stayed, "
            f"and what the voluntary leavers had in "
            f"common. Applying that pattern to this one "
            f"person is an assumption about them, not a "
            f"known reason.")
    return f"{head}. {definition} {counted}"


def _vertical_reasons_options(bars: list[dict], color: str,
                                axis_name: str) -> dict:
    """ECharts options for a VERTICAL reasons chart (Dec 9 fix
    round, E7).

    ``bars`` are plain dicts — ``name`` (the plain reason name),
    ``value`` (the bar's height, always positive: pushes plot
    their SHAP value, holds plot its size), ``personValue``
    (the fact printed on top of the bar) and ``detail`` (the
    line a click pins under the chart). The bars grow on load
    and again when the person changes (``animationDuration`` +
    ``animationDurationUpdate``). Category labels are angled
    so every reason name shows in full — never cut off.
    Kept separate from rendering so the options can be
    unit-checked directly.
    """
    return {
        "animation": True,
        "animationDuration": REASONS_ANIM_MS,
        "animationEasing": "cubicOut",
        "animationDurationUpdate": REASONS_ANIM_MS,
        "animationEasingUpdate": "cubicOut",
        "grid": {
            "left": "3%",
            "right": "4%",
            # Room above the tallest bar for its wrapped
            # top label (see the series label below).
            "top": 64,
            "bottom": 72,
            "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { return p.data.detail || p.name; }"
            ),
        },
        "xAxis": {
            "type": "category",
            "data": [str(b["name"]) for b in bars],
            "axisLabel": {
                "fontSize": 11,
                "color": "#31333F",
                "interval": 0,
                "rotate": 28,
                "width": 96,
                "overflow": "break",
            },
            "axisTick": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "name": axis_name,
            # No tick numbers: they are not percentages or
            # people, and the bar lengths are the point.
            "axisLabel": {"show": False},
            "nameTextStyle": {"fontSize": 13},
            "splitLine": {"lineStyle": {"color": CHART_GRID}},
        },
        "series": [{
            "type": "bar",
            "data": [
                {
                    "value": float(b["value"]),
                    "personValue": str(b.get("personValue", "")),
                    "detail": str(b.get("detail", "")),
                    "itemStyle": {"color": color},
                }
                for b in bars
            ],
            "barWidth": "58%",
            "emphasis": {"itemStyle": {
                "borderColor": "#10243E", "borderWidth": 2}},
            "label": {
                "show": True,
                "position": "top",
                "fontSize": 11,
                "color": "#31333F",
                # The person's own fact can be a whole sentence
                # ("77% of their manager's other people left
                # voluntarily", ~280px at this size). Centred on
                # the first bar unwrapped, it ran off the left
                # edge of the chart live (Dec 10 round 2).
                # Wrap it inside a fixed width instead; the
                # grid top above leaves room for the extra
                # lines.
                "width": 130,
                "overflow": "break",
                "lineHeight": 13,
                "formatter": js_fn(
                    "function (p) { return p.data.personValue "
                    "|| ''; }"
                ),
            },
        }],
    }


def _vertical_reasons_document(bars: list[dict], color: str,
                                 axis_name: str, height_px: int,
                                 detail_id: str) -> str:
    """The self-contained document for a vertical reasons
    chart, plus its pinned detail line: clicking a bar writes
    that bar's ``detail`` text into the div under the chart
    (the same pattern as the Overview's segment charts)."""
    doc = echarts_document(
        _vertical_reasons_options(bars, color, axis_name),
        height_px)
    detail = (
        f'<div id="{detail_id}" style="font-family: '
        f"'Source Sans Pro', sans-serif; font-size: 14px; "
        f'color: #31333F; padding: 6px 4px 2px 4px;">'
        f"</div>"
        f"<script>\n"
        f"  chart.on('click', function (p) {{\n"
        f"    if (p.data && p.data.detail) {{\n"
        f"      document.getElementById(\"{detail_id}\")"
        f".textContent = p.data.detail;\n"
        f"    }}\n"
        f"  }});\n"
        f"</script>\n"
    )
    return doc.replace("</body>", detail + "</body>")


def _panel_in_words(contrib: pd.DataFrame,
                    years_text: str = "") -> str:
    """The chart in words, as bullets, with the plain
    meaning added — not the bar labels repeated."""
    bits = []
    for r in contrib.itertuples():
        meaning = _REASON_MEANINGS.get(str(r.key), "")
        head = (f"{r.name} — {r.value}" if str(r.value)
                else str(r.name))
        bits.append(f"- {head}: {meaning}." if meaning
                    else f"- {head}.")
    years = (f" Looking across the years in this file, "
             f"{years_text}." if years_text else "")
    return ("In words, strongest push first:" + years
            + "\n\n" + "\n".join(bits))


def _panel_bars(contrib: pd.DataFrame,
                  holds: bool = False,
                  years_text: str = "") -> list[dict]:
    """One panel frame as vertical-chart bars: pushes plot
    their strength; holds plot its size (their pull is
    negative). Each bar carries the person's value from
    their row in the file and the detail line its click pins."""
    bars = []
    for r in contrib.itertuples():
        shap = float(r.shap)
        bars.append({
            "name": _AXIS_NAMES.get(str(r.key), str(r.name)),
            "value": abs(shap) if holds else shap,
            "personValue": str(r.value),
            "detail": _reason_detail(
                str(r.name), str(r.value), str(r.key),
                years_text=years_text),
        })
    return bars


def _render_why_employees_stay() -> None:
    st.subheader("Why employees stay")
    st.markdown(
        "This is published research about people "
        "generally, with its source and year on each "
        "line.\n\n"
        "It is not this company's numbers, and nobody "
        "here was scored on how they feel.\n\n"
        "The factors are their manager and good rapport "
        "with their manager and team, feeling "
        "appreciated, culture, benefits, learning and "
        "development, and work-life balance.")
    st.markdown(
        "Salary is not on this list: salary is a reason "
        "people leave, shown in the reasons above.\n\n"
        "Simply having been in the job a long time is "
        "not a reason people stay either.")
    st.markdown(
        "Work-life balance appears on both sides. Good "
        "balance holds people here, and regular "
        "overtime, its opposite in the file, pushes them "
        "out.")
    for label, line in STAY_RESEARCH:
        st.markdown(f"- **{label}** — {line}")
    st.markdown(STAY_RESEARCH_CLOSING)


# Earlier name, kept for any caller still using it.
_render_why_they_stay = _render_why_employees_stay


def _render_shap_panel(shap_series: pd.Series,
                       emp_row: pd.Series,
                       df: pd.DataFrame | None = None) -> None:
    """The person's reasons: the pushes toward leaving as one
    vertical bar chart, explained above the chart — what a
    bar is, what the writing on top of it is, and what a
    longer bar means. The why-employees-stay research panel
    is rendered separately, after the actions."""
    st.subheader("Why this person might leave")
    source = df if df is not None else emp_row
    years_text = years_in_file_text(df) if df is not None else ""
    columns_used = join_plain(present_column_phrases(source))
    missing = missing_columns_sentence(source)
    st.markdown(
        "The statistics point to why this person might "
        "leave.\n\n"
        f"Each bar is one column this file carries in "
        f"this person's row — {columns_used}. The "
        f"manager bar is the one exception to \u201ctheir "
        f"row\u201d: it is worked out from the other "
        f"people's rows in the file, how many of their "
        f"manager's other people, not counting this "
        f"person, have already left voluntarily.\n\n"
        + (f"{missing}\n\n" if missing else "")
        + "The writing on top of each bar is their value "
        "in that column.\n\n"
        "Longer bar = stronger push toward leaving "
        "voluntarily. The bars are in order, strongest "
        "push first, and up to the six strongest pushes "
        "are shown.\n\n"
        "Each bar's length is sized from how strongly "
        "that column pushes their percentage up in the "
        "pattern. The numbers on the side axis "
        "are not shown, because they are not percentages "
        "or people — compare the lengths.\n\n"
        f"These bars apply a pattern across the "
        f"file, over {years_clause(df) if df is not None else 'the years in this file'}, "
        f"to this one person. That is an assumption about "
        f"this person, not a known reason.\n\n"
        "Age, gender and race are never reasons; they "
        "are checked on the Fairness Audit page.")
    direction_line(
        "Hover over a bar, or click it, to find out more "
        "about that reason.")

    grouped = group_shap_reasons(shap_series, emp_row)
    push, _hold = panel_reasons(grouped)

    st.markdown("**What's pushing them out**")
    if len(push):
        components.html(
            _vertical_reasons_document(
                _panel_bars(push, years_text=years_text),
                "#F44336",
                "Longer bar = stronger push",
                300, "re-push-detail"),
            height=336)
        st.markdown(_panel_in_words(push, years_text))
    else:
        st.markdown(
            "Nothing in the columns in their row in the file is "
            "pushing this person toward leaving.")


def _render_recommendations(
    emp_row: pd.Series,
    emp_risk: pd.Series,
    shap_series: pd.Series,
    df: pd.DataFrame,
) -> None:
    """The ranked actions. Each action states its own
    numbers and how they were worked out (see
    recommendations.build_recommendations)."""
    st.subheader("What to do")

    if emp_risk["RiskTier"] == "Low Risk":
        st.success(
            "This person is in the Low Risk group — their "
            "chance of leaving voluntarily in the next "
            "12 months is 15% or below. No special action is "
            "recommended; just keep up normal good "
            "management."
        )
        return

    recs = build_recommendations(emp_row, shap_series, df)
    if not recs:
        st.info(
            f"None of the standard warning signs in their "
            f"row in the file apply to this person, even "
            f"though they are in the {emp_risk['RiskTier']} "
            f"group. Look at the reasons in the "
            "chart above and consider a one-to-one "
            "conversation to surface issues that are not "
            "in the columns in the file."
        )
        return

    st.markdown(
        "In order, biggest push first — ranked by how "
        "strongly each column in their row in the file pushes this "
        "person toward leaving voluntarily, the same "
        "strengths as the bars above. Each action gives "
        "its numbers and how they were worked out.")
    for i, rec in enumerate(recs, start=1):
        st.markdown(
            f"**{i}. {rec['headline']}**\n\n{rec['detail']}")


# ---------------------------------------------------------------------------
# Department view (Dec 9 fix round, E9)
#
# The same Risk Explorer, one department at a time: who is still
# there, how many are High Risk, how many leavers the model
# expects and the replacement money at risk (the app's usual
# maths — each person's chance of leaving × a year of their pay,
# added up), the department's top push reasons (its average
# reason weights, as clickable vertical bars like the person's),
# and its manager-quality split.
# ---------------------------------------------------------------------------

# Reason keys that never appear in the department view: the
# protected characteristics (never reasons, anywhere), the
# panel-excluded keys, and "Department" itself — everyone in
# this view shares it, so it cannot say anything about the
# department's own pushes.
_DEPT_REASON_EXCLUDED = (
    PROTECTED_KEYS + PUSH_EXCLUDED_KEYS + ("Department",))


def department_figures(frames: dict, dept_name: str) -> dict:
    """One department's headline figures, from the frames.

    The headcount, High Risk count, expected leavers and
    dollars at risk cover the people still here (this page is
    about who might leave); the manager split counts everyone
    who has been in the department, so each rating's share who
    left can be worked out. Dollars use the app's standard
    rule: chance of leaving × a year of pay, summed.
    """
    from .board import _department_labels

    df, risk = frames["df"], frames["risk"]
    labels = _department_labels(df)
    mask = (labels == dept_name).to_numpy()
    sub_df, sub_risk = df[mask], risk[mask]
    current = sub_risk["Attrition"] == 0
    cur_df = sub_df[current.to_numpy()]
    cur_risk = sub_risk[current]
    annual = cur_df["MonthlyIncome"].to_numpy(dtype=float) * 12
    prob = cur_risk["AttritionProb1Yr"].to_numpy(dtype=float)

    split = []
    if "ManagerLeaveRate" in sub_df.columns and \
            "ManagerTeamSize" in sub_df.columns:
        big = sub_df["ManagerTeamSize"] - 1 >= 5
        bands = [
            ("Manager's other people who left voluntarily: "
             "under 10%",
             big & (sub_df["ManagerLeaveRate"] < 0.10)),
            ("Manager's other people who left voluntarily: "
             "10% to under 25%",
             big & (sub_df["ManagerLeaveRate"] >= 0.10)
             & (sub_df["ManagerLeaveRate"] < 0.25)),
            ("Manager's other people who left voluntarily: "
             "25% or more",
             big & (sub_df["ManagerLeaveRate"] >= 0.25)),
            ("Team too small to count — manager had fewer "
             "than five other people", ~big),
        ]
        vol = (sub_df["VoluntaryExit"] if "VoluntaryExit" in sub_df
               else sub_df["Attrition"])
        has_kind = ("LeftKind" in sub_df.columns and bool(
            ((sub_df["Attrition"] == 1)
             & (sub_df["LeftKind"].astype(str) != "")).any()))
        invol = ((sub_df["Attrition"] == 1)
                 & (sub_df["LeftKind"] == "Involuntary")
                 ).astype(float) \
            if "LeftKind" in sub_df.columns else vol * 0
        for label, m in bands:
            n = int(m.sum())
            if not n:
                continue
            split.append({
                "band": label, "people": n,
                "share_pct": n / len(sub_df) * 100,
                "left_pct": float(vol[m].mean()) * 100,
                "vol_left": int(vol[m].sum()),
                "invol_left": (int(invol[m].sum())
                               if has_kind else None),
                "invol_pct": (float(invol[m].mean()) * 100
                              if has_kind else None)})
    return {
        "headcount": int(len(cur_df)),
        "high_risk": int((cur_risk["RiskTier"] == "High Risk").sum()),
        "expected_leavers": float(prob.sum()),
        "dollars_at_risk": float((prob * annual).sum()),
        "manager_split": split,
    }


def department_reason_weights(frames: dict, models: dict,
                              dept_name: str,
                              top_n: int = 6) -> pd.DataFrame:
    """A department's top push reasons: for each reason, the
    average push toward leaving across the department's people
    still here — each person contributes their reason's push
    when it pushes them (and nothing when it holds them) —
    grouped into real-world reasons exactly as the person's
    panels group them. Protected characteristics and the
    panel-excluded keys never appear. Returns ``key`` /
    ``name`` / ``weight`` rows, strongest first.
    """
    from .board import _department_labels

    df = frames["df"]
    X_full = frames["X_full"]
    labels = _department_labels(df)
    mask = (labels == dept_name).to_numpy()
    dept_rows = df[mask]
    current_ids = [
        int(i) for i in dept_rows.index
        if int(frames["risk"].loc[i, "Attrition"]) == 0
    ]
    if not current_ids:
        return pd.DataFrame(columns=["key", "name", "weight"])
    scaler = models["scaler"]
    X_scaled = scaler.transform(X_full)
    explainer = build_shap_explainer(
        str(frames["tenant"]["id"]), models["lasso"], X_scaled)
    positions = [int(df.index.get_loc(i)) for i in current_ids]
    shap_values = explainer.shap_values(X_scaled[positions])
    totals: dict[str, float] = {}
    names: dict[str, str] = {}
    for j, emp_id in enumerate(current_ids):
        grouped = group_shap_reasons(
            pd.Series(shap_values[j], index=X_full.columns),
            df.loc[emp_id])
        for r in grouped.itertuples():
            key = str(r.key)
            if key in _DEPT_REASON_EXCLUDED:
                continue
            names[key] = str(r.name)
            totals[key] = totals.get(key, 0.0) + max(float(r.shap), 0.0)
    rows = [
        {"key": key, "name": names[key],
         "weight": total / len(current_ids)}
        for key, total in totals.items()
        if total > 0
    ]
    rows.sort(key=lambda r: -r["weight"])
    return pd.DataFrame(rows[:top_n])


def _render_department_view(frames: dict, models: dict) -> None:
    """The department view: pick a department, see its people
    still here, its risk, its top push reasons and its
    manager split — every figure explained where it sits."""
    df, risk = frames["df"], frames["risk"]
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    dept_options = sorted(
        c.replace("Department_", "") for c in dept_cols)
    # The default department is the one carrying the most
    # replacement money at risk — the app's own "start here"
    # department, the same one the chat suggests first.
    default_dept = skyline_data(df, risk)[0]["name"]
    dept = st.selectbox(
        "Select a department", dept_options,
        index=dept_options.index(default_dept))

    figures = department_figures(frames, dept)
    years_text = years_in_file_text(df)
    missing = missing_columns_sentence(df)
    st.markdown(
        f"These four figures cover the people still here "
        f"in {dept}.\n\n"
        f"\u201cPeople expected to leave\u201d adds up each "
        f"person's percentage chance of leaving "
        f"voluntarily in the next 12 months — so ten "
        f"people at 10% each count as about one expected "
        f"leaver.\n\n"
        f"That is a forecast. It assumes the pattern "
        f"across the file, over "
        f"{years_clause(df)}, carries on over the next "
        f"12 months, and applying it to these people is "
        f"an assumption, not a known future.\n\n"
        f"\u201cReplacement money at risk\u201d is worked "
        f"out person by person the same way: each "
        f"person's chance of leaving voluntarily in the "
        f"next 12 months, times a year of their salary, "
        f"added up across the department.\n\n"
        f"The manager table further down counts everyone "
        f"who has been in the department, including "
        f"people who already left, so its percentages who "
        f"left voluntarily can be worked out.")
    cards = st.columns([1, 1, 1, 1])
    with cards[0]:
        _header_card(
            "People still here", f"{figures['headcount']:,}",
            sub=f"worked out from the Department and Left "
                f"columns in the file for {dept} — people "
                f"whose Left column shows they have not "
                f"left")
    with cards[1]:
        _header_card(
            "In the High Risk group",
            f"{figures['high_risk']:,}",
            sub="chance of leaving voluntarily in the next "
                "12 months above 35%")
    with cards[2]:
        _header_card(
            "People expected to leave, next 12 months",
            f"About {figures['expected_leavers']:.1f}",
            sub="every person's percentage chance added up")
    with cards[3]:
        _header_card(
            "Replacement money at risk, next 12 months",
            f"${figures['dollars_at_risk']:,.0f}",
            sub="each person's chance times a year of "
                "their salary, added up")

    st.subheader(f"Top reasons people in {dept} might leave")
    columns_used = join_plain(present_column_phrases(df))
    st.markdown(
        f"Each bar is one column this file carries in "
        f"the rows of the people still here in this "
        f"department — {columns_used}.\n\n"
        + (f"{missing}\n\n" if missing else "")
        + f"Longer bar = stronger push toward leaving "
        f"voluntarily, on average across this "
        f"department's people still here. The bars are "
        f"in order, strongest first, and up to the six "
        f"strongest pushes are shown.\n\n"
        f"How each bar is worked out: for each person "
        f"still here, that column's push toward leaving "
        f"is worked out where it pushes them, and counts as "
        f"nothing where it holds them; those pushes are "
        f"then averaged across everyone still here in "
        f"{dept}. The numbers on the side axis are not "
        f"shown, because they are not percentages or "
        f"people — compare the lengths.\n\n"
        f"These are department-level figures. They apply "
        f"a pattern across the file, over "
        f"{years_clause(df)}, to this department's "
        f"people still here — an assumption about the "
        f"department, not a known reason for any one "
        f"person in it.\n\n"
        f"Age, gender and race are never reasons.")
    direction_line(
        "Hover over a bar, or click it, to find out more "
        "about that reason.")
    weights = department_reason_weights(frames, models, dept)
    if len(weights):
        bars = [
            {"name": _AXIS_NAMES.get(str(r.key), str(r.name)),
             "value": float(r.weight),
             "personValue": "",
             "detail": _reason_detail(
                 str(r.name), "", str(r.key),
                 years_text=years_text,
                 department_level=True)}
            for r in weights.itertuples()]
        components.html(
            _vertical_reasons_document(
                bars, "#F44336",
                "Longer bar = stronger push",
                300, "re-dept-detail"),
            height=336)
    else:
        st.markdown(
            "Nothing in the columns in their rows in the file is "
            "pushing this department's people toward "
            "leaving.")

    st.subheader("Managers in this department")
    split = figures["manager_split"]
    if not split:
        st.markdown(
            "This file has no manager column — no Manager "
            "column naming each person's manager — so "
            "there is no manager table to show.")
        return
    st.markdown(
        f"Everyone who has been in this department, "
        f"grouped by how many of their manager's other "
        f"people left voluntarily — worked out from the "
        f"{'Manager, Left and How they left columns' if 'VoluntaryExit' in df.columns else 'Manager and Left columns'} "
        f"in the file, over {years_clause(df)}, not a "
        f"rating.\n\n"
        f"\u201cUnder 10%\u201d means fewer than one in ten "
        f"of that manager's other people, not counting "
        f"the person themselves, left voluntarily. "
        f"\u201c25% or more\u201d means at least one in "
        f"four did.\n\n"
        f"\u201cTeam too small to count\u201d means the "
        f"manager had fewer than five other people, so "
        f"no fair count can be made.\n\n"
        f"The percentage-of-the-department column is each "
        f"group's share of everyone who has been in the "
        f"department. The last columns are how many of "
        f"each group actually left voluntarily and how "
        f"many left involuntarily, each as a count and "
        f"a percentage of the group.\n\n"
        f"Managers whose people left the most: this table is the first "
        f"place to look.")
    _has_kind = split[0].get("invol_left") is not None
    table = pd.DataFrame({
        "Their manager": [x["band"] for x in split],
        "People": [int(x["people"]) for x in split],
        "Percentage of everyone who has been in the "
        "department": [float(x["share_pct"]) for x in split],
        "Left voluntarily": [int(x["vol_left"])
                             for x in split],
        "Percentage of that group who left voluntarily": [
            float(x["left_pct"]) for x in split],
        **({
            "Left involuntarily": [
                int(x["invol_left"]) for x in split],
            "Percentage of that group who left "
            "involuntarily": [
                float(x["invol_pct"]) for x in split],
        } if _has_kind else {}),
    })
    if not _has_kind:
        st.markdown(
            "This file has no How they left column with "
            "values in it, so leavers cannot be split "
            "into voluntary and involuntary here.")
    sortable_table(table)
