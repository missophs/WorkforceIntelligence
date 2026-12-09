"""Risk Explorer tab.

Lets a user drill into an individual employee:
  - Select from the filtered cohort (filters live in the tab's own sidebar block).
  - See predicted risk tier, one-year probability, outcome, and key attributes.
  - Inspect the Cox model's individual survival curve.
  - Inspect the LASSO classifier's per-employee SHAP decomposition,
    grouped into real-world reasons and split into two panels:
    what's pushing them out, and what's holding them here.
  - Read rule-based retention recommendations, ranked by SHAP impact.
  - Read the Exit Story: the same facts as a short narrative — pressures
    vs anchors, plus a comparison with people like them.

All four visuals share a single selected employee, so managers get a consistent
picture of *who this person is*, *what the models see*, and *what to do*.
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from .artifacts import build_shap_explainer
from .best_fix import render_best_fix
from .config import CHART_ACCENT, CHART_GRID, SURVIVAL_XMAX_YEARS
from .exit_story import render_exit_story
from .reasons import _reason_for, group_shap_reasons, panel_reasons
from .recommendations import build_recommendations
from .ui import (
    decode_onehot,
    echarts_html,
    js_fn,
    tier_badge,
    tier_thresholds_markdown,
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

    st.markdown(
        "Pick any employee to see how likely they are to leave, the "
        "reasons behind that risk, and what you could do to keep them. "
        "Their **risk group** and their **chance of leaving within 1 "
        "year** come from the fair Cox model (the model that predicts "
        "*when* someone will leave, built without using gender, age "
        "or race). "
        "The **chart of reasons** comes from a different model — the "
        "LASSO model (the one that predicts *who* will leave) — explained "
        "in plain terms by the explainer called SHAP. Use the filters on "
        "the left to narrow down the list of employees."
    )

    # Tier thresholds are repeated here (and not just on the Why People Leave tab)
    # because managers tend to land directly on the Risk Explorer when they
    # have a specific employee in mind, and need to know what "High Risk"
    # actually means without flipping tabs.
    with st.expander("How risk tiers are assigned"):
        st.markdown(tier_thresholds_markdown())

    # Sidebar filters scoped to this tab. Streamlit keeps them visible whenever
    # this tab is active and hides them when the user switches away.
    filters = _render_tab_filters(df)

    # Build the selectable cohort given the current filters.
    candidates = _filter_candidates(risk, df, filters)
    if candidates.empty:
        st.warning("No employees match the selected filters.")
        return

    emp_id = _employee_selector(candidates, df)
    emp_row = df.iloc[emp_id]
    emp_risk = risk.loc[emp_id]

    _render_employee_header(emp_id, emp_row, emp_risk)

    st.divider()

    # SHAP values are needed twice: to draw the reasons panels *and*
    # to rank the retention recommendations. Compute once, share across both.
    shap_series = _compute_shap(models, X_full, emp_id,
                                frames["tenant"]["id"])

    # Full-width stacked sections, never side by side: in the old
    # two-column layout the survival chart and the reasons panels
    # sat next to each other and their headings ("How likely is
    # this person to still be here, year by year?" / "The reasons
    # behind this person's risk") collided and were truncated.
    # Order: (1) the person's survival chart, (2) the reasons —
    # "What's pushing them out" then "What's holding them here" —
    # then the recommendations, the Exit Story and the Best-Fix
    # Finder, in the relative order they have always had.
    _render_survival_curve(cph_fair, cox_fair, emp_id, emp_row)

    st.divider()
    _render_shap_panel(shap_series, emp_row)

    st.divider()
    _render_recommendations(emp_row, emp_risk, shap_series, df)

    st.divider()
    _render_talking_points(shap_series, emp_row)

    # The Exit Story re-tells this same employee's facts as a narrative —
    # it reuses the selection, the row, and the SHAP series computed
    # above, so it can never drift onto a different person.
    st.divider()
    render_exit_story(frames, emp_id, emp_row, emp_risk, shap_series)

    # The Best-Fix Finder goes last: it re-scores this same employee
    # under five single changes, using the build pipeline's own
    # feature engineering, behind a verification gate.
    st.divider()
    render_best_fix(frames, models, emp_id, emp_row)


# ---------------------------------------------------------------------------
# Sub-sections
# ---------------------------------------------------------------------------

def _render_tab_filters(df: pd.DataFrame) -> dict:
    """Sidebar filters for the Risk Explorer.

    Returns a dict of every filter's current value. Kept in the sidebar (not
    the main area) to leave the centre column for the employee detail view.

    Additional filters beyond the basic tier selector keep the 2,500-row
    employee dropdown navigable:
      - Department (derived from one-hot columns)
      - Gender (from the GenderLabel column: Female / Male)
      - Age group (from the AgeBracket column: three brackets)
      - Overtime  (All / Yes / No)
      - Tenure range (years at company)
    """
    # Reconstruct department labels from the one-hot columns so the user can
    # pick by display name rather than having to think in column prefixes.
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    dept_options = sorted(c.replace("Department_", "") for c in dept_cols)

    # Gender and age-group options come straight from the processed
    # columns the Fairness Audit also uses, in a fixed plain order.
    gender_options = ["Female", "Male"]
    age_options = ["Young (<35)", "Mid (35-49)", "Senior (50+)"]

    tenure_min = int(df["YearsAtCompany"].min())
    tenure_max = int(df["YearsAtCompany"].max())

    with st.sidebar:
        st.markdown("### Risk Explorer filters")
        tier_filter = st.multiselect(
            "Risk tier",
            options=["High Risk", "Moderate Risk", "Low Risk"],
            default=["High Risk", "Moderate Risk", "Low Risk"],
        )
        dept_filter = st.multiselect(
            "Department",
            options=dept_options,
            default=dept_options,
        )
        gender_filter = st.multiselect(
            "Gender (women / men)",
            options=gender_options,
            default=gender_options,
        )
        age_filter = st.multiselect(
            "Age group",
            options=age_options,
            default=age_options,
        )
        overtime_filter = st.radio(
            "Overtime",
            options=["All", "Overtime only", "No overtime only"],
            index=0,
            horizontal=True,
        )
        tenure_range = st.slider(
            "Years at company",
            min_value=tenure_min,
            max_value=tenure_max,
            value=(tenure_min, tenure_max),
        )
        sort_mode = st.selectbox(
            "Sort employees by",
            ["Highest risk first", "Lowest risk first", "Row index"],
        )
    return {
        "tiers": tier_filter,
        "departments": dept_filter,
        "genders": gender_filter,
        "age_groups": age_filter,
        "overtime": overtime_filter,
        "tenure_range": tenure_range,
        "sort_mode": sort_mode,
    }


def _filter_candidates(
    risk: pd.DataFrame, df: pd.DataFrame, filters: dict
) -> pd.DataFrame:
    """Apply tier + department + gender + age + overtime + tenure filters, then sort."""
    # Start with the tier filter on the risk frame.
    mask = risk["RiskTier"].isin(filters["tiers"])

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
    # shows nothing.
    if filters["genders"]:
        mask &= df["GenderLabel"].reindex(risk.index).isin(filters["genders"])
    else:
        mask &= pd.Series(False, index=risk.index)

    # Age group filter — same rule again.
    if filters["age_groups"]:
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
    return candidates.sort_values("row")


def _employee_selector(candidates: pd.DataFrame, df: pd.DataFrame) -> int:
    """Render the employee dropdown and return the selected row index."""
    options = [
        _employee_option_label(
            r.row, str(df.loc[r.row, "Name"]), r.RiskTier,
            r.AttritionProb1Yr, r.Attrition)
        for r in candidates.itertuples()
    ]
    choice = st.selectbox("Select an employee", options, index=0)
    # The "(#NNNN)" segment carries the row index — parse it back out.
    return int(re.search(r"\(#(\d+)\)", choice).group(1))


def _render_employee_header(emp_id: int, emp_row: pd.Series,
                            emp_risk: pd.Series) -> None:
    """Name line, four-column KPI header + a single-line attribute summary."""
    st.markdown(
        "### " + _employee_option_label(
            emp_id, str(emp_row["Name"]), emp_risk["RiskTier"],
            float(emp_risk["AttritionProb1Yr"]), emp_risk["Attrition"])
    )
    header = st.columns([1, 1, 1, 1])
    header[0].markdown(
        f"**Risk tier**<br>{tier_badge(emp_risk['RiskTier'])}",
        unsafe_allow_html=True,
    )
    header[1].metric(
        "Chance of leaving within 1 year", f"{emp_risk['AttritionProb1Yr'] * 100:.1f}%"
    )
    header[2].metric(
        "What actually happened", _outcome_text(emp_risk["Attrition"])
    )
    # Tenure here is ``YearsAtCompany`` (renamed ``SurvivalTime`` for the
    # survival-analysis pipeline). The dataset stores it as a whole number of
    # years, so a fresh hire reads as ``0`` — which looks like a missing-data
    # bug at first glance. Tag it with "new hire" so the reader understands
    # the model is flagging a brand-new employee, not a malformed row.
    tenure_yrs = float(emp_row["SurvivalTime"])
    if tenure_yrs < 1:
        tenure_value = "<1"
        tenure_delta = "new hire"
    else:
        tenure_value = f"{tenure_yrs:.0f}"
        tenure_delta = None

    header[3].metric(
        "Time at company (yrs)",
        tenure_value,
        delta=tenure_delta,
        delta_color="off",
        help=(
            "Years at the company. The data uses whole years, so <1 means "
            "an employee in their first year — people in their first year "
            "make up much of the High Risk group (see headline finding #2)."
        ),
    )

    st.markdown(
        f"**Department:** {decode_onehot(emp_row, 'Department')}  •  "
        f"**Role:** {decode_onehot(emp_row, 'JobRole')}  •  "
        f"**Job level:** {int(emp_row['JobLevel'])}  •  "
        f"**Manager:** {emp_row['ManagerName']} "
        f"(rated {int(emp_row['ManagerQuality'])} of 4)  •  "
        f"**Overtime:** {'Yes' if emp_row['OverTime'] else 'No'}  •  "
        f"**Benefits rating:** {int(emp_row['BenefitsSatisfaction'])} of 4  •  "
        f"**Performance rating:** {int(emp_row['PerformanceRating'])} of 4  •  "
        f"**Monthly income:** \\${emp_row['MonthlyIncome']:,.0f}"
    )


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
            "text": ("Fair Cox model (predicts when people leave) "
                     "— forecast for this person"),
            "left": "3%",
            "top": 0,
            "textStyle": {
                "color": "#333333",
                "fontSize": 14,
                "fontWeight": "bold",
            },
        },
        "grid": {
            "left": "3%",
            "right": "4%",
            "top": 56,
            "bottom": 56,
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
            "name": "Years",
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
                                "How long they actually stayed "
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


def _render_survival_curve(cph_fair, cox_fair, emp_id, emp_row) -> None:
    """Cox-predicted individual survival curve, with their observed tenure overlaid."""
    st.subheader("How likely is this person to still be here, year by year?")
    st.caption(
        "This line is the model's forecast of this employee's chance of "
        "still being with the company as the years pass. (Its technical "
        "name is a survival curve.) The red dashed line marks how long "
        "they *actually* stayed — a simple way to check whether the "
        "model's forecast looks sensible."
    )

    emp_cox = cox_fair.iloc[[emp_id]].drop(columns=["SurvivalTime", "EventObserved"])
    sf = cph_fair.predict_survival_function(emp_cox)

    # Animated ECharts through the app's self-sizing document
    # helper (ui.echarts_html — the established pattern from the
    # Survival Curves tab): this tab's content can mount while
    # hidden, and the helper's explicit pixel height is what
    # guarantees the chart measures a real container and draws.
    echarts_html(
        _survival_echarts_options(sf, emp_row["SurvivalTime"]), 420)
    # The same forecast in words, so the chart's key values are
    # on the page as text, not only as a drawn line: the chances
    # at 1, 5 and 10 years, read off the same step curve the
    # chart draws, and how long the person actually stayed.
    st.markdown(
        f"In words: the model gives this person about a "
        f"**{_survival_chance_at(sf, 1) * 100:.0f}%** chance of "
        f"still being here after 1 year, "
        f"**{_survival_chance_at(sf, 5) * 100:.0f}%** after 5 years "
        f"and **{_survival_chance_at(sf, 10) * 100:.0f}%** after "
        f"10 years. They actually stayed "
        f"**{float(emp_row['SurvivalTime']):.0f} years**."
    )


# ---------------------------------------------------------------------------
# Reasons panels: what's pushing them out / what's holding them here
#
# The grouping itself lives in dashboard_lib.reasons (shared with
# the Exit Story): raw SHAP columns are summed into real-world
# reasons — the two manager features into the one "Their manager"
# reason, each _log duplicate into its base feature, each one-hot
# family into one entry — and labelled in plain English with the
# person's own value. The panels then apply Melissa's display
# rules: protected characteristics are never reasons, "Job
# level" appears only as a push toward leaving, the Age group
# and the Stock options group are excluded from the pushing-out
# panel entirely (they are not reasons people leave — see
# reasons.PUSH_EXCLUDED_KEYS), and the holding panel shows only
# her stay factors (their manager, appreciation, culture, pay,
# benefits, learning and development, team, work-life balance)
# — never a backfilled non-stay factor. Both panels are animated
# ECharts horizontal bar charts (see
# _reasons_panel_echarts_options).
# ---------------------------------------------------------------------------

def _reasons_panel_echarts_options(contrib: pd.DataFrame,
                                     color: str) -> dict:
    """ECharts options for one reasons panel (push or holding).

    ``contrib`` is one panel frame from
    :func:`dashboard_lib.reasons.panel_reasons` — the same grouped
    SHAP values the old static chart plotted, in panel order
    (strongest first); the category axis is inverted so the
    strongest reason still lands on top. Only the rendering
    changed. The bars grow to their lengths on load and again
    when the person changes (``animationDuration`` +
    ``animationDurationUpdate``).

    Direct labels, no chart junk: the plain reason name is the
    axis label, and the person's own value for that reason sits
    at the end of every bar as its label ("1 of 4" on the
    "Their manager" bar) — never colour alone. The hover tooltip
    spells the bar out in full: the reason name with the person's
    own value ("Their manager — 1 of 4") plus the exact SHAP
    value. ``color`` carries the panel's existing colour
    semantics — the red family for pushes toward leaving, the
    blue family for holds — and the axis is widened both ways
    (the old chart's ±1.5× rule) so the end labels always have
    room and the two panels share a comparable scale. Kept
    separate from rendering so the options can be unit-checked
    directly.
    """
    names = [str(n) for n in contrib["name"]]
    data = [
        {
            "value": float(r.shap),
            "personValue": str(r.value),
        }
        for r in contrib.itertuples()
    ]
    lim = float(contrib["shap"].abs().max()) if len(contrib) else 1.0
    # Every bar in a panel pulls the same way (push > 0, hold < 0),
    # so the person's-value labels all sit at the same end: past
    # the bar end, away from zero.
    label_position = "left" if data and data[0]["value"] < 0 else "right"
    return {
        "animation": True,
        "animationDuration": REASONS_ANIM_MS,
        "animationEasing": "cubicOut",
        "animationDurationUpdate": REASONS_ANIM_MS,
        "animationEasingUpdate": "cubicOut",
        "grid": {
            "left": "3%",
            "right": "4%",
            "top": 24,
            "bottom": 56,
            "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { var pv = p.data.personValue; "
                "var head = pv ? p.name + ' — ' + pv : p.name; "
                "var v = Number(p.value); return head + '<br/>' + "
                "'Push from the explainer (SHAP): ' + "
                "(v >= 0 ? '+' : '') + v.toFixed(2); }"
            ),
        },
        "xAxis": {
            "type": "value",
            "min": -lim * 1.5,
            "max": lim * 1.5,
            "name": "How strongly each reason pushes (the explainer, SHAP)",
            "nameLocation": "middle",
            "nameGap": 30,
            "axisLabel": {"fontSize": 12},
            "nameTextStyle": {"fontSize": 14},
            "splitLine": {"lineStyle": {"color": CHART_GRID}},
        },
        "yAxis": {
            "type": "category",
            "inverse": True,
            "data": names,
            "axisLabel": {"fontSize": 12, "color": "#333333"},
            "axisTick": {"show": False},
        },
        "series": [{
            "type": "bar",
            "data": data,
            "barWidth": "58%",
            "emphasis": {"itemStyle": {
                "borderColor": "#10243E", "borderWidth": 2}},
            "itemStyle": {"color": color},
            "label": {
                "show": True,
                "position": label_position,
                "fontSize": 12,
                "color": "#333333",
                "formatter": js_fn(
                    "function (p) { return p.data.personValue "
                    "|| ''; }"
                ),
            },
            "markLine": {
                "silent": True,
                "symbol": "none",
                "label": {"show": False},
                "lineStyle": {"color": "#333333", "width": 1},
                "data": [{"xAxis": 0}],
            },
        }],
    }


# Shorter alias, following the "<thing>_echarts_options" naming
# used across the app for these builders.
_panel_echarts_options = _reasons_panel_echarts_options


def _reasons_panel_height(n_bars: int) -> int:
    """Pixel height for a reasons panel: room for every bar, its
    end label and the axis name (the old static figure allowed
    ~0.62in per bar plus its axis)."""
    return int(max(230, 62 * int(n_bars) + 110))


def _panel_in_words(contrib: pd.DataFrame) -> str:
    """One panel's bars as a plain sentence — the same names, the
    person's own values and the exact SHAP pushes the chart
    draws, as text on the page (the chart is never the only
    place its values live)."""
    bits = []
    for r in contrib.itertuples():
        head = (f"{r.name} — {r.value}" if str(r.value)
                else str(r.name))
        bits.append(f"{head} ({float(r.shap):+.2f})")
    return "In words: " + "; ".join(bits) + "."


def _render_shap_panel(shap_series: pd.Series, emp_row: pd.Series) -> None:
    """The two reasons panels for the selected employee.

    Grouped reasons (see dashboard_lib.reasons) split by the
    direction of their pull: the strongest pushes toward leaving
    in red, up to six; the holding side in blue shows only the
    stay factors (Melissa's list — see reasons.HOLDING_ALLOWED_KEYS),
    up to six, and is empty when no stay factor is pulling this
    person to stay. The person's own fact sits at the end of
    every bar.
    """
    st.subheader("The reasons behind this person's risk")

    grouped = group_shap_reasons(shap_series, emp_row)
    push, hold = panel_reasons(grouped)

    st.markdown("**What's pushing them out**")
    if len(push):
        # Panel order is strongest first; the inverted category
        # axis keeps the strongest bar on top.
        echarts_html(_reasons_panel_echarts_options(push, "#F44336"),
                     _reasons_panel_height(len(push)))
        st.markdown(_panel_in_words(push))
    else:
        st.markdown("Nothing in the model is pushing this person "
                    "toward leaving.")

    st.markdown("**What's holding them here**")
    if len(hold):
        echarts_html(_reasons_panel_echarts_options(hold, "#2196F3"),
                     _reasons_panel_height(len(hold)))
        st.markdown(_panel_in_words(hold))
    else:
        st.markdown("Very little is holding this person here.")

    st.caption(
        "Each bar is one real-world reason, and the person's own fact "
        "sits at the end of the bar — their actual pay, their actual "
        "time here, and so on. Their manager is a single reason: how "
        "good the manager is and how long they have worked together, "
        "added into one bar. The holding side only ever shows the "
        "things that keep people here: their manager, feeling "
        "appreciated, the workplace culture, pay, benefits, learning "
        "and development, their team, and work-life balance. Age, "
        "gender and race are never shown as "
        "reasons — they are checked on the Fairness Audit page "
        "instead. These pushes come from the explainer called SHAP, "
        "applied to the LASSO model (the model that predicts who "
        "will leave); the exact unit is called log-odds, but the "
        "length and direction are what matter."
    )


# Openers for the stay conversation, by the person's top push
# reason (the group keys of dashboard_lib.reasons). Each one is
# something a manager can actually say first — plain words, no
# numbers, no model language.
_TALKING_OPENERS = {
    "Their manager": (
        "Start with a simple check-in: ask how the work is really "
        "going, and what would make the next month easier — then "
        "listen more than you talk."),
    "MonthlyIncome": (
        "Raise pay plainly and early: say you are looking at how "
        "their pay compares, and tell them when they will hear "
        "back."),
    "OverTime": (
        "Talk about the extra hours: ask which of them feel worth "
        "it, and agree one thing that can stop, move, or be "
        "shared."),
    "BenefitsSatisfaction": (
        "Ask about the benefits they actually use, and say you "
        "will check what can be improved in their package."),
    "YearsSinceLastPromotion": (
        "Talk about their next step: ask what role they want "
        "next, and name one thing that would get them closer to "
        "it."),
    "YearsAtCompany": (
        "They are still new here: ask what has surprised them so "
        "far, and what they still need to do the job well."),
    "TotalWorkingYears": (
        "Ask about their experience: what they have done before "
        "that this job is not using yet."),
    "WorkLifeBalance": (
        "Ask how work is fitting around the rest of their life, "
        "and agree one change that protects their time."),
    "AppreciationScore": (
        "Say thank you properly: name one specific thing they did "
        "well recently, and what it meant."),
    "CultureScore": (
        "Ask how the workplace feels from where they sit, and "
        "what one change would make it better."),
    "TeamScore": (
        "Ask how the team feels from where they sit, and what "
        "one change would make it better to work in."),
    "TrainingTimesLastYear": (
        "Ask what they would like to learn next, and offer one "
        "real option — a course, a project, or time with someone "
        "senior."),
}


def talking_points(shap_series: pd.Series,
                   emp_row: pd.Series) -> list[str]:
    """Three stay-conversation talking points for one person,
    generated from their own computed reasons: an opener aimed
    at their strongest push reason, a point built on their
    strongest holding factor, and a closing step. Template text
    over the same grouped reasons the panels above draw — no
    new numbers."""
    grouped = group_shap_reasons(shap_series, emp_row)
    push, hold = panel_reasons(grouped)
    points: list[str] = []
    if len(push):
        top = push.iloc[0]
        key, name = str(top["key"]), str(top["name"])
        points.append(
            _TALKING_OPENERS.get(key)
            or f"Open with their biggest reason — {name.lower()}: "
               f"ask how it is affecting them, and what would help "
               f"most.")
    else:
        points.append(
            "Start with a simple check-in: ask how the work is "
            "really going, and what would make the next month "
            "easier — then listen more than you talk.")
    if len(hold):
        hold_name = str(hold.iloc[0]["name"])
        points.append(
            f"Build on what is holding them here — "
            f"{hold_name.lower()}: ask what is working well about "
            f"it, and how the two of you can protect it.")
    else:
        points.append(
            "Very little is holding them here right now — ask, "
            "plainly, what one change would make them want to "
            "stay.")
    points.append(
        "End by agreeing one small next step together, and a "
        "date to talk again — then do what you said you would.")
    return points


def _render_talking_points(shap_series: pd.Series,
                           emp_row: pd.Series) -> None:
    """"What to say to them" — the stay conversation, under the
    recommendations."""
    st.subheader("What to say to them")
    st.markdown("\n".join(
        f"- {point}" for point in talking_points(shap_series,
                                                 emp_row)))


def _render_recommendations(
    emp_row: pd.Series,
    emp_risk: pd.Series,
    shap_series: pd.Series,
    df: pd.DataFrame,
) -> None:
    """Print the ranked retention actions (or an informational note)."""
    st.subheader("Recommended retention actions")

    if emp_risk["RiskTier"] == "Low Risk":
        st.success(
            "This employee is in the Low Risk group. No special action is "
            "recommended — just keep up normal good management."
        )
        return

    recs = build_recommendations(emp_row, shap_series, df)
    if not recs:
        st.info(
            "None of the standard warning signs apply to this employee, "
            "even though their risk score is high. Look at the reasons in "
            "the chart above and consider a one-to-one conversation to "
            "surface issues the data does not capture."
        )
        return

    st.caption(
        "Actions are ranked by how strongly each reason is pushing this "
        "employee toward leaving (worked out by the explainer, SHAP) — "
        "so the action at the top tackles their biggest reason first."
    )
    for i, rec in enumerate(recs, start=1):
        arrow = "↑" if rec["priority"] > 0 else "↓" if rec["priority"] < 0 else "·"
        # The reason is named exactly as the panels above name it —
        # the plain-English label for this driver from the same
        # mapping/grouping (_reason_for), carrying the person's own
        # value — never the raw column name.
        reason_label = _reason_for(rec["feature"], emp_row)[1]
        st.markdown(
            f"**{i}. {rec['headline']}**  "
            f"<span style='color:#888;font-size:0.85em'>"
            f"(reason: {reason_label} · push toward leaving {arrow} {rec['priority']:+.2f})</span>  \n"
            f"{rec['detail']}",
            unsafe_allow_html=True,
        )
