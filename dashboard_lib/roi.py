"""What we can do to save it.

No hypothetical program. The money at risk is worked out from
people still here: each person's chance of leaving
voluntarily within a year, times what replacing them costs.
Each change then works the real people it touches out again with
one hard fact changed — a manager whose people stay, a
salary increase up to typical pay for their job level, no
regular overtime, better benefits worth more dollars a
year — and ranks the changes by the dollars protected.
Wording only in the Dec 10 evening round: the lever
calculations and dollar figures are unchanged.
First-two-years support has no single fact to change, so
its strength is a labelled guess the reader can move.
When the file has no How they left column, the figures
count everyone who left and the wording says so; it never
calls that leaving voluntary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .best_fix import next_benefits_tier, stronger_manager_rate
from .config import CHART_ACCENT, CHART_HIGHLIGHT
from .features import MIN_MANAGER_OTHERS
from .ui import (
    SORT_TABLE_LINE, count_up_metric, direction_line,
    echarts_html, js_fn, page_intro,
)

FORECAST_ASSUMPTION = (
    "if people keep leaving at the same rate as in the "
    "file and nothing changes; if fewer people leave, "
    "the money is less. It is an assumption about next "
    "year, not a promise.")


def _has_how(df) -> bool:
    return "VoluntaryExit" in df.columns

# The benefits packages in the file, by what each is
# worth in dollars a year (and the share of people on each).
# The file carries the dollar value only, not what the
# cover includes.
BENEFITS_TIERS = [
    ("Lowest-value package", 7800, 0.42),
    ("Second package", 14200, 0.12),
    ("Third package", 15600, 0.18),
    ("Richest package", 19500, 0.28),
]


def benefits_blended_cost() -> float:
    return float(sum(cost * share
                     for _name, cost, share in BENEFITS_TIERS))


def _scaled_change(cox, df, col, new_values):
    out = cox.copy()
    if col not in out.columns or col not in df.columns:
        return out
    raw = pd.to_numeric(df[col], errors="coerce")
    scaled = pd.to_numeric(out[col], errors="coerce")
    if raw.std(ddof=0) == 0 or scaled.std(ddof=0) == 0:
        return out
    scale = float(raw.std(ddof=0) / scaled.std(ddof=0))
    mean = float(raw.mean() - scaled.mean() * scale)
    out[col] = (pd.to_numeric(new_values, errors="coerce")
                - mean) / scale
    return out


def _prob_1yr(cph, cox):
    cols = [c for c in cox.columns
            if c not in ("SurvivalTime", "EventObserved")]
    sf = cph.predict_survival_function(cox[cols], times=[1.0])
    return 1.0 - sf.iloc[0].to_numpy(dtype=float)


def lever_figures(frames, models, replacement_multiplier=1.0,
                  early_support_pct=20.0):
    df = frames["df"].reset_index(drop=True)
    risk = frames["risk"].reset_index(drop=True)
    cox = frames["cox_fair"].reset_index(drop=True)
    current = (pd.to_numeric(df["Attrition"], errors="coerce")
               != 1).to_numpy()
    prob = risk["AttritionProb1Yr"].to_numpy(dtype=float)
    annual = df["MonthlyIncome"].to_numpy(dtype=float) * 12
    dollars_each = prob * annual * replacement_multiplier
    levers = []
    has_how = _has_how(df)
    # "voluntarily" is only ever said when the file says how
    # people left; without that column every figure counts
    # everyone who left.
    vol = " voluntarily" if has_how else ""
    has_level = "JobLevel" in df.columns
    typical_where = ("for their job level" if has_level
                     else "in their department")
    typical_group = ("people at that job level" if has_level
                     else "people in that department")

    def add(key, title, mask, new_prob, note,
            who="", how=""):
        mask = np.asarray(mask, dtype=bool) & current
        if mask.sum() == 0:
            return
        fewer = float((prob[mask] - new_prob[mask]).sum())
        dollars = float(((prob[mask] - new_prob[mask])
                         * annual[mask]
                         * replacement_multiplier).sum())
        levers.append({"key": key, "title": title,
                       "people": int(mask.sum()),
                       "fewer_leavers": fewer,
                       "dollars": dollars, "note": note,
                       "who": who or note,
                       "how": how})

    cph = models.get("cph_fair") if models else None
    if cph is not None and len(cox) == len(df):
        if "ManagerLeaveRate" in df and "ManagerTeamSize" in df:
            target = stronger_manager_rate(df)
            mask = ((df["ManagerTeamSize"] - 1 >= MIN_MANAGER_OTHERS)
                    & (df["ManagerLeaveRate"] > target)).to_numpy()
            changed = _scaled_change(
                cox, df, "ManagerLeaveRate",
                pd.Series(np.where(mask, target,
                                   df["ManagerLeaveRate"])))
            _strong_top = (
                "the top of that lowest quarter is 0% — "
                "stronger managers lost none of their "
                "other people" + vol + ". "
                if target <= 0 else
                "the top of that lowest quarter is "
                f"{target * 100:.0f}% — stronger managers "
                f"lost {target * 100:.0f}% or fewer of "
                "their other people" + vol + ". ")
            _mgr_who = (
                "People still here whose manager has "
                "already lost a lot of people, worked out "
                "from the file: of that manager's other "
                "people (everyone who reported to them "
                "except this person, shown only when "
                "there are at least 5 other people), the "
                "share who left" + vol + " is higher than "
                "the stronger-manager figure below.")
            _mgr_how = (
                "Stronger managers means this: take the "
                "manager leaving rates for people "
                "whose manager has at least 5 other "
                "people, and take the lowest quarter of "
                "those rates (the lower quartile); "
                + _strong_top
                + "Each person is then worked out again "
                "as if their manager's rate were "
                "that stronger figure, with nothing else "
                "changed. "
                "Calling that a manager who does not "
                "micromanage, shows appreciation, and "
                "takes an interest in their team and how "
                "everyone is doing is an assumption, "
                "labelled as one: the file cannot see "
                "micromanaging or appreciation. What the "
                "file can count is how many of a "
                "manager's other people actually left"
                + vol + ", so that figure is "
                "what changes. Coaching, support, or a "
                "move: the change is the manager. The "
                "manager number is worked out from the "
                "file, not a rating.")
            add("manager", "Fix the managers whose people left the most", mask,
                _prob_1yr(cph, changed),
                _mgr_who + " " + _mgr_how,
                who=_mgr_who, how=_mgr_how)
        if "CompaRatio" in df and "BandMidpoint" in df:
            mask = (df["CompaRatio"] < 1.0).to_numpy()
            # Salary rises so salary plus bonus (where
            # the file has a Bonus column) reaches
            # typical pay; BandMidpoint is the monthly
            # equivalent of typical pay a year.
            _bonus_m = (df["Bonus"] / 12.0 if "Bonus" in df
                        else 0.0)
            changed = _scaled_change(
                cox, df, "MonthlyIncome",
                pd.Series(np.where(
                    mask,
                    np.maximum(df["MonthlyIncome"],
                               df["BandMidpoint"] - _bonus_m),
                    df["MonthlyIncome"])))
            changed = _scaled_change(
                changed, df, "CompaRatio",
                pd.Series(np.where(mask, 1.0, df["CompaRatio"])))
            _pay_who = (
                "People still here whose salary is below "
                "typical pay " + typical_where + ". "
                "Typical pay is the middle salary a "
                "year of the "
                + typical_group + " in this file"
                + ("." if has_level else
                   " — this file has no Job level column, "
                   "so typical pay is worked out within "
                   "each department, from the Department "
                   "and Monthly pay columns."))
            _pay_how = (
                "Each person is worked out again as if "
                "their salary a year were increased to "
                "that typical figure"
                + (" — salary plus bonus brought up to "
                   "typical pay, where the file has a "
                   "Bonus column"
                   if "Bonus" in df else "")
                + ", with nothing else "
                "changed. The dollars protected are the "
                "replacement cost avoided if fewer of "
                "them leave" + vol + " — they do not "
                "subtract what the salary increases "
                "themselves would cost. What the "
                "increases would cost is priced in Pay "
                "Equity & Compensation Intelligence — "
                "link below.")
            add("pay",
                "Give a salary increase to people paid below "
                "typical pay",
                mask,
                _prob_1yr(cph, changed),
                _pay_who + " " + _pay_how,
                who=_pay_who, how=_pay_how)
        if "OverTime" in df:
            mask = (pd.to_numeric(df["OverTime"], errors="coerce")
                    == 1).to_numpy()
            changed = _scaled_change(
                cox, df, "OverTime",
                pd.Series(np.where(mask, 0, df["OverTime"])))
            _ot_who = (
                "People still here who regularly work "
                "overtime, from the Works overtime "
                "column in the file.")
            _ot_how = (
                "Each person is worked out again with "
                "no regular overtime and nothing else "
                "changed. Work-life balance is on both "
                "sides: good balance is a reason "
                "employees stay, and regular overtime "
                "is its opposite in the file, on the "
                "leaving side.")
            add("overtime", "Better work-life balance — stop the regular overtime", mask,
                _prob_1yr(cph, changed),
                _ot_who + " " + _ot_how,
                who=_ot_who, how=_ot_how)
        if "BenefitsCost" in df:
            nxt = df["BenefitsCost"].map(
                lambda v: next_benefits_tier(float(v)))
            mask = nxt.notna().to_numpy()
            changed = _scaled_change(
                cox, df, "BenefitsCost",
                pd.Series(np.where(mask, nxt.fillna(0),
                                   df["BenefitsCost"])))
            _ben_who = (
                "People still here whose benefits "
                "package is worth less than $19,500 a "
                "year in the Benefits cost column.")
            _ben_how = (
                "Each person is worked out again with "
                "better benefits: a richer package, "
                "moved up to the next of these package "
                "values — $7,800, $14,200, $15,600 or "
                "$19,500 a year. So a package worth "
                "$7,800 a year or less is tested at "
                "$7,800 a year if it is worth less than "
                "that, or at $14,200 a year if it is "
                "already worth $7,800; a package worth "
                "more than $7,800 and less than $14,200 "
                "is tested at $14,200 a year; more than "
                "$14,200 and less than $15,600 at "
                "$15,600 a year; and more than $15,600 "
                "and less than $19,500 at $19,500 a "
                "year. Those are the package values "
                "used for this test. The Benefits cost "
                "column carries only what each package "
                "is worth in dollars a year, not what "
                "the cover includes, so this tests a "
                "package worth more, not a named change "
                "to the cover.")
            add("benefits", "Better benefits", mask,
                _prob_1yr(cph, changed),
                _ben_who + " " + _ben_how,
                who=_ben_who, how=_ben_how)
    if "YearsAtCompany" in df:
        mask = (pd.to_numeric(df["YearsAtCompany"],
                              errors="coerce") < 2).to_numpy() & current
        if mask.sum():
            cut = early_support_pct / 100.0
            _early_who = (
                "People still here in their first two "
                "years at the company, worked out from the "
                "Years at company column in the file.")
            _early_how = (
                "Onboarding and early support for those "
                "people. There is no single column in "
                "their row in the file to change and "
                "work out again here, so this change "
                "rests on a guess, labelled as one: the "
                "slider above, currently set to support "
                "cutting their chance of leaving" + vol
                + " by "
                f"{early_support_pct:.0f}%. Move the "
                "slider and the fewer-leavers figure "
                "and the dollars move with it; the "
                "number of people it touches does not "
                "move, because that count comes from "
                "the file.")
            levers.append({
                "key": "early",
                "title": "Support people in their first two years",
                "people": int(mask.sum()),
                "fewer_leavers": float(prob[mask].sum() * cut),
                "dollars": float(dollars_each[mask].sum() * cut),
                "note": _early_who + " " + _early_how,
                "who": _early_who, "how": _early_how})
    levers.sort(key=lambda x: -x["dollars"])
    return {"money_at_risk": float(dollars_each[current].sum()),
            "expected_leavers": float(prob[current].sum()),
            "people_still_here": int(current.sum()),
            "levers": levers}


def _lever_chart_options(levers):
    return {
        "animation": True, "animationDuration": 900,
        "grid": {"left": "3%", "right": "8%", "top": 30,
                 "bottom": "4%", "containLabel": True},
        "tooltip": {"trigger": "item", "formatter": js_fn(
            "function (p) { return p.name + '<br/>' + "
            "'Dollars protected over the next 12 months: $' + "
            "Number(p.value).toLocaleString('en-US'); }")},
        "xAxis": {"type": "value", "min": 0,
                  "name": "Dollars protected over the next 12 months",
                  "axisLabel": {"fontSize": 12},
                  "nameTextStyle": {"fontSize": 13}},
        "yAxis": {"type": "category", "inverse": True,
                  "data": [x["title"] for x in levers],
                  "axisLabel": {"fontSize": 12,
                                "color": "#31333F"},
                  "axisTick": {"show": False}},
        "series": [{
            "type": "bar",
            "data": [{"value": round(x["dollars"]),
                      "itemStyle": {"color": (
                          CHART_HIGHLIGHT if i == 0
                          else CHART_ACCENT)}}
                     for i, x in enumerate(levers)],
            "barWidth": "58%",
            "emphasis": {"itemStyle": {
                "color": CHART_HIGHLIGHT,
                "borderColor": "#10243E", "borderWidth": 2}},
            "label": {"show": True, "position": "right",
                      "fontSize": 11, "color": "#31333F",
                      "formatter": js_fn(
                          "function (p) { return '$' + "
                          "Number(p.value).toLocaleString"
                          "('en-US'); }")},
        }],
    }


def render_roi_calculator(frames, models=None):
    df = frames["df"]
    has_how = _has_how(df)
    vol = " voluntarily" if has_how else ""
    has_level = "JobLevel" in df.columns
    page_intro(
        "What leaving costs, and what can be done to "
        "save it — one change at a time, ranked by the "
        "dollars each one protects over the next 12 "
        "months.")
    st.markdown(
        "The statistics point to why people leave: every "
        "change is worked out from patterns "
        "across the file.\n\n"
        "Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion.\n\n"
        "Each change works the real people still here "
        "whom it touches out again. It changes one "
        "column in their row in the file and works out "
        "their chance of leaving" + vol + " within a "
        "year again.\n\n"
        "These are estimates from patterns, not "
        "promises. Applying a pattern to one "
        "person is an assumption about that person, "
        "not a known reason they will leave.")
    if not has_how:
        st.markdown(
            "This file has no How they left column, so "
            "it does not say whether people left "
            "voluntarily or involuntarily.\n\n"
            "Every figure on this page therefore "
            "counts everyone who left, and every "
            "chance is a chance of leaving — not "
            "specifically of leaving voluntarily.")
    replacement = st.slider(
        "Replacing a person who leaves costs this many "
        "times their yearly pay (a guess you can move; "
        "1.0 is the starting guess)",
        min_value=0.5, max_value=2.0, value=1.0, step=0.1)
    early_pct = st.slider(
        "First-two-years support cuts those people's "
        "chance of leaving" + vol + " by this percentage "
        "(a guess you can move)",
        min_value=0, max_value=60, value=20, step=5)
    figures = lever_figures(frames, models or {},
                            replacement, float(early_pct))
    c1, c2 = st.columns(2)
    with c1:
        count_up_metric(
            "People expected to leave" + vol
            + ", next 12 months",
            figures["expected_leavers"], "int",
            f"of {figures['people_still_here']:,} people still here")
    with c2:
        count_up_metric(
            "Replacement money at risk, next 12 months",
            figures["money_at_risk"], "money",
            f"at {replacement:.1f} times yearly pay per leaver")
    st.markdown(
        "How those two numbers are worked out, and where "
        "they come from: each person still here has a "
        "percentage chance of leaving" + vol + " within "
        "a year, worked out from the columns in their "
        "row in the file matched against the patterns "
        "of "
        + ("everyone who left voluntarily and everyone "
           "who stayed" if has_how else
           "everyone who left and everyone who stayed")
        + " (<u>Risk Explorer</u> shows one person at a "
        "time).\n\n"
        "Adding all those chances together gives the "
        "people expected to leave" + vol + ". The "
        "money weights each person's chance by what "
        "replacing them would cost — their yearly "
        "salary times the replacement guess on the "
        "slider above, currently "
        f"{replacement:.1f} times yearly pay — and "
        "adds that up over everyone still here.\n\n"
        "That is what the money looks like "
        + FORECAST_ASSUMPTION
        + " Move either slider and the money, and "
        "every change below, moves with it; the "
        "guesses are labelled because they are "
        "guesses, not from the rows in the file.")
    levers = figures["levers"]
    if not levers:
        _missing = []
        if "ManagerLeaveRate" not in df.columns:
            _missing.append("Manager")
        if "OverTime" not in df.columns:
            _missing.append("Works overtime")
        if "BenefitsCost" not in df.columns:
            _missing.append("Benefits cost")
        if "YearsAtCompany" not in df.columns:
            _missing.append("Years at company")
        _missing_text = (
            " This file has no "
            + ", ".join(_missing[:-1])
            + (" or " if len(_missing) > 1 else "")
            + _missing[-1]
            + " column, so the changes that need "
            + ("those columns" if len(_missing) > 1
               else "that column")
            + " cannot be worked out from it."
            if _missing else "")
        st.markdown(
            "No change can be worked out from this "
            "file." + _missing_text
            + " The other changes need people still "
            "here whom they touch — for example people "
            "paid below typical pay "
            + ("for their job level" if has_level
               else "in their department")
            + ", or people in their first two years — "
            "and this file has none the app can count.")
        return
    st.subheader(
        "The changes, ranked by dollars protected "
        "over the next 12 months")
    direction_line(
        "Hover over a bar to find out the dollars that "
        "change protects over the next 12 months. The "
        "same numbers are in the table under the chart.")
    echarts_html(_lever_chart_options(levers),
                 int(max(240, 40 * len(levers) + 70)))
    st.markdown(
        "How each change's numbers in the table are "
        "worked out:\n\n"
        "\u201cPeople it touches\u201d counts the "
        "people still here the change applies to.\n\n"
        "\u201cFewer people expected to leave" + vol
        + "\u201d adds up how much each of those "
        "people's chance of leaving" + vol + " within "
        "a year drops when that one fact is changed "
        "and their percentage is worked out again, "
        "over the next 12 months.\n\n"
        "\u201cDollars protected over the next 12 "
        "months\u201d weights each person's drop in "
        "chance by their yearly salary times the "
        "replacement guess above — the replacement "
        "cost avoided, before what the change itself "
        "costs.")
    # Sortable numeric table, rendered here so the
    # fewer-leavers decimals and the dollars keep their
    # numbers (and sort by size, not as text).
    direction_line(SORT_TABLE_LINE)
    _fewer_col = ("Fewer people expected to leave" + vol
                  + ", next 12 months")
    _dollars_col = "Dollars protected, next 12 months"
    st.dataframe(
        pd.DataFrame({
            "Change": [x["title"] for x in levers],
            "People it touches": [x["people"]
                                  for x in levers],
            _fewer_col: [round(x["fewer_leavers"], 1)
                         for x in levers],
            _dollars_col: [round(x["dollars"])
                           for x in levers],
        }),
        hide_index=True, use_container_width=True,
        column_config={
            "People it touches":
                st.column_config.NumberColumn(
                    format="%,d"),
            _fewer_col:
                st.column_config.NumberColumn(
                    format="%.1f"),
            _dollars_col:
                st.column_config.NumberColumn(
                    format="$%,.0f"),
        })
    st.markdown(
        "The dollars in the table rest on this "
        "assumption: " + FORECAST_ASSUMPTION)
    for x in levers:
        st.markdown(
            f"#### {x['title']}\n\n"
            f"**Numbers.** It touches {x['people']:,} "
            f"people still here; about "
            f"{x['fewer_leavers']:.1f} fewer people "
            f"expected to leave{vol} over the next 12 "
            f"months, and ${x['dollars']:,.0f} "
            f"protected over the next 12 months.\n\n"
            f"**Who it touches.** {x.get('who') or x['note']}\n\n"
            f"**How it was worked out.** "
            f"{x.get('how') or ''}")
    st.markdown(
        "The full pay audit, including what the salary "
        "increases up to typical pay "
        + ("for each job level" if has_level
           else "in each department")
        + " would cost, lives in Pay "
        "Equity & Compensation Intelligence: "
        '<a href="https://total-rewards-intelligence.'
        'streamlit.app/" target="_blank" rel="noopener">'
        "https://total-rewards-intelligence.streamlit.app/"
        "</a> (opens in a new tab).",
        unsafe_allow_html=True)
    st.markdown(
        "Changes overlap — the same person can be "
        "touched by more than one — so the dollars do "
        "not simply add up.\n\n"
        "Start at the top, with the change that "
        "protects the most dollars for the people it "
        "touches.")
