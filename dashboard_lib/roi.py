"""What we can do to save it.

No hypothetical program. The money at risk is counted from
people still here: each person's chance of leaving
voluntarily within a year, times what replacing them costs.
Each lever then re-scores the real people it touches with
one hard fact changed — a manager whose people stay, a
salary increase up to typical pay for their job level, no
regular overtime, better benefits worth more dollars a
year — and ranks the levers by the dollars protected.
Wording only in the Dec 10 evening round: the lever
calculations and dollar figures are unchanged.
First-two-years support has no single fact to change, so
its strength is a labelled guess the reader can move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .best_fix import next_benefits_tier, stronger_manager_rate
from .config import CHART_ACCENT, CHART_HIGHLIGHT
from .features import MIN_MANAGER_OTHERS
from .ui import (
    count_up_metric, direction_line, echarts_html, js_fn,
    page_intro,
)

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

    def add(key, title, mask, new_prob, note):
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
                       "dollars": dollars, "note": note})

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
            add("manager", "Fix the worst managers first", mask,
                _prob_1yr(cph, changed),
                "This touches people still here whose manager "
                "has already lost a lot of people, counted "
                "from the file: of that manager's other "
                "people (everyone who reported to them except "
                "this person, counted only when there are at "
                "least 5 others), the share who left "
                "voluntarily is higher than stronger managers' "
                + ("(stronger managers lost none of their "
                   "other people). " if target <= 0 else
                   f"(stronger managers lost {target * 100:.0f}% "
                   "or fewer of their other people "
                   "voluntarily). ")
                + "Each person is then re-scored as if they "
                "had a manager who does not micromanage, "
                "shows appreciation, and takes an interest "
                "in their team and how everyone is doing — "
                "the kind of manager whose people stay at "
                "that stronger rate. Coaching, support, or a "
                "move: the lever is the manager. The manager "
                "number is counted from the file, not a "
                "rating.")
        if "CompaRatio" in df and "BandMidpoint" in df:
            mask = (df["CompaRatio"] < 1.0).to_numpy()
            changed = _scaled_change(
                cox, df, "MonthlyIncome",
                pd.Series(np.where(mask, df["BandMidpoint"],
                                   df["MonthlyIncome"])))
            changed = _scaled_change(
                changed, df, "CompaRatio",
                pd.Series(np.where(mask, 1.0, df["CompaRatio"])))
            add("pay",
                "Give a salary increase to people paid below "
                "typical pay",
                mask,
                _prob_1yr(cph, changed),
                "This touches people still here whose salary "
                "is below typical pay for their job level. "
                "Typical pay is the middle salary of the "
                "people at that job level in this file. "
                "Each person is re-scored as if their salary "
                "were increased to that typical figure, with "
                "nothing else changed. The dollars protected "
                "are the replacement cost avoided if fewer "
                "of them leave — they do not subtract what "
                "the salary increases themselves would cost. "
                "What the increases would cost is priced in "
                "Pay Equity & Compensation Intelligence — "
                "link below.")
        if "OverTime" in df:
            mask = (pd.to_numeric(df["OverTime"], errors="coerce")
                    == 1).to_numpy()
            changed = _scaled_change(
                cox, df, "OverTime",
                pd.Series(np.where(mask, 0, df["OverTime"])))
            add("overtime", "Stop the regular overtime", mask,
                _prob_1yr(cph, changed),
                "This touches people still here who regularly "
                "work overtime, from the overtime column in "
                "the file. Each person is re-scored with "
                "no regular overtime and nothing else "
                "changed. Work-life balance is on both "
                "sides: good balance is a reason employees "
                "stay, and regular overtime is its opposite "
                "in the file, on the leaving side.")
        if "BenefitsCost" in df:
            nxt = df["BenefitsCost"].map(
                lambda v: next_benefits_tier(float(v)))
            mask = nxt.notna().to_numpy()
            changed = _scaled_change(
                cox, df, "BenefitsCost",
                pd.Series(np.where(mask, nxt.fillna(0),
                                   df["BenefitsCost"])))
            add("benefits", "Better benefits", mask,
                _prob_1yr(cph, changed),
                "This touches people still here whose "
                "benefits package is not already the richest "
                "in the file. Each person is re-scored "
                "with better benefits: a richer package "
                "worth more dollars a year, using the higher "
                "package values already in this file. "
                "The file carries only what each package is "
                "worth in dollars a year, not what the cover "
                "includes, so this tests a package worth "
                "more, not a named change to the cover.")
    if "YearsAtCompany" in df:
        mask = (pd.to_numeric(df["YearsAtCompany"],
                              errors="coerce") < 2).to_numpy() & current
        if mask.sum():
            cut = early_support_pct / 100.0
            levers.append({
                "key": "early",
                "title": "Support people in their first two years",
                "people": int(mask.sum()),
                "fewer_leavers": float(prob[mask].sum() * cut),
                "dollars": float(dollars_each[mask].sum() * cut),
                "note": (
                    "Onboarding and early support for people "
                    "still here in their first two years at "
                    "the company, counted from the years-at-"
                    "the-company column in the file. There "
                    "is no single column in their row in the file to "
                    "change and re-score here, so this lever "
                    "rests on a guess, labelled as one: the "
                    "slider above, currently set to support "
                    "cutting their chance of leaving "
                    "voluntarily by "
                    f"{early_support_pct:.0f}%. Move the "
                    "slider and this lever's people, fewer "
                    "leavers and dollars move with it.")})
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
            "'Dollars protected: $' + "
            "Number(p.value).toLocaleString('en-US'); }")},
        "xAxis": {"type": "value", "min": 0,
                  "name": "Dollars protected",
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
    page_intro(
        "What leaving costs, and what can be done to "
        "save it — lever by lever, ranked by the dollars "
        "each one protects.")
    st.markdown(
        "The statistics point to why people leave: every "
        "lever is worked out from counted patterns across "
        "the file.\n\n"
        "Each lever re-scores the real people still here "
        "whom it touches. It changes one column in their "
        "row in the file and works out their chance of "
        "leaving voluntarily within a year again.\n\n"
        "These are estimates from patterns, not "
        "promises.")
    replacement = st.slider(
        "Replacing a person who leaves costs this many "
        "times their yearly pay (a guess you can move; "
        "1.0 is the middle figure)",
        min_value=0.5, max_value=2.0, value=1.0, step=0.1)
    early_pct = st.slider(
        "First-two-years support cuts those people's "
        "chance of leaving voluntarily by this percentage "
        "(a guess you can move)",
        min_value=0, max_value=60, value=20, step=5)
    figures = lever_figures(frames, models or {},
                            replacement, float(early_pct))
    c1, c2 = st.columns(2)
    with c1:
        count_up_metric(
            "People expected to leave voluntarily, next 12 months",
            figures["expected_leavers"], "int",
            f"of {figures['people_still_here']:,} people still here")
    with c2:
        count_up_metric(
            "Replacement money at risk, next 12 months",
            figures["money_at_risk"], "money",
            f"at {replacement:.1f} times yearly pay per leaver")
    st.markdown(
        "How those two numbers are counted, and where they "
        "come from: each person still here has a percentage "
        "chance of leaving voluntarily within a year, "
        "worked out from the columns in their row in the file "
        "matched against the patterns of everyone who left "
        "voluntarily and everyone who stayed (Risk Explorer "
        "shows one person at a time). Adding all those "
        "chances together gives the people expected to "
        "leave. The money weights each person's chance by "
        "what replacing them would cost — their yearly "
        "salary times the replacement guess on the slider "
        "above, currently "
        f"{replacement:.1f} times yearly pay — and adds "
        "that up over everyone still here. "
        "The money at risk is what it looks like if people "
        "keep leaving at the same rate as in the file and "
        "nothing changes; if fewer people leave, the money "
        "is less. It is an assumption about next year, not a "
        "promise. Move either slider and the money, and every lever below, "
        "moves with it; the guesses are labelled because "
        "they are guesses, not counted from the file.")
    levers = figures["levers"]
    if not levers:
        st.markdown(
            "No lever can be worked out from this file.")
        return
    st.subheader("The levers, ranked by dollars protected")
    direction_line(
        "Hover over a bar to find out the dollars that "
        "lever protects. The same numbers are in the table "
        "under the chart.")
    echarts_html(_lever_chart_options(levers),
                 int(max(240, 40 * len(levers) + 70)))
    st.markdown(
        "How each change's numbers are worked out: "
        "\u201cPeople it touches\u201d counts the people "
        "still here the change applies to. \u201cFewer "
        "leavers expected\u201d adds up how much each of "
        "those people's chance of leaving voluntarily "
        "within a year drops when that one fact is changed "
        "and their percentage is worked out again. "
        "\u201cDollars protected\u201d weights each "
        "person's drop in chance by their yearly salary "
        "times the replacement guess above — the "
        "replacement cost avoided, before what the change "
        "itself costs.")
    st.table(pd.DataFrame({
        "Change": [x["title"] for x in levers],
        "People it touches": [f"{x['people']:,}" for x in levers],
        "Fewer leavers expected": [
            f"About {x['fewer_leavers']:.1f}" for x in levers],
        "Dollars protected": [
            f"${x['dollars']:,.0f}" for x in levers],
    }).style.hide(axis="index"))
    for x in levers:
        st.markdown(
            f"**{x['title']}** — touches {x['people']:,} "
            f"people still here; about "
            f"{x['fewer_leavers']:.1f} fewer leavers and "
            f"${x['dollars']:,.0f} protected. {x['note']}")
    st.markdown(
        "The full pay audit, including what the salary "
        "increases up to typical pay for each job level "
        "would cost, lives in Pay "
        "Equity & Compensation Intelligence: "
        '<a href="https://total-rewards-intelligence.'
        'streamlit.app/" target="_blank" rel="noopener">'
        "https://total-rewards-intelligence.streamlit.app/"
        "</a> (opens in a new tab).",
        unsafe_allow_html=True)
    st.markdown(
        "Levers overlap — the same person can be touched "
        "by more than one — so the dollars do not simply "
        "add up. Start at the top, with the lever that "
        "protects the most dollars for the people it "
        "touches.")
