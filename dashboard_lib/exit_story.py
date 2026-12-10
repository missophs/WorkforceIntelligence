"""Exit Story — one person's facts, told plainly.

Pressures and anchors come from the grouped reasons (hard
records only): a manager whose other people left
voluntarily, overtime, pay against the band middle, benefits
cost in dollars, years in the job. Nobody was asked
anything; there are no ratings or feeling scores.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .features import MIN_MANAGER_OTHERS
from .reasons import group_shap_reasons, manager_rate_text, panel_reasons
from .ui import decode_onehot


def _group_values(shap_series, emp_row):
    grouped = group_shap_reasons(shap_series, emp_row)
    return dict(zip(grouped["key"], grouped["shap"]))


def split_pressures_anchors(shap_series, emp_row, top_n: int = 5):
    grouped = group_shap_reasons(shap_series, emp_row)
    push, hold = panel_reasons(grouped, top_n=top_n)
    return ([(str(r.name), float(r.shap)) for r in push.itertuples()],
            [(str(r.name), float(r.shap)) for r in hold.itertuples()])


def peer_group(df, emp_row):
    dept = decode_onehot(emp_row, "Department")
    role = decode_onehot(emp_row, "JobRole")
    level_group = str(emp_row.get("JobLevelGroup", ""))
    dept_mask = (df[f"Department_{dept}"] == 1
                 if dept and f"Department_{dept}" in df
                 else pd.Series(True, index=df.index))
    role_mask = (df[f"JobRole_{role}"] == 1
                 if role and f"JobRole_{role}" in df
                 else pd.Series(False, index=df.index))
    level_mask = (df["JobLevelGroup"] == level_group
                  if level_group and "JobLevelGroup" in df
                  else pd.Series(True, index=df.index))
    cohort = df.index[dept_mask & role_mask & level_mask]
    if len(cohort) >= 10:
        return cohort, (f"people in {dept} doing the same job "
                        f"({role}) at the same job level")
    cohort = df.index[dept_mask & level_mask]
    if len(cohort) >= 10:
        return cohort, f"people in {dept} at the same job level"
    return df.index[dept_mask], f"people in {dept}"


def peer_stats(df, risk, emp_id: int) -> dict:
    emp_row = df.iloc[emp_id]
    peers, description = peer_group(df, emp_row)
    peer_df = df.loc[peers]
    peer_risk = risk.loc[peers]
    income = float(emp_row["MonthlyIncome"])
    return {
        "description": description,
        "n_peers": int(len(peers)),
        "pay_percentile": float(
            (peer_df["MonthlyIncome"] < income).mean() * 100),
        "income": income,
        "emp_prob_pct": float(
            risk.loc[emp_id, "AttritionProb1Yr"] * 100),
        "peer_avg_prob_pct": float(
            peer_risk["AttritionProb1Yr"].mean() * 100),
        "emp_benefits_cost": float(emp_row.get("BenefitsCost", 0)),
        "peer_benefits_cost": float(
            peer_df["BenefitsCost"].median())
        if "BenefitsCost" in peer_df else 0.0,
        "emp_overtime": int(emp_row.get("OverTime", 0)),
        "peer_overtime_pct": float(peer_df["OverTime"].mean() * 100)
        if "OverTime" in peer_df else 0.0,
    }


def _years(n) -> str:
    n = int(n)
    return "1 year" if n == 1 else f"{n} years"


def _years_or_less(n) -> str:
    return "less than a year" if int(n) == 0 else _years(n)


def _a_or_an(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _pressure_clauses(emp_row, shap_series, peers):
    groups = _group_values(shap_series, emp_row)
    strength = lambda k: float(groups.get(k, 0.0))  # noqa: E731
    candidates = []
    team = int(emp_row.get("ManagerTeamSize", 0) or 0)
    rate = float(emp_row.get("ManagerLeaveRate", 0.0) or 0.0)
    if team - 1 >= MIN_MANAGER_OTHERS and rate >= 0.20:
        candidates.append((strength("Their manager"),
                           manager_rate_text(emp_row)
                           + " — people leave managers"))
    if float(emp_row.get("CompaRatio", 1.0)) < 0.90:
        candidates.append((strength("CompaRatio"),
                           "their pay sits well below the middle "
                           "of their pay band"))
    if peers["pay_percentile"] < 50:
        candidates.append((strength("MonthlyIncome"),
                           f"their pay of ${peers['income']:,.0f} "
                           "a month is below the middle for "
                           "people like them"))
    if int(emp_row.get("OverTime", 0)) == 1:
        candidates.append((strength("OverTime"),
                           "they regularly work overtime"))
    if float(emp_row.get("BenefitsCost", 99999)) <= 7800:
        candidates.append((strength("BenefitsCost"),
                           "their benefits cost is at the "
                           "lowest step"))
    if int(emp_row.get("YearsAtCompany", 99)) < 2:
        candidates.append((strength("YearsAtCompany"),
                           "they are still in their first two "
                           "years here — when people are most "
                           "likely to leave voluntarily"))
    candidates = [c for c in candidates if c[0] > 0] or candidates
    candidates.sort(key=lambda t: t[0], reverse=True)
    return [t for _, t in candidates[:3]]


def _anchor_clauses(emp_row, shap_series):
    groups = _group_values(shap_series, emp_row)
    strength = lambda k: float(groups.get(k, 0.0))  # noqa: E731
    candidates = []
    team = int(emp_row.get("ManagerTeamSize", 0) or 0)
    rate = float(emp_row.get("ManagerLeaveRate", 1.0) or 0.0)
    if team - 1 >= MIN_MANAGER_OTHERS and rate <= 0.10:
        candidates.append((strength("Their manager"),
                           "their manager's people stay — only "
                           + manager_rate_text(emp_row)))
    if int(emp_row.get("OverTime", 1)) == 0:
        candidates.append((strength("OverTime"),
                           "they do not regularly work overtime"))
    if float(emp_row.get("CompaRatio", 0.0)) >= 1.0:
        candidates.append((strength("CompaRatio"),
                           "their pay is at or above the middle "
                           "of their pay band"))
    if float(emp_row.get("BenefitsCost", 0)) >= 15600:
        candidates.append((strength("BenefitsCost"),
                           "their benefits cost is at a higher "
                           "step"))
    candidates = [c for c in candidates if c[0] < 0] or candidates
    candidates.sort(key=lambda t: t[0])
    return [t for _, t in candidates[:2]]


def build_exit_story(emp_row, emp_risk, shap_series, peers,
                     company_name: str = "") -> str:
    dept = decode_onehot(emp_row, "Department") or "their department"
    role = decode_onehot(emp_row, "JobRole") or "their job"
    sentences = [
        f"This person works as {_a_or_an(role)} {role} in "
        f"{dept}, at job level {int(emp_row.get('JobLevel', 1))}. "
        f"They have been here for "
        f"{_years_or_less(emp_row.get('YearsAtCompany', 0))}, and "
        f"their chance of leaving voluntarily within a year is "
        f"{float(emp_risk['AttritionProb1Yr']) * 100:.1f}% — "
        f"{emp_risk['RiskTier']}."]
    pressures = _pressure_clauses(emp_row, shap_series, peers)
    if pressures:
        lead = ("A few pushes are worth knowing about: "
                if str(emp_risk["RiskTier"]) == "Low Risk"
                else "The pressure has been building: ")
        sentences.append(lead + "; ".join(pressures) + ".")
    anchors = _anchor_clauses(emp_row, shap_series)
    if anchors:
        sentences.append("Why they might stay: "
                         + "; ".join(anchors) + ".")
    else:
        sentences.append(
            "On the stay side, nothing stands out in the "
            "records as holding them here.")
    tier = str(emp_risk["RiskTier"])
    if tier == "High Risk":
        sentences.append(
            "Put together, leaving voluntarily looks like a "
            "real, near-term possibility for this person.")
    elif tier == "Moderate Risk":
        sentences.append(
            "Put together, the pressure is building — and "
            "that gap tends to grow if nothing changes.")
    else:
        sentences.append(
            "Put together, staying still makes sense for "
            "this person today.")
    return " ".join(sentences)


def render_exit_story(frames, emp_id, emp_row, emp_risk,
                      shap_series) -> None:
    peers = peer_stats(frames["df"], frames["risk"], emp_id)
    st.subheader("Their story — why leaving might start to make sense")
    st.markdown(
        "The same facts as above, told as a short story. "
        "Every number comes from this person's own record; "
        "nobody was asked anything.")
    st.markdown(build_exit_story(emp_row, emp_risk,
                                 shap_series, peers))
    pressures, anchors = split_pressures_anchors(
        shap_series, emp_row)
    left, right = st.columns(2)
    with left:
        st.markdown("**What is pushing them out**")
        for label, _ in pressures or [("Nothing stands out", 0)]:
            st.markdown(f"- {label}")
    with right:
        st.markdown("**Why they stay**")
        for label, _ in anchors or [(
                "Nothing stands out in the records", 0)]:
            st.markdown(f"- {label}")
    st.markdown("**People like them**")
    st.markdown(
        f"Compared with {peers['n_peers']} "
        f"{peers['description']} (counting this person):")
    st.markdown(
        f"- **Pay:** ${peers['income']:,.0f} a month — more "
        f"than {peers['pay_percentile']:.0f}% of these peers.\n"
        f"- **Chance of leaving voluntarily within a year:** "
        f"{peers['emp_prob_pct']:.1f}%, against an average of "
        f"{peers['peer_avg_prob_pct']:.1f}% for the group.\n"
        f"- **Benefits cost:** "
        f"${peers['emp_benefits_cost']:,.0f} a year; the "
        f"typical figure in the group is "
        f"${peers['peer_benefits_cost']:,.0f}.\n"
        f"- **Overtime:** "
        f"{'they work regular overtime' if peers['emp_overtime'] else 'no regular overtime'}; "
        f"{peers['peer_overtime_pct']:.0f}% of the group do.")
