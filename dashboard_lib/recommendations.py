"""Retention actions from hard records only.

Rules fire on facts a company holds: a manager whose other
people keep leaving voluntarily (counted), regular overtime,
the first two years, pay below the band middle, and low
benefits cost in dollars. Ranked by how strongly that fact
pushes this person toward leaving; the push number itself
is never shown. No ratings, no stock options.
"""
from __future__ import annotations

import pandas as pd

from .features import BENEFITS_TIERS, MIN_MANAGER_OTHERS


def _manager_fires(r) -> bool:
    team = int(r.get("ManagerTeamSize", 0) or 0)
    rate = float(r.get("ManagerLeaveRate", 0.0) or 0.0)
    return team - 1 >= MIN_MANAGER_OTHERS and rate >= 0.20


RECOMMENDATION_RULES: list[tuple] = [
    (
        _manager_fires,
        "ManagerLeaveRate",
        "Look hard at the manager relationship",
        "A large percentage of this manager's other people "
        "left voluntarily — counted from the records, not a "
        "rating. People leave managers. A skip-level "
        "conversation, coaching for the manager, or a move "
        "to a manager whose people stay are the options to "
        "weigh first.",
    ),
    (
        lambda r: r.get("OverTime", 0) == 1,
        "OverTime",
        "Reduce the overtime load",
        "Regular overtime is one of the clearest hard facts "
        "the people who left voluntarily had in common, and "
        "it is one a company can change. Share the workload "
        "across the team. Good work-life balance is a "
        "reason people stay; regular overtime is its "
        "opposite in the records.",
    ),
    (
        lambda r: r.get("YearsAtCompany", 99) < 2,
        "YearsAtCompany",
        "Reinforce the first two years",
        "This person is in their first two years — when "
        "people are most likely to leave voluntarily. Pair "
        "them with a mentor and check in at 90 and 180 days.",
    ),
    (
        lambda r: float(r.get("CompaRatio", 1.0)) < 0.90,
        "CompaRatio",
        "Check the pay against the band",
        "Their pay sits well below the middle of their pay "
        "band. The Pay & Equity page shows the position; "
        "the full pay audit prices the fix.",
    ),
    (
        lambda r: float(r.get("BenefitsCost", 99999)) <= BENEFITS_TIERS[0],
        "BenefitsCost",
        "Review the benefits package",
        "Their benefits cost is at the lowest step. Health "
        "cover, retirement and leave are the parts people "
        "compare first when another employer calls.",
    ),
]


def build_recommendations(emp_row: pd.Series,
                          shap_contrib: pd.Series,
                          df: pd.DataFrame) -> list[dict]:
    recs: list[dict] = []
    for trigger, feature, headline, detail in RECOMMENDATION_RULES:
        try:
            if not trigger(emp_row):
                continue
        except Exception:
            continue
        recs.append({
            "headline": headline,
            "detail": detail,
            "feature": feature,
            "priority": float(shap_contrib.get(feature, 0.0)),
        })
    job_level = emp_row.get("JobLevel")
    income = emp_row.get("MonthlyIncome")
    if job_level is not None and income is not None and "JobLevel" in df:
        peers = df.loc[df["JobLevel"] == job_level, "MonthlyIncome"]
        if len(peers) >= 10:
            peer_median = float(peers.median())
            if float(income) < 0.85 * peer_median:
                gap_pct = (peer_median - float(income)) / peer_median * 100
                recs.append({
                    "headline": "Check pay against people at the same level",
                    "detail": (
                        f"Their pay is {gap_pct:.0f}% below the "
                        f"typical pay for job level "
                        f"{int(job_level)} "
                        f"(${peer_median:,.0f} a month). Flag it "
                        "for a pay comparison check."),
                    "feature": "MonthlyIncome",
                    "priority": float(
                        shap_contrib.get("MonthlyIncome", 0.0)),
                })
    recs.sort(key=lambda r: r["priority"], reverse=True)
    return recs
