"""Retention actions from the file's columns only.

Rules fire on columns in a person's row in the file: a manager whose
other people keep leaving voluntarily (counted from the
file), regular overtime, the first two years, a salary
well below typical pay for their job level (typical pay is
the middle, or median, salary among people at that job level
in this file), and a benefits package with a low dollar
value. Ranked by how strongly that fact pushes this person
toward leaving; the push number itself is never shown. Every
number in an action says what it is, how it was worked out,
and where it came from. No ratings, no stock options.
"""
from __future__ import annotations

import pandas as pd

from .features import BENEFITS_TIERS, MIN_MANAGER_OTHERS
from .reasons import manager_rate_text, typical_pay


def _manager_fires(r) -> bool:
    team = int(r.get("ManagerTeamSize", 0) or 0)
    rate = float(r.get("ManagerLeaveRate", 0.0) or 0.0)
    return team - 1 >= MIN_MANAGER_OTHERS and rate >= 0.20


RECOMMENDATION_RULES: list[tuple] = [
    (
        _manager_fires,
        "ManagerLeaveRate",
        "Look hard at the manager relationship",
        "People leave managers. A skip-level conversation, "
        "coaching for the manager, or a move to a manager "
        "whose people stay are the options to weigh first.",
    ),
    (
        lambda r: r.get("OverTime", 0) == 1,
        "OverTime",
        "Reduce the overtime load",
        "Regular overtime is one of the clearest columns "
        "in the file that the people who left voluntarily "
        "had in common, and it is one a company can change. "
        "Share the workload across the team. Good work-life "
        "balance is a reason employees stay; regular "
        "overtime is its opposite in the file.",
    ),
    (
        lambda r: r.get("YearsAtCompany", 99) < 2,
        "YearsAtCompany",
        "Reinforce the first two years",
        "The first two years are when people are most "
        "likely to leave voluntarily. Years in the job "
        "comes from the years-at-the-company column in "
        "their row in the file: 0 means they had not "
        "finished their first year, 1 means they are in "
        "their second year. That pattern is counted "
        "across everyone in this file who left "
        "voluntarily and everyone who stayed. Pair them "
        "with a mentor and check in at 90 and 180 days.",
    ),
    (
        lambda r: float(r.get("CompaRatio", 1.0)) < 0.90,
        "CompaRatio",
        "Check their salary against typical pay for their job level",
        "Flag it for a salary check. The Pay & Equity page "
        "shows where their salary sits; the full pay audit "
        "prices the fix.",
    ),
    (
        lambda r: float(r.get("BenefitsCost", 99999)) <= BENEFITS_TIERS[0],
        "BenefitsCost",
        "Review the benefits package",
        "Health cover, retirement and leave are the parts "
        "people compare first when another employer calls. "
        "What matters to the employee is richer cover, or "
        "the same cover costing them less; this file "
        "only carries the dollar value of the package, so "
        "that is the figure to check and improve.",
    ),
]


def _typical_pay_sentence(emp_row: pd.Series,
                          df: pd.DataFrame) -> str:
    """How the typical-pay figure was worked out, with the
    dollars: this person's salary, the typical figure, and
    how many people at their job level that middle salary is
    based on."""
    typical = typical_pay(emp_row)
    income = emp_row.get("MonthlyIncome")
    if not typical or income is None:
        return ""
    level = emp_row.get("JobLevel")
    based_on = ""
    if level is not None and "JobLevel" in df:
        n = int((df["JobLevel"] == level).sum())
        if n:
            based_on = (f", worked out from the salaries of "
                        f"the {n:,} people at job level "
                        f"{int(level)} in this file")
    return (
        f"Their salary is ${float(income):,.0f} a month. "
        f"Typical pay for their job level is "
        f"${typical:,.0f} a month — the middle (median) "
        f"salary among people at that job level{based_on}. "
        f"So they are paid {float(income) / typical * 100:.0f}% "
        f"of typical pay for their job level. ")


def _numbers_sentence(feature: str, emp_row: pd.Series,
                      df: pd.DataFrame) -> str:
    """The figures behind one action, explained where the
    action sits."""
    if feature == "ManagerLeaveRate":
        text = manager_rate_text(emp_row)
        if not text:
            return ""
        return (f"For this person: {text}. That is counted "
                f"from the file — of all the other people "
                f"who report to the same manager, that many "
                f"left voluntarily. It is a count, not a "
                f"rating of the manager. ")
    if feature == "OverTime":
        return ("For this person: their row in the file shows "
                "regular overtime. ")
    if feature == "YearsAtCompany":
        years = int(emp_row.get("YearsAtCompany", 0) or 0)
        when = ("less than a year" if years == 0
                else "1 year" if years == 1 else f"{years} years")
        return f"For this person: they have been here {when}. "
    if feature == "CompaRatio":
        return _typical_pay_sentence(emp_row, df)
    if feature == "BenefitsCost":
        value = emp_row.get("BenefitsCost")
        if value is None:
            return ""
        sentence = (
            f"For this person: their benefits package is "
            f"worth ${float(value):,.0f} a year in these "
            f"file — the dollar value of their cover. ")
        if "BenefitsCost" in df and len(df):
            typical = float(df["BenefitsCost"].median())
            sentence += (
                f"The typical figure across everyone in "
                f"this file is ${typical:,.0f} a year "
                f"(the middle value), so theirs sits below "
                f"what most people here get. ")
        return sentence
    return ""


def build_recommendations(emp_row: pd.Series,
                          shap_contrib: pd.Series,
                          df: pd.DataFrame) -> list[dict]:
    recs: list[dict] = []
    fired = set()
    for trigger, feature, headline, detail in RECOMMENDATION_RULES:
        try:
            if not trigger(emp_row):
                continue
        except Exception:
            continue
        fired.add(feature)
        recs.append({
            "headline": headline,
            "detail": _numbers_sentence(feature, emp_row, df) + detail,
            "feature": feature,
            "priority": float(shap_contrib.get(feature, 0.0)),
        })
    # The same-level salary check below says the same thing as
    # the typical-pay action above when both fire (typical pay
    # is the middle salary at the level), so it only appears
    # when that action did not.
    job_level = emp_row.get("JobLevel")
    income = emp_row.get("MonthlyIncome")
    if ("CompaRatio" not in fired and job_level is not None
            and income is not None and "JobLevel" in df):
        peers = df.loc[df["JobLevel"] == job_level, "MonthlyIncome"]
        if len(peers) >= 10:
            peer_median = float(peers.median())
            if float(income) < 0.85 * peer_median:
                gap_pct = (peer_median - float(income)) / peer_median * 100
                recs.append({
                    "headline": "Check their salary against typical "
                                "pay for their job level",
                    "detail": (
                        f"Their salary is ${float(income):,.0f} "
                        f"a month, {gap_pct:.0f}% below typical "
                        f"pay for job level {int(job_level)} "
                        f"(${peer_median:,.0f} a month). Typical "
                        f"pay is the middle (median) salary "
                        f"among the {len(peers):,} people at "
                        f"that job level in this file. "
                        f"Flag it for a salary check."),
                    "feature": "MonthlyIncome",
                    "priority": float(
                        shap_contrib.get("MonthlyIncome", 0.0)),
                })
    recs.sort(key=lambda r: r["priority"], reverse=True)
    return recs
