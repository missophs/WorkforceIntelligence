"""Retention actions from the file's columns only.

Rules fire on columns in a person's row in the file: a manager whose
other people keep leaving voluntarily (worked out from the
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
from .reasons import (
    manager_rate_text,
    typical_pay,
    years_clause,
    years_in_file_text,
)


def _manager_fires(r) -> bool:
    team = int(r.get("ManagerTeamSize", 0) or 0)
    rate = float(r.get("ManagerLeaveRate", 0.0) or 0.0)
    return team - 1 >= MIN_MANAGER_OTHERS and rate >= 0.20


RECOMMENDATION_RULES: list[tuple] = [
    (
        _manager_fires,
        "ManagerLeaveRate",
        "Look hard at the manager relationship",
        "The statistics point to why: people leave "
        "managers. Applying that pattern to this "
        "person is an assumption about them, not a known "
        "reason.\n\n"
        "A skip-level conversation, coaching for the "
        "manager, or a move to a manager whose people stay "
        "are the options to weigh first.",
    ),
    (
        lambda r: r.get("OverTime", 0) == 1,
        "OverTime",
        "Reduce the overtime load",
        "Regular overtime is one of the clearest columns "
        "in the file that the people who left voluntarily "
        "had in common, and it is one a company can "
        "change.\n\n"
        "Share the workload across the team.\n\n"
        "Good work-life balance is a reason employees "
        "stay; regular overtime is its opposite in the "
        "file.",
    ),
    (
        lambda r: r.get("YearsAtCompany", 99) < 2,
        "YearsAtCompany",
        "Reinforce the first two years",
        "The first two years are when people are most "
        "likely to leave voluntarily.\n\n"
        "Years in the job comes from the "
        "years-at-the-company column in their row in the "
        "file: 0 means they had not finished their first "
        "year, 1 means they are in their second year.\n\n"
        "As a suggestion — a suggested timing, not a "
        "figure from the rows in the file — pair them with a "
        "mentor and check in at 90 and 180 days.",
    ),
    (
        lambda r: float(r.get("CompaRatio", 1.0)) < 0.90,
        "CompaRatio",
        "Check their salary against typical pay for their job level",
        "Flag it for a salary check.\n\n"
        "The Pay & Equity page shows where their salary "
        "sits; the full pay audit prices the fix.",
    ),
    (
        lambda r: float(r.get("BenefitsCost", 99999)) <= BENEFITS_TIERS[0],
        "BenefitsCost",
        "Review the benefits package",
        "This file carries the dollar value of the "
        "benefits package only — it does not say what the "
        "package contains.\n\n"
        "What matters to the employee is richer cover, or "
        "the same cover costing them less. The dollar "
        "value in the file is the figure to check and "
        "improve.",
    ),
]


def _typical_pay_sentence(emp_row: pd.Series,
                          df: pd.DataFrame) -> str:
    """How the typical-pay figure was worked out, with the
    dollars: this person's salary, the typical figure, and
    how many people that middle salary is based on — people
    at their job level, or, where the file has no job level
    column, people in their department. Says why the action
    fired: salary below 90% of typical pay."""
    typical = typical_pay(emp_row)
    income = emp_row.get("MonthlyIncome")
    if not typical or income is None:
        return ""
    level = emp_row.get("JobLevel")
    based_on = ""
    basis = "their job level"
    if level is not None and "JobLevel" in df:
        n = int((df["JobLevel"] == level).sum())
        if n:
            based_on = (f", worked out from the salaries of "
                        f"the {n:,} people at job level "
                        f"{int(level)} in this file, people "
                        f"still here and people who left alike")
    elif level is None:
        from .ui import decode_onehot
        dept = decode_onehot(emp_row, "Department")
        basis = "their department"
        col = f"Department_{dept}"
        if col in df:
            n = int((df[col] == 1).sum())
            if n:
                based_on = (f", worked out from the salaries "
                            f"of the {n:,} people in {dept} "
                            f"in this file, people still here "
                            f"and people who left alike — this "
                            f"file has no job level column")
    _bonus = float(emp_row.get("Bonus", 0) or 0)
    _total_year = float(income) * 12 + _bonus
    pct = _total_year / (typical * 12) * 100
    return (
        f"Their {'salary plus bonus is' if 'Bonus' in emp_row.index else 'salary is'} "
        f"${_total_year:,.0f} a year. "
        f"Typical pay for {basis} is "
        f"${typical * 12:,.0f} a year — the middle (median) "
        f"salary among people at that "
        f"{'job level' if basis == 'their job level' else 'department'}"
        f"{based_on}.\n\n"
        f"So they are paid {pct:.0f}% of typical pay for "
        f"{basis}. This action shows because that is below "
        f"90% of typical pay. ")


def _early_years_counted(df: pd.DataFrame) -> str:
    """The counted early-years figures from this file: how
    many people in their first two years left voluntarily,
    against people here two years or more. Empty where the
    file cannot support the count."""
    if "YearsAtCompany" not in df or not len(df):
        return ""
    if "VoluntaryExit" in df:
        left = df["VoluntaryExit"] == 1
        left_words = "left voluntarily"
    elif "Attrition" in df:
        left = df["Attrition"] == 1
        left_words = "left"
    else:
        return ""
    early = df["YearsAtCompany"] < 2
    later = ~early
    if not early.sum() or not later.sum():
        return ""
    early_left = int((early & left).sum())
    later_left = int((later & left).sum())
    return (
        f"Looking across {years_clause(df)}: of the "
        f"{int(early.sum()):,} people in their first two "
        f"years in this file, {early_left:,} {left_words} "
        f"({early_left / int(early.sum()) * 100:.0f}%); of "
        f"the {int(later.sum()):,} people here two years or "
        f"more, {later_left:,} {left_words} "
        f"({later_left / int(later.sum()) * 100:.0f}%). "
        f"Applying that pattern to this person is "
        f"an assumption about them, not a known reason. ")


def _numbers_sentence(feature: str, emp_row: pd.Series,
                      df: pd.DataFrame) -> str:
    """The figures behind one action, explained where the
    action sits — including why the action fired."""
    if feature == "ManagerLeaveRate":
        text = manager_rate_text(
            emp_row, years_text=years_in_file_text(df))
        if not text:
            return ""
        return (f"For this person: {text}.\n\n"
                f"That is worked out from the "
                f"{'Manager, Left and How they left columns' if 'VoluntaryExit' in df.columns else 'Manager and Left columns'} "
                f"in the file — of all the other people who "
                f"report to the same manager, not counting "
                f"this person, that many left voluntarily. "
                f"It is a count, not a rating of the "
                f"manager.\n\n"
                f"This action shows because 20% or more of "
                f"their manager's other people left "
                f"voluntarily, across "
                f"{years_clause(df)}, and the manager had at "
                f"least five other people to count. ")
    if feature == "OverTime":
        return ("For this person: their row in the file "
                "shows regular overtime, from the Works "
                "overtime column. This action shows because "
                "that column says they regularly work "
                "overtime. ")
    if feature == "YearsAtCompany":
        years = int(emp_row.get("YearsAtCompany", 0) or 0)
        when = ("less than a year" if years == 0
                else "1 year" if years == 1 else f"{years} years")
        return (f"For this person: they have been here "
                f"{when}. This action shows because they "
                f"are in their first two years.\n\n"
                + _early_years_counted(df))
    if feature == "CompaRatio":
        return _typical_pay_sentence(emp_row, df)
    if feature == "BenefitsCost":
        value = emp_row.get("BenefitsCost")
        if value is None:
            return ""
        value = float(value)
        sentence = (
            f"For this person: their benefits package is "
            f"worth ${value:,.0f} a year in this file — "
            f"the dollar value of their cover, from the "
            f"Benefits cost column.\n\n"
            f"This action shows because that figure is "
            f"${BENEFITS_TIERS[0]:,.0f} a year or below. ")
        if "BenefitsCost" in df and len(df):
            typical = float(df["BenefitsCost"].median())
            if value < typical:
                where = "below that middle figure"
            elif value > typical:
                where = "above that middle figure"
            else:
                where = "at that middle figure"
            sentence += (
                f"\n\nThe middle (median) figure in the "
                f"Benefits cost column across the "
                f"{len(df):,} people in this file is "
                f"${typical:,.0f} a year, so theirs sits "
                f"{where}. ")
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
        if feature == "CompaRatio" and "JobLevel" not in emp_row.index:
            headline = ("Check their salary against typical "
                        "pay for their department")
        numbers = _numbers_sentence(feature, emp_row, df).strip()
        recs.append({
            "headline": headline,
            "detail": (numbers + "\n\n" + detail
                       if numbers else detail),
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
                        f"Their salary is "
                        f"${float(income) * 12:,.0f} "
                        f"a year, {gap_pct:.0f}% below typical "
                        f"pay for job level {int(job_level)} "
                        f"(${peer_median * 12:,.0f} a year).\n\n"
                        f"Typical pay is the middle (median) "
                        f"salary a year among the {len(peers):,} "
                        f"people at that job level in this "
                        f"file, people still here and people "
                        f"who left alike.\n\n"
                        f"This action shows because their "
                        f"salary is below 85% of that typical "
                        f"pay figure. Flag it for a salary "
                        f"check."),
                    "feature": "MonthlyIncome",
                    "priority": float(
                        shap_contrib.get("MonthlyIncome", 0.0)),
                })
    recs.sort(key=lambda r: r["priority"], reverse=True)
    return recs
