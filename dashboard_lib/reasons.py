"""Grouped reasons — hard records only (Dec 10, 2026 round).

Reasons are worked out from patterns: everyone who left
voluntarily, everyone who stayed, and what the leavers had in
common. Nobody was asked. Every fact behind a reason is a
hard record a company holds — years in the job, pay, pay
against the band middle, department, role, level, overtime,
benefits cost in dollars, and each manager's counted leaving
rate (how many of that manager's other people left
voluntarily). There are no ratings or feeling scores anywhere.

Protected characteristics (age, gender, race) are never
reasons; they are checked on the Fairness Audit page. Job
level may push toward leaving but never appears as a reason
someone stays.
"""
from __future__ import annotations

import re

import pandas as pd

from .features import MIN_MANAGER_OTHERS
from .ui import decode_onehot

PROTECTED_KEYS = ("Age", "Gender", "Race")
PUSH_EXCLUDED_KEYS = ("Age",)

PERCENTAGE_REASONS_SENTENCE = (
    "The percentage tells you how likely someone is to "
    "leave. The reasons tell you why — and they're "
    "different for every person, because they're worked "
    "out from that person's own facts."
)

# How we know, in plain words — shown wherever reasons appear.
HOW_WE_KNOW_REASONS = (
    "Nobody was asked why they might leave. These reasons "
    "are worked out from patterns in the records: everyone "
    "who left voluntarily, everyone who stayed, and what the "
    "leavers had in common. Every fact is a hard record — "
    "years in the job, pay, overtime, benefits cost, and "
    "how many of each manager's other people left "
    "voluntarily. There are no ratings and no survey scores."
)

MANAGER_GROUP_KEY = "Their manager"
MANAGER_FEATURES = ("ManagerLeaveRate",)

# The stay side may only show hard facts that can hold
# someone here. The same factors cut both ways: a manager
# whose people stay holds people here; a manager whose
# people keep leaving voluntarily pushes them out. Good pay,
# benefits and no regular overtime hold; the reverse pushes.
HOLDING_ALLOWED_KEYS = (
    MANAGER_GROUP_KEY,
    "MonthlyIncome",
    "CompaRatio",
    "BenefitsCost",
    "OverTime",
    "YearsAtCompany",
)
HOLDING_ALLOWED_NAMES = (
    "Their manager", "Monthly pay", "Pay against the band middle",
    "Benefits cost", "Works overtime", "Years in this job",
)

# Published research on why people stay (item 18 refresh:
# every figure verified at the publisher's own page; source
# and year on each line). Research about people generally —
# never this company's numbers, never a person's scores.
STAY_RESEARCH = (
    ("Their manager",
     "45% of employees say a good relationship with their "
     "boss is the main reason they stayed in their role. "
     "(BambooHR, 2025)"),
    ("Feeling appreciated",
     "People who received good recognition at work were 45% "
     "less likely to have left two years later. "
     "(Gallup & Workhuman, 2024)"),
    ("Workplace culture",
     "Where people rate the culture good or excellent, 15% "
     "are looking for a new job or soon will be; where they "
     "rate it poor or terrible, 57% are. (SHRM, 2024)"),
    ("Monthly pay",
     "63% of people who quit in 2021 said low pay was one of "
     "the reasons. (Pew Research Center, 2022)"),
    ("Benefits cost",
     "Health insurance is the benefit people name most often "
     "when deciding whether to stay or leave — 72% name it, "
     "and 62% name a retirement savings plan. "
     "(EBRI/Greenwald Workplace Wellness Survey, 2025, "
     "sponsored research)"),
    ("Learning and advancement",
     "People who strongly agree their organization encourages "
     "them to learn new skills are 47% less likely to be "
     "looking or watching for another job. "
     "(Gallup & Workhuman, 2024)"),
    ("Their team",
     "55% of workers say they would quit if they did not "
     "feel they belonged. "
     "(Randstad Workmonitor, 2025, vendor research)"),
    ("Work-life balance",
     "Work-life balance is the number one thing people look "
     "for in a new job — 59% call it very important. "
     "(Gallup, 2025)"),
)
STAY_RESEARCH_CLOSING = (
    "42% of people who left voluntarily said their manager or company "
    "could have done something to prevent them from leaving. (Gallup, 2024)"
)
STAY_FACTORS = tuple(dict.fromkeys(
    label[0].lower() + label[1:] for label, _line in STAY_RESEARCH))

_REASON_LABELS = {
    "ManagerLeaveRate": "Their manager",
    "BenefitsCost": "Benefits cost",
    "MonthlyIncome": "Monthly pay",
    "CompaRatio": "Pay against the band middle",
    "OverTime": "Works overtime",
    "YearsAtCompany": "Years in this job",
    "JobLevel": "Job level",
}
_ONEHOT_FAMILY_LABELS = {
    "Department": "Department",
    "JobRole": "Job role",
    "Race": "Race",
}


def _years_text(value) -> str:
    n = int(round(float(value)))
    return f"{n} year" if n == 1 else f"{n} years"


def _money_text(value) -> str:
    return f"${float(value):,.0f}"


_VALUE_TEXT = {
    "YearsAtCompany": _years_text,
    "MonthlyIncome": _money_text,
    "BenefitsCost": lambda v: f"${float(v):,.0f} a year",
    "CompaRatio": lambda v: f"{float(v) * 100:.0f}% of the band middle",
    "OverTime": lambda v: "Yes" if float(v) else "No",
    "JobLevel": lambda v: f"Level {int(round(float(v)))}",
}


def _generic_value_text(value) -> str:
    if isinstance(value, str):
        return value
    f = float(value)
    return f"{int(f)}" if f == int(f) else f"{f:.2f}".rstrip("0").rstrip(".")


def _humanise(name: str) -> str:
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ")
    text = " ".join(words.split())
    return text[:1].upper() + text[1:]


def manager_rate_text(emp_row: pd.Series) -> str:
    """The counted manager fact for one person, in plain words.
    Empty when the file has no manager column; a plain
    too-small line when the team cannot be counted."""
    if "ManagerLeaveRate" not in emp_row.index:
        return ""
    team = emp_row.get("ManagerTeamSize", 0)
    try:
        team = int(team)
    except (TypeError, ValueError):
        team = 0
    if team - 1 < MIN_MANAGER_OTHERS:
        return "team too small to count"
    rate = float(emp_row["ManagerLeaveRate"]) * 100
    return f"{rate:.0f}% of their manager's other people left voluntarily"


def _value_for(key: str, emp_row: pd.Series) -> str:
    if key == MANAGER_GROUP_KEY:
        return manager_rate_text(emp_row)
    if key in _ONEHOT_FAMILY_LABELS:
        return decode_onehot(emp_row, key)
    if key not in emp_row.index:
        return ""
    fmt = _VALUE_TEXT.get(key, _generic_value_text)
    try:
        return str(fmt(emp_row[key]))
    except (TypeError, ValueError):
        return ""


def _name_for(key: str, emp_row: pd.Series) -> str:
    if key == MANAGER_GROUP_KEY:
        return MANAGER_GROUP_KEY
    if key in _ONEHOT_FAMILY_LABELS:
        return _ONEHOT_FAMILY_LABELS[key]
    return _REASON_LABELS.get(key) or _humanise(key)


def _group_key(feature: str) -> str:
    if feature.endswith("_log"):
        return _group_key(feature[: -len("_log")])
    if feature in MANAGER_FEATURES:
        return MANAGER_GROUP_KEY
    for prefix in _ONEHOT_FAMILY_LABELS:
        if feature.startswith(prefix + "_"):
            return prefix
    return feature


def _reason_parts(feature, emp_row):
    key = _group_key(feature)
    return key, _name_for(key, emp_row), _value_for(key, emp_row)


def _reason_for(feature, emp_row):
    key, name, value_text = _reason_parts(feature, emp_row)
    label = f"{name}: {value_text}" if key in _ONEHOT_FAMILY_LABELS \
        else (f"{name} — {value_text}" if value_text else name)
    return key, label


def group_shap_reasons(shap_series, emp_row):
    totals, labels, names, values = {}, {}, {}, {}
    for feature, value in shap_series.items():
        key, label = _reason_for(str(feature), emp_row)
        _, name, value_text = _reason_parts(str(feature), emp_row)
        totals[key] = totals.get(key, 0.0) + float(value)
        labels[key], names[key], values[key] = label, name, value_text
    grouped = pd.DataFrame(
        {"key": list(totals), "label": [labels[k] for k in totals],
         "name": [names[k] for k in totals],
         "value": [values[k] for k in totals],
         "shap": list(totals.values())})
    grouped["abs"] = grouped["shap"].abs()
    grouped = grouped.sort_values("abs", ascending=False)
    return grouped.drop(columns="abs").reset_index(drop=True)


def panel_reasons(grouped, top_n: int = 6):
    visible = grouped[~grouped["key"].isin(PROTECTED_KEYS)]
    push = visible[(visible["shap"] > 0)
                   & ~visible["key"].isin(PUSH_EXCLUDED_KEYS)]
    push = push.sort_values("shap", ascending=False).head(top_n)
    hold = visible[(visible["shap"] < 0)
                   & visible["key"].isin(HOLDING_ALLOWED_KEYS)]
    hold = hold.sort_values("shap", ascending=True).head(top_n)
    return (push.reset_index(drop=True), hold.reset_index(drop=True))


def grouped_mean_abs(shap_frame):
    keys = [_group_key(str(c)) for c in shap_frame.columns]
    grouped = shap_frame.T.groupby(keys).sum().T
    return grouped.abs().mean().sort_values(ascending=False)
