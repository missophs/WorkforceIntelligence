"""Grouped reasons — turning the LASSO model's raw SHAP values into
real-world reasons a manager can read.

The feature matrix (X_full) is written for the model, not for
people: it keeps both a measure and its log transform
(``YearsAtCompany`` *and* ``YearsAtCompany_log``), and it spreads
each category across many one-hot columns (``JobRole_Research
Engineer`` …). Plotting the raw values therefore shows the same
fact twice under two code names and never says what the person's
actual value was. SHAP values are additive, so summing the slices
of one real-world reason into a single bar is legitimate: the
grouped bars still add up to the person's score.

v13 curation (Melissa's rules):

  * The manager is ONE reason — "Their manager" — summing the
    manager-quality score and the years with the current manager.
  * The stay scores get their plain names: AppreciationScore is
    "Feeling appreciated", CultureScore is "Workplace culture",
    TeamScore is "Their team", and training is "Learning &
    development".
  * "Job level" may appear ONLY as a push toward leaving — if it
    points toward staying for a person, it is left out entirely
    (see :func:`panel_reasons`).
  * "Age" and "Stock options" are never PUSH reasons (Melissa:
    they are not reasons people leave). Age is a protected
    characteristic and already never appears in either panel;
    stock options are excluded from the pushing-out panel at
    panel-building level (see :data:`PUSH_EXCLUDED_KEYS` and
    :func:`panel_reasons`). The grouped data itself is
    unchanged — and because the Exit Story's pressures list and
    the Ask-the-Data employee answer are built by the same
    :func:`panel_reasons`, the exclusion applies there too,
    consistently.
  * The stay side may only ever show Melissa's stay factors
    — their manager, appreciation, culture, pay, benefits,
    learning and development, team, work-life balance. Any
    other factor with a holding pull (education, business
    travel, stock options, a short wait for a promotion, …)
    is not a thing that keeps people, so it never
    appears on the holding side — the panel shows fewer bars, or
    none, rather than backfilling (see
    :data:`HOLDING_ALLOWED_KEYS`).
  * Protected characteristics (age, gender, race) are never
    presented as reasons. They are audited on the Fairness Audit
    tab instead, and marital status and the old composite
    features are no longer in the model at all.

This module is shared by the Risk Explorer (the two-panel reasons
chart + the recommendations list) and the Exit Story (pressures vs
anchors), so the three views can never tell different stories
about the same person.
"""
from __future__ import annotations

import re

import pandas as pd

from .ui import decode_onehot

# Group keys whose grouped SHAP is never shown as a reason.
# Age and Gender are single features; Race is a one-hot family.
PROTECTED_KEYS = ("Age", "Gender", "Race")

# Group keys excluded from the PUSHING-OUT panel only (Melissa:
# they are not reasons people leave). "Age" is listed explicitly
# even though it is already in PROTECTED_KEYS, so the push rule
# reads complete on its own; "StockOptionLevel" ("Stock options")
# is the effective new exclusion. Neither key is in
# HOLDING_ALLOWED_KEYS, so the holding panel is untouched by
# this — it stays restricted to the stay factors exactly as
# before. Applied inside panel_reasons (the panel-building
# level), never in group_shap_reasons, so the grouped data and
# every consumer's return shape stay exactly as they were.
# "NumCompaniesWorked" ("Companies worked at before") joined the
# list in the Dec 9 fix round: Melissa removed it from every
# person-level surface, so it never appears as a reason here.
# "TotalWorkingYears" ("Total years worked") and
# "PerformanceRating" ("Performance rating") are in the same
# removal rule (Dec 9): they were already dropped from the
# global drivers chart and the department view, and they now
# come out of the person-level panels too, so no person page,
# Exit Story pressures list or chat person answer can list
# them as reasons.
PUSH_EXCLUDED_KEYS = ("Age", "StockOptionLevel", "NumCompaniesWorked",
                      "TotalWorkingYears", "PerformanceRating")

# Melissa's sentence on percentages vs reasons (Dec 9,
# Addition 7), verbatim — it heads the prediction part of
# Why People Leave, sits above the reasons chart on the Risk
# Explorer person view, and closes the guide's "How can it
# predict this?" block.
PERCENTAGE_REASONS_SENTENCE = (
    "The percentage tells you how likely someone is to "
    "leave. The reasons tell you why — and they're "
    "different for every person, because they're worked "
    "out from that person's own facts."
)

# The two manager features form ONE reason.
MANAGER_GROUP_KEY = "Their manager"
MANAGER_FEATURES = ("ManagerQuality", "YearsWithCurrManager")

# The only reasons the stay side may ever show: Melissa's
# stay factors — the things that keep people. These are the
# group keys (see group_shap_reasons) behind the eight
# reasons; each comment gives the display name.
# Any other factor, however strong its holding pull, is not a
# stay factor and never appears on the holding side.
HOLDING_ALLOWED_KEYS = (
    MANAGER_GROUP_KEY,        # "Their manager"
    "AppreciationScore",      # "Feeling appreciated"
    "CultureScore",           # "Workplace culture"
    "MonthlyIncome",          # "Monthly pay"
    "BenefitsSatisfaction",   # "Benefits cost"
    "TrainingTimesLastYear",  # "Learning & development"
    "TeamScore",              # "Their team"
    "WorkLifeBalance",        # "Work-life balance"
)

# The same eight stay factors by their display names.
HOLDING_ALLOWED_NAMES = (
    "Their manager", "Feeling appreciated", "Workplace culture",
    "Monthly pay", "Benefits cost", "Learning & development",
    "Their team", "Work-life balance",
)

# The "Why they stay" block (Dec 9, Addition 6 + its
# follow-up): the stay side is no longer scored per person —
# the app does not rate how people feel — so the panel and
# the chat present the stay reasons as PUBLISHED RESEARCH:
# one verified public statistic per stay factor (two for
# their manager), each with its source and year, presented
# as research about people
# generally, never as the company's own numbers and never
# as a person's scores. This is the ONE place the block
# lives. (The "75% left because of their boss" figure is
# deliberately absent: it could not be verified at any
# Gallup source.)
STAY_RESEARCH = (
    ("Their manager",
     "Gallup found that 1 in 2 people have left a job at "
     "some point to get away from their manager, and that "
     "managers account for at least 70% of the difference in "
     "how engaged teams are. (Gallup, 2015)"),
    ("Their manager",
     "45% of employees say a good relationship with their "
     "boss is the main reason they stayed in their role. "
     "(BambooHR, 2025)"),
    ("Feeling appreciated",
     "People who received good recognition at work were 45% "
     "less likely to have left two years later. "
     "(Gallup & Workhuman, 2024)"),
    ("Workplace culture",
     "A toxic culture predicted people leaving more than "
     "ten times as strongly as pay did. "
     "(MIT Sloan Management Review, 2022)"),
    ("Pay",
     "63% of people who quit in 2021 said low pay was one of "
     "the reasons. (Pew Research Center, 2022)"),
    ("Benefits",
     "43% of people who quit in 2021 said not having good "
     "benefits was one of the reasons. "
     "(Pew Research Center, 2022)"),
    ("Learning & development",
     "94% of employees said they would stay longer at a "
     "company that invested in their learning. "
     "(LinkedIn Workplace Learning Report, 2019)"),
    ("Their team",
     "51% of people who quit said not feeling a sense of "
     "belonging was one of the reasons. (McKinsey, 2021)"),
    ("Work-life balance",
     "Work-life balance is the number one thing people look "
     "for in a new job — 59% call it very important. "
     "(Gallup, 2025)"),
)

# The block's closing line, shown under the eight factors.
STAY_RESEARCH_CLOSING = (
    "42% of people who left said their manager or company "
    "could have done something to stop them. (Gallup, 2024)"
)

# The eight factors as plain sentence phrases (the chat's
# short form of the block). The manager factor carries two
# research lines, so the labels are de-duplicated here.
STAY_FACTORS = tuple(dict.fromkeys(
    label[0].lower() + label[1:] for label, _line in STAY_RESEARCH))

# Plain-English name for every non-one-hot feature that can reach
# the panels, in Melissa's wording.
_REASON_LABELS = {
    "ManagerQuality": "Their manager",
    "YearsWithCurrManager": "Their manager",
    "AppreciationScore": "Feeling appreciated",
    "CultureScore": "Workplace culture",
    "TeamScore": "Their team",
    "BenefitsSatisfaction": "Benefits cost",
    "WorkLifeBalance": "Work-life balance",
    "TrainingTimesLastYear": "Learning & development",
    "MonthlyIncome": "Monthly pay",
    "OverTime": "Works overtime",
    "YearsSinceLastPromotion": "Wait for a promotion",
    "PercentSalaryHike": "Last pay rise",
    "YearsAtCompany": "Years in this job",
    "TotalWorkingYears": "Total years worked",
    "PerformanceRating": "Performance rating",
    "JobLevel": "Job level",
    "StockOptionLevel": "Stock options",
    "DistanceFromHome": "Distance from home",
    "NumCompaniesWorked": "Companies worked at before",
    "Education": "Education level",
}

# One-hot families in X_full: column prefix → the plain name of the
# thing the family encodes. A family's columns are summed into one
# reason, labelled with the category this person actually has.
_ONEHOT_FAMILY_LABELS = {
    "Department": "Department",
    "JobRole": "Job role",
    "BusinessTravel": "Business travel",
    "Race": "Race",
}


def _years_text(value) -> str:
    n = int(round(float(value)))
    return f"{n} year" if n == 1 else f"{n} years"


def _rating4_text(value) -> str:
    return f"{int(round(float(value)))} of 4"


def _money_text(value) -> str:
    return f"${float(value):,.0f}"


def _yes_no_text(value) -> str:
    return "Yes" if float(value) else "No"


# How each feature's own value is written, so a bar reads as a fact
# about this person ("Monthly pay — $2,646"). For the manager
# group the value is the manager's quality rating.
_VALUE_TEXT = {
    "ManagerQuality": _rating4_text,
    "AppreciationScore": _rating4_text,
    "CultureScore": _rating4_text,
    "TeamScore": _rating4_text,
    "BenefitsSatisfaction": _rating4_text,
    "PerformanceRating": _rating4_text,
    "WorkLifeBalance": _rating4_text,
    "YearsAtCompany": _years_text,
    "TotalWorkingYears": _years_text,
    "YearsSinceLastPromotion": _years_text,
    "MonthlyIncome": _money_text,
    "OverTime": _yes_no_text,
    "PercentSalaryHike": lambda v: f"{float(v):.0f}%",
    "StockOptionLevel": lambda v: f"{int(round(float(v)))} of 3",
    "TrainingTimesLastYear": (
        lambda v: f"{int(round(float(v)))} sessions"),
    "DistanceFromHome": lambda v: f"{int(round(float(v)))}",
    "NumCompaniesWorked": lambda v: f"{int(round(float(v)))}",
    "Education": lambda v: f"{int(round(float(v)))} of 5",
    "JobLevel": lambda v: f"{int(round(float(v)))}",
}


def _generic_value_text(value) -> str:
    if isinstance(value, str):
        return value
    f = float(value)
    return f"{int(f)}" if f == int(f) else f"{f:.2f}".rstrip("0").rstrip(".")


def _humanise(name: str) -> str:
    """Last-resort plain label for a feature missing from the map:
    split the CamelCase column name into words. Never returns the
    raw column name itself."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ")
    text = " ".join(words.split())
    return text[:1].upper() + text[1:]


# The feeling scores (Melissa's ruling, Dec 9, after the
# live check caught "Workplace culture — 3 of 4" quoted as a
# person's fact): the app does not rate how people feel, so
# a person's own appreciation / culture / team rating is
# never printed as their fact — not on the reasons bars,
# not in the recommendations' reason strings, not in the
# chat's person answers. The reason is still NAMED (the
# model weighs the column when the data carries it) and its
# push is still shown; only the score itself is never
# quoted. Manager rating, pay, overtime, tenure and
# benefits ratings are facts of record and are still shown.
FEELING_SCORE_KEYS = ("AppreciationScore", "CultureScore",
                      "TeamScore")


def _value_for(key: str, emp_row: pd.Series) -> str:
    """The person's own fact for one group, as display text."""
    if key in FEELING_SCORE_KEYS:
        return ""
    if key == MANAGER_GROUP_KEY:
        fmt = _VALUE_TEXT["ManagerQuality"]
        try:
            return str(fmt(emp_row["ManagerQuality"]))
        except (TypeError, ValueError, KeyError):
            return ""
    if key in _ONEHOT_FAMILY_LABELS:
        category = decode_onehot(emp_row, key)
        if key == "BusinessTravel":
            category = category.replace("_", " ")
        return category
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
    """Which real-world reason one raw X_full column belongs to."""
    if feature.endswith("_log"):
        return _group_key(feature[: -len("_log")])
    if feature in MANAGER_FEATURES:
        return MANAGER_GROUP_KEY
    for prefix in _ONEHOT_FAMILY_LABELS:
        if feature.startswith(prefix + "_"):
            return prefix
    return feature


def _reason_parts(feature: str, emp_row: pd.Series) -> tuple[str, str, str]:
    """Map one raw X_full column to ``(group key, factor name,
    value text)`` — the group it belongs to, the plain factor name
    for the chart axis, and the person's own value for the bar end.
    """
    key = _group_key(feature)
    return key, _name_for(key, emp_row), _value_for(key, emp_row)


def _reason_for(feature: str, emp_row: pd.Series) -> tuple[str, str]:
    """Map one raw X_full column to its real-world reason.

    Returns ``(group key, display label)`` where the label is the
    combined "name — value" form (the recommendations list uses
    it). A ``_log`` column joins its base feature's group; a
    one-hot column joins its family's group, labelled with the
    category this person actually has; the two manager features
    join the single "Their manager" group.
    """
    key, name, value_text = _reason_parts(feature, emp_row)
    label = f"{name}: {value_text}" if key in _ONEHOT_FAMILY_LABELS \
        else (f"{name} — {value_text}" if value_text else name)
    return key, label


def group_shap_reasons(shap_series: pd.Series,
                       emp_row: pd.Series) -> pd.DataFrame:
    """Group one employee's raw SHAP values into real-world reasons.

    Sums every ``_log`` duplicate into its base feature, every
    one-hot family into a single entry, and the two manager
    features into the one "Their manager" reason (SHAP is
    additive, so the grouped values still sum to the person's
    total). Returns ALL groups as a frame with ``key`` / ``label``
    / ``name`` / ``value`` / ``shap`` columns, strongest absolute
    impact first. ``label`` is the combined "name — value" form;
    ``name`` and ``value`` are the two halves on their own, for
    the chart.
    """
    totals: dict[str, float] = {}
    labels: dict[str, str] = {}
    names: dict[str, str] = {}
    values: dict[str, str] = {}
    for feature, value in shap_series.items():
        key, label = _reason_for(str(feature), emp_row)
        _, name, value_text = _reason_parts(str(feature), emp_row)
        totals[key] = totals.get(key, 0.0) + float(value)
        labels[key] = label
        names[key] = name
        values[key] = value_text
    grouped = pd.DataFrame(
        {"key": list(totals.keys()),
         "label": [labels[k] for k in totals],
         "name": [names[k] for k in totals],
         "value": [values[k] for k in totals],
         "shap": list(totals.values())}
    )
    grouped["abs"] = grouped["shap"].abs()
    grouped = grouped.sort_values("abs", ascending=False)
    return grouped.drop(columns="abs").reset_index(drop=True)


def panel_reasons(grouped: pd.DataFrame,
                  top_n: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split grouped reasons into the two Risk Explorer panels.

    Returns ``(pushing_out, holding_here)``: positive-pull reasons
    strongest first, negative-pull reasons strongest (most
    negative) first, at most ``top_n`` each. Protected
    characteristics never appear in either panel. The holding
    panel is restricted to Melissa's stay factors
    (:data:`HOLDING_ALLOWED_KEYS`) — a factor that is not one of
    the things that keep people never appears there, however
    strong its holding pull, so the panel may hold fewer than
    ``top_n`` bars, or none. That restriction also keeps "Job
    level" out of the holding panel (Melissa's rule: job level is
    a reason people leave, not a reason they stay).

    The pushing-out panel additionally excludes
    :data:`PUSH_EXCLUDED_KEYS` — the Age group, the Stock
    options group, and the groups Melissa removed from every
    reasons list (companies worked at before, total years
    worked, performance rating). Age was already unreachable
    here via :data:`PROTECTED_KEYS`; the others are the groups
    this rule removes. The exclusion lives here, at the
    panel-building level, so every view built from these
    panels — the Risk Explorer panels, the Exit Story's
    pressures list (via ``split_pressures_anchors``) and the
    Ask-the-Data employee answer — follows the same rule,
    while :func:`group_shap_reasons` still returns every group.
    """
    visible = grouped[~grouped["key"].isin(PROTECTED_KEYS)]
    push = visible[(visible["shap"] > 0)
                   & ~visible["key"].isin(PUSH_EXCLUDED_KEYS)]
    push = push.sort_values("shap", ascending=False).head(top_n)
    hold = visible[(visible["shap"] < 0)
                   & visible["key"].isin(HOLDING_ALLOWED_KEYS)]
    hold = hold.sort_values("shap", ascending=True).head(top_n)
    return (push.reset_index(drop=True), hold.reset_index(drop=True))


def grouped_mean_abs(shap_frame: pd.DataFrame) -> pd.Series:
    """Mean |grouped SHAP| per reason across many employees.

    ``shap_frame`` holds one raw SHAP row per employee (columns =
    X_full columns). Only the group *keys* matter here, and those
    depend on the column names alone. Returns the reasons sorted
    strongest first. Used by the build to prove "Their manager"
    is the model's biggest overall reason, and by the tests to
    re-prove it from the shipped artifacts.
    """
    keys = [_group_key(str(c)) for c in shap_frame.columns]
    grouped = shap_frame.T.groupby(keys).sum().T
    return grouped.abs().mean().sort_values(ascending=False)
