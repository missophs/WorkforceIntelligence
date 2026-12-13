"""Grouped reasons — the file's columns only.

There is the file: one row per person, and the columns are
the information in the file about them. Nothing is in the
file unless the company put that column there.

The statistics point to why people leave. That comes from
what the people who left had in common: everyone who left
voluntarily, everyone who stayed, and what the leavers had
in common. Applying a pattern to one person is an
assumption about that person, labelled as such — never a
known reason for that person.

Every fact behind a reason is a column in their row in the
file — years in the job, salary, salary compared with
typical pay for their job level (typical pay is the middle,
or median, salary among people at that job level in this
file), department, role, level, overtime, benefits cost in
dollars, and each manager's leaving rate (how many
of that manager's other people left voluntarily). There are
no ratings or feeling scores anywhere.

Protected characteristics (age, gender, race) are never
reasons; they are checked on the Fairness Audit page. Job
level may push toward leaving but never appears as a reason
someone stays. Salary is a leave-side fact only: monthly pay,
salary compared with typical pay, and years in the job are
never presented as reasons someone stays.
"""
from __future__ import annotations

import re

import pandas as pd

from .features import MIN_MANAGER_OTHERS
from .ui import decode_onehot

PROTECTED_KEYS = ("Age", "Gender", "Race")
PUSH_EXCLUDED_KEYS = ("Age",)

PERCENTAGE_REASONS_SENTENCE = (
    "The percentage tells you how likely someone is to leave "
    "voluntarily in the next 12 months.\n\n"
    "The statistics point to why: the reasons are what "
    "the people who left had in common — what the people who left "
    "voluntarily had in common, compared with the people who "
    "stayed.\n\n"
    "For one person, those patterns are applied to the "
    "columns this file carries in their row: their salary "
    "and how long they have been in the job, and — only "
    "where the file carries those columns — their overtime, "
    "their benefits cost, their department and job level, "
    "and how many of their manager's other people left "
    "voluntarily. A column the file does not carry is never "
    "filled in.\n\n"
    "That application to one person is an assumption, not a "
    "known reason for that person."
)

# How we know, in plain words — shown wherever reasons appear.
# Separated pieces: what the file is, where the pattern comes
# from, and what applying it to one person means.
HOW_WE_KNOW_REASONS = (
    "The file has one row per person. The columns are the "
    "information in the file about them.\n\n"
    "The statistics point to why people leave: these reasons "
    "are what the people who left had in common — everyone who "
    "left voluntarily, everyone who stayed, and what the "
    "leavers had in common.\n\n"
    "Each reason is a column this file carries in the "
    "person's row: their salary and how long they have been "
    "in the job, and — only where the file carries those "
    "columns — their overtime, what their benefits cost, "
    "their department and job level, and how many of each "
    "manager's other people left voluntarily, worked out from "
    "the other people's rows in the file.\n\n"
    "Applying a pattern to one person is an "
    "assumption about that person, not a known reason. "
    "There are no ratings and no survey scores."
)


def reasons_column_name(columns) -> str | None:
    """The file's reasons column, if it has one.

    ``columns`` is a frame or an iterable of column names. A
    column counts only when its name says reasons (for
    example "Reason for leaving" or "ExitReason"). When the
    file has no such column, callers say nothing about
    reasons people gave — no flat negative either way."""
    cols = getattr(columns, "columns", columns)
    names = list(cols) if cols is not None else []
    for name in names:
        squashed = re.sub(r"[^a-z]", "", str(name).lower())
        if "reason" in squashed:
            return str(name)
    return None


def reasons_column_sentence(columns) -> str:
    """One plain sentence naming the file's reasons column —
    or nothing at all when the file has no reasons column."""
    name = reasons_column_name(columns)
    if not name:
        return ""
    return (
        f"This file has a {name} column, naming reasons "
        "people gave for leaving. Those stated reasons are "
        "not used in the percentages or in the reasons shown "
        "here.\n\n"
        "The percentages and reasons here are patterns "
        "across the file, as set out above, from the "
        "columns named there.")


def file_years(df) -> list[int]:
    """The years named in the file's year-left column, in
    order — empty when the file names no years."""
    if df is None or "ExitYear" not in getattr(df, "columns", []):
        return []
    years = pd.to_numeric(df["ExitYear"], errors="coerce")
    return sorted({int(y) for y in years.dropna()})


def years_in_file_text(df) -> str:
    """The years in the file, named: "2021–2025", "2025", or
    a plain statement that the file names no years."""
    years = file_years(df)
    if len(years) > 1:
        return f"{years[0]}–{years[-1]}"
    if years:
        return str(years[0])
    return ""


def years_clause(df) -> str:
    """A clause naming the years the pattern covers,
    for use mid-sentence; plain when the file names none."""
    years = years_in_file_text(df)
    if years:
        return f"the years in this file, {years}"
    return "the years covered by this file, which the file does not name"


def join_plain(items: list[str]) -> str:
    """A plain-English list: "a, b and c"."""
    items = [str(i) for i in items if str(i)]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _column_names(source) -> list[str]:
    cols = getattr(source, "columns", None)
    if cols is None:
        cols = getattr(source, "index", source)
    return [str(c) for c in cols]


def present_column_phrases(source) -> list[str]:
    """The columns this file actually carries that a
    percentage or reason can be worked out from, in plain
    words — only the ones present. ``source`` is a frame or
    one person's row."""
    cols = _column_names(source)
    phrases = []
    if "MonthlyIncome" in cols:
        phrases.append("their salary")
    if "CompaRatio" in cols:
        phrases.append(
            "their salary compared with typical pay"
            + (" for their job level" if "JobLevel" in cols
               else " for their department"))
    if "YearsAtCompany" in cols:
        phrases.append("how long they have been in the job")
    if any(c.startswith("Department_") for c in cols):
        phrases.append("their department")
    if "JobLevel" in cols:
        phrases.append("their job level")
    if "OverTime" in cols:
        phrases.append("their overtime")
    if "BenefitsCost" in cols:
        phrases.append("what their benefits cost")
    if "ManagerLeaveRate" in cols:
        phrases.append(
            "how many of their manager's other people left "
            "voluntarily, worked out from the other people's "
            "rows in the file")
    return phrases


def missing_column_phrases(source) -> list[str]:
    """Plain names for the optional columns this file does
    not carry, so a page can say so instead of implying
    them."""
    cols = _column_names(source)
    missing = []
    if "OverTime" not in cols:
        missing.append("no overtime column")
    if "BenefitsCost" not in cols:
        missing.append("no benefits cost column")
    if "JobLevel" not in cols:
        missing.append("no job level column")
    if "ManagerLeaveRate" not in cols:
        missing.append("no manager column")
    return missing


def missing_columns_sentence(source) -> str:
    """One plain sentence naming the optional columns this
    file does not carry — or nothing when it carries them
    all."""
    missing = missing_column_phrases(source)
    if not missing:
        return ""
    return (
        f"This file has {join_plain(missing)}, so nothing "
        "here is worked out from "
        + ("that column." if len(missing) == 1
           else "those columns."))


MANAGER_GROUP_KEY = "Their manager"
MANAGER_FEATURES = ("ManagerLeaveRate",)

# The stay side may only show hard facts that can hold someone
# here: their manager (a manager whose people stay holds
# people; a manager whose people keep leaving voluntarily
# pushes them out), richer benefits, and no regular overtime
# (good work-life balance holds; regular overtime, its
# opposite in the file, pushes). Salary, salary compared
# with typical pay, and years in the job are leave-side only
# and never appear here.
HOLDING_ALLOWED_KEYS = (
    MANAGER_GROUP_KEY,
    "BenefitsCost",
    "OverTime",
)
HOLDING_ALLOWED_NAMES = (
    "Their manager", "Benefits cost", "Works overtime",
)

# Published research on why employees stay (every figure
# verified at the publisher's own page; source and year on
# each line). Research about people generally — never this
# company's numbers, never a person's scores. Monthly pay is
# deliberately not here: salary is a leave-side fact.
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
     "Where people describe the culture as good or "
     "excellent, 15% say they are looking for a new job or "
     "soon will be; where they describe it as poor or "
     "terrible, 57% say they are. (SHRM, 2024)"),
    ("Benefits",
     "Health insurance is the benefit people name most often "
     "when deciding whether to stay or leave — 72% name it, "
     "and 62% name a retirement savings plan. "
     "(EBRI/Greenwald Workplace Wellness Survey, 2025, "
     "sponsored research)"),
    ("Learning and advancement",
     "People who say their organization encourages them to "
     "learn new skills are 47% less likely to be looking "
     "or watching for another job. "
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
    "MonthlyIncome": "Salary",
    "CompaRatio": "Salary compared with typical pay for their job level",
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
    # MonthlyIncome in the file; stated as salary a year.
    return f"${float(value) * 12:,.0f} a year"


def typical_pay(emp_row: pd.Series) -> float | None:
    """Typical pay for this person's job level, in dollars a
    month: the middle (median) salary among people at that
    job level in this file. The file carries that middle
    figure per person; where it is absent it is recovered
    from the person's salary and their salary-compared-with-
    typical figure. ``None`` when neither is available."""
    midpoint = emp_row.get("BandMidpoint")
    try:
        if midpoint is not None and float(midpoint) > 0:
            return float(midpoint)
    except (TypeError, ValueError):
        pass
    try:
        ratio = float(emp_row.get("CompaRatio"))
        income = float(emp_row.get("MonthlyIncome"))
    except (TypeError, ValueError):
        return None
    if ratio > 0:
        return income / ratio
    return None


def typical_pay_basis(emp_row: pd.Series) -> str:
    """What typical pay is the middle salary among, for this
    person: their job level where the file carries one,
    otherwise their department."""
    if "JobLevel" in emp_row.index:
        return "their job level"
    return "their department"


def salary_vs_typical_text(emp_row: pd.Series,
                           df: pd.DataFrame | None = None) -> str:
    """This person's salary against typical pay, in plain
    words with the dollars: e.g. "92% of typical pay for
    their job level ($3,830 against typical $4,165 a
    month)". Where the frame is given, the line also says
    who was worked out for the typical figure — everyone in
    the file at that job level (or, with no job level
    column, in that department), people still here and
    people who left alike."""
    try:
        ratio = float(emp_row.get("CompaRatio"))
    except (TypeError, ValueError):
        return ""
    basis = typical_pay_basis(emp_row)
    text = f"{ratio * 100:.0f}% of typical pay for {basis}"
    typical = typical_pay(emp_row)
    income = emp_row.get("MonthlyIncome")
    if typical and income is not None:
        # Salary a year; where the file has a Bonus
        # column, salary plus bonus is what is compared.
        bonus = float(emp_row.get("Bonus", 0) or 0)
        total_year = float(income) * 12 + bonus
        label = "salary plus bonus " if "Bonus" in emp_row.index else ""
        text += (f" ({label}${total_year:,.0f} against "
                 f"typical ${typical * 12:,.0f} a year)")
    if df is not None and typical:
        counted = ""
        if "JobLevel" in emp_row.index and "JobLevel" in df:
            n = int((df["JobLevel"] == emp_row["JobLevel"]).sum())
            if n:
                counted = (
                    f"typical pay is the middle (median) salary "
                    f"a year among the {n:,} people at job level "
                    f"{int(emp_row['JobLevel'])} in this file, "
                    f"people still here and people who left "
                    f"alike")
        elif "JobLevel" not in emp_row.index:
            dept = decode_onehot(emp_row, "Department")
            col = f"Department_{dept}"
            if col in df:
                n = int((df[col] == 1).sum())
                if n:
                    counted = (
                        f"this file has no job level column, so "
                        f"typical pay is the middle (median) "
                        f"salary a year among the {n:,} people in "
                        f"{dept} in this file, people still "
                        f"here and people who left alike")
        if counted:
            text += f" — {counted}"
    return text


_VALUE_TEXT = {
    "YearsAtCompany": _years_text,
    "MonthlyIncome": _money_text,
    "BenefitsCost": lambda v: f"${float(v):,.0f} a year",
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


def manager_counts(emp_row: pd.Series) -> tuple[int, int] | None:
    """(how many of the manager's other people left
    voluntarily, how many other people there are), counted
    from the file. The rate leaves this person
    out, so the count is the rate times the other people.
    ``None`` when there is no manager column or the team is
    too small to count."""
    if "ManagerLeaveRate" not in emp_row.index:
        return None
    try:
        team = int(emp_row.get("ManagerTeamSize", 0) or 0)
    except (TypeError, ValueError):
        team = 0
    others = team - 1
    if others < MIN_MANAGER_OTHERS:
        return None
    try:
        rate = float(emp_row["ManagerLeaveRate"])
    except (TypeError, ValueError):
        return None
    return int(round(rate * others)), others


def manager_rate_text(emp_row: pd.Series,
                      years_text: str = "") -> str:
    """The manager fact for one person, in plain words
    with the counts stated: e.g. "10 of their manager's 13
    other people (not including this person) left voluntarily
    (77%)". Empty when the file has no manager column; a
    plain too-small line, naming the fewer-than-five
    threshold, when the team cannot be worked out.
    ``years_text`` names the years in the file the count
    covers, where the caller has the frame."""
    if "ManagerLeaveRate" not in emp_row.index:
        return ""
    counts = manager_counts(emp_row)
    if counts is None:
        return ("their manager had fewer than five other "
                "people in this file, so no manager count is "
                "shown — a count needs at least five other "
                "people, not including this person")
    left, others = counts
    pct = left / others * 100 if others else 0.0
    text = (f"{left} of their manager's {others} other people "
            f"(not including this person) left voluntarily "
            f"({pct:.0f}%)")
    if years_text:
        text += f", over the years in this file, {years_text}"
    return text


def _value_for(key: str, emp_row: pd.Series) -> str:
    if key == MANAGER_GROUP_KEY:
        return manager_rate_text(emp_row)
    if key == "CompaRatio":
        return salary_vs_typical_text(emp_row)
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
    if key == "CompaRatio" and value_text:
        # The name already says "compared with typical pay for
        # their job level"; the label keeps only the figure and
        # the dollars so the phrase is not said twice.
        short = value_text.replace(
            " of typical pay for their job level", "", 1)
        return key, f"{name} — {short}"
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
