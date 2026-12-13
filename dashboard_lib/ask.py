"""Ask the Data tab — a chat box that answers questions about this
company's numbers, in plain English.

Melissa asked for a chat box (Dec 8, 2026 — reversing the earlier
no-chat decision), with a hard constraint: **free only**. So there
is no language model here and no API key. The "chat" is a
deterministic question-answerer in the same spirit as the rest of
the app: the typed question is matched against intent patterns
(keywords and synonyms), and every answer is computed live from the
current company's own data paths — :func:`board.board_numbers` for
the money, :mod:`reasons` for the reasons panels, :mod:`best_fix`
for what-if questions, :mod:`fairness` for the audit verdicts, the
hiring frame for the funnel, the ROI page's benefit tiers, and the
Overview aggregates for how long people stay. Nothing is invented:
a question the patterns don't recognise gets an honest fallback
that says so and offers the suggested questions.

Every invited person sees everything (Melissa, Dec 11,
2026): CEO, Finance and HR all get the full answers,
including person-by-person ones. Access is by named invite
only.

Names resolve fuzzily: department and employee names match
case-insensitively, on part of the name, and through small
misspellings. A name that matches nobody gets a plain "can't find"
answer offering the closest real names — never a made-up person.
"""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd
import streamlit as st

from . import upload_model
from .best_fix import (GATE_TOLERANCE, _apply_lever, cox_person_fix,
                       applicable_levers, evaluate_levers,
                       next_benefits_tier,
                       stronger_manager_rate)
from .board import _department_labels, board_numbers, leaver_period_clause, skyline_data, what_changed, yearly_turnover
from .config import (
    CALIBRATION_GAP_FLAG_PP,
    C_INDEX_GAP_FLAG,
    DISPARITY_FLAG,
)
from .fairness import _CHECK_NAMES, audit_summary_rows
from .features import raw_row_to_X, reconstruct_raw_row
from .pay_equity import pay_fix_numbers
from .overview import grouped_global_importance
from .reasons import (
    MANAGER_GROUP_KEY,
    PROTECTED_KEYS,
    STAY_FACTORS,
    _REASON_LABELS,
    group_shap_reasons,
    panel_reasons,
)
from .risk_explorer import _compute_shap
from .roi import BENEFITS_TIERS, benefits_blended_cost
from .ui import decode_onehot

# Kept for the fact pack's shape; with every invited person
# seeing everything (Dec 11, 2026) it is no longer shown.
ROLE_RESTRICTION_LINE = (
    "Everyone invited to this app sees everything, "
    "including person-by-person details."
)

# Every invited role has the full view.
FULL_VIEW_ROLES = ("ceo", "finance", "hr")


def _full_view(role: str) -> bool:
    return role in FULL_VIEW_ROLES


# Where the file lives and how quarters work, in plain
# words (Dec 11, 2026). The widget carries the same words.
SAVING_ANSWER = (
    "**One saved people file for each year.**\n\n"
    "Save the same year again whenever the file "
    "changes — the newer file replaces the older "
    "one.\n\n"
    "Your people file is saved in the cloud, "
    "privately: sign in and your numbers are where "
    "you left them, and nothing is stored on your "
    "computer.\n\n"
    "Only people invited by name can sign in, and "
    "everyone invited — CEO, Finance and HR — sees "
    "everything, the same pages and the same saved "
    "people file. The most recently saved year's "
    "people file loads when they sign in.\n\n"
    "The quarters are part of that saved people "
    "file. If the people file carries a Quarter "
    "left column (written Q1, Q2, Q3 or Q4, or just "
    "the number), the app works the quarters out "
    "from the saved file.\n\n"
    "Pick the year in the sidebar, then the whole "
    "year or Q1, Q2, Q3 or Q4, and the Overview and "
    "People who left and why people might leave "
    "figures re-work themselves for that quarter. A "
    "quarter lines up against the quarter before "
    "it, and a year against the year before.\n\n"
    "If the people file has no Quarter left column, "
    "you just see the year — quarters appear when "
    "the people file carries that column.\n\n"
    "A saved year can be deleted in Saved files on "
    "the Overview: pick the year, press Delete a "
    "saved year, then confirm. Only saved years can "
    "be deleted. The risk percentages always cover "
    "the "
    "next 12 months, whichever period is picked."
)

FORECAST_ASSUMPTION = (
    "if people keep leaving at the same rate as in "
    "the file and nothing changes; if fewer people "
    "leave, the money is less. It is an assumption "
    "about next year, not a promise.")

FALLBACK_OPENING = (
    "I can answer anything about this app — the pages, the "
    "numbers, the file, saving and quarters. Try one of these:"
)

# The pointer to the full pay audit — the same verbatim wording the
# Pay & Equity page ends with. Do not reword.
# The reasons framing (Dec 11, 2026 midday round, item 19):
# the statistics point to why — patterns across the
# file, one row per person, in the columns the file carries.
# Static text never asserts whether the file has a reasons
# column; when the loaded file does carry one, the answers
# that talk about reasons say so, naming the column (see
# _reasons_column_sentence). When it does not, no sentence
# about a reasons column appears at all. The JS carries the
# same words and the same dynamic sentence.
STATISTICS_LINE = (
    "The statistics point to why. Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion. "
    "Patterns across "
    "the file — everyone who left compared "
    "with everyone who stayed, and what the leavers had "
    "in common in the columns the file carries."
)
# Kept as an alias for anything still importing the old name.
ASKED_LINE = STATISTICS_LINE


def _reasons_column(df: pd.DataFrame) -> str | None:
    """The file's reasons column, if it carries one.

    A column whose name says "reason" (for example "Reason
    for leaving"). None when the file has no such column —
    and then no answer mentions one."""
    for column in df.columns:
        if "reason" in str(column).lower():
            return str(column)
    return None


def _reasons_column_sentence(frames: dict) -> str:
    """One sentence naming the reasons column — only when
    the loaded file actually carries one, else empty."""
    column = _reasons_column(frames["df"])
    if not column:
        return ""
    return (
        f" This file also carries a '{column}' column, so "
        f"the reason each person gave is in the file "
        f"alongside the patterns.")

# How a chance is worked out, in plain words, wherever a
# percentage is quoted.
CHANCE_HOW_LINE = (
    "That chance is worked out from their row in the "
    "file, using the columns the file carries. Their "
    "row is matched against the patterns of "
    "everyone who left and everyone who stayed; "
    "applying that pattern to one person is an "
    "assumption, not a known reason they will leave. "
    "Gender, age and race are never part of it."
)

PAY_POINTER = (
    "The full pay audit is in Pay Equity & "
    "Compensation Intelligence.\n\n"
    "That app shows the starting pay gap between "
    "groups, how much of it fair reasons explain, "
    "how much is left over, which groups are "
    "flagged for a closer look, and what fixing it "
    "would cost, worked through from start to "
    "finish: "
    "https://total-rewards-intelligence.streamlit.app/"
    "\n\n"
    "This app keeps only the summary, because here "
    "pay matters as one reason people leave."
)


# ---------------------------------------------------------------------------
# Wording that follows the file: how people left, which
# columns are present, and which years the file gives
# ---------------------------------------------------------------------------

def _has_how(df: pd.DataFrame) -> bool:
    """True when the file says how people left. Only then
    may an answer say "voluntarily" about the leavers
    counted; without a How they left column every number
    counts everyone who left."""
    return "VoluntaryExit" in df.columns


def _vol(df: pd.DataFrame) -> str:
    return " voluntarily" if _has_how(df) else ""


def _blank_how_count(df: pd.DataFrame) -> int:
    if not _has_how(df) or "LeftKind" not in df.columns:
        return 0
    leavers = df[df["Attrition"] == 1]
    return int((leavers["LeftKind"].astype(str) == "").sum())


def _split_text(df: pd.DataFrame) -> str:
    if not _has_how(df):
        return (
            "This file has no How they left column, so "
            "it does not say whether people left "
            "voluntarily or involuntarily, and no "
            "split is shown — every number here counts "
            "everyone who left.")
    leavers = df[df["Attrition"] == 1]
    vol = int((leavers["LeftKind"] == "Voluntary").sum()) \
        if "LeftKind" in df.columns else 0
    invol = int((leavers["LeftKind"] == "Involuntary").sum()) \
        if "LeftKind" in df.columns else 0
    blank = _blank_how_count(df)
    text = (f"Of the people who left, {vol:,} left "
            f"voluntarily and {invol:,} left "
            f"involuntarily, from the How they left "
            f"column in the file.")
    if blank:
        text += (
            f" For {blank:,} people who left, the How "
            f"they left column is blank, so they are "
            f"in the total but in neither the "
            f"voluntary nor the involuntary count.")
    return text


def _split_counts(df: pd.DataFrame) -> dict | None:
    """Voluntary / involuntary / blank counts among the
    leavers in ``df``, or None where the file does not
    say how people left (Dec 12, 2026: wherever a
    voluntary figure appears, the involuntary side
    appears beside it)."""
    if not _has_how(df) or "LeftKind" not in df.columns:
        return None
    leavers = df[df["Attrition"] == 1]
    vol = int((leavers["LeftKind"] == "Voluntary").sum())
    invol = int((leavers["LeftKind"] == "Involuntary").sum())
    if not vol and not invol:
        return None
    return {"voluntary": vol, "involuntary": invol,
            "blank": int(len(leavers)) - vol - invol}


def _split_sentence(df: pd.DataFrame, people: int,
                    where: str = "") -> str:
    """One plain sentence splitting a group's leavers
    voluntary / involuntary, with each count as a
    percentage of the group — or the plain no-split
    sentence where the file does not say how."""
    split = _split_counts(df)
    if split is None:
        return ("This file has no How they left column, "
                "so leavers cannot be split into "
                "voluntary and involuntary here.")
    vol_pct = (split["voluntary"] / people * 100
               if people else 0.0)
    invol_pct = (split["involuntary"] / people * 100
                 if people else 0.0)
    text = (
        f"Of those leavers{where}, "
        f"{split['voluntary']:,} left voluntarily "
        f"({vol_pct:.1f}% of the group) and "
        f"{split['involuntary']:,} left involuntarily "
        f"({invol_pct:.1f}%), from the How they left "
        f"column.")
    if split["blank"]:
        text += (
            f" For {split['blank']:,} leavers the How "
            f"they left column is blank, so they are in "
            f"the total but in neither count.")
    return text


def _year_entries(df: pd.DataFrame) -> list[dict]:
    if "ExitYear" not in df.columns:
        return []
    leavers = df[df["Attrition"] == 1]
    years = pd.to_numeric(leavers["ExitYear"], errors="coerce")
    entries = []
    for year in sorted(years.dropna().unique()):
        in_year = leavers[years == year]
        entry = {"year": int(year),
                 "count": int(len(in_year))}
        if _has_how(df) and "LeftKind" in df.columns:
            entry["voluntary"] = int(
                (in_year["LeftKind"] == "Voluntary").sum())
            entry["involuntary"] = int(
                (in_year["LeftKind"] == "Involuntary").sum())
            entry["blank"] = int(
                len(in_year) - entry["voluntary"]
                - entry["involuntary"])
        entries.append(entry)
    return entries


def _years_text(df: pd.DataFrame) -> str:
    """Leavers each year first, then all the years
    together with the span named; no leaving years in
    the file, say so."""
    entries = _year_entries(df)
    if not entries:
        return (
            "The file doesn't say which years people "
            "left in — there is no Year left column "
            "with a year for the people who left — so "
            "the leaver counts carry no period.")
    parts = []
    for entry in entries:
        noun = "person" if entry["count"] == 1 else "people"
        bit = f"{entry['year']}: {entry['count']:,} {noun} left"
        if "voluntary" in entry:
            bit += (f" — {entry['voluntary']:,} voluntary "
                    f"and {entry['involuntary']:,} "
                    f"involuntary")
            if entry.get("blank"):
                bit += (f", and for {entry['blank']:,} "
                        f"the How they left column is "
                        f"blank")
        parts.append(bit)
    text = ("Each year on its own, worked out from the "
            "Year left column in the file: "
            + "; ".join(parts) + ".")
    leavers = df[df["Attrition"] == 1]
    undated = int(pd.to_numeric(
        leavers["ExitYear"], errors="coerce").isna().sum()) \
        if "ExitYear" in df.columns else int(len(leavers))
    if len(entries) > 1:
        dated = sum(e["count"] for e in entries)
        span = f"{entries[0]['year']}–{entries[-1]['year']}"
        text += (f"\n\nAll the years together ({span}): "
                 f"{dated:,} people left in those years.")
    else:
        text += (f"\n\n{entries[0]['year']} is the only "
                 f"leaving year the file gives.")
    if undated:
        text += (
            f" For {undated:,} people who left, the "
            f"Year left column is blank, so they are "
            f"in the total count of leavers but in no "
            f"single year above.")
    return text


def _period_phrase(df: pd.DataFrame) -> str:
    entries = _year_entries(df)
    if not entries:
        return ("the file doesn't say which years "
                "people left in, so these counts carry "
                "no period")
    if len(entries) == 1:
        return (f"in {entries[0]['year']}, the only "
                f"leaving year in the file")
    return (f"across {entries[0]['year']}–"
            f"{entries[-1]['year']}, the leaving years "
            f"in the file")


def _columns_present(df: pd.DataFrame) -> list[str]:
    cols = df.columns
    present = []
    if "Name" in cols:
        present.append("Name")
    if any(str(c).startswith("Department_") for c in cols):
        present.append("Department")
    if any(str(c).startswith("JobRole_") for c in cols):
        present.append("Job role")
    if "JobLevel" in cols:
        present.append("Job level")
    if ("ManagerLeaveRate" in cols
            or ("ManagerName" in cols
                and df["ManagerName"].astype(str)
                .str.strip().ne("").any())):
        present.append("Manager")
    if "MonthlyIncome" in cols:
        present.append("Monthly pay")
    if "Bonus" in cols:
        present.append("Bonus")
    if "YearsAtCompany" in cols:
        present.append("Years at company")
    if "Attrition" in cols:
        present.append("Left")
    if _has_how(df):
        present.append("How they left")
    if _year_entries(df):
        present.append("Year left")
    if ("ExitQuarter" in cols
            and pd.to_numeric(df["ExitQuarter"],
                              errors="coerce").notna().any()):
        present.append("Quarter left")
    if "OverTime" in cols:
        present.append("Works overtime")
    if "BenefitsCost" in cols:
        present.append("Benefits cost")
    if "GenderLabel" in cols or "Gender" in cols:
        present.append("Gender")
    if "Age" in cols or "AgeBracket" in cols:
        present.append("Age")
    if ("RaceLabel" in cols
            or any(str(c).startswith("Race_") for c in cols)):
        present.append("Race")
    return present


def _columns_text(df: pd.DataFrame) -> str:
    present = _columns_present(df)
    if not present:
        return "the columns in the file"
    if len(present) == 1:
        return f"the {present[0]} column"
    return ("the " + ", ".join(present[:-1])
            + f" and {present[-1]} columns")


def _typical_where(df: pd.DataFrame) -> str:
    return ("for their job level" if "JobLevel" in df.columns
            else "in their department")


def _typical_group(df: pd.DataFrame) -> str:
    return ("people at that job level"
            if "JobLevel" in df.columns
            else "people in that department")


def _statistics_line(frames: dict) -> str:
    df = frames["df"]
    return (
        "The statistics point to why: patterns "
        "across the file — everyone who left"
        + _vol(df) + " compared with everyone who "
        "stayed, and what the leavers had in common "
        "in the columns the file carries.")


def _chance_columns_text(df: pd.DataFrame) -> str:
    """The columns a person's chance is worked out from,
    named only where this file carries them."""
    parts = []
    if "MonthlyIncome" in df.columns:
        parts.append(
            "Monthly pay (their salary a year, compared "
            "with typical pay " + _typical_where(df) + ")"
            + (", plus Bonus in dollars a year — salary "
               "plus bonus compared with typical pay"
               if "Bonus" in df.columns else ""))
    if "OverTime" in df.columns:
        parts.append("Works overtime")
    if "YearsAtCompany" in df.columns:
        parts.append("Years at company")
    if "BenefitsCost" in df.columns:
        parts.append("Benefits cost in dollars a year")
    if "ManagerLeaveRate" in df.columns:
        parts.append(
            "how many of their manager's other people "
            "left" + _vol(df) + ", worked out from the "
            "Manager column")
    if not parts:
        return "the columns the file carries"
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def _chance_how_line(frames: dict) -> str:
    df = frames["df"]
    return (
        "That chance is worked out from their row in "
        "the file, using the columns the file "
        "carries: " + _chance_columns_text(df) + ".\n\n"
        "Their row is matched against the "
        "patterns of everyone who left" + _vol(df)
        + " and everyone who stayed. Applying that "
        "pattern to one person is an assumption, not "
        "a known reason they will leave.\n\n"
        "Gender, age and race are never part of it.")


def _howto_answers(frames: dict | None = None) -> dict:
    """How-to answers about the app itself — the pages,
    uploading, Export, High Risk, typical pay, how the
    prediction works, and saving. The same words ship
    to the widget in the fact pack."""
    df = frames["df"] if frames else None
    vol = _vol(df) if df is not None else ""
    chance_cols = (_chance_columns_text(df)
                   if df is not None else
                   "the columns the file carries")
    typical_where = (_typical_where(df) if df is not None
                     else "for their job level, or in "
                     "their department where the file "
                     "has no Job level column")
    typical_group = (_typical_group(df) if df is not None
                     else "people in that group")
    return {
        "pages": (
            "There are eight pages, in order.\n\n"
            "**Overview** — what people leaving "
            "costs, what is coming in the next 12 "
            "months, and three watch-outs worked out "
            "from the file.\n\n"
            "**People who left and why people might "
            "leave** — who already left, and what "
            "they had in common.\n\n"
            "**Risk Explorer** — who might leave "
            "next, one person still here at a time, "
            "with the reasons the statistics point "
            "to and the what-if tests.\n\n"
            "**Survival Curves** — when each group "
            "of people tends to leave.\n\n"
            "**Fairness Audit** — checks that the "
            "prediction does not treat any group "
            "unfairly.\n\n"
            "**Pay & Equity** — salary compared "
            "with typical pay, and a link to the "
            "full pay audit.\n\n"
            "**What we can do to save it** — the "
            "changes ranked by the dollars each one "
            "protects over the next 12 months.\n\n"
            "**Export** — take the lists and "
            "summaries out as spreadsheets."),
        "uploading": (
            "Drop a people file into the upload box "
            "on the Overview, and every page works "
            "from that file. The x on the upload box "
            "clears it. Save this year's file, right "
            "under the upload box, saves it for "
            "everyone invited.\n\n"
            "The people file has one row per person. "
            "The columns the app reads are Name, "
            "Department, Monthly pay (their salary a "
            "year, the column times 12), "
            "Years at company, and Left (whether "
            "they left).\n\n"
            "When the people file has them, the app "
            "also reads Bonus (dollars a year; then "
            "salary plus bonus is compared with "
            "typical pay), Job role, Job level, "
            "Manager, Gender, Age, Race, Works "
            "overtime, Benefits cost in dollars a "
            "year, Year left, Quarter left (Q1, Q2, "
            "Q3 or Q4, or just the number), and How "
            "they left (voluntary: they decided to "
            "go; involuntary: the company ended "
            "it).\n\n"
            "A column the file does not carry is "
            "never used and never invented — the "
            "pages name the columns they used.\n\n"
            "A file with under 50 people, or under "
            "10 leavers — under 10 voluntary "
            "leavers where the file says how people "
            "left — is too small to work chances of "
            "leaving out from, so the pages show "
            "the counts from the file only."),
        "export": (
            "The Export page is where the lists and "
            "summaries come out as spreadsheets.\n\n"
            "You can download the people at high "
            "risk, the department summary, who left "
            "by group, and a one-page summary your "
            "browser can print.\n\n"
            "Each download says what it contains, "
            "which columns and period its numbers "
            "come from, and how they were worked out. "
            "Numbers in the spreadsheets stay "
            "numbers, so they sort and add up.\n\n"
            "The voluntary/involuntary split "
            "appears only where the people file "
            "says how people left, and blank "
            "answers in that column are worked out and "
            "stated."),
        "high_risk": (
            "High Risk means a chance of leaving"
            + vol + " above 35% within a year.\n\n"
            "Above 15% up to 35% is Moderate Risk, "
            "and 15% or below is Low Risk.\n\n"
            "The chance is worked out from the "
            "person's row in the file, matched "
            "against the patterns of "
            "everyone who left" + vol + " and "
            "everyone who stayed. Applying that "
            "pattern to one person is an "
            "assumption, not a known reason they "
            "will leave.\n\n"
            "The people in the High Risk group are "
            "listed on the Risk Explorer page, and "
            "the same list can be downloaded on "
            "the Export page."),
        "typical_pay": (
            "Typical pay is the middle salary a year "
            + typical_where + " — the middle "
            "(median) salary a year among the "
            + typical_group + " in this file, "
            "worked out from the Monthly pay column "
            "(times 12)"
            + (", with salary plus bonus compared "
               "with typical pay where the file has "
               "a Bonus column"
               if df is not None and "Bonus" in df.columns
               else "") + "."
            + ("\n\nThis file has no Job level "
               "column, so typical pay is worked "
               "out within each department."
               if df is not None
               and "JobLevel" not in df.columns
               else "")
            + "\n\nA salary below typical pay is "
            "one of the things the people who left"
            + vol + " had in common, so salary sits "
            "on the leaving side.\n\n"
            + PAY_POINTER),
        "prediction": (
            "The statistics point to why.\n\n"
            "The people file has one row per "
            "person, and the app counts patterns "
            "across those rows: everyone who left"
            + vol + ", everyone who stayed, and "
            "what the leavers had in common in the "
            "columns the file carries.\n\n"
            "The columns used here are: "
            + chance_cols + ". A column the file "
            "does not carry is never used and "
            "never invented.\n\n"
            "Gender, age and race, when the file "
            "has those columns, are never reasons "
            "for a person's percentage. They are "
            "only checked on the Fairness Audit "
            "page.\n\n"
            "A person's percentage is how strongly "
            "their row in the file matches the "
            "leavers' pattern. Applying that "
            "pattern to one person is an "
            "assumption, not a known reason they "
            "will leave.\n\n"
            "The plain test is on the Risk "
            "Explorer page: the pattern is learned "
            "from some people in the file and "
            "tested on people it had never seen, "
            "and the page shows whether the people "
            "put in the highest risk group really "
            "did leave most.\n\n"
            "There are no ratings and no survey "
            "scores anywhere in this."),
        "saving": SAVING_ANSWER,
    }


def _counts_only_line(df: pd.DataFrame) -> str:
    gate = ("under 10 voluntary leavers, because "
            "this file says how people left and the "
            "prediction is learned from the voluntary "
            "leavers"
            if _has_how(df) else "under 10 leavers")
    return (
        "This file is too small to work chances of "
        "leaving out from — under 50 people, or "
        + gate + " — so the pages show the counts "
        "from the file only.\n\n"
        "No chances of leaving are shown, because "
        "there are not enough people in the file to "
        "work them out honestly.")


def _counts_answer(frames: dict) -> str:
    """The counts-only answer: the file's counts, their
    period and basis, and the columns they came from."""
    df = frames["df"]
    n = upload_model.upload_board_numbers(frames)
    total = len(df)
    left = int(df["Attrition"].sum())
    share = left / total * 100 if total else 0.0
    labels = _department_labels(df)
    by_dept = (
        pd.DataFrame({"Department": labels,
                      "left": (df["Attrition"] == 1)
                      .astype(int)})
        .groupby("Department")["left"].sum()
        .sort_values(ascending=False))
    top_dept = str(by_dept.index[0]) if len(by_dept) else ""
    top_left = int(by_dept.iloc[0]) if len(by_dept) else 0
    top_sub = df[(labels == top_dept).to_numpy()]
    return (
        f"**This file holds {total:,} people, and "
        f"{left:,} have left ({share:.1f}% of "
        f"everyone in the file — the people who "
        f"left divided by everyone in the file), "
        f"costing about ${n['total_cost']:,.0f} in "
        f"replacement costs.**\n\n"
        + _years_text(df) + "\n\n"
        + _split_text(df) + "\n\n"
        f"Those counts come straight from the "
        f"file, one row per person, from "
        f"{_columns_text(df)}. The cost is priced "
        f"at one year's salary for each person who "
        f"left, from the Monthly pay column — that "
        f"one year's salary is a guess, labelled "
        f"as one.\n\n"
        f"The department with the most leavers is "
        f"{top_dept}, with {top_left:,} people "
        f"gone, worked out from the Department and "
        f"Left columns. "
        + _split_sentence(top_sub, len(top_sub),
                          where=f" in {top_dept}")
        + "\n\n"
        + _counts_only_line(df))


# ---------------------------------------------------------------------------
# Name resolution (fuzzy, plain about failure)
# ---------------------------------------------------------------------------

_DEPT_STOP_TOKENS = {"and", "of", "the"}


def _norm(text: str) -> str:
    """Lowercase, punctuation-free, single-spaced text for matching."""
    t = str(text).lower().replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


def _fuzzy_token_in(token: str, q_tokens: set[str]) -> bool:
    """True when ``token`` appears in the question, exactly or with
    a small misspelling ("enginering" for "engineering")."""
    if token in q_tokens:
        return True
    return bool(difflib.get_close_matches(
        token, sorted(q_tokens), n=1, cutoff=0.85))


def department_names(df: pd.DataFrame) -> list[str]:
    """Every department name in this company, alphabetical."""
    return sorted(set(_department_labels(df).astype(str)))


def resolve_department(question: str,
                       df: pd.DataFrame) -> tuple[str | None, list[str]]:
    """Match a department named in ``question``.

    Returns ``(name, [])`` on a match — exact, partial ("Customer
    Success" for Customer Success & Support), or misspelled — and
    ``(None, suggestions)`` with the closest real names otherwise.
    """
    qn = _norm(question)
    q_tokens = set(qn.split())
    names = department_names(df)
    for name in names:
        if _norm(name) in qn:
            return name, []
    scored: list[tuple[float, str]] = []
    for name in names:
        dtoks = [t for t in _norm(name).split()
                 if t not in _DEPT_STOP_TOKENS]
        if not dtoks:
            continue
        hits = sum(1 for t in dtoks if _fuzzy_token_in(t, q_tokens))
        score = hits / len(dtoks)
        scored.append((score, name))
        if (hits >= 2 and score >= 0.6) or score == 1.0:
            return name, []
    scored.sort(key=lambda s: (-s[0], s[1]))
    suggestions = [name for score, name in scored if score > 0][:3]
    if not suggestions:
        close = difflib.get_close_matches(
            qn, [_norm(n) for n in names], n=3, cutoff=0.4)
        by_norm = {_norm(n): n for n in names}
        suggestions = [by_norm[c] for c in close]
    return None, suggestions


def resolve_employee(question: str,
                     df: pd.DataFrame) -> tuple[int | None, list[str]]:
    """Match an employee named in ``question`` to their row index.

    Full names match exactly, by tokens, or through a small
    misspelling of every name token; a single first or last name
    matches only when it belongs to exactly one person. Returns
    ``(row_index, [])`` or ``(None, closest_names)``.

    Only people still at the company resolve (Dec 9 fix round,
    E1): person-level surfaces cover current employees, so a
    name belonging to someone who has left gets the plain
    can't-find answer, with the closest current names offered.
    """
    qn = _norm(question)
    q_tokens = qn.split()
    q_set = set(q_tokens)
    names = df.loc[df["Attrition"] == 0, "Name"].astype(str)
    normed = {int(i): _norm(n) for i, n in names.items()}
    for i, nn in normed.items():
        toks = nn.split()
        if nn and (nn in qn or all(t in q_set for t in toks)):
            return i, []
    for i, nn in normed.items():
        toks = nn.split()
        if toks and all(_fuzzy_token_in(t, q_set) for t in toks):
            return i, []
    # A single name token, only when it identifies one person —
    # and never when the question gave a full two-token name
    # that matched nobody: "Tell me about Dmitri Vaughn" must
    # not resolve to a different Vaughn who happens to still
    # work here.
    _tail_tokens = _norm(_name_tail(question)).split()
    if len(_tail_tokens) < 2:
        for pos, field in ((-1, "last"), (0, "first")):
            owners: dict[str, list[int]] = {}
            for i, nn in normed.items():
                toks = nn.split()
                if toks:
                    owners.setdefault(toks[pos], []).append(i)
            for token in q_tokens:
                if token in owners and len(owners[token]) == 1:
                    return owners[token][0], []
    tail = _name_tail(question)
    by_norm = {nn: int(i) for i, nn in normed.items()}
    close = difflib.get_close_matches(
        _norm(tail), list(by_norm.keys()), n=3, cutoff=0.45)
    suggestions = [str(names.loc[by_norm[c]]) for c in close]
    return None, suggestions


def _name_tail(question: str) -> str:
    """The name-ish tail of a "tell me about X" / "who is X" question,
    used for the not-found message and its closest-name offers."""
    m = re.search(r"(?:tell me about|who is|about)\s+(.+?)\s*\??$",
                  str(question), re.IGNORECASE)
    return m.group(1) if m else str(question)


# ---------------------------------------------------------------------------
# Suggested questions (the chips)
# ---------------------------------------------------------------------------

def suggested_questions(frames: dict, role: str) -> list[str]:
    """The tappable starter questions for this company and role.

    Built from the company's own data — its biggest-money
    department and its highest-risk person — so a chip
    always asks about something real here.
    """
    df, risk = frames["df"], frames["risk"]
    top_dept = skyline_data(df, risk)[0]["name"]
    questions = [f"Why is {top_dept} losing people?"]
    if _full_view(role):
        # The riskiest person still here (E1) — the chip must
        # never name someone who has already left.
        current = risk[risk["Attrition"] == 0]
        top_id = int(current["AttritionProb1Yr"].idxmax())
        questions.append("Who needs attention first?")
        questions.append(
            f"Tell me about {df.loc[top_id, 'Name']}")
    else:
        questions.append("Which departments need attention first?")
    questions += [
        "Is it getting better or worse?",
        "What if we fix the managers whose people left the most?",
        "What does people leaving cost us?",
        "Is the prediction fair?",
        "What did the people who left have in common?",
    ]
    return questions


def _fallback(frames: dict, role: str) -> str:
    chips = "\n".join(
        f"- {q}" for q in suggested_questions(frames, role))
    return f"{FALLBACK_OPENING}\n\n{chips}"


# ---------------------------------------------------------------------------
# Answer builders — one per question family, all from the app's
# own data paths
# ---------------------------------------------------------------------------

def _dept_checks(df: pd.DataFrame, sub: pd.DataFrame) -> list:
    """The department-answer reason checks: (phrase,
    department value, company value) for each fact BOTH
    frames carry — an uploaded file may have no Manager
    column or no overtime column, and a check is only
    run when its column exists. Each phrase states its
    threshold; the percentages are shares of everyone
    in the department and everyone in the company."""
    checks = []
    if "ManagerLeaveRate" in df and "ManagerTeamSize" in df:
        def _mgr_pct(frame):
            big = frame["ManagerTeamSize"] - 1 >= 5
            return float((big & (frame["ManagerLeaveRate"] >= 0.25)).mean()) * 100
        checks.append((
            "have a manager who had already lost at "
            "least 25% of their other people"
            + _vol(df)
            + " (shown only where the manager has "
            "at least 5 other people)",
            _mgr_pct(sub), _mgr_pct(df)))
    if "BenefitsCost" in df:
        checks.append((
            "have a benefits package worth $7,800 a "
            "year or less, from the Benefits cost "
            "column",
            float((sub["BenefitsCost"] <= 7800).mean()) * 100,
            float((df["BenefitsCost"] <= 7800).mean()) * 100))
    checks.append((
        "are paid a salary below typical pay "
        + _typical_where(df)
        + " (typical pay is the middle salary among "
        "the " + _typical_group(df) + " in the file)",
        float((sub["CompaRatio"] < 1.0).mean()) * 100,
        float((df["CompaRatio"] < 1.0).mean()) * 100))
    return checks


def _dept_reason_text(df: pd.DataFrame,
                      sub: pd.DataFrame) -> str:
    """The reasons sentence for a department answer —
    shared by the Python answer and the fact pack, so
    the widget quotes the same words. Thresholds are in
    each phrase; the denominator is stated."""
    reasons = []
    for phrase, dept_v, comp_v in _dept_checks(df, sub):
        if dept_v - comp_v >= 2.0:
            reasons.append((dept_v - comp_v,
                            f"more of its people {phrase} — "
                            f"{dept_v:.0f}% against "
                            f"{comp_v:.0f}% across the "
                            f"company"))
    reasons.sort(key=lambda d: -d[0])
    denominator = (
        "Each of those percentages is the people "
        "it describes divided by everyone in the "
        "department, against the same share of "
        "everyone in the company — people still "
        "here and people who left both included.")
    if reasons:
        return ("In its numbers, " + "; ".join(
            r[1] for r in reasons[:3]) + ".\n\n"
            + denominator)
    return (
        "No single reason stands out against the "
        "company as a whole — its leaving is spread "
        "across the same reasons as everywhere "
        "else.\n\n" + denominator)


def _dept_answer(frames: dict, dept_name: str) -> str:
    """(a) Why is this department losing people / at risk?"""
    df, risk = frames["df"], frames["risk"]
    vol = _vol(df)
    labels = _department_labels(df)
    mask = (labels == dept_name).to_numpy()
    sub, sub_risk = df[mask], risk[mask]
    n = len(sub)
    left = int(sub["Attrition"].sum())
    pct = left / n * 100 if n else 0.0
    company_pct = float(df["Attrition"].mean()) * 100
    money = {d["name"]: d["dollars"]
             for d in skyline_data(df, risk)}[dept_name]
    expected = float(sub_risk.loc[sub["Attrition"] == 0, "AttritionProb1Yr"].sum())
    if pct > company_pct + 0.5:
        rel = "losing people faster than the company as a whole"
    elif pct < company_pct - 0.5:
        rel = "losing people more slowly than the company as a whole"
    else:
        rel = "losing people at about the company rate"
    return (
        f"**{dept_name} is {rel}.**\n\n"
        f"It has lost {left} of its {n} people — "
        f"{pct:.1f}%, against {company_pct:.1f}% "
        f"across the company. Those percentages "
        f"count everyone who left: the people "
        f"marked as left in the Left column, "
        f"divided by everyone in the department, "
        f"and the leavers included are the people "
        f"who left {_period_phrase(df)}.\n\n"
        + _split_sentence(sub, n) + "\n\n"
        f"About {expected:.0f} more people there "
        f"are expected to leave{vol} in the next "
        f"12 months — that adds up the chance of "
        f"leaving{vol} of everyone still there — "
        f"putting about **${money:,.0f}** of "
        f"replacement cost at risk, which weights "
        f"each person's chance by their yearly "
        f"salary at one year's salary per person "
        f"who leaves, a guess labelled as one.\n\n"
        f"That is what the money looks like "
        f"{FORECAST_ASSUMPTION}\n\n"
        + _dept_reason_text(df, sub)
    )


def _active_board_numbers(frames: dict) -> dict:
    """board_numbers for the active dataset: an upload dataset
    carries its own version (the full board_numbers reads
    columns a people file never carries)."""
    if frames.get("upload_mode"):
        return upload_model.upload_board_numbers(frames)
    return board_numbers(frames["df"], frames["risk"])


def _attention_answer(frames: dict, role: str) -> str:
    """(b) Who / what needs attention first?"""
    df, risk = frames["df"], frames["risk"]
    vol = _vol(df)
    if not _full_view(role):
        n = _active_board_numbers(frames)
        labels = _department_labels(df)
        high = ((risk["RiskTier"] == "High Risk")
                & (risk["Attrition"] == 0)).to_numpy()
        lines = [ROLE_RESTRICTION_LINE,
                 "**At department level, attention "
                 "belongs here first** — ranked by "
                 "replacement money at risk over the "
                 "next 12 months, which weights each "
                 "person still here's chance of "
                 "leaving" + vol + " within a year by "
                 "their yearly salary at one year's "
                 "salary per person who leaves, a "
                 "guess labelled as one.\n\n"
                 "The High Risk count is the people "
                 "still here whose chance of leaving"
                 + vol + " within a year is above "
                 "35%.\n\n"
                 "That is what the money looks like "
                 + FORECAST_ASSUMPTION]
        for dept_name, money in n["top_risk_departments"].items():
            count = int((high & (labels == dept_name).to_numpy()).sum())
            lines.append(
                f"- **{dept_name}** — ${float(money):,.0f} of "
                f"replacement money at risk over the "
                f"next 12 months, {count} "
                f"{'person' if count == 1 else 'people'} in the "
                f"High Risk group.")
        return lines[0] + "\n\n" + "\n".join(lines[1:])
    current = risk[risk["Attrition"] == 0]
    top = current.sort_values(
        "AttritionProb1Yr", ascending=False).head(5)
    lines = ["**Start with the people at the top of "
             "the risk list** — the highest chance of "
             "leaving" + vol + " within a year, among "
             "people still here.\n\n"
             "Each chance is worked out from their "
             "row in the file, matched against the "
             "patterns of everyone who left"
             + vol + " and everyone who stayed. "
             "Applying a pattern to one person is an "
             "assumption, not a known reason they "
             "will leave. High Risk means a chance "
             "above 35% within a year.\n\n"
             "That is what the money looks like "
             + FORECAST_ASSUMPTION]
    for emp_id, row in top.iterrows():
        lines.append(
            f"- **{df.loc[emp_id, 'Name']}** "
            f"(#{int(emp_id):04d}) — "
            f"{decode_onehot(df.loc[emp_id], 'Department')}: "
            f"{float(row['AttritionProb1Yr']) * 100:.1f}% chance "
            f"of leaving{vol} within a year, "
            f"{row['RiskTier']}.")
    return lines[0] + "\n\n" + "\n".join(lines[1:])


def _plain_fix_label(label: str, df: pd.DataFrame) -> str:
    """A single-change label in this file's terms:
    typical pay where the file actually works it out,
    and the richest benefits package named by value."""
    out = str(label)
    if "JobLevel" not in df.columns:
        out = out.replace(
            "typical pay for their job level",
            "typical pay in their department")
    out = out.replace(
        "already the richest in the file",
        "already worth $19,500 a year or more")
    return out


def _employee_parts(frames: dict, models: dict, emp_id: int) -> dict:
    """The pieces of a person answer, structured.

    Shared by :func:`_employee_answer` (which renders them as
    prose) and :func:`build_fact_pack` (which ships them to the
    chat widget), so the two can never quote different figures
    for the same person.
    """
    df, risk = frames["df"], frames["risk"]
    emp_row = df.loc[emp_id]
    emp_risk = risk.loc[emp_id]
    shap_series = _compute_shap(
        models, frames["X_full"], emp_id, str(frames["tenant"]["id"]))
    push, hold = panel_reasons(group_shap_reasons(shap_series, emp_row))
    result = cox_person_fix(frames, models, emp_id)
    for _row in result["rows"]:
        _row["fix"] = _plain_fix_label(_row["fix"], df)
    if result["rows"]:
        best = result["rows"][0]
        fix_line = (
            f"Best first fix: **{best['fix']}** — their chance "
            f"of leaving{_vol(df)} within a year is "
            f"{best['before'] * 100:.1f}% now and "
            f"{best['after'] * 100:.1f}% after that one change. "
            f"That after figure is the same person with just "
            f"that one fact changed and the percentage worked "
            f"out again.")
    else:
        fix_line = (
            "None of the single changes checked here applies to "
            "this person.")
    job_role = decode_onehot(emp_row, "JobRole")
    # The manager count in plain numbers (Dec 10 evening
    # round, item 18): "10 of their manager's 13 other
    # people left voluntarily (77%)" — worked out from the
    # Manager and How they left columns, only when there
    # are enough other people to count. Empty when the
    # file carries no Manager column.
    manager_count_text = ""
    if "ManagerLeaveRate" in emp_row.index:
        try:
            others = int(emp_row.get("ManagerTeamSize", 0) or 0) - 1
        except (TypeError, ValueError):
            others = 0
        if others >= 5:
            rate = float(emp_row["ManagerLeaveRate"])
            gone = int(round(rate * others))
            manager_count_text = (
                f"{gone} of their manager's {others} other "
                f"people left{_vol(df)} ({rate * 100:.0f}%)")
    return {
        "name": str(emp_row["Name"]),
        "id": int(emp_id),
        "department": decode_onehot(emp_row, "Department"),
        # "—" when the data has no job-role column (an uploaded
        # file): the renderers then name the department only.
        "job_role": "" if job_role == "—" else job_role,
        "tier": str(emp_risk["RiskTier"]),
        "prob_pct": float(emp_risk["AttritionProb1Yr"]) * 100,
        "left": bool(int(emp_risk["Attrition"])),
        "push_labels": [str(r.label)
                        for r in push.head(3).itertuples()],
        "manager_count_text": manager_count_text,
        "fix_line": fix_line,
    }


def _employee_answer(frames: dict, models: dict, emp_id: int) -> str:
    """(c) Tell me about one employee (HR only — gated by caller)."""
    df = frames["df"]
    vol = _vol(df)
    p = _employee_parts(frames, models, emp_id)
    status = ("has already left the company" if p["left"]
              else "is still here")
    place = (f"{p['department']}, {p['job_role']}"
             if p["job_role"] else p["department"])
    lines = [
        f"**{p['name']}** (#{p['id']:04d}) — "
        f"{place}. "
        f"{p['tier']}: a {p['prob_pct']:.1f}% chance of leaving{vol} "
        f"within a year, and this person {status}."
        + (" High Risk means a chance above 35% "
           "within a year."
           if p["tier"] == "High Risk" else "")
    ]
    lines.append(_chance_how_line(frames))
    if p["push_labels"]:
        lines.append(
            "What's pushing them out, from their row in "
            "the file: "
            + "; ".join(p["push_labels"]) + ".")
        if p.get("manager_count_text") and any(
                "manager" in label.lower()
                for label in p["push_labels"]):
            lines.append(
                "The manager number worked out: "
                + p["manager_count_text"]
                + ". That is worked out from the Manager"
                + (" and How they left columns"
                   if _has_how(df) else " and Left columns")
                + " in the file — it means this "
                "manager has already lost several "
                "people, which is why it pushes this "
                "person's chance up.")
    else:
        lines.append("No strong push toward leaving stands "
                     "out in their row in the file.")
    lines.append(_stay_research_line())
    lines.append(p["fix_line"])
    return "\n\n".join(lines)


def _stay_factors() -> list[str]:
    """The "Why employees stay" factors for the chat.

    Monthly pay / salary is NOT a stay factor (Dec 10
    evening round, item 4): salary sits on the leaving
    side. Filtered here as well as in reasons.STAY_RESEARCH
    so the chat can never quote it on the stay side.
    Work-life balance stays on both sides."""
    return [f for f in STAY_FACTORS
            if "monthly pay" not in f.lower()
            and f.strip().lower() != "salary"]


def _stay_research_line() -> str:
    """The chat's "Why employees stay" line: the research
    block's short form, framed as published research about
    people generally — never this company's numbers."""
    return (
        "Why employees stay — published research says "
        "people stay for: " + "; ".join(_stay_factors())
        + ". That is research about people generally, not "
        "numbers from this file.")


def _plain_direction_line(line: str | None) -> str | None:
    """The board's direction line with "turnover" said
    plainly, in the chat layer — the board's own string
    is not this file's to change."""
    if not line:
        return line
    return (line
            .replace("Turnover **rose**",
                     "The percentage who left **rose**")
            .replace("Turnover **fell**",
                     "The percentage who left **fell**")
            .replace("Turnover **held steady**",
                     "The percentage who left **held "
                     "steady**")
            .replace("turnover", "the percentage who left"))


def _changed_answer(frames: dict) -> str:
    """(d) What changed / is it getting better or worse?"""
    df = frames["df"]
    if frames.get("upload_mode") and not (
            df["ExitYear"].notna() & (df["Attrition"] == 1)).any():
        return (
            "This file doesn't include the year "
            "people left, so I can't say whether "
            "the numbers rose or fell over time — "
            "the pages show the file's totals.\n\n"
            + _years_text(df))
    trend = yearly_turnover(df)
    first = trend.iloc[0]
    last = trend.iloc[-1]
    if float(last["Turnover"]) - float(first["Turnover"]) > 0.5:
        direction = "risen"
    elif float(first["Turnover"]) - float(last["Turnover"]) > 0.5:
        direction = "fallen"
    else:
        direction = "stayed much the same"
    head = (
        f"**Across {int(first['Year'])}–"
        f"{int(last['Year'])}, the percentage who "
        f"left has {direction}** — from "
        f"{float(first['Turnover']):.1f}% in "
        f"{int(first['Year'])} to "
        f"{float(last['Turnover']):.1f}% in "
        f"{int(last['Year'])}.\n\n"
        f"Each year's percentage counts everyone "
        f"who left that year: the people whose "
        f"Year left column says that year, divided "
        f"by everyone employed during that year."
    )
    changed = what_changed(df)
    parts = [head,
             _plain_direction_line(changed["direction_line"])]
    for line in (changed["rise_line"], changed["fall_line"]):
        if line:
            parts.append(_plain_direction_line(line))
    return "\n\n".join(x for x in parts if x)


# --- (e) What-if questions, scored with the Best-Fix machinery ---

_LEVER_KEYWORDS = [
    ("early", ("first two years", "early support",
               "onboarding", "new starter",
               "new joiner")),
    ("manager", ("manager",)),
    ("benefits", ("benefit",)),
    ("pay", ("pay", "salary")),
    ("overtime", ("overtime",)),
]

_LEVER_GROUP_TEXT = {
    "manager": "everyone still here whose manager had already lost many people",
    "benefits": "everyone still here whose benefits package is worth less than $19,500 a year",
    "pay": "everyone still here paid a salary below typical pay",
    "overtime": "everyone still here who works regular overtime",
    "early": "everyone still here in their first two years at the company",
}

_LEVER_CHANGE_TEXT = {
    "manager": ("moved to a manager who does not micromanage, "
                "shows appreciation, and takes an interest in "
                "their team and how everyone is doing"),
    "benefits": ("given better benefits — a richer package "
                 "worth more dollars a year"),
    "pay": "given a salary increase up to typical pay",
    "overtime": "taken off regular overtime",
    "early": "given onboarding and early support",
}

_LEVER_NOT_APPLICABLE = {
    "pay": "their salary is already at or above typical pay",
    "benefits": "their benefits package is already worth $19,500 a year or more",
    "overtime": "they do not work regular overtime",
    "manager": "their manager's people already stay, or the team is too small to count",
    "early": "they are not in their first two years",
}


def _lever_group_text(lever: str, df: pd.DataFrame) -> str:
    if lever == "pay":
        return ("everyone still here paid a salary "
                "below typical pay " + _typical_where(df))
    return _LEVER_GROUP_TEXT[lever]


def _lever_change_text(lever: str, df: pd.DataFrame) -> str:
    if lever == "pay":
        return ("given a salary increase up to typical "
                "pay " + _typical_where(df)
                + " (the middle salary among the "
                + _typical_group(df) + " in the file)")
    return _LEVER_CHANGE_TEXT[lever]


def _lever_threshold_text(lever: str,
                          df: pd.DataFrame) -> str:
    """The threshold the change is tested at, and any
    guess it rests on, in plain words."""
    vol = _vol(df)
    if lever == "manager":
        target = stronger_manager_rate(df)
        return (
            "The manager figure it is tested at is "
            "the stronger-manager rate: the top of "
            "the lowest quarter (the lower quartile) "
            "of the manager leaving rates "
            "for people whose manager has at least 5 "
            f"other people — {target * 100:.0f}% of "
            "their other people left" + vol + ". "
            "Calling that a manager who does not "
            "micromanage or shows appreciation is an "
            "assumption: the file cannot see "
            "micromanaging or appreciation, only how "
            "many of a manager's other people left"
            + vol + ".")
    if lever == "benefits":
        return (
            "Each package is tested at the next of "
            "these values: $7,800, $14,200, $15,600 "
            "or $19,500 a year. The Benefits cost "
            "column carries only what each package "
            "is worth in dollars a year, not what "
            "the cover includes.")
    if lever == "pay":
        return (
            "Typical pay is the middle salary among "
            "the " + _typical_group(df) + " in the "
            "file, from the Monthly pay column"
            + ("." if "JobLevel" in df.columns else
               " — this file has no Job level column, "
               "so typical pay is worked out within "
               "each department."))
    if lever == "overtime":
        return (
            "Regular overtime comes from the Works "
            "overtime column in the file; the test "
            "takes it away and changes nothing else.")
    if lever == "early":
        return (
            "There is no single column to change "
            "for early support, so this rests on a "
            "guess, labelled as one: support cuts "
            "those people's chance of leaving" + vol
            + " by 20%, the starting guess on the "
            "What we can do to save it page, where "
            "you can move it. The number of people "
            "it touches comes from the Years at "
            "company column and does not move with "
            "the guess.")
    return ""


def _detect_lever(qn: str) -> str | None:
    """The lever a what-if question names, by earliest mention."""
    best, best_pos = None, None
    for lever, keywords in _LEVER_KEYWORDS:
        for kw in keywords:
            pos = qn.find(kw)
            if pos >= 0 and (best_pos is None or pos < best_pos):
                best, best_pos = lever, pos
    return best


def _company_lever_effect(frames: dict, models: dict,
                          lever: str) -> dict | None:
    """The same lever figures the What we can do to save it
    page shows: people still here worked out again with one fact
    changed, on the one-year chance. Chat and page can never
    quote different numbers for the same lever."""
    from .roi import lever_figures
    for row in lever_figures(frames, models)["levers"]:
        if row["key"] == lever:
            return {"people": row["people"],
                    "avoided": row["fewer_leavers"],
                    "dollars": row["dollars"]}
    return None


def _looks_like_name(tail: str) -> bool:
    """True when the tail of a "tell me about X" question reads as
    a person's name (a capitalised word) rather than a topic
    ("who is at risk" is not asking about a person)."""
    return any(w[:1].isupper() for w in str(tail).split())


def _what_if_answer(frames: dict, models: dict, role: str,
                    question: str, qn: str) -> str:
    df = frames["df"]
    vol = _vol(df)
    lever = _detect_lever(qn)
    emp_id, _ = resolve_employee(question, df)
    if emp_id is not None and _norm(
            str(df.loc[emp_id, "Name"])) not in qn:
        emp_id = None
    if emp_id is not None and lever != "early":
        if not _full_view(role):
            return (
                ROLE_RESTRICTION_LINE + " I can answer that kind "
                "of question for a whole group instead — try "
                "\"What if we fix the managers whose people left the most?\"")
        return _person_what_if(frames, models, emp_id, lever)
    lever = lever or "manager"
    effect = _company_lever_effect(frames, models, lever)
    if effect is None:
        return (
            "That change doesn't apply to anyone "
            "still here in this file, so there is no "
            "figure to quote for it.\n\n"
            "The columns this file carries are "
            + _columns_text(df) + ".")
    avoided = effect["avoided"]
    if avoided >= 0:
        outcome = (f"about **{avoided:.0f} fewer people "
                   f"leaving{vol}** over the next 12 "
                   f"months, worth about "
                   f"**${effect['dollars']:,.0f}** in "
                   f"replacement costs avoided")
    else:
        outcome = (f"about **{abs(avoided):.0f} more "
                   f"people leaving{vol}** over the "
                   f"next 12 months, adding about "
                   f"**${abs(effect['dollars']):,.0f}** "
                   f"in replacement costs")
    if lever == "early":
        how = (
            "How that is worked out: the people "
            "still here in their first two years "
            "are worked out from the Years at company "
            "column, and their chances of leaving"
            + vol + " within a year are added up "
            "and cut by the guessed 20%. Weighting "
            "each person's cut in chance by their "
            "yearly salary gives the dollars.")
    else:
        how = (
            "How that is worked out: each of those "
            "real people still here has just that "
            "one thing in their row in the file "
            "changed and their chance of leaving"
            + vol + " within a year worked out "
            "again. The drops in chance add up to "
            "the fewer leavers, and weighting each "
            "drop by that person's yearly salary "
            "gives the dollars.")
    return (
        f"If {_lever_group_text(lever, df)} "
        f"({effect['people']:,} people) were "
        f"{_lever_change_text(lever, df)}, expect "
        f"{outcome}.\n\n"
        + how + "\n\n"
        + _lever_threshold_text(lever, df) + "\n\n"
        f"The dollars price replacing each person "
        f"at one year's salary, which is a guess, "
        f"labelled as one, and they do not "
        f"subtract what the change itself would "
        f"cost. That is what the money looks like "
        f"{FORECAST_ASSUMPTION}"
    )


def _person_what_if(frames: dict, models: dict, emp_id: int,
                    lever: str | None) -> str:
    df = frames["df"]
    vol = _vol(df)
    emp_row = df.loc[emp_id]
    name = str(emp_row["Name"])
    result = cox_person_fix(frames, models, emp_id)
    for _row in result["rows"]:
        _row["fix"] = _plain_fix_label(_row["fix"], df)
    if not result["rows"]:
        return (f"None of the single changes checked here applies "
                f"to {name}.")
    emp2 = emp_row.copy()
    emp2["_manager_target"] = stronger_manager_rate(df)
    labels = {k: _plain_fix_label(v, df)
              for k, v in applicable_levers(emp2)}
    if lever is None:
        best = result["rows"][0]
        return (
            f"For {name}, the single change that would help most "
            f"is: **{best['fix']}** — their chance of leaving"
            f"{vol} within a year would move from "
            f"{best['before'] * 100:.1f}% to "
            f"{best['after'] * 100:.1f}%.\n\n"
            f"The after figure is the same person with just "
            f"that one fact changed and the percentage worked "
            f"out again. Applying the pattern to one "
            f"person is an assumption, not a known reason.")
    if lever not in labels:
        return (f"That change doesn't apply to {name}: "
                f"{_LEVER_NOT_APPLICABLE[lever]}"
                + (f" {_typical_where(df)}" if lever == "pay" else "")
                + ".")
    row = next(r for r in result["rows"]
               if r["fix"] == labels[lever])
    return (
        f'For {name}, "{labels[lever].lower()}" would move '
        f"their chance of leaving{vol} within a year from "
        f"{row['before'] * 100:.1f}% to "
        f"{row['after'] * 100:.1f}%.\n\n"
        f"The after figure is the same person with just "
        f"that one fact changed and the percentage worked "
        f"out again. "
        + _lever_threshold_text(lever, df)
        + f"\n\nThe single change that would help them "
        f'most is "{result["rows"][0]["fix"]}".'
    )


def _totals_sentence(frames: dict, n: dict) -> str:
    """The leaver totals, each year first and then all
    the years together with the span named, with the
    voluntary/involuntary split only where the file
    says how people left, and blank answers included."""
    df = frames["df"]
    return (
        f"{n['n_leavers']:,} people have left.\n\n"
        + _years_text(df) + "\n\n"
        + _split_text(df))


def _cost_answer(frames: dict) -> str:
    """(f) What does people leaving cost / what is at risk?"""
    df = frames["df"]
    vol = _vol(df)
    n = _active_board_numbers(frames)
    return (
        f"**People who left have cost about "
        f"${n['total_cost']:,.0f} in replacement "
        f"costs.**\n\n"
        f"{_totals_sentence(frames, n)}\n\n"
        f"That cost counts everyone who left and "
        f"is priced at one year's salary for each "
        f"person who left, from the Monthly pay "
        f"column in the file. That one year's "
        f"salary is a guess, labelled as one.\n\n"
        f"Looking ahead, about "
        f"{n['forecast_leavers']:.0f} people still "
        f"here are expected to leave{vol} in the "
        f"next 12 months — that adds up the chance "
        f"of leaving{vol} of everyone still here — "
        f"putting about "
        f"**${n['dollars_at_risk']:,.0f}** of "
        f"replacement cost at risk, which weights "
        f"each person's chance by their yearly "
        f"salary at that same one-year's-salary "
        f"guess.\n\n"
        f"That is what the money looks like "
        f"{FORECAST_ASSUMPTION}"
    )


def _plain_char_name(label: str) -> str:
    """A grouping's plain name for rendering. The scorecard's
    internal column heading never renders."""
    return {"Gender": "gender", "Age group": "age group",
            "Age bracket": "age group",
            "Race": "race"}.get(str(label), str(label).lower())


def _fairness_how_line() -> str:
    """What the audit runs on and what each check
    compares, in plain words, with the pass/flag
    limits and the accuracy scale."""
    return (
        "How it works: gender, age and race come "
        "from the Gender, Age and Race columns in "
        "the file, when the file has them. For "
        "each one the file carries, the audit "
        "runs three checks on the prediction.\n\n"
        "Equal treatment compares the groups' "
        "average chances of leaving — it flags "
        "if the highest group's average is more "
        f"than {DISPARITY_FLAG:.2f} times the "
        "lowest group's.\n\n"
        "Predictions match reality compares, "
        "inside each risk group, the average "
        "chance the app gave with how many "
        "people actually left — it flags if "
        "those differ by more than "
        f"{CALIBRATION_GAP_FLAG_PP:.0f} "
        "percentage points for any group.\n\n"
        "Equal accuracy checks the prediction "
        "puts people in the right order by risk "
        "equally well in every group. That "
        "accuracy score is on a scale where 0.5 "
        "is guessing and 1.0 is perfect; the "
        "check flags if the scores differ by "
        f"more than {C_INDEX_GAP_FLAG:.2f} "
        "between groups.\n\n"
        "A flag is a prompt for a person to look "
        "closely, not proof of unfairness.")


def _fairness_chars_text(rows: list[dict]) -> str:
    """The audited groupings as a plain list — "gender, age
    group and race" when all three are audited (the built-in
    frames), only the ones present for an uploaded file
    that carries fewer."""
    names = [_plain_char_name(row["Group checked"])
             for row in rows]
    if len(names) > 1:
        return ", ".join(names[:-1]) + f" and {names[-1]}"
    return names[0] if names else ""


def _fairness_answer(frames: dict) -> str:
    """(g) Is the prediction fair? — the audit
    scorecard in plain words, split into pieces."""
    rows = audit_summary_rows(frames["risk"])
    if not rows:
        return (
            "This file doesn't include gender, age "
            "or race columns, so the fairness "
            "checks aren't run — there are no "
            "groups to check the prediction "
            "against.\n\n"
            "Gender, age and race are never used "
            "as reasons for a person's chance of "
            "leaving.")
    total = len(_CHECK_NAMES) * len(rows)
    flagged = [
        (_plain_char_name(row["Group checked"]), plain)
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "Flag"
    ]
    not_checked = sum(
        1 for row in rows for column, _plain in _CHECK_NAMES
        if row[column] == "Not checked")
    passed = total - len(flagged) - not_checked
    head = (
        f"**Of the {total - not_checked} fairness checks "
        f"that could run — three each for "
        f"{_fairness_chars_text(rows)} — {passed} pass and "
        f"{len(flagged)} are flagged.**"
        + (f" {not_checked} checks could not run: too few "
           "people, or only one group in the file."
           if not_checked else ""))
    tail = (
        "Gender, age and race are never used as "
        "reasons for a person's chance of leaving "
        "— they are only checked, here and on the "
        "Fairness Audit page, where every check "
        "is shown group by group.")
    if not flagged:
        middle = (
            "No check is flagged: every check that "
            "could run sits inside this page's flag "
            "lines. That is not proof the predictions "
            "are fair — it means nothing crossed the "
            "line where someone should look closer.")
    else:
        listing = "; ".join(
            f"{plain} (for {char})" for char, plain in flagged)
        middle = (
            f"The flags are on: {listing}. A flag "
            "marks where the numbers should not be "
            "trusted group by group until someone "
            "has looked closely.")
    return "\n\n".join(
        [head, middle, _fairness_how_line(), tail])


def _pay_answer(frames: dict) -> str:
    df = frames["df"]
    numbers = pay_fix_numbers(df)
    return (
        f"**{numbers['people']:,} people still here "
        f"are paid a salary below typical pay "
        f"{_typical_where(df)}.**\n\n"
        f"Typical pay is the middle salary of the "
        f"{_typical_group(df)} in the file"
        + ("" if "JobLevel" in df.columns else
           " — this file has no Job level column, "
           "so typical pay is worked out within "
           "each department")
        + f", and the count compares each person "
        f"still here's salary in the Monthly pay "
        f"column with that middle figure.\n\n"
        f"A salary below typical pay is one of "
        f"the things the people who left"
        f"{_vol(df)} had in common — salary is on "
        f"the leaving side.\n\n"
        f"{_statistics_line(frames)}"
        f"{_reasons_column_sentence(frames)}"
        f"\n\n{PAY_POINTER}")


def _stay_answer(frames: dict) -> str:
    """(j) How long do people stay / who leaves early?"""
    df = frames["df"]
    median_years = float(np.median(df["YearsAtCompany"]))
    leavers = df[df["Attrition"] == 1]
    total = len(leavers)
    first_year = int((leavers["YearsAtCompany"] == 0).sum())
    first_two = int((leavers["YearsAtCompany"] <= 1).sum())
    early = leavers[leavers["YearsAtCompany"] <= 1]
    early_split = _split_counts(early.assign(
        Attrition=1)) if len(early) else None
    early_line = (
        f"Of those {first_two:,} early leavers, "
        f"{early_split['voluntary']:,} left voluntarily "
        f"and {early_split['involuntary']:,} left "
        f"involuntarily, from the How they left "
        f"column.\n\n" if early_split else "")
    return (
        f"**The middle Years at company figure in "
        f"this file is {median_years:.1f} years.**\n\n"
        f"That is the middle (median) value of "
        f"the Years at company column for "
        f"everyone in the file — people still "
        f"here and people who left both included, "
        f"{_period_phrase(df)}.\n\n"
        f"Of the {total:,} people who left — "
        f"everyone who left, worked out from the "
        f"Left column — {first_two:,} "
        f"({first_two / total * 100:.0f}%) went "
        f"within their first two years, and "
        f"{first_year:,} "
        f"({first_year / total * 100:.0f}%) in "
        f"their first year alone, worked out from "
        f"the Years at company column.\n\n"
        f"{_split_text(df)}\n\n"
        + early_line
        + f"The first two years are where keeping "
        f"people is won or lost.\n\n"
        + _stay_research_line()
    )


_ONEHOT_FAMILY_NAMES = {
    "Department": "Department",
    "JobRole": "Job role",
    "BusinessTravel": "Business travel",
}


def _reason_name(key: str) -> str:
    if key == MANAGER_GROUP_KEY:
        return key
    if key in _REASON_LABELS:
        return _REASON_LABELS[key]
    return _ONEHOT_FAMILY_NAMES.get(key, key)


def _reasons_answer(frames: dict, models: dict) -> str:
    """(k) What the people who left had in common,
    company-wide — the grouped reasons list the People
    who left page chart draws, same order, same
    source."""
    df = frames["df"]
    importance = grouped_global_importance(frames, models, top_n=5)
    top = [(str(r.key), str(r.name))
           for r in importance.itertuples()]
    listing = ", ".join(
        f"{i}. {name}" for i, (_k, name) in enumerate(top, 1))
    closing = (
        "\n\nThe manager is the single biggest "
        "reason — people leave managers."
        if top and top[0][0] == MANAGER_GROUP_KEY else "")
    return (
        f"**The biggest things the people who left"
        f"{_vol(df)} had in common are: {listing}.**"
        f"{closing}\n\n"
        f"{_statistics_line(frames)}"
        f"{_reasons_column_sentence(frames)}\n\n"
        f"The list is worked out by comparing "
        f"everyone who left{_vol(df)} with "
        f"everyone who stayed and ranking the "
        f"columns this file carries — "
        f"{_chance_columns_text(df)} — by how "
        f"strongly each separated the leavers "
        f"from the stayers.\n\n"
        f"There are no ratings and no survey "
        f"scores behind these — every reason "
        f"comes from a column in the file. "
        f"Applying the pattern to one person is "
        f"an assumption, not a known reason that "
        f"person will leave."
    )


def _benefits_answer(frames: dict) -> str:
    df = frames["df"]
    if "BenefitsCost" in df:
        current = df[df["Attrition"] != 1]
        avg = float(current["BenefitsCost"].mean())
        values = sorted(
            float(v) for v in df["BenefitsCost"].dropna().unique())
        lowest = values[0] if values else 0.0
        low = int((current["BenefitsCost"] <= lowest).sum())
        values_text = ", ".join(f"${v:,.0f}" for v in values)
        return (
            f"**The Benefits cost column says what "
            f"each person's package is worth in "
            f"dollars a year** — no rating, and that "
            f"column does not say what the cover "
            f"includes.\n\n"
            f"People still here average "
            f"**${avg:,.0f}** a year, worked out from "
            f"that column, and {low:,} have the "
            f"lowest-value package (${lowest:,.0f} "
            f"a year). The package values in that "
            f"column are {values_text} a year.\n\n"
            f"Better benefits — a richer package "
            f"worth more dollars a year — is one of "
            f"the what-if changes, because a "
            f"low-value package is one of the things "
            f"the people who left{_vol(df)} had in "
            f"common.")
    return (
        "This file has no Benefits cost column, so "
        "better benefits cannot be tested from it.\n\n"
        "Add that column — what each person's "
        "package is worth in dollars a year — and "
        "the app can work it out from the file.")

# ---------------------------------------------------------------------------
# The answerer — intent patterns over the families above
# ---------------------------------------------------------------------------

_WHAT_IF_VERBS = ("fix", "improve", "raise", "stop",
                  "move", "change", "give", "support")


def answer_question(question: str, frames: dict, models: dict,
                    role: str) -> str:
    """Answer one typed question from this company's numbers.

    Pure routing + the family builders above: no Streamlit state,
    so the figures tests can run a whole battery through it. Every
    figure in every answer comes from the app's existing data
    paths; an unmatched question gets the honest fallback.
    """
    df = frames["df"]
    qn = _norm(question)
    if not qn:
        return _fallback(frames, role)
    q_tokens = set(qn.split())

    # Saving / quarters / where the data lives (Dec 11).
    if ({"save", "saved", "saving", "quarter", "quarters",
         "cloud", "stored", "storage"} & q_tokens
            or "where is" in qn and "file" in q_tokens
            or "where does" in qn):
        return SAVING_ANSWER

    # How-to questions about the app itself. These are
    # answered in every mode, including counts-only.
    howto = _howto_answers(frames)
    if ("what pages" in qn or "which pages" in qn
            or "pages are there" in qn
            or qn in ("pages", "the pages")
            or "how do i use" in qn
            or "how does this app work" in qn
            or "what can i ask" in qn):
        return howto["pages"]
    if ("upload" in qn or "drop in" in qn
            or "add my file" in qn
            or "add a file" in qn
            or "what file" in qn
            or "which columns" in qn
            or "what columns" in qn):
        return howto["uploading"]
    if ("export" in q_tokens or "download" in qn
            or "spreadsheet" in qn):
        return howto["export"]
    if ("high risk" in qn and ("mean" in qn
            or "what is" in qn or "what does" in qn)
            or qn == "high risk"):
        return howto["high_risk"]
    if ("typical pay" in qn and ("mean" in qn
            or "what is" in qn or "worked out" in qn
            or "how is" in qn)):
        return howto["typical_pay"]
    if ("how does the prediction" in qn
            or "how can it predict" in qn
            or "how does it predict" in qn
            or "how is the percentage worked out" in qn
            or "how is the chance worked out" in qn
            or "how does the model" in qn):
        return howto["prediction"]

    # A counts-only file: how-to and saving above still
    # answer; everything else gets the counts.
    if frames.get("counts_only"):
        return _counts_answer(frames)

    # (e) What-if — a lever plus an action (or an explicit "what if").
    lever = _detect_lever(qn)
    if lever is not None and ("what if" in qn or any(
            v in q_tokens for v in _WHAT_IF_VERBS)):
        return _what_if_answer(frames, models, role, question, qn)

    # (c) A named person: an explicit "tell me about / who is"
    # pattern, or a full name that appears in the question. A bare
    # single-token match (a surname that is also an ordinary word)
    # never routes here on its own.
    person_pattern = bool(re.search(
        r"tell me about|who is", str(question), re.IGNORECASE))
    emp_id, suggestions = resolve_employee(question, df)
    name_focused = emp_id is not None and _norm(
        str(df.loc[emp_id, "Name"])) in qn
    if person_pattern or name_focused:
        if not _full_view(role):
            top_dept = skyline_data(df, frames["risk"])[0]["name"]
            return (
                ROLE_RESTRICTION_LINE + " Ask me about a "
                "department instead — for example, \"Why is "
                f"{top_dept} losing people?\"")
        if emp_id is not None:
            return _employee_answer(frames, models, emp_id)
        tail = _name_tail(question)
        if _looks_like_name(tail):
            closest = (f" The closest names here are: "
                       f"{', '.join(suggestions)}."
                       if suggestions else "")
            return (
                f"I can't find anyone called {tail}."
                f"{closest}")
        # "Who is at risk?" and the like are not person questions —
        # fall through to the other families.

    # (b) Attention first.
    if "attention" in q_tokens:
        return _attention_answer(frames, role)

    # (d) What changed / better or worse.
    if ("better or worse" in qn or "changed" in q_tokens
            or "change" in q_tokens or "trend" in q_tokens
            or "getting better" in qn or "getting worse" in qn):
        return _changed_answer(frames)

    # (a) A named department — why it is losing people / at risk.
    # Checked before the topic families below: a department name
    # can contain a topic word ("Health, Safety & Environment"
    # contains "health"), and the department question is the one
    # being asked.
    dept_name, dept_suggestions = resolve_department(question, df)
    if dept_name is not None:
        return _dept_answer(frames, dept_name)
    if ("why is" in qn or "losing" in q_tokens
            or "department" in q_tokens):
        closest = (f" The closest departments here are: "
                   f"{', '.join(dept_suggestions)}."
                   if dept_suggestions else "")
        return (f"I can't find that department."
                f"{closest}")

    # (g) Fairness.
    if ("fair" in q_tokens or "bias" in q_tokens
            or "biased" in q_tokens or "gender" in q_tokens
            or "race" in q_tokens or "age" in q_tokens
            or "discriminat" in qn):
        return _fairness_answer(frames)

    # (l) Benefits (before pay: "benefits" questions are their own
    # family; the what-if form was already handled above).
    if "benefit" in qn or "coverage" in q_tokens or "health" in q_tokens:
        return _benefits_answer(frames)

    # (h) Pay.
    if ("pay" in q_tokens or "band" in q_tokens
            or "equity" in q_tokens or "salary" in q_tokens):
        return _pay_answer(frames)

    # Hiring/candidates are talent acquisition, not this app.
    if ("hir" in qn or "applicant" in qn or "candidate" in qn
            or "funnel" in q_tokens or "recruit" in qn):
        return ("That is talent acquisition — this app "
                "covers who left, who might leave next, and "
                "what that costs.")
    # (j) How long people stay / leaving early.
    if ("how long" in qn or "stay" in q_tokens or "early" in q_tokens
            or "tenure" in q_tokens or "first year" in qn
            or "first two years" in qn):
        return _stay_answer(frames)

    # (k) What the people who left had in common, company-wide.
    if ("reason" in qn or "why do people leave" in qn
            or "driver" in qn or "cause" in qn
            or "have in common" in qn or "who left" in qn):
        return _reasons_answer(frames, models)

    # (f) Cost / money at risk.
    if ("cost" in q_tokens or "at risk" in qn
            or "turnover cost" in qn):
        return _cost_answer(frames)

    return _fallback(frames, role)


# ---------------------------------------------------------------------------
# The fact pack (for the floating chat widget)
# ---------------------------------------------------------------------------
def build_fact_pack(frames: dict, models: dict, role: str) -> dict:
    """Everything the floating chat widget may answer from.

    Built once per (tenant, role) from the same data paths the
    answer families above use, so the widget and the Python
    reference implementation quote the same figures. Every
    invited role gets the full pack, person rows
    included (Dec 11, 2026).
    """
    df, risk = frames["df"], frames["risk"]
    pack: dict = {
        "role": role,
        "employees": int(len(df)),
        "company_pct": float(df["Attrition"].mean()) * 100,
        "restriction_line": ROLE_RESTRICTION_LINE,
        "saving_answer": SAVING_ANSWER,
        "fallback_opening": FALLBACK_OPENING,
        # The file's reasons column by name, or None: the
        # widget names it in reasons answers only when the
        # loaded file actually carries one (item 19).
        "reasons_column": _reasons_column(df),
        "suggestions": suggested_questions(frames, role),
        # Mode-honest wording the widget shares with
        # the Python answers word for word.
        "has_how": _has_how(df),
        "blank_how": _blank_how_count(df),
        "period_phrase": _period_phrase(df),
        "years_text": _years_text(df),
        "split_text": _split_text(df),
        "columns_text": _columns_text(df),
        "chance_how_line": _chance_how_line(frames),
        "statistics_line": _statistics_line(frames),
        "chance_columns_text": _chance_columns_text(df),
        "typical_where": _typical_where(df),
        "typical_group": _typical_group(df),
        "howto": _howto_answers(frames),
        "forecast_assumption": FORECAST_ASSUMPTION,
    }

    yearly = yearly_turnover(df)
    n = _active_board_numbers(frames)
    _clause = leaver_period_clause(
        df, from_file=bool(frames.get("upload_mode")))
    pack["board"] = {
        "total_cost": float(n["total_cost"]),
        "n_leavers": int(n["n_leavers"]),
        # The period the leaver totals cover (Addition 1),
        # and whether the totals are an upload's with no
        # period to claim — the widget's cost answer builds
        # its totals sentence from these, word for word the
        # same as the Python _totals_sentence.
        "period_clause": _clause,
        "in_file_no_period": bool(
            frames.get("upload_mode") and not _clause),
        # The latest leaving year: the trend's last year for
        # the built-in frames; the file's own latest exit year
        # for an upload (None when the file has no Year left —
        # the widget then drops its "in <year> alone" clause,
        # which is gated on n_latest_year).
        "latest_year": (n["latest_year"]
                        if frames.get("upload_mode")
                        else int(yearly.iloc[-1]["Year"])),
        "n_latest_year": int(n["n_latest_year"]),
        "latest_year_cost": float(n["latest_year_cost"]),
        "n_voluntary": int(n.get("n_voluntary", 0)),
        "n_involuntary": int(n.get("n_involuntary", 0)),
        "forecast_leavers": float(n["forecast_leavers"]),
        "dollars_at_risk": float(n["dollars_at_risk"]),
        # The totals sentence exactly as the Python
        # cost answer says it: each year first, then
        # all the years together with the span named,
        # split only where the file says how.
        "totals_text": _totals_sentence(frames, n),
    }

    # Departments: the _dept_answer computation, structured —
    # including its reasons sentence verbatim, so the widget
    # quotes the identical words and rounded figures.
    labels = _department_labels(df)
    money_by_dept = {d["name"]: d["dollars"]
                     for d in skyline_data(df, risk)}
    departments = []
    for dept_name in dict.fromkeys(labels.astype(str)):
        mask = (labels == dept_name).to_numpy()
        sub, sub_risk = df[mask], risk[mask]
        left = int(sub["Attrition"].sum())
        driver_text = _dept_reason_text(df, sub)
        _split = _split_counts(sub)
        departments.append({
            "name": str(dept_name),
            "people": int(len(sub)),
            "left": left,
            "voluntary": (_split["voluntary"]
                          if _split else None),
            "involuntary": (_split["involuntary"]
                            if _split else None),
            "blank_how": (_split["blank"]
                          if _split else None),
            "pct": (left / len(sub) * 100) if len(sub) else 0.0,
            "expected": float(sub_risk.loc[sub["Attrition"] == 0, "AttritionProb1Yr"].sum()),
            "money": float(money_by_dept[dept_name]),
            "driver_text": driver_text,
        })
    departments.sort(key=lambda d: -d["money"])
    pack["departments"] = departments

    # What changed / trend (``yearly`` computed above; its
    # Turnover column is already in percent).
    first, last = yearly.iloc[0], yearly.iloc[-1]
    diff = float(last["Turnover"]) - float(first["Turnover"])
    changed = what_changed(df)
    pack["changed"] = {
        "first_year": int(first["Year"]),
        "first_pct": float(first["Turnover"]),
        "last_year": int(last["Year"]),
        "last_pct": float(last["Turnover"]),
        "direction": ("risen" if diff > 0.5 else
                      "fallen" if diff < -0.5 else "stayed much the same"),
        "direction_line": _plain_direction_line(changed["direction_line"]),
        "rise_line": _plain_direction_line(changed["rise_line"]),
        "fall_line": _plain_direction_line(changed["fall_line"]),
        # An uploaded file with no leaving years has no trend
        # to quote: the widget answers with the plain line
        # instead (the Python _changed_answer does the same).
        "no_year_data": bool(
            frames.get("upload_mode") and not (
                df["ExitYear"].notna() & (df["Attrition"] == 1)
            ).any()),
    }

    # Company-wide what-ifs, precomputed per lever.
    whatif = {}
    for lever in ("manager", "benefits", "pay",
                  "overtime", "early"):
        effect = _company_lever_effect(frames, models, lever)
        whatif[lever] = (None if effect is None else {
            "group_text": _lever_group_text(lever, df),
            "change_text": _lever_change_text(lever, df),
            "threshold_text": _lever_threshold_text(lever, df),
            "people": int(effect["people"]),
            "avoided": float(effect["avoided"]),
            "dollars": float(effect["dollars"]),
        })
    pack["whatif"] = whatif

    # Fairness — the _fairness_answer counting, structured.
    rows = audit_summary_rows(risk)
    flagged = [
        {"characteristic":
            _plain_char_name(row["Group checked"]),
         "check": plain}
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "Flag"
    ]
    _not_checked = sum(
        1 for row in rows for column, _plain in _CHECK_NAMES
        if row[column] == "Not checked")
    pack["fairness"] = {
        "total": len(_CHECK_NAMES) * len(rows) - _not_checked,
        "passed": (len(_CHECK_NAMES) * len(rows)
                   - len(flagged) - _not_checked),
        "not_checked": _not_checked,
        "flagged": flagged,
        "check_names": [plain for _col, plain in _CHECK_NAMES],
        # The characteristics actually audited, as a plain
        # list — all three for the built-in frames, only the
        # ones the file carries for an upload.
        "chars_text": _fairness_chars_text(rows),
        # The plain how-it-works line, word for word the
        # Python answer's, so the widget explains the
        # checks and their limits the same way.
        "how_line": _fairness_how_line(),
    }

    # Pay summary + the pointer (verbatim).
    pay = pay_fix_numbers(df)
    pack["pay"] = {
        "cost": float(pay["cost"]),
        "people": int(pay["people"]),
        "pct": float(pay["pct_of_payroll"]),
        "pointer": PAY_POINTER,
    }

    # Staying / leaving early (the _stay_answer definitions:
    # first year = leavers with YearsAtCompany 0).
    leavers = df[df["Attrition"] == 1]
    _early = leavers[leavers["YearsAtCompany"] <= 1]
    _early_split = (_split_counts(_early.assign(Attrition=1))
                    if len(_early) else None)
    pack["stay"] = {
        "median_years": float(np.median(df["YearsAtCompany"])),
        "period_phrase": _period_phrase(df),
        "split_text": _split_text(df),
        "total_leavers": int(len(leavers)),
        "first_year": int((leavers["YearsAtCompany"] == 0).sum()),
        "first_two": int((leavers["YearsAtCompany"] <= 1).sum()),
        "early_voluntary": (_early_split["voluntary"]
                            if _early_split else None),
        "early_involuntary": (_early_split["involuntary"]
                              if _early_split else None),
    }

    # Top reasons (the _reasons_answer computation): the
    # GROUPED reasons list from grouped_global_importance —
    # the same list, order and source the People who left
    # and why people might leave reasons chart uses for the
    # active dataset. The widget's
    # reasonsAnswer renders exactly this list, so both chat
    # implementations answer from the chart's reasons, and
    # the removed reasons (total years worked, companies
    # worked at before, performance rating, age, stock
    # options) can never appear here.
    importance = grouped_global_importance(frames, models, top_n=5)
    pack["reasons"] = [str(n) for n in importance["name"]]
    # Whether the manager really is the top reason here — the
    # widget only adds its "people leave managers" line when
    # this is true (it always is for the built-in frames).
    _top_keys = [str(k) for k in importance["key"]]
    pack["manager_top"] = bool(
        _top_keys and _top_keys[0] == MANAGER_GROUP_KEY)
    # The "Why employees stay" short form: the chat's
    # person answers present the stay side as this research
    # line, never as a person's scores, and never with
    # monthly pay / salary on the stay side.
    pack["stay_factors"] = _stay_factors()

    # Benefits package values: worked out from the Benefits
    # cost column when the file carries one, so the widget
    # only ever lists values that are in the file.
    if "BenefitsCost" in df:
        _current = df[df["Attrition"] != 1]
        _values = sorted(
            float(v) for v in df["BenefitsCost"].dropna().unique())
        pack["benefits"] = {
            "in_file": True,
            "blended": float(_current["BenefitsCost"].mean())
            if len(_current) else 0.0,
            "tiers": [
                {"name": f"Package worth ${v:,.0f} a year",
                 "cost": v,
                 "share": float(
                     (df["BenefitsCost"] == v).mean())}
                for v in _values
            ],
        }
    else:
        pack["benefits"] = {
            "in_file": False,
            "blended": float(round(benefits_blended_cost(), -1)),
            "tiers": [
                {"name": str(name), "cost": float(cost),
                 "share": float(share)}
                for name, cost, share in BENEFITS_TIERS
            ],
        }

    if _full_view(role):
        # Attention list + full detail for the 25 riskiest people,
        # plus a compact index for name resolution — current
        # employees only (E1): people who have left are not on
        # any person-level surface, the chat included.
        current = risk[risk["Attrition"] == 0]
        ranked = current.sort_values(
            "AttritionProb1Yr", ascending=False)
        pack["attention"] = [
            {
                "name": str(df.loc[eid, "Name"]),
                "id": int(eid),
                "department":
                    decode_onehot(df.loc[eid], "Department"),
                "pct": float(risk.loc[eid, "AttritionProb1Yr"]) * 100,
                "tier": str(risk.loc[eid, "RiskTier"]),
                "left": bool(int(risk.loc[eid, "Attrition"])),
            }
            for eid in ranked.head(5).index
        ]
        pack["people"] = [
            _employee_parts(frames, models, int(eid))
            for eid in ranked.head(25).index
        ]
        pack["people_index"] = [
            {
                "name": str(df.loc[eid, "Name"]),
                "id": int(eid),
                "department": decode_onehot(df.loc[eid], "Department"),
                "tier": str(risk.loc[eid, "RiskTier"]),
                "pct": float(risk.loc[eid, "AttritionProb1Yr"]) * 100,
                "left": bool(int(risk.loc[eid, "Attrition"])),
            }
            for eid in current.index
        ]
    else:
        # Department-level attention, exactly as _attention_answer
        # computes it for non-HR roles.
        high = ((risk["RiskTier"] == "High Risk") & (risk["Attrition"] == 0)).to_numpy()
        pack["attention_departments"] = [
            {
                "name": str(dept_name),
                "money": float(money),
                "high": int((high & (labels == dept_name)
                             .to_numpy()).sum()),
            }
            for dept_name, money in n["top_risk_departments"].items()
        ]
    return pack


# ---------------------------------------------------------------------------
# Rendering — the chat tab
# ---------------------------------------------------------------------------

def render_ask_the_data(frames: dict, models: dict, role: str) -> None:
    """Render the Ask the Data tab into the current Streamlit container.

    History lives in session state, keyed to the company on
    screen: switching company clears it, so one company's answers
    never sit in another company's chat.
    """
    tenant_id = str(frames["tenant"]["id"])
    if st.session_state.get("ask_tenant") != tenant_id:
        st.session_state["ask_history"] = []
        st.session_state["ask_tenant"] = tenant_id
    history: list[dict] = st.session_state.setdefault("ask_history", [])

    st.markdown(
        "Ask anything about this app — the pages, the "
        "numbers, the file, saving and quarters — in plain "
        "words, and the app answers from the same figures "
        "shown on the other pages. Tap a suggested question "
        "or type your own below."
    )

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    chips = suggested_questions(frames, role)
    pending = None
    columns = st.columns(4)
    for i, chip in enumerate(chips):
        if columns[i % 4].button(
                chip, key=f"ask_chip_{tenant_id}_{role}_{i}"):
            pending = chip

    typed = st.chat_input("Ask anything about this app…")
    question = typed or pending
    if question:
        history.append({"role": "user", "content": question})
        history.append({
            "role": "assistant",
            "content": answer_question(question, frames, models, role),
        })
        st.rerun()
