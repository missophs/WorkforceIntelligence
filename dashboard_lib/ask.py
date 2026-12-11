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
    "**One file, saved once a year. Your file is saved "
    "in the cloud, privately: "
    "sign in and your numbers are where you left them, and "
    "nothing is stored on your computer.** Only people "
    "invited by name can sign in, and everyone invited — "
    "CEO, Finance and HR — sees everything, the same pages "
    "and the same saved file; the most recently saved "
    "year's file loads when they sign in. The quarters "
    "are part of that saved file: if the staff list "
    "carries a Quarter column (written Q1, Q2, Q3 or Q4, "
    "or just the number), the app works the quarters out "
    "from the saved file. Pick "
    "the year in the sidebar, then the whole year or Q1, "
    "Q2, Q3 or Q4, and the Overview and People who left "
    "and why people might leave figures re-work "
    "themselves for that quarter. A "
    "quarter lines up against the quarter before it, and "
    "a year against the year before. If the file has no "
    "Quarter column, you just see the year — quarters "
    "appear when the staff list carries that column. "
    "Saved years stay saved — there is no delete button. "
    "The risk percentages always cover the next 12 "
    "months, whichever period is picked."
)

FALLBACK_OPENING = (
    "I can answer anything about this app — the pages, the "
    "numbers, the file, saving and quarters. Try one of these:"
)

# The pointer to the full pay audit — the same verbatim wording the
# Pay & Equity page ends with. Do not reword.
# The reasons framing (Dec 11, 2026 midday round, item 19):
# the statistics point to why — counted patterns across the
# file, one row per person, in the columns the file carries.
# Static text never asserts whether the file has a reasons
# column; when the loaded file does carry one, the answers
# that talk about reasons say so, naming the column (see
# _reasons_column_sentence). When it does not, no sentence
# about a reasons column appears at all. The JS carries the
# same words and the same dynamic sentence.
STATISTICS_LINE = (
    "The statistics point to why: counted patterns across "
    "the file — everyone who left voluntarily compared "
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
        f"alongside the counted patterns.")

# How a chance is worked out, in plain words, wherever a
# percentage is quoted.
CHANCE_HOW_LINE = (
    "That chance is worked out from their row in the file, "
    "using the columns the file carries: Monthly pay "
    "(their salary, compared with typical pay for their "
    "job level), Works overtime, Years at company, "
    "Benefits cost in dollars a year, and how many of "
    "their manager's other people are marked as left "
    "voluntarily. Their row is matched against the "
    "counted patterns of everyone who left voluntarily "
    "and everyone who stayed; applying that pattern to "
    "one person is an assumption, not a known reason "
    "they will leave. Gender, age and race are never "
    "part of it."
)

PAY_POINTER = (
    "The full pay audit lives in Pay Equity & Compensation "
    "Intelligence — the starting gap, what fair reasons explain, "
    "what's left over, the group-by-group flags, and the costed "
    "fix, worked end to end: "
    "https://total-rewards-intelligence.streamlit.app/"
    "\n\n"
    "This page keeps only the summary, because here pay matters as "
    "one reason people leave."
)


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
        "What if we fix the worst managers?",
        "What does turnover cost us?",
        "Is the model fair?",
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
    """The department-answer driver checks: (phrase, department
    value, company value) for each fact BOTH frames carry — an
    uploaded file may have no Manager column or no overtime
    column, and a check is only run when its column exists.
    The salary check always runs (typical pay for each job
    level is the middle salary at that Job level among the
    people in the file, built from the Monthly pay column
    for an upload)."""
    checks = []
    if "ManagerLeaveRate" in df and "ManagerTeamSize" in df:
        def _mgr_pct(frame):
            big = frame["ManagerTeamSize"] - 1 >= 5
            return float((big & (frame["ManagerLeaveRate"] >= 0.25)).mean()) * 100
        checks.append((
            "have a manager who had already lost many people",
            _mgr_pct(sub), _mgr_pct(df)))
    if "BenefitsCost" in df:
        checks.append((
            "have a benefits package worth $7,800 a year or less",
            float((sub["BenefitsCost"] <= 7800).mean()) * 100,
            float((df["BenefitsCost"] <= 7800).mean()) * 100))
    checks.append((
        "are paid a salary below typical pay for their job level",
        float((sub["CompaRatio"] < 1.0).mean()) * 100,
        float((df["CompaRatio"] < 1.0).mean()) * 100))
    return checks


def _dept_answer(frames: dict, dept_name: str) -> str:
    """(a) Why is this department losing people / at risk?"""
    df, risk = frames["df"], frames["risk"]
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

    drivers = []
    checks = _dept_checks(df, sub)
    for phrase, dept_v, comp_v in checks:
        if dept_v - comp_v >= 2.0:
            drivers.append((dept_v - comp_v,
                            f"more of its people {phrase} — "
                            f"{dept_v:.0f}% against {comp_v:.0f}% "
                            f"across the company"))
    drivers.sort(key=lambda d: -d[0])
    if drivers:
        driver_text = ("In its numbers, " + "; ".join(
            d[1] for d in drivers[:3]) + ".")
    else:
        driver_text = (
            "No single driver stands out against the company as a "
            "whole — its leaving is spread across the same drivers "
            "as everywhere else.")
    if pct > company_pct + 0.5:
        rel = "losing people faster than the company as a whole"
    elif pct < company_pct - 0.5:
        rel = "losing people more slowly than the company as a whole"
    else:
        rel = "losing people at about the company rate"
    return (
        f"**{dept_name} is {rel}.**\n\n"
        f"It has lost {left} of its {n} people — "
        f"{pct:.1f}%, against {company_pct:.1f}% across the "
        f"company. Those percentages are counted from the "
        f"file: the people marked as left in the Left "
        f"column, divided by everyone in the department. "
        f"About {expected:.0f} "
        f"more people there are expected to leave "
        f"voluntarily in the next 12 months — that adds up "
        f"the chance of leaving of everyone still there — "
        f"putting about **${money:,.0f}** of replacement "
        f"cost at risk, which weights each person's chance "
        f"by their yearly salary. That is what the money "
        f"looks like if the department keeps losing people "
        f"at the same rate as in the file and nothing "
        f"changes; if fewer people leave, the money is "
        f"less. It is an assumption about next year, not a "
        f"promise. {driver_text}"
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
    if not _full_view(role):
        n = _active_board_numbers(frames)
        labels = _department_labels(df)
        high = ((risk["RiskTier"] == "High Risk")
                & (risk["Attrition"] == 0)).to_numpy()
        lines = [ROLE_RESTRICTION_LINE,
                 "**At department level, attention belongs here "
                 "first** — ranked by replacement money at risk "
                 "over the next 12 months, which weights each "
                 "person still here's chance of leaving "
                 "voluntarily within a year by their yearly "
                 "salary. The High Risk count is the people "
                 "still here in the highest risk group on the "
                 "Risk Explorer page:"]
        for dept_name, money in n["top_risk_departments"].items():
            count = int((high & (labels == dept_name).to_numpy()).sum())
            lines.append(
                f"- **{dept_name}** — ${float(money):,.0f} of "
                f"replacement money at risk, {count} "
                f"{'person' if count == 1 else 'people'} in the "
                f"High Risk group.")
        return lines[0] + "\n\n" + "\n".join(lines[1:])
    # Current employees only: the list is who to act on, so it
    # never names someone who has already left.
    current = risk[risk["Attrition"] == 0]
    top = current.sort_values(
        "AttritionProb1Yr", ascending=False).head(5)
    lines = ["**Start with the people at the top of the risk "
             "list** — the highest chance of leaving "
             "voluntarily within a year, among people still "
             "here. Each chance is worked out from their row "
             "in the file, matched against the counted "
             "patterns of everyone who left voluntarily and "
             "everyone who stayed; applying a pattern to "
             "one person is an assumption, not a known "
             "reason they will leave:"]
    for emp_id, row in top.iterrows():
        lines.append(
            f"- **{df.loc[emp_id, 'Name']}** "
            f"(#{int(emp_id):04d}) — "
            f"{decode_onehot(df.loc[emp_id], 'Department')}: "
            f"{float(row['AttritionProb1Yr']) * 100:.1f}% chance "
            f"of leaving voluntarily within a year, "
            f"{row['RiskTier']}.")
    return lines[0] + "\n\n" + "\n".join(lines[1:])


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
    if result["rows"]:
        best = result["rows"][0]
        fix_line = (
            f"Best first fix: **{best['fix']}** — their chance "
            f"of leaving voluntarily within a year is "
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
    # people left voluntarily (77%)" — counted from the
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
                f"people left voluntarily ({rate * 100:.0f}%)")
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
    p = _employee_parts(frames, models, emp_id)
    status = ("has already left the company" if p["left"]
              else "is still here")
    place = (f"{p['department']}, {p['job_role']}"
             if p["job_role"] else p["department"])
    lines = [
        f"**{p['name']}** (#{p['id']:04d}) — "
        f"{place}. "
        f"{p['tier']}: a {p['prob_pct']:.1f}% chance of leaving voluntarily "
        f"within a year, and this person {status}."
    ]
    lines.append(CHANCE_HOW_LINE)
    if p["push_labels"]:
        lines.append(
            "What's pushing them out, from their row in "
            "the file: "
            + "; ".join(p["push_labels"]) + ".")
        if p.get("manager_count_text") and any(
                "manager" in label.lower()
                for label in p["push_labels"]):
            lines.append(
                "The manager number counted out: "
                + p["manager_count_text"]
                + ". That is counted from the Manager and "
                "How they left columns in the file — it "
                "means this manager has already lost several "
                "people, which is why it pushes this person's "
                "chance up.")
    else:
        lines.append("No strong push toward leaving stands "
                     "out in their row in the file.")
    # The stay side is published research, not this person's
    # scores (Addition 6): the same line for every person.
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


def _changed_answer(frames: dict) -> str:
    """(d) What changed / is it getting better or worse?"""
    df = frames["df"]
    if frames.get("upload_mode") and not (
            df["ExitYear"].notna() & (df["Attrition"] == 1)).any():
        # The file carries no leaving years, so no trend can be
        # worked out from it — say so rather than reading a
        # trend into years the file never gave.
        return (
            "This file doesn't include the year people left, "
            "so I can't say whether the numbers rose or fell "
            "over time — the pages show the file's totals.")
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
        f"**Across the years in the data, the percentage who "
        f"left has {direction}** — from "
        f"{float(first['Turnover']):.1f}% in {int(first['Year'])} "
        f"to {float(last['Turnover']):.1f}% in "
        f"{int(last['Year'])}. Each year's percentage is "
        f"counted from the file: the people whose Year "
        f"left column says that year, divided by everyone "
        f"employed during that year. "
    )
    changed = what_changed(df)
    parts = [head + changed["direction_line"]]
    for line in (changed["rise_line"], changed["fall_line"]):
        if line:
            parts.append(line)
    return "\n\n".join(parts)


# --- (e) What-if questions, scored with the Best-Fix machinery ---

_LEVER_KEYWORDS = [
    ("manager", ("manager",)),
    ("benefits", ("benefit",)),
    ("pay", ("pay", "salary")),
    ("overtime", ("overtime",)),
]

_LEVER_GROUP_TEXT = {
    "manager": "everyone still here whose manager had already lost many people",
    "benefits": "everyone still here whose benefits package is not already the richest in the file",
    "pay": "everyone still here paid a salary below typical pay for their job level",
    "overtime": "everyone still here who works regular overtime",
}

_LEVER_CHANGE_TEXT = {
    "manager": ("moved to a manager who does not micromanage, "
                "shows appreciation, and takes an interest in "
                "their team and how everyone is doing"),
    "benefits": ("given better benefits — a richer package "
                 "worth more dollars a year"),
    "pay": ("given a salary increase up to typical pay for "
            "their job level (the middle salary at that Job "
            "level among the people in the file)"),
    "overtime": "taken off regular overtime",
}

_LEVER_NOT_APPLICABLE = {
    "pay": "their salary is already at or above typical pay for their job level",
    "benefits": "their benefits package is already the richest in the file",
    "overtime": "they do not work regular overtime",
    "manager": "their manager's people already stay, or the team is too small to count",
}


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
    page shows: people still here re-scored with one fact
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
    lever = _detect_lever(qn)
    emp_id, _ = resolve_employee(question, frames["df"])
    if emp_id is not None and _norm(
            str(frames["df"].loc[emp_id, "Name"])) not in qn:
        # A single name token matched by accident (a surname that
        # is also an ordinary word) — not a person question.
        emp_id = None
    if emp_id is not None:
        if not _full_view(role):
            return (
                ROLE_RESTRICTION_LINE + " I can answer that kind "
                "of question for a whole group instead — try "
                "\"What if we fix the worst managers?\"")
        return _person_what_if(frames, models, emp_id, lever)
    lever = lever or "manager"
    effect = _company_lever_effect(frames, models, lever)
    if effect is None:
        return (
            "That change doesn't apply to anyone still here, "
            "or the check scores did not line up well enough "
            "to quote a figure I trust.")
    avoided = effect["avoided"]
    if avoided >= 0:
        outcome = (f"about **{avoided:.0f} fewer people leaving** "
                   f"over the next 12 months, worth about "
                   f"**${effect['dollars']:,.0f}** in replacement "
                   f"costs avoided")
    else:
        outcome = (f"about **{abs(avoided):.0f} more people "
                   f"leaving** over the next 12 months, adding "
                   f"about **${abs(effect['dollars']):,.0f}** in "
                   f"replacement costs")
    return (
        f"If {_LEVER_GROUP_TEXT[lever]} ({effect['people']:,} "
        f"people) were {_LEVER_CHANGE_TEXT[lever]}, expect "
        f"{outcome}. How that is worked out: each of those "
        f"real people still here is re-scored with just that "
        f"one thing in their row in the file changed and "
        f"their chance of leaving voluntarily within a "
        f"year worked out again; the drops in chance add "
        f"up to the fewer leavers, and weighting each drop "
        f"by that person's yearly salary gives the dollars. "
        f"That is an estimate from counted patterns in the "
        f"file, not a promise, and it does not subtract "
        f"what the change itself would cost."
    )


def _person_what_if(frames: dict, models: dict, emp_id: int,
                    lever: str | None) -> str:
    df = frames["df"]
    emp_row = df.loc[emp_id]
    name = str(emp_row["Name"])
    result = cox_person_fix(frames, models, emp_id)
    if not result["rows"]:
        return (f"None of the single changes checked here applies "
                f"to {name}.")
    emp2 = emp_row.copy()
    emp2["_manager_target"] = stronger_manager_rate(df)
    labels = dict(applicable_levers(emp2))
    if lever is None:
        best = result["rows"][0]
        return (
            f"For {name}, the single change that would help most "
            f"is: **{best['fix']}** — their chance of leaving "
            f"voluntarily within a year would move from "
            f"{best['before'] * 100:.1f}% to "
            f"{best['after'] * 100:.1f}%. The after figure is "
            f"the same person with just that one fact changed "
            f"and the percentage worked out again.")
    if lever not in labels:
        return (f"That change doesn't apply to {name}: "
                f"{_LEVER_NOT_APPLICABLE[lever]}.")
    row = next(r for r in result["rows"]
               if r["fix"] == labels[lever])
    return (
        f'For {name}, "{labels[lever].lower()}" would move '
        f"their chance of leaving voluntarily within a year from "
        f"{row['before'] * 100:.1f}% to "
        f"{row['after'] * 100:.1f}%. The after figure is the "
        f"same person with just that one fact changed and the "
        f"percentage worked out again. The single change that "
        f'would help them most is "{result["rows"][0]["fix"]}".'
    )


def _totals_sentence(frames: dict, n: dict) -> str:
    """The leaver-totals sentence (chat form): past tense —
    people who LEFT — with the period the totals cover
    (Addition 1): the data's own years, the file's own years
    for an upload, and no period claim at all when a file
    has no Year left (its totals then read "people in this
    file have left")."""
    clause = leaver_period_clause(
        frames["df"], from_file=bool(frames.get("upload_mode")))
    if clause:
        base = f"{n['n_leavers']} people have left, {clause}"
    elif frames.get("upload_mode"):
        base = f"{n['n_leavers']} people in this file have left"
    else:
        base = f"{n['n_leavers']} people have left"
    if n.get("n_voluntary") or n.get("n_involuntary"):
        base += (f" — {n['n_voluntary']} voluntary and "
                 f"{n['n_involuntary']} involuntary")
    if n["n_latest_year"]:
        year = (n["latest_year"] if frames.get("upload_mode")
                else 2025)
        base += (f", including {n['n_latest_year']} in {year} "
                 f"alone (${n['latest_year_cost']:,.0f})")
    return base + "."


def _cost_answer(frames: dict) -> str:
    """(f) What does turnover cost / what is at risk?"""
    n = _active_board_numbers(frames)
    return (
        f"**People who left have cost about "
        f"${n['total_cost']:,.0f} in replacement costs.** "
        f"{_totals_sentence(frames, n)} That cost is priced "
        f"at one year's salary for each person who left, "
        f"from the Monthly pay column in the file. Looking "
        f"ahead, "
        f"about {n['forecast_leavers']:.0f} people still "
        f"here are expected to leave voluntarily in the "
        f"next 12 months — that adds up the chance of "
        f"leaving of everyone still here — putting about "
        f"**${n['dollars_at_risk']:,.0f}** of replacement "
        f"cost at risk, which weights each person's chance "
        f"by their yearly salary. That is what the money "
        f"looks like if people keep leaving at the same "
        f"rate as in the file and nothing changes; if fewer "
        f"people leave, the money is less. It is an "
        f"assumption about next year, not a promise."
    )


def _plain_char_name(label: str) -> str:
    """A grouping's plain name for rendering. The scorecard's
    internal column heading never renders."""
    return {"Gender": "gender", "Age group": "age group",
            "Age bracket": "age group",
            "Race": "race"}.get(str(label), str(label).lower())


def _fairness_how_line() -> str:
    """What the audit runs on and what each check compares,
    in plain words, with the pass/flag limits."""
    return (
        "How it works: gender, age and race come from the "
        "Gender, Age and Race columns in the file, when "
        "the file has them. For each one, "
        "the audit runs three checks on the prediction. "
        "Equal treatment compares the groups' average "
        "chances of leaving — it flags if the highest "
        f"group's average is more than {DISPARITY_FLAG:.2f} "
        "times the lowest group's. Predictions match "
        "reality compares, inside each risk group, the "
        "average chance the app gave with how many people "
        "actually left — it flags if those differ by more "
        f"than {CALIBRATION_GAP_FLAG_PP:.0f} percentage "
        "points for any group. Equal accuracy checks the "
        "prediction ranks people by risk equally well in "
        "every group — it flags if the accuracy scores "
        f"differ by more than {C_INDEX_GAP_FLAG:.2f} "
        "between groups. A flag is a prompt for a person to "
        "look closely, not proof of unfairness.")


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
    """(g) Is the model fair? — the audit scorecard in plain words.

    Built from :func:`fairness.audit_summary_rows` — the same
    scorecard the Fairness Audit tab prints — counted up here
    rather than quoting the tab's takeaway, whose wording points
    at "this page" and the tables below it.
    """
    rows = audit_summary_rows(frames["risk"])
    if not rows:
        return (
            "This file doesn't include gender, age or race "
            "columns, so the fairness checks aren't run — "
            "there are no groups to check the model against.")
    total = len(_CHECK_NAMES) * len(rows)
    flagged = [
        (_plain_char_name(row["Group checked"]), plain)
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "Flag"
    ]
    passed = total - len(flagged)
    head = (
        f"**Of the {total} fairness checks — three each for "
        f"{_fairness_chars_text(rows)} — {passed} pass and "
        f"{len(flagged)} are flagged.**")
    tail = (
        " Gender, age and race are never used as reasons "
        "for a person's chance of leaving — they are only "
        "checked, here and on the Fairness Audit page, "
        "where every check is shown group by group.")
    if not flagged:
        return (
            head + " No check is flagged: on the audit's "
            "evidence the predictions treat every group "
            "fairly. " + _fairness_how_line() + tail)
    listing = "; ".join(
        f"{plain} (for {char})" for char, plain in flagged)
    return (
        head + f" The flags are on: {listing}. A flag marks "
        "where the numbers should not be trusted group by "
        "group until someone has looked closely. "
        + _fairness_how_line() + tail)


def _pay_answer(frames: dict) -> str:
    numbers = pay_fix_numbers(frames["df"])
    return (
        f"**{numbers['people']:,} people still here are "
        f"paid a salary below typical pay for their job "
        f"level.** Typical pay is the middle salary of the "
        f"people at that Job level in the file, and the "
        f"count compares each person still here's salary "
        f"in the Monthly pay column with that middle "
        f"figure. A salary below typical pay is one of the "
        f"things the people who left voluntarily had in "
        f"common — salary is on the leaving side. "
        f"{STATISTICS_LINE}{_reasons_column_sentence(frames)}"
        f"\n\n{PAY_POINTER}")



def _stay_answer(frames: dict) -> str:
    """(j) How long do people stay / who leaves early?"""
    df = frames["df"]
    median_years = float(np.median(df["SurvivalTime"]))
    leavers = df[df["Attrition"] == 1]
    total = len(leavers)
    first_year = int((leavers["YearsAtCompany"] == 0).sum())
    first_two = int((leavers["YearsAtCompany"] <= 1).sum())
    return (
        f"**The typical person here has been at the company "
        f"{median_years:.1f} years** — the middle value of "
        f"the Years at company column in the file. "
        f"The people who left mostly went early: of the "
        f"{total:,} people who left, {first_two:,} "
        f"({first_two / total * 100:.0f}%) went within their "
        f"first two years, and {first_year:,} "
        f"({first_year / total * 100:.0f}%) in their first "
        f"year alone, counted from that column. The first "
        f"two years are where keeping people is won or "
        f"lost.\n\n" + _stay_research_line()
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
    """(k) What the people who left had in common, company-wide.

    The list is the GROUPED drivers list — the same
    :func:`dashboard_lib.overview.grouped_global_importance`
    the People who left and why people might leave drivers
    chart draws, same order, same
    source — never the raw grouped_mean_abs ranking. The raw
    ranking still carries the reasons Melissa removed from
    every reasons list ("Total years worked", "Companies
    worked at before", "Performance rating", plus age and
    stock options); the chart's computation already excludes
    them, so the chat follows the chart.
    """
    importance = grouped_global_importance(frames, models, top_n=5)
    top = [(str(r.key), str(r.name))
           for r in importance.itertuples()]
    listing = ", ".join(
        f"{i}. {name}" for i, (_k, name) in enumerate(top, 1))
    # The closing line is only said when the manager really is
    # the top reason in this data (always true for the built-in
    # frames; checked, not assumed, for an uploaded file).
    closing = (
        " The manager is the single biggest reason — people "
        "leave managers."
        if top and top[0][0] == MANAGER_GROUP_KEY else "")
    # Past-pattern phrasing (Addition 8): these are patterns
    # among the people who left, not predictions.
    return (
        f"**The biggest things the people who left "
        f"voluntarily had in common are: {listing}.**"
        f"{closing} {STATISTICS_LINE}"
        f"{_reasons_column_sentence(frames)} The list is "
        f"worked out by comparing everyone who left "
        f"voluntarily with everyone who stayed and ranking "
        f"the columns the file carries — Monthly pay "
        f"(salary compared with typical pay for their job "
        f"level), Works overtime, Benefits cost in dollars "
        f"a year, Years at company, and how many of each "
        f"manager's other people are marked as left "
        f"voluntarily — by how strongly each separated the "
        f"leavers from the stayers. There are no ratings "
        f"and no survey scores behind these — every reason "
        f"comes from a column in the file. Applying the "
        f"pattern to one person is an assumption, not a "
        f"known reason that person will leave."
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
            f"**The Benefits cost column says what each "
            f"person's package is worth in dollars a year** "
            f"— no rating, and that column does not say "
            f"what the cover includes. People still here "
            f"average **${avg:,.0f}** a year, counted from "
            f"that column, and {low:,} have the "
            f"lowest-value package (${lowest:,.0f} a year). "
            f"The package values in that column are "
            f"{values_text} a year. Better benefits — a "
            f"richer package worth more dollars a year — "
            f"is one of the what-if levers, because a "
            f"low-value package is one of the things the "
            f"people who left voluntarily had in common.")
    return (
        "This file has no Benefits cost column, so "
        "better benefits cannot be tested from it. Add "
        "that column — what each person's package is "
        "worth in dollars a year — and the app can work "
        "it out from the file.")

# ---------------------------------------------------------------------------
# The answerer — intent patterns over the families above
# ---------------------------------------------------------------------------

_WHAT_IF_VERBS = ("fix", "improve", "raise", "stop",
                  "move", "change", "give")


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
    }

    # Departments: the _dept_answer computation, structured —
    # including its driver sentence verbatim, so the widget
    # quotes the identical words and rounded figures.
    labels = _department_labels(df)
    money_by_dept = {d["name"]: d["dollars"]
                     for d in skyline_data(df, risk)}
    departments = []
    for dept_name in dict.fromkeys(labels.astype(str)):
        mask = (labels == dept_name).to_numpy()
        sub, sub_risk = df[mask], risk[mask]
        left = int(sub["Attrition"].sum())
        checks = _dept_checks(df, sub)
        drivers = []
        for phrase, dept_v, comp_v in checks:
            if dept_v - comp_v >= 2.0:
                drivers.append(
                    (dept_v - comp_v,
                     f"more of its people {phrase} — "
                     f"{dept_v:.0f}% against {comp_v:.0f}% "
                     f"across the company"))
        drivers.sort(key=lambda d: -d[0])
        if drivers:
            driver_text = ("In its numbers, " + "; ".join(
                d[1] for d in drivers[:3]) + ".")
        else:
            driver_text = (
                "No single driver stands out against the company "
                "as a whole — its leaving is spread across the "
                "same drivers as everywhere else.")
        departments.append({
            "name": str(dept_name),
            "people": int(len(sub)),
            "left": left,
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
        "direction_line": changed["direction_line"],
        "rise_line": changed["rise_line"],
        "fall_line": changed["fall_line"],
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
    for lever in ("manager", "benefits", "pay", "overtime"):
        effect = _company_lever_effect(frames, models, lever)
        whatif[lever] = (None if effect is None else {
            "group_text": _LEVER_GROUP_TEXT[lever],
            "change_text": _LEVER_CHANGE_TEXT[lever],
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
    pack["fairness"] = {
        "total": len(_CHECK_NAMES) * len(rows),
        "passed": len(_CHECK_NAMES) * len(rows) - len(flagged),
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
    pack["stay"] = {
        "median_years": float(np.median(df["SurvivalTime"])),
        "total_leavers": int(len(leavers)),
        "first_year": int((leavers["YearsAtCompany"] == 0).sum()),
        "first_two": int((leavers["YearsAtCompany"] <= 1).sum()),
    }

    # Top reasons (the _reasons_answer computation): the
    # GROUPED drivers list from grouped_global_importance —
    # the same list, order and source the People who left
    # and why people might leave drivers chart uses for the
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

    # Benefits package values: counted from the Benefits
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
