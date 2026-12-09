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

Answers are scoped by role, like the rest of the app. HR sees
everything, including person-by-person answers. CEO and Finance
get company- and department-level answers; when a question asks
about individual people they are told plainly that person details
are HR-only (see :data:`ROLE_RESTRICTION_LINE`).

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
from .best_fix import GATE_TOLERANCE, _apply_lever, applicable_levers, evaluate_levers
from .board import _department_labels, board_numbers, leaver_period_clause, skyline_data, what_changed, yearly_turnover
from .fairness import _CHECK_NAMES, audit_summary_rows
from .features import raw_row_to_X, reconstruct_raw_row
from .hiring import _stage_counts, hiring_takeaway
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

# The plain line non-HR roles get when a question asks about
# individual people. Pinned by the figures tests.
ROLE_RESTRICTION_LINE = (
    "Person-by-person details are HR-only in this view, so I can't "
    "name or describe individual employees here."
)

FALLBACK_OPENING = (
    "I can only answer from the numbers in this app. Try one of these:"
)

# The pointer to the full pay audit — the same verbatim wording the
# Pay & Equity page ends with. Do not reword.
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
    department, and (for HR) its highest-risk person — so a chip
    always asks about something real here.
    """
    df, risk = frames["df"], frames["risk"]
    top_dept = skyline_data(df, risk)[0]["name"]
    questions = [f"Why is {top_dept} losing people?"]
    if role == "hr":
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
    uploaded file may have no manager ratings or no overtime
    column, and a check is only run when its column exists.
    The pay-band check always runs (the band columns are built
    from the file's own pay for an upload)."""
    checks = []
    if "ManagerQuality" in df:
        checks.append((
            "have a manager rated 1 of 4 (the lowest rating)",
            float((sub["ManagerQuality"] == 1).mean()) * 100,
            float((df["ManagerQuality"] == 1).mean()) * 100))
    if "OverTime" in df:
        checks.append((
            "work regular overtime",
            float((sub["OverTime"] == 1).mean()) * 100,
            float((df["OverTime"] == 1).mean()) * 100))
    checks.append((
        "are paid below the middle of their pay band",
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
    expected = float(sub_risk["AttritionProb1Yr"].sum())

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
    return (
        f"**{dept_name}** has lost {left} of its {n} people — "
        f"{pct:.1f}%, against {company_pct:.1f}% across the "
        f"company. The model expects about {expected:.0f} more "
        f"people to leave there in the next 12 months, putting "
        f"about **${money:,.0f}** of replacement cost at risk. "
        f"{driver_text}"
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
    if role != "hr":
        n = _active_board_numbers(frames)
        labels = _department_labels(df)
        high = (risk["RiskTier"] == "High Risk").to_numpy()
        lines = [ROLE_RESTRICTION_LINE,
                 "At department level, attention belongs here first:"]
        for dept_name, money in n["top_risk_departments"].items():
            count = int((high & (labels == dept_name).to_numpy()).sum())
            lines.append(
                f"- **{dept_name}** — ${float(money):,.0f} of "
                f"replacement money at risk, {count} people in the "
                f"High Risk group.")
        return "\n".join(lines)
    # Current employees only (E1): the list is who to act on,
    # so it never names someone who has already left.
    current = risk[risk["Attrition"] == 0]
    top = current.sort_values(
        "AttritionProb1Yr", ascending=False).head(5)
    lines = ["These are the people to look at first — the highest "
             "chances of leaving among the people still here:"]
    for emp_id, row in top.iterrows():
        emp_id = int(emp_id)
        lines.append(
            f"- **{df.loc[emp_id, 'Name']}** "
            f"(#{emp_id:04d}, "
            f"{decode_onehot(df.loc[emp_id], 'Department')}) — "
            f"{float(row['AttritionProb1Yr']) * 100:.1f}% chance of "
            f"leaving within a year, {row['RiskTier']}.")
    return "\n".join(lines)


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
    if frames.get("upload_mode"):
        # No raw record exists to rebuild for an uploaded file:
        # the fix is scored natively on the file's own model.
        fix_line = upload_model.person_fix_line(frames, models, emp_id)
    else:
        result = evaluate_levers(models, frames["X_full"], emp_id, emp_row)
        if result["gate_delta"] > GATE_TOLERANCE:
            fix_line = (
                "The Best-Fix Finder can't give a trustworthy fix for "
                "this person — its check score did not match — so I "
                "won't quote one.")
        elif result["rows"]:
            best = result["rows"][0]
            fix_line = (
                f"Best first fix: **{best['fix']}** — the model puts "
                f"their leaving score at {best['before'] * 100:.1f}% "
                f"now and {best['after'] * 100:.1f}% after that one "
                f"change.")
        else:
            fix_line = (
                "None of the five standard single fixes applies to "
                "this person.")
    job_role = decode_onehot(emp_row, "JobRole")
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
        f"{p['tier']}: a {p['prob_pct']:.1f}% chance of leaving "
        f"within a year, and this person {status}."
    ]
    if p["push_labels"]:
        lines.append(
            "What's pushing them out: "
            + "; ".join(p["push_labels"]) + ".")
    else:
        lines.append("Nothing in the model is pushing this person "
                     "toward leaving.")
    # The stay side is published research, not this person's
    # scores (Addition 6): the same line for every person.
    lines.append(_stay_research_line())
    lines.append(p["fix_line"])
    return "\n\n".join(lines)


def _stay_research_line() -> str:
    """The chat's "Why they stay" line: the research block's
    short form — the eight factors, framed as published
    research about people generally."""
    return (
        "Why they stay — published research says people stay "
        "for: " + "; ".join(STAY_FACTORS) + ".")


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
        f"Across the five years, turnover has {direction} — from "
        f"{float(first['Turnover']):.1f}% in {int(first['Year'])} "
        f"to {float(last['Turnover']):.1f}% in {int(last['Year'])}. "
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
    ("promotion", ("promot",)),
]

_LEVER_GROUP_TEXT = {
    "manager": "everyone whose manager is rated 1 of 4 (the lowest rating)",
    "benefits": "everyone whose benefits are below the top level",
    "pay": "everyone paid below the middle of their pay band",
    "overtime": "everyone who works regular overtime",
    "promotion": "everyone who has been waiting for a promotion",
}

_LEVER_CHANGE_TEXT = {
    "manager": "moved to a top-rated manager",
    "benefits": "given a benefits package one level better",
    "pay": "raised to the middle of their pay band",
    "overtime": "taken off regular overtime",
    "promotion": "promoted now (time since last promotion back to zero)",
}

_LEVER_NOT_APPLICABLE = {
    "pay": "their pay is already at or above the middle of their band",
    "benefits": "their benefits are already at the top level",
    "overtime": "they do not work regular overtime",
    "promotion": "they have only just been promoted",
    "manager": "their manager is already top-rated",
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
    """Re-score a whole group under one lever, the Best-Fix way.

    The group is everyone the lever applies to (for managers, the
    "worst managers" group: everyone whose manager is rated 1 of
    4). Each person's raw record is rebuilt and changed with
    :func:`best_fix._apply_lever` — the finder's own edit — then
    the batch is engineered by the build pipeline's
    :func:`features.raw_row_to_X` and scored with the same LASSO
    model and scaler the finder uses. People whose rebuilt
    baseline fails the finder's own ±0.02 check gate are left out,
    exactly as the finder refuses to quote for them.
    """
    if frames.get("upload_mode"):
        # An uploaded file has no raw records to rebuild: the
        # same levers are scored on the file's own model.
        return upload_model.company_lever_effect(
            frames, models, lever)
    df, X_full = frames["df"], frames["X_full"]
    if lever == "manager":
        mask = df["ManagerQuality"] == 1
    elif lever == "benefits":
        mask = df["BenefitsSatisfaction"] < 4
    elif lever == "pay":
        mask = df["CompaRatio"] < 1.0
    elif lever == "overtime":
        mask = df["OverTime"] == 1
    elif lever == "promotion":
        mask = df["YearsSinceLastPromotion"] > 0
    else:
        return None
    positions = np.flatnonzero(mask.to_numpy())
    if not len(positions):
        return None
    x_columns = list(X_full.columns)
    raws_base, raws_after = [], []
    for pos in positions:
        emp_row = df.iloc[int(pos)]
        raw = reconstruct_raw_row(emp_row)
        raws_base.append(raw)
        raws_after.append(_apply_lever(raw, lever, emp_row))
    scaler, lasso = models["scaler"], models["lasso"]
    base = lasso.predict_proba(scaler.transform(
        raw_row_to_X(pd.concat(raws_base, ignore_index=True),
                     x_columns)))[:, 1]
    after = lasso.predict_proba(scaler.transform(
        raw_row_to_X(pd.concat(raws_after, ignore_index=True),
                     x_columns)))[:, 1]
    direct = lasso.predict_proba(
        scaler.transform(X_full.iloc[positions]))[:, 1]
    ok = np.abs(base - direct) <= GATE_TOLERANCE
    if not ok.any():
        return None
    delta = base[ok] - after[ok]
    annual = (df["MonthlyIncome"].to_numpy(dtype=float)[positions][ok]
              * 12)
    return {
        "people": int(ok.sum()),
        "avoided": float(delta.sum()),
        "dollars": float((delta * annual).sum()),
    }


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
        if role != "hr":
            return (
                ROLE_RESTRICTION_LINE + " I can answer that kind "
                "of question for a whole group instead — try "
                "\"What if we fix the worst managers?\"")
        return _person_what_if(frames, models, emp_id, lever)
    lever = lever or "manager"
    if frames.get("upload_mode") and lever == "promotion":
        return (
            "That change can't be tested from this file: it "
            "doesn't include how long people have waited for a "
            "promotion, so there is nothing to re-score.")
    effect = _company_lever_effect(frames, models, lever)
    if effect is None:
        return (
            "That change doesn't apply to anyone here, or the "
            "model's check scores did not line up well enough to "
            "quote a figure I trust.")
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
        f"people) were {_LEVER_CHANGE_TEXT[lever]}, the model "
        f"expects {outcome}. That is the model's estimate, worked "
        f"out by re-scoring each of those people with just that "
        f"one change — not a promise."
    )


def _person_what_if(frames: dict, models: dict, emp_id: int,
                    lever: str | None) -> str:
    if frames.get("upload_mode"):
        return upload_model.person_what_if(
            frames, models, emp_id, lever)
    df = frames["df"]
    emp_row = df.loc[emp_id]
    name = str(emp_row["Name"])
    result = evaluate_levers(models, frames["X_full"], emp_id, emp_row)
    if result["gate_delta"] > GATE_TOLERANCE:
        return (
            f"The Best-Fix Finder can't give a trustworthy fix "
            f"for {name} — its check score did not match — so I "
            f"won't quote one.")
    if not result["rows"]:
        return (f"None of the five standard single fixes applies "
                f"to {name}.")
    labels = dict(applicable_levers(emp_row))
    if lever is None:
        best = result["rows"][0]
        return (
            f"For {name}, the single change that would help most "
            f"is: **{best['fix']}** — their leaving score would "
            f"move from {best['before'] * 100:.1f}% to "
            f"{best['after'] * 100:.1f}%.")
    if lever not in labels:
        return (f"That change doesn't apply to {name}: "
                f"{_LEVER_NOT_APPLICABLE[lever]}.")
    row = next(r for r in result["rows"]
               if r["fix"] == labels[lever])
    return (
        f"For {name}, \"{labels[lever].lower()}\" would move "
        f"their leaving score from {row['before'] * 100:.1f}% to "
        f"{row['after'] * 100:.1f}%. The single change that "
        f"would help them most is \"{result['rows'][0]['fix']}\"."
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
        f"People who left have cost about "
        f"**${n['total_cost']:,.0f}** in replacement costs — "
        f"{_totals_sentence(frames, n)} Looking ahead, the "
        f"model expects about {n['forecast_leavers']:.0f} "
        f"people to leave in the next 12 months, putting about "
        f"**${n['dollars_at_risk']:,.0f}** of replacement cost "
        f"at risk."
    )


def _fairness_chars_text(rows: list[dict]) -> str:
    """The audited characteristics as a plain list — "gender,
    age bracket and race" when all three are audited (the
    built-in frames), only the ones present for an uploaded
    file that carries fewer."""
    names = [row["Protected characteristic"].lower()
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
        (row["Protected characteristic"], plain)
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "FLAG"
    ]
    passed = total - len(flagged)
    head = (
        f"Of the {total} fairness checks — three each for "
        f"{_fairness_chars_text(rows)} — **{passed} pass** and "
        f"**{len(flagged)} are flagged**.")
    if not flagged:
        return (
            head + " No check is flagged: on the audit's evidence "
            "the model's predictions treat every group fairly. "
            "Gender, age and race are never used as reasons for a "
            "person's risk — they are only checked, here and on "
            "the Fairness Audit page.")
    listing = "; ".join(
        f"{plain} (for {char.lower()})" for char, plain in flagged)
    return (
        head + f" The flags are on: {listing}. A flag marks where "
        "the model's numbers should not be trusted group by group "
        "until someone has looked closely. Gender, age and race "
        "are never used as reasons for a person's risk — they are "
        "only checked, here and on the Fairness Audit page.")


def _pay_answer(frames: dict) -> str:
    """(h) Pay — the summary figures + the pointer to the full audit."""
    numbers = pay_fix_numbers(frames["df"])
    return (
        f"Fixing pay — lifting everyone paid below the middle of "
        f"their pay band up to that middle — would cost about "
        f"**${numbers['cost']:,.0f}** a year, covering "
        f"{numbers['people']:,} people. That is "
        f"{numbers['pct_of_payroll']:.1f}% of the total pay bill."
        f"\n\n{PAY_POINTER}"
    )


def _hiring_answer(frames: dict) -> str:
    """(i) Hiring — the funnel numbers."""
    hiring = frames["hiring"]
    counts = _stage_counts(hiring)
    stages = ", ".join(
        f"{int(counts[s]):,} {label}"
        for s, label in [("Applied", "applied"),
                         ("Screened", "were screened"),
                         ("Interviewed", "were interviewed"),
                         ("Offer", "got an offer"),
                         ("Hired", "were hired")])
    takeaway = hiring_takeaway(hiring)
    return f"{takeaway}\n\nStage by stage: {stages}."


def _stay_answer(frames: dict) -> str:
    """(j) How long do people stay / who leaves early?"""
    df = frames["df"]
    median_years = float(np.median(df["SurvivalTime"]))
    leavers = df[df["Attrition"] == 1]
    total = len(leavers)
    first_year = int((leavers["YearsAtCompany"] == 0).sum())
    first_two = int((leavers["YearsAtCompany"] <= 1).sum())
    return (
        f"The typical person here has been at the company "
        f"{median_years:.1f} years. The people who left mostly "
        f"went early: of the {total:,} people who left, "
        f"{first_two:,} "
        f"({first_two / total * 100:.0f}%) went within their "
        f"first two years, and {first_year:,} "
        f"({first_year / total * 100:.0f}%) in their first year "
        f"alone. The first two years are where keeping people is "
        f"won or lost."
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
    the Why People Leave drivers chart draws, same order, same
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
        f"The biggest things the people who left had in "
        f"common, across the whole workforce, are: "
        f"{listing}.{closing}"
    )


def _benefits_answer(frames: dict) -> str:
    """(l) Benefits — the coverage-tier costs from the ROI page."""
    blended = round(benefits_blended_cost(), -1)
    tiers = "; ".join(
        f"{name} ${cost:,.0f} ({share * 100:.0f}% of employees)"
        for name, cost, share in BENEFITS_TIERS)
    return (
        f"Health coverage adds about **${blended:,.0f}** per "
        f"employee per year on average, on top of salary. By "
        f"coverage: {tiers}. Those are the planning assumptions "
        f"used in this app, set out on the ROI Calculator page."
    )


# ---------------------------------------------------------------------------
# The answerer — intent patterns over the families above
# ---------------------------------------------------------------------------

_WHAT_IF_VERBS = ("fix", "improve", "raise", "stop", "promote",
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
        if role != "hr":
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

    # (i) Hiring.
    if ("hir" in qn or "applicant" in qn or "candidate" in qn
            or "funnel" in q_tokens or "recruit" in qn):
        return _hiring_answer(frames)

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
    reference implementation quote the same figures. Role
    scoping is structural: a non-HR pack contains NO person
    records at all — not even a name index — so individual
    employees are unanswerable from it, not merely filtered.
    """
    df, risk = frames["df"], frames["risk"]
    pack: dict = {
        "role": role,
        "employees": int(len(df)),
        "company_pct": float(df["Attrition"].mean()) * 100,
        "restriction_line": ROLE_RESTRICTION_LINE,
        "fallback_opening": FALLBACK_OPENING,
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
            "expected": float(sub_risk["AttritionProb1Yr"].sum()),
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
    for lever in ("manager", "benefits", "pay", "overtime",
                  "promotion"):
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
        {"characteristic": row["Protected characteristic"],
         "check": plain}
        for row in rows
        for column, plain in _CHECK_NAMES
        if row[column] == "FLAG"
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
    }

    # Pay summary + the pointer (verbatim).
    pay = pay_fix_numbers(df)
    pack["pay"] = {
        "cost": float(pay["cost"]),
        "people": int(pay["people"]),
        "pct": float(pay["pct_of_payroll"]),
        "pointer": PAY_POINTER,
    }

    # Hiring funnel.
    counts = _stage_counts(frames["hiring"])
    pack["hiring"] = {
        "takeaway": hiring_takeaway(frames["hiring"]),
        "stages": [
            ["applied", int(counts["Applied"])],
            ["were screened", int(counts["Screened"])],
            ["were interviewed", int(counts["Interviewed"])],
            ["got an offer", int(counts["Offer"])],
            ["were hired", int(counts["Hired"])],
        ],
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
    # the same list, order and source the Why People Leave
    # drivers chart uses for the active dataset. The widget's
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
    # The "Why they stay" short form (Addition 6): the chat's
    # person answers present the stay side as this research
    # line, never as a person's scores.
    pack["stay_factors"] = list(STAY_FACTORS)

    # Benefits tiers (tuples of name, cost, share).
    pack["benefits"] = {
        "blended": float(round(benefits_blended_cost(), -1)),
        "tiers": [
            {"name": str(name), "cost": float(cost),
             "share": float(share)}
            for name, cost, share in BENEFITS_TIERS
        ],
    }

    if role == "hr":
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
        high = (risk["RiskTier"] == "High Risk").to_numpy()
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
        "Ask a question about this company's numbers, in plain "
        "words, and the app answers from the same figures shown on "
        "the other pages — worked out live from the figures. Tap a "
        "suggested question or type your own below."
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

    typed = st.chat_input("Ask about this company's numbers…")
    question = typed or pending
    if question:
        history.append({"role": "user", "content": question})
        history.append({
            "role": "assistant",
            "content": answer_question(question, frames, models, role),
        })
        st.rerun()
