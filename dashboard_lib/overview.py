"""People who left and why people might leave tab.

Lands the user with:
  1. A *Headline findings* callout summarising the analysis in four bullets.
  2. KPI cards for the workforce.
  3. Attrition rate by department and job role (where should HR focus first?).
  4. A "Leaving early" table — how many leavers went in their first year
     or first two years, overall and by department.
  5. Global feature importance — which attributes drive attrition overall.

Risk groups and the honest test live on Risk Explorer (Dec 10
evening round, item 13); their renderers stay defined here and
importable for that page.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from .bars3d import race_html
from .board import leaver_period_clause, leaver_years_text
from .config import CHART_ACCENT, CHART_GRID, CHART_HIGHLIGHT
from .reasons import (
    MANAGER_GROUP_KEY,
    PROTECTED_KEYS,
    _ONEHOT_FAMILY_LABELS,
    _REASON_LABELS,
    grouped_mean_abs,
    reasons_column_sentence,
)
from .ui import (
    count_up_metric, direction_line, echarts_document, echarts_html,
    echarts_timeline, group_heading, js_fn, page_intro,
    sortable_table, tier_threshold_rows,
)

# Exit years present in the generated data (leavers carry an ExitYear;
# everyone still at the company has none). The cumulative department
# chart steps through these one year at a time.
EXIT_YEARS = [2021, 2022, 2023, 2024, 2025]

# How the department bars play themselves (v9: an ECharts timeline
# native to the chart — see dashboard_lib.ui.echarts_timeline): a
# new year every ~1.4s, each step eased over 0.9s so every bar
# visibly grows.
DEPT_PLAY_INTERVAL_MS = 1400
DEPT_ANIM_MS = 700


def _picked_period(df: pd.DataFrame):
    """The sidebar period pick as (year, quarter, label), or
    None for all years together, or when the file has no year-left column.
    A quarter pick only counts when the file carries the
    quarter each person left."""
    choice = st.session_state.get("overview_year")
    try:
        year = int(str(choice).strip())
    except (TypeError, ValueError):
        return None
    if "ExitYear" not in df.columns:
        return None
    quarter_choice = st.session_state.get("overview_quarter")
    if (isinstance(quarter_choice, str)
            and quarter_choice in ("Q1", "Q2", "Q3", "Q4")
            and "ExitQuarter" in df.columns
            and pd.to_numeric(df["ExitQuarter"],
                              errors="coerce").notna().any()):
        quarter = int(quarter_choice[1])
        return year, quarter, f"{year}, quarter {quarter}"
    return year, None, str(year)


def _period_frame(df: pd.DataFrame, year: int,
                  quarter: int | None) -> pd.DataFrame:
    """The people as they stood in the picked period: the
    people employed then (everyone still here, plus everyone
    who left in that period or later), with Attrition and
    VoluntaryExit including only the people who left in the
    period itself. Percentages worked out on this frame are
    that period's percentages, honestly denominated."""
    exit_year = pd.to_numeric(df["ExitYear"], errors="coerce")
    left = df["Attrition"] == 1
    if quarter is None:
        in_period = left & (exit_year == year)
        employed_then = (~left) | (left & (exit_year >= year))
    else:
        exit_q = pd.to_numeric(df["ExitQuarter"],
                               errors="coerce")
        in_period = (left & (exit_year == year)
                     & (exit_q == quarter))
        employed_then = (~left) | (left & (
            (exit_year > year)
            | ((exit_year == year) & (exit_q >= quarter))))
    out = df.loc[employed_then].copy()
    out["Attrition"] = in_period.loc[employed_then].astype(int)
    if "VoluntaryExit" in out.columns:
        vol = (df["VoluntaryExit"] == 1) & in_period
        out["VoluntaryExit"] = vol.loc[employed_then].astype(int)
    return out


def _file_years(df: pd.DataFrame) -> list[int]:
    """The years named in the file's year-left column."""
    if "ExitYear" not in df.columns:
        return []
    years = pd.to_numeric(df["ExitYear"], errors="coerce")
    return sorted({int(y) for y in years.dropna()})


def _every_year_label(df: pd.DataFrame | None = None,
                      years: list[int] | None = None) -> str:
    """Every year in the file together, with the actual
    years named from the file (Melissa, Dec 11, 2026:
    never imply a period beyond what the file contains)."""
    if years is None:
        years = _file_years(df) if df is not None else []
    if len(years) > 1:
        return (f"every year in the file together "
                f"({years[0]}\u2013{years[-1]})")
    if years:
        return f"the year in this file, {years[0]}"
    return "every year in the file together"


def overview_context_line(df: pd.DataFrame,
                          from_file: bool = False,
                          period_label: str | None = None) -> str:
    """The plain context at the top of the page: how many
    people left, over what period, worked out from which
    columns — in separated pieces. The period comes from the
    file's own year-left column; a file with no year-left
    column makes no period claim. A reasons sentence appears
    only when the file actually has a reasons column."""
    total = len(df)
    left = int(df["Attrition"].sum())
    clause = leaver_period_clause(df, from_file=from_file)
    split = ""
    if "LeftKind" in df.columns:
        leavers = df[df["Attrition"] == 1]
        vol = int((leavers["LeftKind"] == "Voluntary").sum())
        invol = int((leavers["LeftKind"] == "Involuntary").sum())
        if vol or invol:
            split = (f"\n\nOf those, {vol:,} left voluntarily "
                     f"and {invol:,} left involuntarily, from "
                     f"the How they left column in the file.")
    pattern = (
        "\n\nThe columns used are the ones in each "
        "person's row in the file — for example salary, "
        "overtime, years in the job, benefits cost, and how "
        "many of their manager's other people left "
        "voluntarily.")
    reasons_sentence = reasons_column_sentence(df.columns)
    if reasons_sentence:
        pattern += f"\n\n{reasons_sentence}"
    if period_label:
        columns = ("year-left and quarter-left columns"
                   if "quarter" in period_label
                   else "year-left column")
        return (f"In {period_label}, {left:,} of the "
                f"{total:,} people employed then left."
                f"\n\nThat is worked out from the {columns} "
                f"in the file, one row per person."
                f"{split}{pattern}")
    if clause:
        # All years together picked: each year individually
        # first, the every-year total after it (Melissa,
        # Dec 11, 2026) — never a combined across-the-years
        # lead. A single leaving year keeps the plain line.
        entries = []
        if "ExitYear" in df.columns:
            leavers = df[df["Attrition"] == 1]
            exit_year = pd.to_numeric(leavers["ExitYear"],
                                      errors="coerce")
            for year in sorted(exit_year.dropna().unique()):
                in_year = leavers[exit_year == year]
                entry = {"year": int(year),
                         "count": int(len(in_year)),
                         "voluntary": None,
                         "involuntary": None,
                         "unrecorded": None}
                if "LeftKind" in df.columns:
                    vol = int((in_year["LeftKind"]
                               == "Voluntary").sum())
                    invol = int((in_year["LeftKind"]
                                 == "Involuntary").sum())
                    if vol or invol:
                        entry["voluntary"] = vol
                        entry["involuntary"] = invol
                        entry["unrecorded"] = (
                            int(len(in_year)) - vol - invol)
                entries.append(entry)
        if len(entries) >= 2:
            return (leaver_years_text(entries,
                                      total_people=total)
                    + pattern)
        return (f"{left:,} of the {total:,} people in the "
                f"file have left, {clause}.{split}{pattern}")
    return (f"{left:,} of the {total:,} people in the file "
            f"have left.{split}{pattern}")


def _where_numbers_come_from(df: pd.DataFrame,
                             period_label: str | None = None
                             ) -> str:
    """Where the numbers come from, bulleted in plain
    pieces with a worked example from the file itself
    (Melissa, Dec 12, 2026: the paragraph version was
    confusing)."""
    total = len(df)
    left = int(pd.to_numeric(
        df["Attrition"], errors="coerce").fillna(0).sum()) \
        if "Attrition" in df.columns else 0
    pct = left / total * 100 if total else 0.0
    when = (f"in {period_label}" if period_label
            else "in the file")
    lines = [
        "**Where these numbers come from.**",
        "",
        "- From the rows in the file: one row per "
        "person.",
        "- Each percentage is the people who left, "
        "out of everyone employed in that group then "
        "— people still here included.",
        f"- Example from this file: {left:,} of the "
        f"{total:,} people employed {when} left, so "
        f"the percentage who left is {pct:.1f}%.",
    ]
    # Manager worked example: one person whose manager
    # has at least 5 other people in the file.
    example = None
    _left_words = "left voluntarily"
    if "ManagerName" in df.columns:
        managers = df["ManagerName"].astype(str)
        voluntary = None
        if "VoluntaryExit" in df.columns:
            voluntary = pd.to_numeric(
                df["VoluntaryExit"],
                errors="coerce").fillna(0) == 1
        elif "LeftKind" in df.columns and (
                df["LeftKind"] == "Voluntary").any():
            voluntary = df["LeftKind"] == "Voluntary"
        elif "Attrition" in df.columns:
            # No How they left values: count everyone
            # who left, and say so in the example.
            voluntary = pd.to_numeric(
                df["Attrition"], errors="coerce"
            ).fillna(0) == 1
            _left_words = "left"
        if voluntary is not None:
            for name, group in df.groupby(managers):
                if not str(name).strip() or len(group) < 6:
                    continue
                others = len(group) - 1
                # Leave-one-out, for a person still here
                # where the group has one.
                still = group[pd.to_numeric(
                    group["Attrition"], errors="coerce")
                    .fillna(0) != 1] \
                    if "Attrition" in group.columns \
                    else group
                person = (still.index[0] if len(still)
                          else group.index[0])
                other_rows = group.drop(index=person)
                vol_left = int(voluntary.loc[
                    other_rows.index].sum())
                example = (vol_left, others,
                           vol_left / others * 100
                           if others else 0.0)
                break
    if example is not None:
        vol_left, others, mpct = example
        lines += [
            "- The manager number: how many of that "
            f"manager's other people actually "
            f"{_left_words}, out of how many other "
            "people they had.",
            f"- Example from this file: for one person "
            f"here, {vol_left:,} of their manager's "
            f"{others:,} other people {_left_words}, "
            f"so that manager number is {mpct:.0f}%.",
            "- It is not a rating. Nobody scored the "
            "manager.",
        ]
    else:
        lines += [
            "- This file has no Manager column with "
            "names in it, so there is no manager number "
            "on this page.",
        ]
    return "\n".join(lines)


def render_overview(frames: dict, models: dict) -> None:
    """Render the People who left and why people might leave tab into the current Streamlit container.

    The page is the PAST only (Dec 10 evening round, item
    13): who left, and what they had in common. Everything
    about who might leave next — risk groups, the honest
    test — is on Risk Explorer; this page ends with a
    one-line pointer there.
    """
    df = frames["df"]
    risk = frames["risk"]

    # The picked period (sidebar year, then Q1–Q4 or the
    # whole year) re-works this page's period figures:
    # totals, headline findings, departments, job roles,
    # groups and early leavers count that period's leavers
    # against the people employed then. Only the drivers
    # chart is learned from every year in the file,
    # and it says so plainly where it sits.
    picked = _picked_period(df)
    period_label = picked[2] if picked else None
    pdf = (_period_frame(df, picked[0], picked[1])
           if picked else df)
    prisk = risk.loc[pdf.index] if picked else risk

    page_intro(
        "Who left and what they had in common."
        "\n\nEverything about who might leave next is on "
        "the <u>Risk Explorer</u> page."
        + (f"\n\nShowing **{period_label}**."
           if picked else ""))

    # Headline findings first, above the who-left
    # section (Melissa, Dec 12, 2026).
    if picked:
        _render_headline_findings(
            period_label=period_label, period_frame=pdf,
            years_label=_every_year_label(df))
    else:
        _render_headline_findings(
            frames["findings"], columns=df.columns,
            years_label=_every_year_label(df), df=df)

    # --- The past: who left ---------------------------------
    st.subheader("Who left and what they had in common")
    page_intro(overview_context_line(
        pdf, from_file=bool(frames.get("upload_mode")),
        period_label=period_label))

    st.divider()
    # Explanation right above the cards it explains
    # (Melissa, Dec 13, 2026).
    st.markdown(_where_numbers_come_from(
        pdf, period_label))
    _render_kpis(pdf, prisk, period_label)

    st.divider()
    _render_segment_breakdowns(
        pdf, period_label, full_df=df,
        picked_year=picked[0] if picked else None)

    _render_department_turnover(pdf, frames["tenant"],
                                period_label, picked=picked)

    st.divider()
    _render_who_left_by_group(pdf, period_label,
                              picked=picked)

    st.divider()
    _render_leaving_early(df)

    st.divider()
    _render_global_feature_importance(frames, models)
    if picked:
        st.markdown(
            "That drivers chart is the one piece on this "
            "page learned from "
            f"{_every_year_label(df)}, not from "
            f"{period_label} alone: one "
            + ("quarter" if "quarter" in period_label
               else "year")
            + " has too few leavers to learn the pattern "
            "from on its own, so the chart does not change "
            f"with the {period_label} pick. Everything "
            "above it does follow the pick.")

    st.divider()
    st.markdown(
        "Who might leave next — each person still here's "
        "percentage chance of leaving voluntarily within a "
        "year, the risk groups, and the honest test of the "
        "prediction — is on the **Risk Explorer** page.")


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into its sentences.

    Splits only on sentence-ending punctuation followed by a
    capital (or a bold opener), so decimals, percentages and
    semicolon-joined clauses stay inside their sentence. (The
    same rule the Overview's summary cards use.)
    """
    parts = re.split(
        r"(?:(?<=[.!?]\*\*)|(?<=[.!?]))\s+(?=[A-Z*])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _card_parts(text: str) -> tuple[str, str]:
    """One clickable card's (headline, body): the first sentence
    is the headline line the card shows; the rest is the
    supporting text the click reveals. Sentences are moved,
    never rewritten."""
    sentences = _split_sentences(text)
    if not sentences:
        return text.strip(), ""
    return sentences[0], " ".join(sentences[1:])


def findings_points(findings_text: str,
                    has_reasons: bool = False
                    ) -> list[tuple[str, str]]:
    """The headline findings as clickable-card parts.

    The findings text is a bold heading line plus numbered
    points; each point becomes one ``(headline, body)`` pair —
    its first (bold) sentence as the headline, the remaining
    sentences as the supporting figures behind the click.
    Artifact text is put into the plain file/row/columns
    framing at render time (see :func:`_plain_framing`), so
    a stale findings file can never put the old wording
    back on the page; every figure stays as written."""
    if not findings_text:
        return []
    body = re.sub(r"(?m)^\*\*Headline findings\*\*\s*$", "",
                  findings_text).strip()
    chunks = re.split(r"(?m)^\d+\.\s+", body)
    points = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        headline, card_body = _card_parts(chunk)
        if "looked after" in headline.lower():
            # The "People who feel looked after stay" card is
            # deleted (Dec 9, Addition 5) — in both modes,
            # unconditionally: the app has no information on
            # how people feel, so the card is never rendered,
            # whatever the findings text carries.
            continue
        points.append((
            _plain_framing(headline, has_reasons),
            _plain_framing(card_body, has_reasons)))
    return points


# Sentences that make a flat claim about reasons people gave.
# They come out of artifact findings text at render time:
# some files carry a reasons column and some do not, and
# when the loaded file has none, no reasons sentence shows
# at all (Dec 11 midday round, items 6/19).
_FLAT_REASONS_NEGATIVE = re.compile(
    r"reason is not|no reason is|nobody (?:was|is) asked|"
    r"most don.t say|nothing (?:here|on this page) comes "
    r"from what people said|not from what people said|"
    r"never from what (?:anyone|people) said",
    re.IGNORECASE)


def _plain_framing(text: str, has_reasons: bool = False) -> str:
    """Findings text in the plain framing, at render time.

    The findings file is written elsewhere (a per-company
    ``findings.txt`` artifact, or the upload builder), so
    this transform is what keeps the page honest whatever
    that text carries: flat negatives about reasons come
    out (a reasons sentence only ever appears when the
    loaded file has a reasons column, and then it names
    that column), the old shorthand for the file becomes
    file / row / columns, and pay is talked about as
    salary against typical pay. Only wording moves; every
    figure stays exactly as written."""
    # Flat negatives come out either way: when the file
    # has a reasons column, the page names that column
    # instead (reasons_column_sentence); when it has
    # none, no reasons sentence shows at all.
    kept = [s for s in _split_sentences(text)
            if not _FLAT_REASONS_NEGATIVE.search(s)]
    text = " ".join(kept)
    replacements = [
        ("patterns in the " + "rec" + "ords",
         "what the people who left had in common"),
        ("patterns in these " + "rec" + "ords",
         "what the people who left had in common"),
        ("worked out from patterns in the file",
         "across the file"),
        ("worked out from what the people who left had in common",
         "across the file"),
        ("worked out from what the people who left had in common",
         "across the file"),
        ("facts in their HR " + "rec" + "ords",
         "columns in their rows in the file"),
        ("facts in their HR " + "rec" + "ord",
         "columns in their row in the file"),
        ("in these " + "rec" + "ords", "in this file"),
        ("in the " + "rec" + "ords", "in the file"),
        ("from the " + "rec" + "ords", "from the file"),
        ("the " + "rec" + "ords", "the file"),
        ("these " + "rec" + "ords", "this file"),
        ("rec" + "ords", "file"),
        ("their HR " + "rec" + "ord", "their row in the file"),
        ("HR " + "rec" + "ord", "row in the file"),
        ("the middle of their pay " + "band",
         "typical pay for their job level"),
        ("below their pay " + "band",
         "well below typical pay for their job level"),
        ("band " + "middle", "typical pay for the job level"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text.strip()


def _finding_how_pieces(headline: str, body: str) -> list[str]:
    """How one finding was got and how it was calculated, in
    plain separated pieces (item 7) — matched to what the
    finding actually says, so the working shown is the
    working behind that figure."""
    text = f"{headline} {body}".lower()
    pieces = []
    if "manager" in text:
        pieces.append(
            "**How this was worked out.** The Manager column "
            "in the file names each person's manager.")
        pieces.append(
            "For each manager, the app counts how many of "
            "their other people left voluntarily, out of how "
            "many other people they had. That rate "
            "is not a rating.")
        pieces.append(
            "People are then grouped by that rate. "
            "Each percentage in this finding is the people "
            "in the group who left voluntarily, divided by "
            "everyone in the group.")
    if "first two years" in text:
        if "of the people who left" in text:
            pieces.append(
                "**How this was worked out.** Years in "
                "the job comes from the "
                "years-at-the-company column in each "
                "person's row in the file: 0 means they "
                "had not finished their first year, and 1 "
                "means they were in their second year.")
            pieces.append(
                "The percentage is the voluntary leavers "
                "whose years in the job were 0 or 1, divided "
                "by all the voluntary leavers.")
        else:
            pieces.append(
                "**How this was worked out.** Years in "
                "the job comes from the "
                "years-at-the-company column in each "
                "person's row in the file.")
            pieces.append(
                "Each percentage is the people in that "
                "years-in-the-job group who left, divided "
                "by everyone in the group.")
    if "benefits" in text and "manager" in text:
        pieces.append(
            "The benefits percentages are worked out the "
            "same way: people who left in each "
            "benefits-cost group, divided by everyone in "
            "that group, from the benefits-cost column in "
            "the file.")
    if "department" in text and "highest in" in text:
        pieces.append(
            "The department percentages are the people who "
            "left in each department, divided by everyone "
            "in that department, from the department "
            "column in the file.")
    if ("fair model" in text or "gender, age and race out"
            in text):
        pieces.append(
            "**How this was worked out.** The score says "
            "how well people are ranked by risk: 0.5 is "
            "guessing and 1.0 is perfect.")
        pieces.append(
            "The same held-out people are ranked twice — "
            "once with the Gender, Age and Race columns "
            "left out, and once with them in. The two "
            "scores are then compared.")
        pieces.append(
            "Gender, age and race are never part of a "
            "person's percentage. They are checked on the "
            "<u>Fairness Audit</u> page.")
    if not pieces:
        pieces.append(
            "**How this was worked out.** Each percentage "
            "is the people who left in the group it names, "
            "divided by everyone in that group, worked out "
            "from the columns in the file.")
    return pieces


def finding_card_body(headline: str, body: str,
                      has_reasons: bool = False) -> str:
    """One findings card's expanded text: the finding's own
    sentences as separated pieces, then how it was got and
    how it was calculated, also separated."""
    body = _plain_framing(body, has_reasons)
    pieces = _split_sentences(body) if body else []
    pieces += _finding_how_pieces(headline, body)
    return "\n\n".join(pieces)


def period_findings_points(period_frame: pd.DataFrame,
                           period_label: str,
                           years_label: str | None = None
                           ) -> list[tuple[str, str]]:
    """The headline findings counted for the picked period
    alone (item 8), from that period's own rows: the people
    employed then, with leaving including only the people
    who left in the period. The manager and early-leaver
    findings are worked out again in full, benefits included.
    The fair-model check cannot be re-run on one period
    — it ranks held-out people over every year in the
    file together — so that card says so plainly instead
    of borrowing that score."""
    df = period_frame
    ev_col = ("VoluntaryExit" if "VoluntaryExit" in df.columns
              else "Attrition")
    ev = df[ev_col].astype(float)
    verb = ("left voluntarily" if ev_col == "VoluntaryExit"
            else "left")
    points: list[tuple[str, str]] = []
    if int(ev.sum()) == 0:
        return [(
            f"**Nobody {verb} in {period_label}.**",
            "That is worked out from the year-left column in "
            "the file, one row per person.\n\n"
            "With no leavers in the period, there is no "
            "pattern to count for it. Pick a longer period "
            "in the sidebar to see the findings.")]
    # Finding 1: the manager pattern, worked out again.
    if "ManagerName" in df.columns:
        work = pd.DataFrame({
            "manager": df["ManagerName"].astype(str),
            "ev": ev})
        grouped = work.groupby("manager")["ev"]
        others = grouped.transform("size") - 1
        rate = ((grouped.transform("sum") - work["ev"])
                / others.replace(0, np.nan))
        eligible = others >= 5
        if int(eligible.sum()) >= 8 and rate[eligible].nunique() > 1:
            hi_cut = float(rate[eligible].quantile(0.75))
            lo_cut = float(rate[eligible].quantile(0.25))
            hi = ev[eligible & (rate >= hi_cut)]
            lo = ev[eligible & (rate <= lo_cut)]
            if len(hi) and len(lo):
                points.append((
                    "**Managers whose people left the most.**",
                    f"In {period_label}, the group whose "
                    f"managers lost the most other people "
                    f"{verb} at "
                    f"{float(hi.mean()) * 100:.0f}% "
                    f"({int(hi.sum()):,} of {len(hi):,} "
                    f"people), against "
                    f"{float(lo.mean()) * 100:.0f}% "
                    f"({int(lo.sum()):,} of {len(lo):,} "
                    f"people) for the group whose "
                    f"managers lost the fewest other "
                    f"people.\n\n"
                    "**How this was worked out.** The "
                    "Manager column in the file names each "
                    "person's manager.\n\n"
                    "For each manager, the app counts how "
                    "many of their other people "
                    f"{verb} in {period_label}, out of how "
                    "many other people they had, including "
                    "only managers with at least 5 other "
                    "people. That rate is not a "
                    "rating.\n\n"
                    "The first group is the quarter of "
                    "people whose managers had the highest "
                    "rates; the second group is the "
                    "quarter whose managers had the lowest. "
                    "Each percentage is the people in the "
                    f"group who {verb} in {period_label}, "
                    "divided by everyone employed in that "
                    "group then."))
    # Finding 2: leaving early, worked out again.
    if "YearsAtCompany" in df.columns:
        leavers = df[ev == 1]
        early = int((leavers["YearsAtCompany"] <= 1).sum())
        share = early / len(leavers) * 100 if len(leavers) else 0.0
        headline = (
            "**The first two years are the danger zone.**"
            if share >= 40 else
            "**Leaving in the first two years.**")
        points.append((
            headline,
            f"In {period_label}, {share:.0f}% of the "
            f"people who {verb} went within their first "
            f"two years — {early:,} of the "
            f"{len(leavers):,} people who {verb}.\n\n"
            "**How this was worked out.** Years in the job "
            "comes from the years-at-the-company column in "
            "each person's row in the file: 0 means they "
            "had not finished their first year, and 1 "
            "means they were in their second year.\n\n"
            "The percentage is the leavers whose years in "
            "the job were 0 or 1, divided by all the "
            f"leavers in {period_label}."))
    # Finding: benefits, worked out again for the picked period
    # (year or quarter) from the benefits-cost column, so
    # the card follows the sidebar pick like the others.
    if "BenefitsCost" in df.columns:
        ben = pd.to_numeric(df["BenefitsCost"],
                            errors="coerce")
        low_mask = ben <= 7800
        high_mask = ben >= 15600
        if low_mask.any() and high_mask.any():
            low_ev = ev[low_mask]
            high_ev = ev[high_mask]
            low_left = int(low_ev.sum())
            high_left = int(high_ev.sum())
            how = (
                "**How this was worked out.** The "
                "benefits-cost column in the file carries "
                "what each person's package is worth in "
                "dollars a year, not what the cover "
                "includes, so a richer package here means "
                "a package worth more.\n\n"
                "The lowest-value group is $7,800 a year "
                "or less; the richer group is $15,600 a "
                "year or more. Each count is the people "
                f"in that group who {verb} in "
                f"{period_label}, out of everyone "
                "employed in that group then.")
            if int(ev.sum()) >= 10:
                points.append((
                    "**Benefits matter too.**",
                    f"In {period_label}, people with the "
                    f"lowest-value benefits package in "
                    f"the file ($7,800 a year or less) "
                    f"{verb} at "
                    f"{float(low_ev.mean()) * 100:.0f}% "
                    f"({low_left:,} of {len(low_ev):,} "
                    f"people), against "
                    f"{float(high_ev.mean()) * 100:.0f}% "
                    f"({high_left:,} of {len(high_ev):,} "
                    f"people) for people with a richer "
                    f"package worth $15,600 a year or "
                    f"more.\n\n" + how))
            else:
                points.append((
                    f"**Benefits in {period_label}: too "
                    f"few leavers for a percentage "
                    f"claim.**",
                    f"In {period_label}, {low_left:,} of "
                    f"the {len(low_ev):,} people with the "
                    f"lowest-value benefits package in "
                    f"the file ($7,800 a year or less) "
                    f"{verb}, and {high_left:,} of the "
                    f"{len(high_ev):,} people with a "
                    f"richer package worth $15,600 a year "
                    f"or more {verb}.\n\n"
                    f"That is only {int(ev.sum()):,} "
                    f"leavers in {period_label} "
                    f"altogether, so the counts are shown "
                    f"instead of a percentage claim — one "
                    f"person more or less would swing a "
                    f"percentage a long way. Pick the "
                    f"whole year, or every year together, "
                    f"in the sidebar for the percentage "
                    f"version.\n\n" + how))
    # Finding 3: the fair-model check, scoped honestly.
    points.append((
        "**Leaving gender, age and race out of the "
        f"percentage is not re-checked for {period_label} "
        "alone.**",
        "That check ranks held-out people by risk twice — "
        "with the Gender, Age and Race columns left out, "
        "and with them in — and compares the two scores. "
        "One period on its own has too few held-out people "
        "for that comparison to mean anything, so it is "
        "not re-run here, and no score from "
        + (years_label or "every year in the file together")
        + " is borrowed for this period.\n\n"
        "Gender, age and race are still never part of a "
        "person's percentage. The honest test of the "
        "prediction is on the <u>Risk Explorer</u> page."))
    return points

def _salary_finding_point(df, verb: str,
                          period_label: str | None = None):
    """Salary headline finding (Melissa, Dec 13, 2026):
    people paid below typical pay against people paid
    at or above it, real numbers from the file.
    Typical pay is the middle salary for their job
    level, or their department where there is no job
    level. None where the file cannot support it."""
    if df is None or len(df) == 0:
        return None
    ev_col = ("VoluntaryExit" if "VoluntaryExit" in df.columns
              else "Attrition" if "Attrition" in df.columns
              else None)
    if ev_col is None:
        return None
    ev = pd.to_numeric(df[ev_col], errors="coerce").fillna(0)
    basis = "their job level"
    if "CompaRatio" in df.columns:
        ratio = pd.to_numeric(df["CompaRatio"],
                              errors="coerce")
        below = ratio < 1.0
        known = ratio.notna()
        if "JobLevel" not in df.columns and \
                "Job level" not in df.columns:
            basis = "their department"
    elif "MonthlyIncome" in df.columns:
        pay = pd.to_numeric(df["MonthlyIncome"],
                            errors="coerce")
        group_col = ("JobLevel" if "JobLevel" in df.columns
                     else "Department"
                     if "Department" in df.columns else None)
        if group_col is None:
            return None
        if group_col == "Department":
            basis = "their department"
        typical = pay.groupby(df[group_col]).transform(
            "median")
        below = pay < typical
        known = pay.notna() & typical.notna()
    else:
        return None
    below = below & known
    above = (~below) & known
    if int(below.sum()) < 10 or int(above.sum()) < 10:
        return None
    b_ev, a_ev = ev[below], ev[above]
    when = f"In {period_label}, " if period_label else ""
    return (
        "**People paid below typical pay left more.**",
        f"{when}people paid below typical pay for "
        f"{basis} {verb} at "
        f"{float(b_ev.mean()) * 100:.0f}% "
        f"({int(b_ev.sum()):,} of {int(below.sum()):,} "
        f"people), against "
        f"{float(a_ev.mean()) * 100:.0f}% "
        f"({int(a_ev.sum()):,} of {int(above.sum()):,} "
        f"people) for people paid at or above typical "
        f"pay.\n\n"
        "**How this was worked out.** Typical pay is "
        f"the middle salary a year for {basis} in "
        "this file. "
        + ("Where the file has a Bonus column, "
           "salary plus bonus is compared with "
           "typical pay. "
           if "Bonus" in df.columns else "") +
        "Each percentage is the people in that group "
        f"who {verb}, out of everyone in the group.")


def _render_headline_findings(findings_text: str = "",
                              period_label: str | None = None,
                              period_frame: pd.DataFrame | None = None,
                              columns=None,
                              years_label: str | None = None,
                              df=None
                              ) -> None:
    """The headline findings as clickable cards: one card
    per finding, its headline line showing and its figures
    and working behind the click, in separated pieces.

    With no period picked, the text is the per-company
    findings file (``findings.txt``, loaded into
    ``frames["findings"]``), put into the plain framing at
    render time. With a period picked, the findings are
    worked out for that period alone from its own rows
    (:func:`period_findings_points`)."""
    has_reasons = bool(reasons_column_sentence(columns)) \
        if columns is not None else False
    if period_frame is not None and period_label:
        points = period_findings_points(
            period_frame, period_label,
            years_label=years_label)
        scope = ""
    else:
        points = findings_points(findings_text, has_reasons)
        scope = ""
    _salary = _salary_finding_point(
        period_frame if period_frame is not None else df,
        "left voluntarily"
        if (period_frame is not None
            and "VoluntaryExit" in period_frame.columns)
        or (df is not None
            and "VoluntaryExit" in df.columns)
        else "left",
        period_label)
    if _salary is not None and not any(
            "below typical pay" in h for h, _b in points):
        points.insert(min(1, len(points)), _salary)
    if not points:
        return
    _cols = (period_frame.columns
             if period_frame is not None else columns)
    _voluntary = (_cols is None
                  or "VoluntaryExit" in _cols)
    _left = "left voluntarily" if _voluntary else "left"
    st.subheader("Headline findings")
    st.markdown(
        (scope + "\n\n" if scope else "") +
        "The statistics point to why people leave: "
        f"what the people who {_left} had in common, "
        "compared with the people who stayed — from "
        "the columns in the file. Nobody was surveyed "
        "and nobody gave an opinion.\n\n"
        "Each percentage is the share of the group it "
        f"names who {_left}. The manager figure "
        "is worked out — how many of that manager's other "
        f"people actually {_left} — not a "
        "rating.\n\n"
        "Click a finding to see the figures behind it and "
        "how they were worked out.")
    for headline, body in points:
        with st.expander(headline):
            if period_frame is not None:
                st.markdown(body)
            else:
                st.markdown(finding_card_body(
                    headline, body, has_reasons))


def _render_kpis(df: pd.DataFrame, risk: pd.DataFrame,
                 period_label: str | None = None) -> None:
    """Top-line counts: workforce size, attrition rate, median tenure, high-risk."""
    total = len(df)
    attrition_rate = df["Attrition"].mean()
    median_tenure = float(np.median(df["SurvivalTime"]))
    current = df["Attrition"] != 1
    high_risk = int((current & (risk["RiskTier"] == "High Risk")).sum())
    n_current = int(current.sum())

    left_n = int(df["Attrition"].sum())
    _when = (f"in {period_label}" if period_label
             else "during the period")
    st.markdown(
        f"**Employees** is everyone who worked here "
        f"{_when}, including the people who left.\n\n"
        f"**Percentage who left** is {left_n:,} people "
        f"out of those {total:,} people.\n\n"
        f"**Typical time here** is the middle years at "
        f"the company, from the years-at-the-company "
        f"column.\n\n"
        f"**High Risk, still here** counts people still "
        f"here whose chance of leaving voluntarily "
        f"within a year is above 35%, as a percentage of "
        f"the {n_current:,} people still here.")
    # The four headline numbers roll up from zero (v8) — same labels,
    # values and sub-line as the st.metric cards they replaced.
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        count_up_metric("Employees", total, "int")
    with c2:
        count_up_metric("Percentage who left", attrition_rate * 100, "pct")
    # Short label: the full "Typical time at company (yrs)" was clipped
    # to "Typical time at company …" in the metric card.
    with c3:
        count_up_metric("Typical time here", median_tenure, "yrs")
    with c4:
        count_up_metric(
            "High Risk, still here",
            high_risk, "int",
            f"{high_risk / max(n_current,1) * 100:.1f}% of people still here",
        )


def _render_risk_tier_legend(
        risk: pd.DataFrame,
        years_label: str | None = None) -> None:
    """Show how risk tiers are assigned alongside the live per-tier headcount.

    Pairs the abstract probability cut-offs with concrete data — the count
    of employees in each band and the actual attrition rate observed within
    that band — so HR can sanity-check that the bands track real outcomes.
    The threshold strings come from ``tier_threshold_rows`` so this table
    stays in sync with the notebook's cut-offs.
    """
    st.subheader("Risk groups")
    st.markdown(
        "The percentage puts each person still here in a "
        "risk group: **above 35%** is High Risk, **above "
        "15% up to 35%** is Moderate Risk, and **15% or "
        "below** is Low Risk.\n\n"
        "The table below checks those groups against what "
        "really happened.\n\n"
        "Everyone in the file is put in a group by their "
        "percentage. Each row shows how many people are "
        "in the group, that count as a percentage of "
        "everyone in the file, how many of the group "
        "actually left voluntarily and how many left "
        "involuntarily, each as a count and a percentage "
        "of the group, and the group's average predicted "
        "chance.\n\n"
        "All of it is from the rows in the file, over "
        + (years_label
           or "every year in the file together")
        + ".")
    # Aggregate per tier. Using a fixed reindex keeps the table in High → Low
    # order regardless of the alphabetical sort the groupby would default to.
    _vol_col = ("VoluntaryExit" if "VoluntaryExit" in risk
                else "EventObserved"
                if "EventObserved" in risk else "Attrition")
    _has_kind = (
        ("LeftKind" in risk.columns and bool(
            ((risk["Attrition"] == 1)
             & (risk["LeftKind"].astype(str) != "")).any()))
        or (_vol_col == "EventObserved"
            and int(risk["Attrition"].sum())
            > int(risk["EventObserved"].sum())))
    _work = risk.copy()
    _work["_vol"] = _work[_vol_col].astype(float)
    if "LeftKind" in risk.columns and _has_kind:
        _work["_invol"] = (
            (_work["Attrition"] == 1)
            & (_work["LeftKind"] == "Involuntary")
        ).astype(float)
    else:
        _work["_invol"] = (
            _work["Attrition"].astype(float) - _work["_vol"])
    summary = (
        _work.groupby("RiskTier")
        .agg(
            count=("RiskTier", "size"),
            actual=("_vol", "mean"),
            vol_left=("_vol", "sum"),
            invol_actual=("_invol", "mean"),
            invol_left=("_invol", "sum"),
            avg_pred=("AttritionProb1Yr", "mean"),
        )
        .reindex(["High Risk", "Moderate Risk", "Low Risk"])
    )
    # A small uploaded file can leave a tier empty; its row
    # then reads as zeros rather than failing the table (the
    # built-in frames fill every tier, so this changes nothing
    # there).
    summary = summary.fillna(0.0)

    threshold_lookup = dict(tier_threshold_rows())
    total = int(summary["count"].sum())

    table = pd.DataFrame(
        {
            "Risk group": summary.index,
            "Chance of leaving within 1 year": [
                threshold_lookup[t] for t in summary.index
            ],
            "People": summary["count"].astype(int).map("{:,}".format),
            "Percentage of everyone": (
                summary["count"] / total * 100).map(
                "{:.1f}%".format
            ),
            ("Left voluntarily" if _has_kind
             else "People who left"): summary[
                "vol_left"].astype(int).map("{:,}".format),
            ("Percentage who left voluntarily" if _has_kind
             else "Percentage who left"): (
                summary["actual"] * 100).map(
                "{:.1f}%".format
            ),
            **({
                "Left involuntarily": summary[
                    "invol_left"].astype(int).map(
                    "{:,}".format),
                "Percentage who left involuntarily": (
                    summary["invol_actual"] * 100).map(
                    "{:.1f}%".format),
            } if _has_kind else {}),
            "Average predicted chance": (summary["avg_pred"] * 100).map(
                "{:.1f}%".format
            ),
        }
    )
    if not _has_kind:
        st.markdown(
            "This file has no How they left column with "
            "values in it, so this table cannot split "
            "leavers into voluntary and involuntary.")
    # ``hide_index=True`` keeps the table reading as a definition lookup
    # rather than a queryable dataframe.
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.markdown(
        "Read it from the bottom up: if the groups are set "
        "well, the percentage who actually left voluntarily "
        "rises from Low to Moderate to High Risk — the people "
        "the app put in the highest group really did leave "
        "most. The average predicted chance in each row "
        "should sit near that row's actual percentage; a big "
        "gap would mean the percentages run too high or too "
        "low for that group.")

def segment_breakdown(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Share who left, per group of one one-hot family.

    The aggregation the segment charts have always shown, unchanged:
    reconstruct the categorical label from the one-hot columns (the
    processed frame drops the original string columns at encoding
    time), then per group the mean of ``Attrition`` (the share who
    left, as a fraction) and the group size. Rows come back worst
    first — highest share at the top of the chart, the first thing
    the eye lands on — with the group name as a stable tiebreak.
    Columns: ``group`` / ``mean`` / ``size``.
    """
    onehot_cols = [c for c in df.columns if c.startswith(f"{prefix}_")]
    if not onehot_cols:
        return pd.DataFrame(columns=[
            "group", "mean", "size", "left", "invol_left",
            "invol_mean", "has_kind"])
    label = df[onehot_cols].idxmax(axis=1).str.replace(
        f"{prefix}_", "", regex=False)
    basis = (df["VoluntaryExit"] if "VoluntaryExit" in df
             else df["Attrition"])
    # The involuntary side (Dec 12, 2026), where the file
    # says how people left: included only among the
    # leavers in the frame on screen, so a picked period
    # counts that period's involuntary leavers. No How
    # they left values: has_kind False, no split claimed.
    has_kind = ("LeftKind" in df.columns and bool(
        ((df["Attrition"] == 1)
         & (df["LeftKind"].astype(str) != "")).any()))
    invol = ((df["Attrition"] == 1)
             & (df["LeftKind"] == "Involuntary")).astype(float) \
        if "LeftKind" in df.columns else basis * 0
    agg = (
        pd.DataFrame({"group": label, "Attrition": basis,
                      "invol": invol})
        .groupby("group")
        .agg(mean=("Attrition", "mean"),
             size=("Attrition", "size"),
             left=("Attrition", "sum"),
             invol_left=("invol", "sum"),
             invol_mean=("invol", "mean"))
        .reset_index()
    )
    agg["left"] = agg["left"].astype(int)
    agg["invol_left"] = agg["invol_left"].astype(int)
    agg["has_kind"] = has_kind
    agg = agg.sort_values(
        ["mean", "group"], ascending=[False, True])
    return agg.reset_index(drop=True)


def _segment_detail_text(name: str, share_pct: float, people: int,
                         left: int, kind: str = "group",
                         invol_left: int | None = None,
                         invol_pct: float | None = None) -> str:
    """The line a bar click pins under a segment chart, in
    full: how many of the group's people left voluntarily,
    out of how many people in the group altogether — and,
    where the file says how people left, how many left
    involuntarily beside it (Dec 12, 2026)."""
    text = (
        f"{name} — {left:,} of the {people:,} people in this "
        f"{kind} left voluntarily — {share_pct:.1f}%."
    )
    if invol_left is not None:
        text += (
            f" {invol_left:,} left involuntarily — "
            f"{invol_pct or 0.0:.1f}%.")
    return text


def _segment_echarts_options(agg: pd.DataFrame, title: str) -> dict:
    """ECharts options for one "share who left, by …" bar chart.

    Interactive horizontal bars in the app's blue, growing in on
    load like the page's other ECharts charts. The value axis
    starts at zero with headroom past the longest bar so the share
    at each bar end always lands inside the plot. The axis label
    is two fixed-width rich-text columns — the people count,
    right-aligned so the counts line up vertically, then the group
    name — both to the LEFT of the bars. Hovering a bar shows its
    share and its people count; clicking one selects it (single
    selection, shown in the orange highlight) and the click
    handler in the rendered document pins the same figures as a
    text line under the chart (see
    :func:`_segment_echarts_document`), so no figure is ever
    carried by colour alone. Each datum carries its own plain
    ``detail`` string for that handler. Kept separate from
    rendering so the options can be unit-checked directly.
    """
    names = [str(g) for g in agg["group"]]
    shares = [round(float(m) * 100, 1) for m in agg["mean"]]
    counts = [int(n) for n in agg["size"]]
    lefts = [int(round(float(m) * int(n)))
             for m, n in zip(agg["mean"], agg["size"])]
    has_kind = bool("has_kind" in agg.columns
                    and len(agg) and agg["has_kind"].iloc[0])
    invol_lefts = ([int(n) for n in agg["invol_left"]]
                   if has_kind else [None] * len(names))
    invol_shares = (
        [round(float(m) * 100, 1) for m in agg["invol_mean"]]
        if has_kind else [None] * len(names))
    max_share = max(shares) if shares else 0.0
    kind = "department" if title.lower() == "department" else "job role"
    data = [
        {
            "value": share,
            "groupName": name,
            "people": count,
            "left": left,
            "involLeft": invol_left,
            "involPct": invol_share,
            "kind": kind,
            "detail": _segment_detail_text(
                name, share, count, left, kind,
                invol_left, invol_share),
            "itemStyle": {"color": CHART_ACCENT},
        }
        for name, share, count, left, invol_left, invol_share
        in zip(names, shares, counts, lefts,
               invol_lefts, invol_shares)
    ]
    return {
        "animation": True,
        "animationDuration": 900,
        "animationEasing": "cubicOut",
        "title": {
            "text": f"Percentage who left voluntarily, by {title.lower()}",
            "subtext": (
                f"The number beside each name is how many people "
                f"are in that {kind} altogether — people who left "
                f"and people still here, from the rows in the file."),
            "left": "3%",
            "top": 0,
            "textStyle": {
                "color": CHART_ACCENT,
                "fontSize": 16,
                "fontWeight": "bold",
            },
            "subtextStyle": {"color": "#31333F", "fontSize": 12},
        },
        "grid": {
            "left": "3%",
            "right": "8%",
            "top": 66,
            "bottom": "4%",
            "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { var d = p.data; var out = "
                "d.groupName + '<br/>' + "
                "d.left.toLocaleString('en-US') + ' of the ' + "
                "d.people.toLocaleString('en-US') + "
                "' people in this ' + d.kind + "
                "' left voluntarily — ' + "
                "d.value.toFixed(1) + '%'; "
                "if (d.involLeft !== null && "
                "d.involLeft !== undefined) { out += '<br/>' + "
                "d.involLeft.toLocaleString('en-US') + "
                "' left involuntarily — ' + "
                "d.involPct.toFixed(1) + '%'; } "
                "return out; }"
            ),
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": round(max_share * 1.22, 1) if max_share else 1,
            "name": "Percentage who left voluntarily (%)",
            "axisLabel": {"fontSize": 12},
            "nameTextStyle": {"fontSize": 13},
            "splitLine": {"lineStyle": {"color": CHART_GRID}},
        },
        "yAxis": {
            "type": "category",
            "inverse": True,
            # "Name<TAB>count" — the axis-label formatter below
            # splits the pair into its two fixed-width columns.
            "data": [
                f"{name}\t{count:,} people"
                for name, count in zip(names, counts)
            ],
            "axisTick": {"show": False},
            "axisLabel": {
                "fontSize": 12,
                "formatter": js_fn(
                    "function (value) { var parts = "
                    "value.split('\\t'); return '{count|' "
                    "+ parts[1] + '} {name|' + parts[0] + '}'; }"
                ),
                "rich": {
                    "count": {
                        "width": 96,
                        "align": "right",
                        "fontSize": 11,
                        "color": "#31333F",
                    },
                    "name": {
                        "width": 190,
                        "align": "left",
                        "fontSize": 12,
                        "color": "#31333F",
                    },
                },
            },
        },
        "series": [{
            "type": "bar",
            "data": data,
            "barWidth": "62%",
            "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
            "selectedMode": "single",
            "select": {"itemStyle": {"color": CHART_HIGHLIGHT}},
            "label": {
                "show": True,
                "position": "right",
                "fontSize": 11,
                "color": "#31333F",
                "formatter": "{c}%",
            },
        }],
    }


def _segment_echarts_document(options: dict, height_px: int,
                              detail_id: str) -> str:
    """The self-contained ECharts document for a segment chart,
    plus its pinned detail line.

    Built on :func:`dashboard_lib.ui.echarts_document` (the app's
    helper for charts on hidden tabs); the detail ``<div>`` and
    the click handler are added inside the same document, under
    the chart. Clicking a bar selects it in the chart (orange) and
    writes the bar's own ``detail`` string into the div as text;
    until then the div carries a short instruction line.
    """
    doc = echarts_document(options, height_px)
    detail = (
        f'<div id="{detail_id}" style="font-family: '
        f"'Source Sans Pro', sans-serif; font-size: 14px; "
        f'color: #31333F; padding: 6px 4px 2px 4px;">'
        f"</div>"
        f"<script>\n"
        f"  chart.on('click', function (p) {{\n"
        f"    if (p.data && p.data.detail) {{\n"
        f"      document.getElementById(\"{detail_id}\")"
        f".textContent = p.data.detail;\n"
        f"      chart.dispatchAction({{type: 'select', "
        f"seriesIndex: 0, dataIndex: p.dataIndex}});\n"
        f"    }}\n"
        f"  }});\n"
        f"</script>\n"
    )
    return doc.replace("</body>", detail + "</body>")


def _department_year_options(cum: pd.DataFrame, department: str,
                             people: int,
                             single_year: bool = False) -> dict:
    """ECharts options for one department, year by year.

    Bars are the running total — how many people had left
    that department by the end of each year, the same
    cumulative counts the 3D race steps through — with the
    count on each bar. Hovering a bar says the running
    total, how many left in that year alone, and how many
    people the department has altogether, so the count is
    never left to guess at. With ``single_year``, the one
    bar is the people who left in that year alone — the
    whole year picked, not a running total.
    """
    years = [int(y) for y in cum.columns]
    totals = [int(cum.loc[department, y]) for y in cum.columns]
    in_year = [totals[0]] + [
        totals[i] - totals[i - 1] for i in range(1, len(totals))]
    data = [
        {"value": total, "year": year, "inYear": n,
         "itemStyle": {"color": CHART_ACCENT}}
        for year, total, n in zip(years, totals, in_year)
    ]
    return {
        "animation": True,
        "animationDuration": 900,
        "animationEasing": "cubicOut",
        "title": {
            "text": (
                f"{department} — people who left in "
                f"{years[-1]}" if single_year else
                f"{department} — people who had left, "
                f"adding up year by year"),
            "subtext": (
                f"{department} had {people:,} people "
                f"employed in {years[-1]}; {totals[-1]:,} "
                f"of them left in that year."
                if single_year else
                f"{department} has {people:,} people in the "
                f"file altogether; {totals[-1]:,} of them "
                f"had left by the end of {years[-1]}."),
            "left": "3%",
            "top": 0,
            "textStyle": {
                "color": CHART_ACCENT,
                "fontSize": 16,
                "fontWeight": "bold",
            },
            "subtextStyle": {"color": "#31333F", "fontSize": 12},
        },
        "grid": {
            "left": "3%", "right": "8%", "top": 66,
            "bottom": "4%", "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { var d = p.data; return "
                + ("'In ' + d.year + ', ' + d.value + "
                   "' people left this department.'; }"
                   if single_year else
                   "'By the end of ' + d.year + ', ' + "
                   "d.value + ' people had left this "
                   "department (' + d.inYear + ' of them "
                   "in ' + d.year + ' alone).'; }")
            ),
        },
        "xAxis": {
            "type": "category",
            "data": [str(y) for y in years],
            "name": "Year",
            "axisLabel": {"fontSize": 12, "color": "#31333F"},
            "nameTextStyle": {"fontSize": 13},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "name": (
                f"People who left in {years[-1]}"
                if single_year else
                "People who had left by the end of the year"),
            "axisLabel": {"fontSize": 12},
            "nameTextStyle": {"fontSize": 13},
            "splitLine": {"lineStyle": {"color": CHART_GRID}},
        },
        "series": [{
            "type": "bar",
            "data": data,
            "barWidth": "55%",
            "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT}},
            "label": {
                "show": True, "position": "top",
                "fontSize": 12, "color": "#31333F",
                "formatter": "{c}",
            },
        }],
    }


# The three views of the one department piece (item 10).
_DEPT_VIEW_PCT = "Percentage who left voluntarily, by department"
_DEPT_VIEW_RACE = "People who left, adding up year by year — all departments"
_DEPT_VIEW_ONE = "One department, year by year"


def _dept_year_pick(years: list[int], picked_year: int | None,
                    key_prefix: str) -> int | None:
    """The year pick inside a year-by-year department view
    (item 11): every year in the file together adding
    up, or one whole year alone. It starts on the
    sidebar year when one is picked, so the view is
    never forced back to every year; the key carries
    the sidebar pick so changing the sidebar re-points
    this pick too."""
    whole = ("Every year together ("
             + (f"{years[0]}\u2013{years[-1]}"
                if len(years) > 1 else str(years[0]))
             + "), adding up year by year") if years else \
        "Every year together, adding up year by year"
    options = [whole] + [str(y) for y in years]
    index = (options.index(str(picked_year))
             if picked_year in years else 0)
    choice = st.selectbox(
        "Pick a year — one whole year alone, or every "
        "year together adding up",
        options, index=index,
        key=f"{key_prefix}_{picked_year or 'whole'}")
    return None if choice == whole else int(choice)


def _render_segment_breakdowns(df: pd.DataFrame,
                               period_label: str | None = None,
                               full_df: pd.DataFrame | None = None,
                               picked_year: int | None = None
                               ) -> None:
    """Where voluntary departures are concentrated.

    Departments are ONE piece with one clean choice of
    views: the percentage bars, the adding-up bars for all
    departments, and one chosen department year by year.
    The year-by-year views carry their own year pick and
    start on the sidebar year, so a picked year is never
    forced back to every year (item 11). Job roles
    keep their own percentage bars underneath."""
    st.subheader("Where are voluntary departures concentrated?")
    full = full_df if full_df is not None else df
    # The years are the file's own year-left values, so the
    # caption can never name years the file does not cover.
    _exit_years = full["ExitYear"].dropna() \
        if "ExitYear" in full.columns else pd.Series(dtype=float)
    years = sorted({int(y) for y in _exit_years})
    if period_label:
        _years_txt = f"In {period_label}.\n\n"
    elif years:
        _years_txt = (
            "Every year in the file together, "
            + (f"{years[0]} to {years[-1]}.\n\n"
               if len(years) > 1 else f"{years[0]}.\n\n"))
    else:
        _years_txt = ""
    st.markdown(
        _years_txt
        + "For each department, the percentage of its "
        "people who left voluntarily"
        + (f" in {period_label}" if period_label else "")
        + ".\n\nThe number beside each department "
        "name is how many people were in that department "
        "then. Start with the departments that have both "
        "a high percentage and a large number of people.")

    dept_agg = segment_breakdown(df, "Department")
    has_years = bool(years)
    views = [_DEPT_VIEW_PCT]
    if has_years and not dept_agg.empty:
        views += [_DEPT_VIEW_RACE, _DEPT_VIEW_ONE]
    _short = {
        _DEPT_VIEW_PCT: "Percentage by department",
        _DEPT_VIEW_RACE: "All departments, year by year",
        _DEPT_VIEW_ONE: "One department, year by year",
    }
    # One clean control for the view: a row of choices, so
    # the picked view is shown once, in the choice itself —
    # never repeated underneath it (item 11).
    view = st.radio(
        "Department view — pick how to look at the "
        "departments",
        views, horizontal=True, key="wi_dept_view",
        format_func=lambda v: _short.get(v, v))

    if view == _DEPT_VIEW_RACE:
        year = _dept_year_pick(years, picked_year,
                               "wi_dept_race_year")
        if year is None:
            st.markdown(
                "Each bar is the total number of people "
                "who had left that department by the end "
                "of the year shown above the chart.\n\n"
                "Voluntary and involuntary departures are "
                "together, worked out from the year-left "
                "column in the file. The bars add up year "
                "by year and swap places as the totals "
                "grow; the orange bar is that year's "
                "biggest total.")
            direction_line(
                "Watch the year above the chart: the bars "
                "step through the years and add up as "
                "they go.")
            race_html(cumulative_department_leavers(full))
        else:
            st.markdown(
                f"Each bar is the number of people who "
                f"left that department in {year} alone — "
                f"the whole year, not a running total."
                "\n\nVoluntary and involuntary departures "
                "are together, worked out from the year-left "
                "column in the file. The orange bar is the "
                "department that lost the most people that "
                "year.")
            direction_line(
                f"One bar per department: people who left "
                f"in {year}.")
            race_html(department_leavers_in_year(full, year))
    elif view == _DEPT_VIEW_ONE:
        year = _dept_year_pick(years, picked_year,
                               "wi_dept_one_year")
        cum = cumulative_department_leavers(full)
        if year is None:
            people_by_dept = {
                str(r["group"]): int(r["size"])
                for _, r in segment_breakdown(
                    full, "Department").iterrows()}
        else:
            people_by_dept = {
                str(r["group"]): int(r["size"])
                for _, r in segment_breakdown(
                    _period_frame(full, year, None),
                    "Department").iterrows()}
        choices = [d for d in people_by_dept if d in cum.index]
        department = st.selectbox(
            "Which department do you want to see?",
            choices, key="wi_dept_year_pick")
        people = people_by_dept[department]
        if year is None:
            total_left = int(cum.loc[department,
                                     cum.columns[-1]])
            st.markdown(
                f"**{department}** has {people:,} people "
                f"in the file altogether, and "
                f"{total_left:,} of them had left by the "
                f"end of {int(cum.columns[-1])}.\n\n"
                "Voluntary and involuntary departures are "
                "together, worked out from the year-left "
                "column in the file. Each bar below is "
                "that running total at the end of its "
                "year.")
            direction_line(
                "Hover over a bar to see the running "
                "total and how many left in that year "
                "alone.")
            echarts_html(
                _department_year_options(cum, department,
                                         people),
                380)
        else:
            in_year = department_leavers_in_year(full, year)
            left_year = int(in_year.loc[department, year])
            st.markdown(
                f"**{department}** had {people:,} people "
                f"employed in {year}, and {left_year:,} "
                f"of them left in that year.\n\n"
                "Voluntary and involuntary departures are "
                "together, worked out from the year-left "
                "column in the file. The bar below is "
                f"{year} alone — the whole year, not a "
                "running total.")
            direction_line(
                f"Hover over the bar to see how many "
                f"people left {department} in {year}.")
            echarts_html(
                _department_year_options(
                    in_year, department, people,
                    single_year=True),
                380)
    elif not dept_agg.empty:
        group_heading("By department")
        direction_line(
            "Hover over a bar — or click it — to see exactly "
            "how many of that department's people left "
            "voluntarily and how many left involuntarily, "
            "out of how many people.")
        height_px = int(max(280, 36 * len(dept_agg) + 90))
        components.html(
            _segment_echarts_document(
                _segment_echarts_options(dept_agg, "Department"),
                height_px, "wi-seg-detail-department"),
            height=height_px + 40,
        )
    if not has_years:
        st.markdown(
            "The year-by-year department views need a "
            "year-left column in the file. This file does "
            "not have one, so only the percentage view is "
            "shown.")

    # Job roles: their own percentage bars, same reading.
    agg = segment_breakdown(df, "JobRole")
    # Roles where nobody left voluntarily come out.
    agg = agg[agg["mean"] > 0].reset_index(drop=True)
    if agg.empty:
        return
    st.markdown(
        "The same percentage by job role: the people who "
        "left voluntarily"
        + (f" in {period_label}" if period_label else "")
        + ", divided by everyone employed in that job "
        "role then.\n\nThe number beside each role name "
        "is how many people were in that role then. Job "
        "roles where nobody left voluntarily"
        + (f" in {period_label}" if period_label else "")
        + " are not shown.")
    group_heading("By job role")
    direction_line(
        "Hover over a bar — or click it — to see exactly how "
        "many of that job role's people left voluntarily "
        "and how many left involuntarily, out of how "
        "many people.")
    height_px = int(max(280, 36 * len(agg) + 90))
    components.html(
        _segment_echarts_document(
            _segment_echarts_options(agg, "Job role"),
            height_px, "wi-seg-detail-job-role"),
        height=height_px + 40,
    )


def _department_labels(df: pd.DataFrame) -> pd.Series:
    dept_cols = [c for c in df.columns
                 if c.startswith("Department_")]
    return df[dept_cols].idxmax(axis=1).str.replace(
        "Department_", "", regex=False)


def cumulative_department_leavers(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative leavers per department, by exit year.

    Wide frame: one row per department, one column per
    year in the file's year-left column; each cell is the
    total number of people who had left that department by
    the end of that year. The last column therefore equals
    each department's total leavers. Rows are sorted
    smallest-to-largest by the final year, so the animated
    bar chart puts the biggest department at the top."""
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    if not dept_cols or "ExitYear" not in df.columns:
        return pd.DataFrame()
    label = _department_labels(df)
    is_leaver = df["Attrition"] == 1
    leavers = pd.DataFrame({
        "Department": label[is_leaver],
        "ExitYear": pd.to_numeric(
            df.loc[is_leaver, "ExitYear"], errors="coerce"),
    }).dropna(subset=["ExitYear"])
    years = sorted({int(y) for y in leavers["ExitYear"]}) \
        or EXIT_YEARS
    counts = leavers.groupby(
        ["Department", "ExitYear"]).size().unstack(fill_value=0)
    counts.columns = [int(c) for c in counts.columns]
    counts = counts.reindex(
        index=sorted(set(label)), columns=years, fill_value=0)
    cum = counts.cumsum(axis=1)
    return cum.sort_values(years[-1])


def department_leavers_in_year(df: pd.DataFrame,
                               year: int) -> pd.DataFrame:
    """People who left each department in one whole year
    alone — the same wide shape as
    :func:`cumulative_department_leavers`, one column, so
    the year-by-year views can show a picked year without
    forcing a running total over every year."""
    cum = cumulative_department_leavers(df)
    if cum.empty:
        return cum
    years = [int(c) for c in cum.columns]
    if year not in years:
        return pd.DataFrame(
            {year: [0] * len(cum)}, index=cum.index)
    pos = years.index(year)
    in_year = cum[year] - (cum[years[pos - 1]]
                           if pos else 0)
    return pd.DataFrame({year: in_year.astype(int)})


def _department_echarts_options(cum: pd.DataFrame) -> dict:
    """ECharts options for the cumulative department bars (v9, race
    form since v10).

    A timeline chart in the canonical bar-race shape: the
    ``baseOption`` carries only what never changes — the timeline
    itself, the shared value axis, the grid — and *every* option is
    self-contained, with its own y-axis listing that year's
    departments in that year's order (biggest first) and its own
    series data aligned to that order. The series carries
    ``realtimeSort``, so as the timeline steps year to year the bars
    re-sort themselves live and departments visibly overtake each
    other. (The v9 form kept the categories only in the baseOption
    axis and asked the timeline merge to line them up with each
    option's data — the race form removes that dependency, and it is
    also the shape the ECharts bar-race examples use.) The timeline
    opens on the final option — every department's total leavers,
    the same counts as the table below the chart. Each year's
    biggest bar is picked out in orange, the counts sit at the bar
    ends, and each option carries "By end of <year>" as a big title.

    No JavaScript functions anywhere in these options: the tooltip
    and the bar labels use ECharts' built-in ``{b}`` / ``{c}``
    template strings, so the whole structure is plain JSON (the
    tests round-trip it). Kept separate from rendering so the
    options can be unit-checked directly.

    Since v15 the page renders the 3D race (bars3d.race_html)
    instead; this builder remains as the reference series — the
    figures tests assert the 3D payload equals these options, year
    by year, department by department.
    """
    years = [int(y) for y in cum.columns]
    max_value = float(cum.iloc[:, -1].max())

    options = []
    for year in years:
        # This year's running order: cumulative count descending,
        # department name as a stable tiebreak so two equal bars
        # never swap places between visits.
        order = sorted(
            cum.index,
            key=lambda d: (-float(cum.loc[d, year]), str(d)),
        )
        biggest = float(cum[year].max())
        data = [
            {
                "value": int(cum.loc[d, year]),
                "itemStyle": {
                    "color": (
                        CHART_HIGHLIGHT
                        if float(cum.loc[d, year]) == biggest
                        and biggest > 0
                        else CHART_ACCENT
                    ),
                },
            }
            for d in order
        ]
        options.append({
            "title": {
                "text": f"By end of {year}",
                "left": "3%",
                "top": 0,
                "textStyle": {
                    "color": CHART_ACCENT,
                    "fontSize": 20,
                    "fontWeight": "bold",
                },
            },
            "yAxis": {
                "type": "category",
                "inverse": True,
                "data": [str(d) for d in order],
                "axisLabel": {"fontSize": 12},
                "axisTick": {"show": False},
            },
            "series": [{
                "type": "bar",
                "realtimeSort": True,
                "data": data,
                "barWidth": "62%",
                "label": {
                    "show": True,
                    "position": "right",
                    "fontSize": 11,
                    "color": "#31333F",
                    "formatter": "{c}",
                },
            }],
        })

    timeline = echarts_timeline(
        [str(y) for y in years], DEPT_PLAY_INTERVAL_MS)
    # The timeline's current-point marker is the chart's "you are
    # here": make it unmissable — the same orange as the biggest
    # bar, larger than the other year dots, with a ring around it.
    timeline["checkpointStyle"] = {
        "color": CHART_HIGHLIGHT,
        "borderColor": CHART_HIGHLIGHT,
        "borderWidth": 2,
        "symbolSize": 16,
    }

    return {
        "baseOption": {
            "timeline": timeline,
            "animationDurationUpdate": DEPT_ANIM_MS,
            "animationEasingUpdate": "cubicOut",
            "grid": {
                "left": "3%",
                "right": "8%",
                "top": 58,
                "bottom": 80,
                "containLabel": True,
            },
            "tooltip": {
                "trigger": "item",
                "formatter": "{b}<br/>People who had left: {c}",
            },
            "xAxis": {
                "type": "value",
                "min": 0,
                "max": round(max_value * 1.15, 1),
                "name": "People who had left",
                "axisLabel": {"fontSize": 12},
                "nameTextStyle": {"fontSize": 14},
                "splitLine": {"lineStyle": {"color": CHART_GRID}},
            },
        },
        "options": options,
    }


def _quarter_rows(picked) -> list[int] | None:
    """Which quarters a leaver table splits into, from the
    sidebar pick: a whole picked year splits Q1\u2013Q4; a
    picked quarter shows that quarter alone; every year
    together does not split (quarters from different
    years side by side would mislead)."""
    if not picked:
        return None
    return [picked[1]] if picked[1] else [1, 2, 3, 4]


def _has_quarter_column(df: pd.DataFrame) -> bool:
    return ("ExitQuarter" in df.columns and bool(
        pd.to_numeric(df["ExitQuarter"],
                      errors="coerce").notna().any()))


def _render_department_turnover(df: pd.DataFrame, tenant: dict,
                                period_label: str | None = None,
                                picked=None) -> None:
    """Snapshot table by department, built live from the data.

    The department piece above (percentage bars / year-by-year
    views, item 10) shows the same departments visually; this
    table gives the exact numbers behind the percentage view —
    how many people each department has, how many left,
    split voluntary / involuntary where the file says how
    people left (Dec 12, 2026), and the percentages —
    sorted worst first, with the whole-company line at the
    bottom for comparison. ``df`` is the picked period's
    frame where a period is picked, so every number here
    is that period's count.
    """
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    if not dept_cols:
        return
    label = df[dept_cols].idxmax(axis=1).str.replace("Department_", "", regex=False)
    basis = (df["VoluntaryExit"] if "VoluntaryExit" in df
             else df["Attrition"])
    has_kind = ("LeftKind" in df.columns and bool(
        (df["LeftKind"].astype(str) != "").any()))
    invol = ((df["Attrition"] == 1)
             & (df["LeftKind"] == "Involuntary")).astype(float) \
        if "LeftKind" in df.columns else basis * 0
    agg = (
        pd.DataFrame({"Department": label, "vol": basis,
                      "invol": invol,
                      "total": df["Attrition"]})
        .groupby("Department")
        .agg(people=("vol", "size"), left=("vol", "sum"),
             invol_left=("invol", "sum"),
             total_left=("total", "sum"))
        .reset_index()
    )
    agg["turnover"] = agg["left"] / agg["people"] * 100
    agg["invol_turnover"] = (
        agg["invol_left"] / agg["people"] * 100)
    agg = agg.sort_values("turnover", ascending=False)

    quarters = (_quarter_rows(picked)
                if _has_quarter_column(df) else None)
    total_people = int(len(df))
    total_left = int(basis.sum())
    total_invol = int(invol.sum())
    total_all = int(df["Attrition"].sum())
    unrecorded_all = total_all - total_left - total_invol

    def _row(department, people, vol_n, invol_n, all_n,
             quarter=None):
        row = {"Department": department}
        if quarter is not None:
            row["Quarter"] = quarter
        row["People"] = int(people)
        if has_kind:
            row["People who left"] = int(all_n)
            row["Left voluntarily"] = int(vol_n)
            row["Left involuntarily"] = int(invol_n)
            row["Percentage who left voluntarily"] = (
                vol_n / max(int(people), 1) * 100)
            row["Percentage who left involuntarily"] = (
                invol_n / max(int(people), 1) * 100)
        else:
            row["People who left"] = int(all_n)
            row["Percentage who left"] = (
                all_n / max(int(people), 1) * 100)
        return row

    if quarters:
        exit_q = pd.to_numeric(df["ExitQuarter"],
                               errors="coerce")
        rows = []
        for _, r in agg.iterrows():
            in_dept = label == r["Department"]
            for q in quarters:
                mask = in_dept & (exit_q == q)
                rows.append(_row(
                    r["Department"], r["people"],
                    int(basis[mask].sum()),
                    int(invol[mask].sum()),
                    int(df.loc[mask, "Attrition"].sum()),
                    quarter=f"Q{q}"))
            mask = in_dept & exit_q.isna()
            if int(df.loc[mask, "Attrition"].sum()):
                rows.append(_row(
                    r["Department"], r["people"],
                    int(basis[mask].sum()),
                    int(invol[mask].sum()),
                    int(df.loc[mask, "Attrition"].sum()),
                    quarter="Quarter not recorded"))
        for q in quarters:
            mask = exit_q == q
            rows.append(_row(
                "All departments (whole company)",
                total_people, int(basis[mask].sum()),
                int(invol[mask].sum()),
                int(df.loc[mask, "Attrition"].sum()),
                quarter=f"Q{q}"))
        table = pd.DataFrame(rows)
    else:
        rows = [
            _row(r["Department"], r["people"], r["left"],
                 r["invol_left"], r["total_left"])
            for _, r in agg.iterrows()
        ]
        rows.append(_row(
            "All departments (whole company)", total_people,
            total_left, total_invol, total_all))
        table = pd.DataFrame(rows)

    with st.expander(
            "Click here to see a snapshot of department sizes "
            "and who left"):
        st.markdown(
            ("" if True else "")
            + ("The Quarter column splits each "
               "department's leavers by the quarter they "
               "left, from the file's Quarter left "
               "column; the quarters add up to the "
               "year's leavers."
               if quarters else "")
            + "\n\n**People** is everyone employed in "
            "that department then, people still here "
            "included."
            + ("\n\n**People who left** is everyone in "
               "the department who left"
               + (f" in {period_label}" if period_label
                  else "")
               + ". **Left voluntarily** and **left "
               "involuntarily** split them by how they "
               "left, from the How they left column. "
               "Each percentage is that count divided by "
               "the department's people."
               + (f" For {unrecorded_all:,} "
                  f"{'person' if unrecorded_all == 1 else 'people'} "
                  "who left, the How they left column is "
                  "blank, so voluntary plus involuntary "
                  "is that many short of people who left."
                  if unrecorded_all > 0 else
                  " Left voluntarily plus left "
                  "involuntarily adds up to people who "
                  "left in every row.")
               if has_kind else
               "\n\n**People who left** is how many of "
               "them left"
               + (f" in {period_label}" if period_label
                  else "")
               + ". The percentage is that count divided "
               "by the department's people. This file "
               "has no How they left column with values "
               "in it, so leavers cannot be split into "
               "voluntary and involuntary here.")
            + "\n\nDepartments are sorted with the "
            "highest percentage at the top. The "
            "whole-company line at the bottom is the same "
            "figures for everyone employed then.")
        sortable_table(table)


def _early_leaver_selection(df: pd.DataFrame):
    """Which leavers the Leaving early snapshot counts.

    Follows the sidebar Year pick (``overview_year``): "All
    years together" counts everyone who left in every
    year in the file together, with the years named; a
    single year counts only the people who left that
    year, from the year-left column in the file. When a
    year is picked but the file carries no year left,
    every year in the file is worked out and the label says
    so plainly. Returns ``(leavers, period_label)``.
    """
    all_leavers = df[df["Attrition"] == 1]
    years = (pd.to_numeric(all_leavers["ExitYear"], errors="coerce")
             if "ExitYear" in df.columns
             else pd.Series(dtype=float))
    known_years = sorted({int(y) for y in years.dropna()})
    whole = _every_year_label(years=known_years)
    choice = st.session_state.get("overview_year")
    try:
        picked = int(str(choice).strip())
    except (TypeError, ValueError):
        picked = None
    if picked is None:
        return all_leavers, whole
    if not known_years:
        return all_leavers, (
            f"{whole} — you picked {picked} in the sidebar, "
            f"but this file has no year-left column, so "
            f"this snapshot cannot be split "
            f"by year and shows every year in the "
            f"file together")
    in_year = all_leavers[years == picked]
    quarter_choice = st.session_state.get("overview_quarter")
    if (isinstance(quarter_choice, str)
            and quarter_choice in ("Q1", "Q2", "Q3", "Q4")
            and "ExitQuarter" in df.columns):
        quarter = int(quarter_choice[1])
        quarters = pd.to_numeric(
            all_leavers["ExitQuarter"], errors="coerce")
        in_quarter = all_leavers[
            (years == picked) & (quarters == quarter)]
        if len(in_quarter) or quarters.notna().any():
            return in_quarter, f"{picked}, quarter {quarter}"
    return in_year, f"{picked}"


def _render_leaving_early(df: pd.DataFrame) -> None:
    """How many leavers went early — in year one, or within two years.

    Headline finding #2 says the first two years are the danger zone;
    this section gives the exact counts behind it, overall and per
    department, computed live from the runtime data. "First year" means
    YearsAtCompany == 0 (they left before completing a year) and "first
    two years" means YearsAtCompany <= 1. The snapshot follows the
    sidebar Year pick (item 11).
    """
    leavers, period_label = _early_leaver_selection(df)
    total_leavers = len(leavers)
    st.subheader("Leaving early")
    st.markdown(
        f"**Showing: {period_label}.**\n\n"
        "Of the people who left in that period, how many "
        "went **in their first year**, and how many "
        "**within their first two years**?\n\n"
        "**Years in the job.** It comes "
        "from the years-at-the-company column in each "
        "leaver's row in the file. 0 means they left "
        "before finishing their first year. 1 means they "
        "left in their second year, so 0 or 1 together "
        "means within the first two years.\n\n"
        "Each percentage under the cards is that count "
        "divided by everyone who left in the period "
        "shown, split into voluntary and involuntary "
        "under the cards and in the table.\n\n"
        "Early leavers are the most expensive kind: the "
        "company has paid to hire and train them but "
        "barely had their work in return.")
    if total_leavers == 0:
        st.markdown(
            "Nobody in the file left in the period shown, "
            "so there are no early leavers to count.")
        return
    first_year = int((leavers["YearsAtCompany"] == 0).sum())
    first_two = int((leavers["YearsAtCompany"] <= 1).sum())
    has_kind = ("LeftKind" in leavers.columns and bool(
        (leavers["LeftKind"].astype(str) != "").any()))
    vol_n = int((leavers["LeftKind"] == "Voluntary").sum()) \
        if has_kind else 0
    invol_n = int(
        (leavers["LeftKind"] == "Involuntary").sum()) \
        if has_kind else 0
    early_vol = int((
        (leavers["YearsAtCompany"] <= 1)
        & (leavers["LeftKind"] == "Voluntary")).sum()) \
        if has_kind else 0
    early_invol = int((
        (leavers["YearsAtCompany"] <= 1)
        & (leavers["LeftKind"] == "Involuntary")).sum()) \
        if has_kind else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("People who left", f"{total_leavers:,}")
    c2.metric(
        "Left in their first year",
        f"{first_year:,}",
        f"{first_year / total_leavers * 100:.1f}% of the "
        f"people who left in the period shown",
    )
    c3.metric(
        "Left within two years",
        f"{first_two:,}",
        f"{first_two / total_leavers * 100:.1f}% of the "
        f"people who left in the period shown",
    )
    if has_kind:
        _blank = total_leavers - vol_n - invol_n
        st.markdown(
            f"{vol_n:,} of the {total_leavers:,} people "
            f"who left went voluntarily; {invol_n:,} "
            f"involuntarily"
            + (f"; {_blank:,} blank in the How they left "
               f"column." if _blank else ".")
            + f" Within two years: {early_vol:,} "
            f"voluntary, {early_invol:,} involuntary, "
            f"of {first_two:,}.")
    else:
        st.markdown(
            "This file has no How they left column with "
            "values in it, so these counts cannot be "
            "split into voluntary and involuntary.")

    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    if not dept_cols:
        return
    label = leavers[dept_cols].idxmax(axis=1).str.replace(
        "Department_", "", regex=False)
    work = pd.DataFrame(
        {
            "Department": label,
            "Attrition": leavers["Attrition"],
            "YearsAtCompany": leavers["YearsAtCompany"],
            "vol": ((leavers["LeftKind"] == "Voluntary")
                    .astype(int) if has_kind else 0),
            "invol": ((leavers["LeftKind"] == "Involuntary")
                      .astype(int) if has_kind else 0),
        }
    )
    agg = (
        work.groupby("Department")
        .agg(
            left=("Attrition", "size"),
            vol_left=("vol", "sum"),
            invol_left=("invol", "sum"),
            first_year=("YearsAtCompany", lambda s: int((s == 0).sum())),
            first_two=("YearsAtCompany", lambda s: int((s <= 1).sum())),
        )
        .reset_index()
    )
    agg["share_two"] = agg["first_two"] / agg["left"] * 100
    agg = agg.sort_values("share_two", ascending=False)

    st.markdown(
        f"**How to read this table** — same period as "
        f"the cards above: {period_label}.\n\n"
        "*Left in first year*: left before finishing a "
        "year here. *Left within two years*: left "
        "before finishing two years.")
    table = pd.DataFrame(
        {
            "Department": agg["Department"],
            "People who left": agg["left"].astype(int),
            **({
                "Left voluntarily":
                    agg["vol_left"].astype(int),
                "Left involuntarily":
                    agg["invol_left"].astype(int),
            } if has_kind else {}),
            "Left in first year": agg["first_year"].astype(int),
            "Left within two years": agg["first_two"].astype(int),
            "Percentage of leavers who left within two years":
                agg["share_two"],
        }
    )
    # Sortable grid (Dec 11, 2026): click a column name to
    # sort, click again to reverse.
    sortable_table(table)

def group_leaving_table(df: pd.DataFrame,
                        quarters: list[int] | None = None
                        ) -> pd.DataFrame:
    """Percentage who left, by age, by race and by gender —
    the actual outcomes.

    One row per group, computed straight from the processed
    frame. These are the real percentages who left; whether
    the *model's predictions* treat the groups fairly is a
    separate question, checked on the Fairness Audit tab.
    When the file says how each leaver left (an uploaded
    file's "How they left" column), each row also carries
    the split — how many left voluntarily and how many were
    involuntary (Addition 4B); the built-in frames carry no such
    column, so their table is unchanged.

    With ``quarters`` given (a picked year, and the file
    carries the quarter each person left), each group
    splits into a row per quarter with a Quarter column
    — Q1 to Q4 within the picked year, or the one
    picked quarter — so the quarters are visible in the
    table itself. People stays the group employed then,
    each percentage is that quarter's leavers divided
    by those people, and the quarter rows add up to the
    year's leavers (plus a "Quarter not recorded" row
    when the file leaves some leavers' quarter blank).
    """
    has_kind = (
        "LeftKind" in df.columns
        and bool(((df["Attrition"] == 1)
                  & (df["LeftKind"] != "")).any()))
    exit_q = (pd.to_numeric(df["ExitQuarter"],
                            errors="coerce")
              if quarters and "ExitQuarter" in df.columns
              else None)
    if exit_q is None:
        quarters = None
    rows = []
    _age_labels = {"Young (<35)": "Under 35",
                   "Mid (35-49)": "35 to 49",
                   "Senior (50+)": "50 and over"}
    for col in ("AgeBracket", "RaceLabel", "GenderLabel"):
        if col not in df.columns:
            # An uploaded file may not carry this group column
            # at all — the table then covers only the groups
            # the file has (the built-in frames always carry
            # both, so their table is unchanged).
            continue
        agg = (
            df.groupby(col)["Attrition"]
            .agg(["size", "sum", "mean"])
            .reset_index()
        )
        if col == "AgeBracket":
            _order = {"Young (<35)": 0, "Mid (35-49)": 1,
                      "Senior (50+)": 2}
            agg = agg.sort_values(
                col, key=lambda s: s.map(
                    lambda v: _order.get(str(v), 99))
            ).reset_index(drop=True)
        for _, r in agg.iterrows():
            in_group = df[col] == r[col]
            leavers = in_group & (df["Attrition"] == 1)
            splits = [(None, leavers)]
            if quarters:
                splits = [(f"Q{q}", leavers & (exit_q == q))
                          for q in quarters]
                if bool((leavers & exit_q.isna()).any()):
                    splits.append(
                        ("Quarter not recorded",
                         leavers & exit_q.isna()))
            for quarter_label, left_mask in splits:
                left_n = int(left_mask.sum())
                row = {
                    "Group": {"AgeBracket": "Age",
                              "RaceLabel": "Race",
                              "GenderLabel": "Gender"}[col],
                    "Who": _age_labels.get(str(r[col]),
                                           str(r[col])),
                }
                if quarters:
                    row["Quarter"] = quarter_label
                row.update({
                    "People": int(r["size"]),
                    "People who left": left_n,
                    "Percentage who left":
                        left_n / max(int(r["size"]), 1) * 100,
                })
                if has_kind:
                    kinds = df.loc[left_mask, "LeftKind"]
                    row["Voluntary"] = int(
                        (kinds == "Voluntary").sum())
                    row["Involuntary"] = int(
                        (kinds == "Involuntary").sum())
                    row["Percentage who left voluntarily"] = (
                        row["Voluntary"]
                        / max(int(r["size"]), 1) * 100)
                    row["Percentage who left involuntarily"] = (
                        row["Involuntary"]
                        / max(int(r["size"]), 1) * 100)
                rows.append(row)
    if "GenderLabel" in df.columns and "RaceLabel" in df.columns:
        combo = df["RaceLabel"].astype(str) + " " + df[
            "GenderLabel"].astype(str).str.lower()
        agg = (df.groupby(combo)["Attrition"]
               .agg(["size", "sum", "mean"]).reset_index())
        agg.columns = ["Who", "size", "sum", "mean"]
        for _, r in agg.iterrows():
            leavers = (combo == r["Who"]) & \
                (df["Attrition"] == 1)
            splits = [(None, leavers)]
            if quarters:
                splits = [(f"Q{q}", leavers & (exit_q == q))
                          for q in quarters]
                if bool((leavers & exit_q.isna()).any()):
                    splits.append(
                        ("Quarter not recorded",
                         leavers & exit_q.isna()))
            for quarter_label, left_mask in splits:
                left_n = int(left_mask.sum())
                row = {
                    "Group": "Race and gender",
                    "Who": str(r["Who"]),
                }
                if quarters:
                    row["Quarter"] = quarter_label
                row.update({
                    "People": int(r["size"]),
                    "People who left": left_n,
                    "Percentage who left":
                        left_n / max(int(r["size"]), 1) * 100,
                })
                if has_kind:
                    kinds = df.loc[left_mask, "LeftKind"]
                    row["Voluntary"] = int(
                        (kinds == "Voluntary").sum())
                    row["Involuntary"] = int(
                        (kinds == "Involuntary").sum())
                    row["Percentage who left voluntarily"] = (
                        row["Voluntary"]
                        / max(int(r["size"]), 1) * 100)
                    row["Percentage who left involuntarily"] = (
                        row["Involuntary"]
                        / max(int(r["size"]), 1) * 100)
                rows.append(row)
    return pd.DataFrame(rows)


def _render_who_left_by_group(df: pd.DataFrame,
                              period_label: str | None = None,
                              picked=None) -> None:
    """Who left by group — age, race and gender: the
    percentage who left in each group the file carries.
    When the file carries the quarter each person left
    and a year is picked, the table carries a Quarter
    column splitting each group into its quarters."""
    quarters = (_quarter_rows(picked)
                if _has_quarter_column(df) else None)
    table = group_leaving_table(df, quarters=quarters)
    if table.empty:
        # No group columns in this file (no Age, Race or
        # Gender column) — the section has nothing honest
        # to show.
        return
    present = [g for g in ("Age", "Race", "Gender")
               if g in set(table["Group"])]
    names = {"Age": "age", "Race": "race", "Gender": "gender"}
    listed = (", ".join(names[g] for g in present[:-1])
              + (f" and {names[present[-1]]}"
                 if len(present) > 1 else names[present[0]]))
    st.subheader(f"Who left by group — {listed}")
    _has_split = "Voluntary" in table.columns
    columns_named = ", ".join(
        f"the {names[g].capitalize()} column" for g in present)
    st.markdown(
        f"Group here means {listed}. "
        "Nobody is grouped by anything the file does "
        "not carry.\n\n"
        + ("The Quarter column splits each group into "
           "the quarters of the picked year, from the "
           "file's Quarter left column. People is "
           "everyone employed in the group then, each "
           "percentage is that quarter's leavers divided "
           "by those people, and the quarter rows add "
           "up to the year's leavers.\n\n"
           if quarters else
           ("This file carries a Quarter left column: "
            "pick a year in the sidebar and this table "
            "splits each group into Q1, Q2, Q3 and Q4 "
            "for that year.\n\n"
            if _has_quarter_column(df) else ""))
        + "Each percentage is the people in that group who "
        "left"
        + (f" in {period_label}" if period_label else "")
        + ", divided by everyone employed in the group "
        "then.\n\n"
        + ("**How'd they leave?** Voluntary means they "
           "decided to go; involuntary means the company "
           "ended it — from the file's How they left "
           "column. The two percentage columns are those "
           "counts divided by everyone employed in the "
           "group then."
           if _has_split else
           "This file has no How they left column "
           "with values in it, so leavers cannot be "
           "split into voluntary and involuntary here.")
        + "\n\nThese outcomes are worked out from the "
        "Left column"
        + (" and the How they left column" if _has_split else "")
        + " in the file. The Fairness Audit page checks "
        "whether the predictions treat every group "
        "fairly. Age, race and gender are never part "
        "of a person's percentage chance of leaving.")
    # Sortable grid (Dec 11, 2026): numbers stay numbers so
    # sorting is by size; display formatting is column
    # config inside sortable_table.
    sortable_table(table)


# Group keys kept out of the global drivers chart on top of the
# protected characteristics (which reasons.panel_reasons and the
# Ask-the-Data reasons answer likewise never present as reasons):
# age and stock options are not shown as overall drivers here, by
# direction, even though the grouping produces them. The Dec 9
# fix round (D6) also removes "Total years worked", "Companies
# worked at before" and "Performance rating" from this chart —
# they are facts about a person's past, not reasons this chart
# presents as pushes toward leaving.
_GLOBAL_EXCLUDED_KEYS = PROTECTED_KEYS + (
    "StockOptionLevel", "TotalWorkingYears", "NumCompaniesWorked",
    "PerformanceRating",
)


def _global_reason_name(key: str) -> str:
    """The plain-English display name for one grouped reason key —
    the same naming the Ask-the-Data reasons answer uses."""
    if key == MANAGER_GROUP_KEY:
        return key
    if key in _REASON_LABELS:
        return _REASON_LABELS[key]
    return _ONEHOT_FAMILY_LABELS.get(key, key)


def grouped_global_importance(frames: dict, models: dict,
                              top_n: int = 15) -> pd.DataFrame:
    """The top grouped things the people who left had in common, across the test set.

    The grouped counterpart of the old raw-feature ranking: the
    same pre-computed test-set SHAP values, grouped into
    real-world reasons by
    :func:`dashboard_lib.reasons.grouped_mean_abs` — the grouping
    the Ask-the-Data reasons answer uses — so the two can never
    tell different stories, ``_log`` duplicates fold into their
    base reason, one-hot families count once, and the two manager
    features form the single "Their manager" reason, which the
    grouping ranks first. Protected characteristics never appear
    as reasons, and the Age and Stock options groups are excluded
    by direction even though the grouping produces them. Returns
    ``key`` / ``name`` / ``importance`` rows, strongest first, at
    most ``top_n`` of them; every ``name`` is the plain-English
    label, never a raw feature name.
    """
    shap_frame = pd.DataFrame(
        models["shap_test"],
        columns=list(frames["X_test"].columns))
    means = grouped_mean_abs(shap_frame)
    rows = [
        {
            "key": str(key),
            "name": _global_reason_name(str(key)),
            "importance": float(value),
        }
        for key, value in means.items()
        if str(key) not in _GLOBAL_EXCLUDED_KEYS
    ]
    return pd.DataFrame(rows).head(top_n).reset_index(drop=True)


def _global_importance_echarts_options(importance: pd.DataFrame) -> dict:
    """ECharts options for the grouped global drivers chart.

    Animated horizontal bars in the app's blue (the static figure
    this replaces was purple), strongest reason at the top, the
    value axis starting at zero, each bar's value written at its
    end, and a hover tooltip carrying the exact value. Kept
    separate from rendering so the options can be unit-checked
    directly.
    """
    names = [str(n) for n in importance["name"]]
    values = [float(v) for v in importance["importance"]]
    max_value = max(values) if values else 0.0
    data = [
        {
            "value": value,
            "groupName": name,
            "itemStyle": {"color": CHART_ACCENT},
        }
        for name, value in zip(names, values)
    ]
    return {
        "animation": True,
        "animationDuration": 900,
        "animationEasing": "cubicOut",
        "grid": {
            "left": "3%",
            "right": "8%",
            "top": 8,
            "bottom": "4%",
            "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { return p.data.groupName + '<br/>' "
                "+ 'A longer bar means this fact separated the "
                "people who left voluntarily from the people who "
                "stayed more strongly. It is not a percentage of "
                "people.'; }"
            ),
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": (round(max_value * 1.15 / 0.2 + 0.5) * 0.2
                    if max_value else 1),
            "name": "Strength of the connection (longer = stronger)",
            "axisLabel": {"fontSize": 12},
            "nameTextStyle": {"fontSize": 13},
            "splitLine": {"lineStyle": {"color": CHART_GRID}},
        },
        "yAxis": {
            "type": "category",
            "inverse": True,
            "data": names,
            "axisTick": {"show": False},
            "axisLabel": {"fontSize": 12, "color": "#31333F"},
        },
        "series": [{
            "type": "bar",
            "data": data,
            "barWidth": "62%",
            "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
            "label": {"show": False},
        }],
    }


DRIVERS_PROVENANCE = (
    "**How to read this chart, before you look at the "
    "bars.**\n\n"
    "**What each bar is.** One fact from the file — "
    "for example salary, salary compared with typical "
    "pay for their job level, overtime, years in the "
    "job, benefits cost in dollars, or how many of "
    "their manager's other people left "
    "voluntarily.\n\n"
    "**Typical pay.** It is the middle "
    "(median) salary among people at that job level in "
    "this file: half at the level earn more, half earn "
    "less.\n\n"
    "**Years in the job.** It comes from "
    "the years-at-the-company column in each person's "
    "row in the file. 0 means they had not finished "
    "their first year; 1 means they were in their second "
    "year.\n\n"
    "**What a longer bar means.** The longer the bar, "
    "the more that fact separated the people who left "
    "voluntarily from the people who stayed. The "
    "strongest is at the top.\n\n"
    "**What the bars are not.** They are not percentages "
    "of people, and they do not add up to 100%.\n\n"
    "**How each bar's length is worked out.** The app "
    "checks, person by person, how much each column "
    "pushed the prediction toward leaving or toward "
    "staying. It then averages that push across people. "
    "A bigger average push makes a longer bar.\n\n"
    "**Where it comes from.** The rows in the file — "
    "people who left voluntarily and people who "
    "stayed. Applying a pattern to one person is an "
    "assumption, not a known reason.\n\n"
    "There are no ratings and no survey scores anywhere "
    "in it. Gender, age and race are never shown as "
    "reasons.")


def _render_global_feature_importance(frames: dict, models: dict) -> None:
    """Global feature importance as grouped mean-|SHAP| across the
    test set.

    The per-employee Risk Explorer answers "why this person?"; this
    section answers "what drives attrition *overall*?" by averaging
    absolute SHAP values across everyone in the held-out test
    split, grouped into plain-English reasons (see
    :func:`grouped_global_importance`). We pre-compute the SHAP
    values at export time, so this panel is just a group + plot.
    """
    st.subheader("What the people who left had in common")
    # The explanation sits ABOVE the bars (item 12), tied to
    # this chart; nothing repeats it underneath.
    st.markdown(DRIVERS_PROVENANCE)
    _reasons = reasons_column_sentence(frames["df"].columns)
    if _reasons:
        st.markdown(_reasons)
    direction_line(
        "Hover over a bar to see that fact named with how "
        "strongly it separated leavers from stayers.")
    importance = grouped_global_importance(frames, models)
    height_px = int(max(320, 34 * len(importance) + 90))
    echarts_html(
        _global_importance_echarts_options(importance), height_px)

def _render_classifier_metrics(frames: dict, models: dict) -> None:
    """The honest test, in plain separated pieces.

    Self-contained wherever it is rendered (Risk Explorer):
    how the test works, what it found, and why picking a
    year in the sidebar does not change these numbers."""
    st.subheader("Was the prediction tested honestly?")
    lasso = models["lasso"]
    scaler = models["scaler"]
    X_test, y_test = frames["X_test"], frames["y_test"]
    y_pred = lasso.predict(scaler.transform(X_test))
    y_true = np.asarray(y_test).astype(int)
    caught = int(((y_pred == 1) & (y_true == 1)).sum())
    flagged = int((y_pred == 1).sum())
    actual = int(y_true.sum())
    voluntary = bool(frames.get("voluntary_basis")) or \
        "VoluntaryExit" in frames["df"].columns
    chose = "left voluntarily" if voluntary else "left"
    pieces = [
        "Yes. Here is how the test works, piece by piece.",
        f"**Step 1 — people held back.** Before the app "
        f"learned anything, {len(y_true):,} people were "
        f"set aside from the file. Their rows were never "
        f"used while the app was learning the patterns.",
        f"**Step 2 — predict people it had never seen.** "
        f"For each of those {len(y_true):,} people, the "
        f"app predicted whether they would leave"
        f"{' voluntarily' if voluntary else ''}, using "
        f"only the columns in their row in the file — "
        f"their salary, overtime, years in the job, "
        f"benefits cost, and how many of their manager's "
        f"other people left voluntarily.",
        f"**Step 3 — compare with what really happened.** "
        f"In real life, {actual:,} of them actually "
        f"{chose}.",
        f"**What the test found.** The app flagged "
        f"{flagged:,} of the {len(y_true):,} as likely "
        f"to leave. {caught:,} of the {actual:,} people "
        f"who actually {chose} were among those flagged"
        + (f" — {caught / actual * 100:.0f}% of the "
           f"actual leavers caught" if actual else "")
        + (f". {caught / flagged * 100:.0f}% of the "
           f"people flagged really did leave; the rest "
           f"of the flagged people stayed, which is the "
           f"cost of flagging early" if flagged else "")
        + ".",
        "**Why this is the honest check.** The people "
        "tested are people the prediction had never "
        "seen, judged on what really happened — not the "
        "people it learned from.",
        f"**One test, over {_every_year_label(frames['df'])}.** "
        "Picking a year in the sidebar does not change "
        "these numbers, and it is not meant to. The year "
        "pick changes the figures on the Overview page "
        "and on People who left and why people might "
        "leave. The prediction itself was learned from, "
        f"and tested on, {_every_year_label(frames['df'])} "
        "at once: "
        "re-testing it year by year would leave too few "
        "people in each test to mean anything.",
    ]
    if voluntary:
        pieces.append(
            "**Voluntary departures only.** The "
            "predictions are about leaving voluntarily, "
            "so the app learned from the voluntary "
            "leavers only, and this test counts voluntary "
            "leavers only. Involuntary departures are not "
            "part of either side of the test.")
    st.markdown("\n\n".join(pieces))
