"""Pay & Equity tab — the summary page.

Pay gets a full audit of its own in the separate Pay Equity &
Compensation Intelligence app, so this page deliberately keeps
only the summary:

  1. Where people's salary sits against typical pay for
     their job level — how many are paid below that typical
     figure, as a leaving-risk signal. (What fixing pay would cost is NOT here: that
     lives in the Pay Equity app, and Melissa called the
     duplicate redundant — Dec 9 fix round, H.)
  2. A short section on pay's role as part of why people left —
     because in this app, that is why pay is here at all.
  3. A pointer to the full audit, worded exactly as agreed, at the
     bottom of the page.

The detailed tables, group workings and fix lists that used
to live here duplicated the other app and are gone. Everything
shown is computed live from the file. In an uploaded file,
typical pay is the middle Monthly pay at a person's job
level, or in their department when the file has no Job
level column. In the data loaded in the app, each salary
is compared with the typical pay figure for their job
level held in this file, and the page does not claim that
figure is a middle salary. Internally ``CompaRatio`` is a
person's salary divided by that typical figure. The page
talks about salary and typical pay, in plain words.

The measures used here (compa-ratio, band position) were inspired by
the open-source hr-people-analytics-pipeline by gastonjrodriguez
(GitHub); the implementation is original to this codebase.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .ui import page_intro


def pay_fix_numbers(df: pd.DataFrame) -> dict:
    """The headline cost-to-fix figures, computed from the frame.

    For each person paid a salary below the typical pay
    figure held for them in this file, the yearly cost of
    a salary increase up to that typical figure is the
    monthly gap times 12. Also returns the whole yearly pay bill so
    the cost can be read as a share of it. The Pay & Equity tab and
    the Ask the Data chat both read from here, so the two can never
    quote different figures.
    """
    current = df[df["Attrition"] != 1] if "Attrition" in df else df
    below_mid = current[current["CompaRatio"] < 1.0]
    # BandMidpoint is typical pay a year in monthly
    # equivalent; where the file has a Bonus column,
    # salary plus bonus is compared with typical pay.
    _bonus_m = (below_mid["Bonus"] / 12.0
                if "Bonus" in below_mid else 0.0)
    monthly_gap = (below_mid["BandMidpoint"]
                   - below_mid["MonthlyIncome"] - _bonus_m)
    cost = float((monthly_gap * 12).sum())
    payroll = float((current["MonthlyIncome"] * 12).sum()
                    + (current["Bonus"].sum()
                       if "Bonus" in current else 0.0))
    pct = cost / payroll * 100 if payroll else 0.0
    return {
        "cost": cost,
        "people": int(len(below_mid)),
        "payroll": payroll,
        "pct_of_payroll": pct,
    }


def _context(frames: dict, df: pd.DataFrame) -> dict:
    """How this page should word typical pay and leaving,
    for the data on screen.

    In an uploaded file, typical pay is the middle Monthly
    pay at a person's job level — or in their department
    when the file has no Job level column. In the data
    loaded in the app, the count compares each salary with
    the typical pay figure for their job level held in this
    file; that figure is not claimed to be a middle salary.
    Leaving is voluntary where the file says how people
    left, and leaving at all where it does not."""
    upload = bool(frames.get("upload_mode")) if frames else False
    if frames and "voluntary_basis" in frames:
        voluntary = bool(frames["voluntary_basis"])
    elif upload:
        voluntary = "VoluntaryExit" in df.columns
    else:
        voluntary = True
    basis = "job level" if "JobLevel" in df.columns else "department"
    return {"upload": upload, "voluntary": voluntary,
            "basis": basis}


def _years_line(df: pd.DataFrame) -> str:
    """The years in this file, named from the Year left
    column — or a plain line saying the file does not say."""
    years = []
    if "ExitYear" in df.columns:
        values = pd.to_numeric(df["ExitYear"], errors="coerce")
        if "Attrition" in df.columns:
            values = values[df["Attrition"] == 1]
        years = sorted({int(y) for y in values.dropna()})
    if not years:
        return (
            "This file doesn't say which years people left "
            "in — there are no years written in a Year left "
            "column — so this page names no years.")
    if len(years) == 1:
        return (
            f"The people who left in this file left in "
            f"{years[0]}, from the Year left column in the "
            "file.")
    listed = ", ".join(str(y) for y in years[:-1])
    return (
        f"The people who left in this file left in "
        f"{listed} and {years[-1]}, from the Year left "
        "column in the file.")


def _typical_words(context: dict) -> list[str]:
    """What typical pay means here, in plain pieces, honest
    about how the figure is got in each kind of data."""
    basis = context["basis"]
    if context["upload"]:
        return [
            f"Typical pay means the middle salary a year "
            f"of the people at that {basis} in this file.",
            f"Half the people at that {basis} earn more "
            "than it, and half earn less.",
            f"Everyone in the file at that {basis} is "
            "included in that middle figure — people still "
            "here and people who left together.",
        ]
    return [
        "Typical pay means the typical pay figure for "
        "their job level in this file.",
        "Each person's Monthly pay is compared with "
        "that figure for their job level.",
    ]


def _below_typical_pattern(df: pd.DataFrame,
                           context: dict) -> bool | None:
    """Whether this file itself shows people paid below
    typical pay leaving at a higher rate than people paid
    at or above it. The sign only, to word the claim
    honestly; no new figure is shown. None where the file
    cannot show it either way."""
    if "CompaRatio" not in df.columns:
        return None
    if context["voluntary"] and "VoluntaryExit" in df.columns:
        left = df["VoluntaryExit"].astype(float)
    elif "Attrition" in df.columns:
        left = df["Attrition"].astype(float)
    else:
        return None
    below = df["CompaRatio"] < 1.0
    if not below.any() or below.all():
        return None
    return bool(left[below].mean() > left[~below].mean())


def render_pay_equity(frames: dict) -> None:
    """Render the Pay & Equity tab into the current Streamlit container."""
    df = frames["df"]
    context = _context(frames, df)
    basis = context["basis"]
    basis_column = "Job level" if basis == "job level" else "Department"

    page_intro(
        "Where each person's salary sits compared with "
        f"typical pay for their {basis}.")
    pieces = [
        _years_line(df),
        "Each person's salary a year comes from the "
        "Monthly pay column in the file (times 12), "
        "one row per person."
        + (" Where the file has a Bonus column, "
           "salary plus bonus is compared with "
           "typical pay."
           if "Bonus" in df.columns else ""),
        f"Each person's {basis} comes from the "
        f"{basis_column} column in the file.",
        "Whether someone is still here or has left "
        "comes from the Left column in the file.",
    ]
    if context["basis"] == "department":
        pieces.append(
            "This file has no Job level column, so "
            "typical pay is worked out within each "
            "department instead.")
    if context["upload"] and context["voluntary"]:
        pieces.append(
            "How people left comes from the How they left "
            "column in the file: voluntary means they "
            "decided to go, and involuntary means the "
            "company ended it.")
    elif context["upload"]:
        pieces.append(
            "This file has no How they left column, so "
            "leaving on this page means leaving at all, "
            "with no voluntary and involuntary split.")
    pieces += _typical_words(context)
    st.markdown("\n\n".join(pieces))
    _render_band_position(df, context)

    _render_pay_and_leaving(df, context)

    # The pointer to the full audit — Melissa's exact wording,
    # verbatim, at the bottom of the page. Do not reword.
    st.markdown(
        "The full pay audit lives in Pay Equity & Compensation Intelligence — the starting gap, what fair reasons explain, what's left over, the group-by-group flags, and the costed fix, worked end to end: "
        '<a href="https://total-rewards-intelligence.streamlit.app/" target="_blank" rel="noopener">https://total-rewards-intelligence.streamlit.app/</a>'
        " (opens in a new tab — close that tab to come back here)"
        "\n\n"
        "This page keeps only the summary, because here pay matters as one reason people leave.",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _render_band_position(df: pd.DataFrame,
                          context: dict) -> None:
    """Where people's salary sits against typical pay — the
    leaving-risk signal this page keeps (Dec 9 fix round, H).

    The count and share of people still here whose salary
    is below typical pay for their job level (or, in an
    uploaded file with no Job level column, their
    department). No dollars: what a salary increase would
    cost is worked out in the Pay Equity app, and showing
    it here as well was redundant.
    """
    basis = context["basis"]
    st.subheader(
        f"Salary compared with typical pay for their {basis}")
    numbers = pay_fix_numbers(df)
    people = numbers["people"]
    total = int((df["Attrition"] != 1).sum()) if "Attrition" in df else len(df)
    share = people / total * 100 if total else 0.0

    st.metric(
        f"People still here paid below typical pay for "
        f"their {basis}",
        f"{people:,}")
    pieces = [
        f"That is {share:.1f}% of the {total:,} people "
        "still here.",
        "Still here means the Left column in the file "
        "does not mark them as left.",
        "How it is worked out: each person still here "
        "has their salary a year"
        + (" plus bonus" if "Bonus" in df.columns else "")
        + f" compared with typical pay for their {basis}.",
        "This counts the people still here whose "
        "salary a year"
        + (" plus bonus" if "Bonus" in df.columns else "")
        + " is under that typical figure.",
    ]
    pieces += _typical_words(context)
    if context["upload"]:
        pieces.append(
            "Where Monthly pay was blank for someone, it "
            "is worked out as 0 in these workings, so that "
            "person counts as paid below typical pay.")
        if basis == "job level":
            pieces.append(
                "Where Job level was blank for someone, "
                "the middle job level in the file was "
                "used for them.")
        else:
            dept_cols = [c for c in df.columns
                         if c.startswith("Department_")]
            if any(c.strip().lower() in (
                    "department_nan", "department_",
                    "department_none") for c in dept_cols):
                pieces.append(
                    "People with no department written "
                    "are worked out together for the middle "
                    "salary a year in their group, because "
                    "the file does not say which "
                    "department they are in.")
    st.markdown("\n\n".join(pieces))


def _render_pay_and_leaving(df: pd.DataFrame,
                            context: dict) -> None:
    """Pay's role as part of why people left — the summary
    version, claimed only where this file shows it.

    Plain lines only; no new numbers. The detailed audit
    workings live in the other app (see the bottom of this
    page).
    """
    basis = context["basis"]
    voluntary = context["voluntary"]
    left_words = "left voluntarily" if voluntary else "left"
    st.subheader("Salary and why people left")
    pieces = [
        "The statistics point to why people leave. "
        "Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion.",
        "Applying a pattern across the file to "
        "one person is an assumption about that person, "
        "not a known reason they left or would leave.",
    ]
    pattern = _below_typical_pattern(df, context)
    if pattern:
        pieces.append(
            "Looking across the file, people paid below "
            f"typical pay for their {basis} "
            f"{left_words} at a higher rate than people "
            "paid at or above typical pay.")
        pieces.append(
            "That is one of the patterns the people who "
            f"{left_words} had in common, which is why "
            "salary is checked here.")
    elif pattern is False:
        pieces.append(
            "Looking across the file, people paid below "
            f"typical pay for their {basis} did not "
            f"{'leave voluntarily' if voluntary else 'leave'} "
            "at a higher rate than people paid at or "
            "above typical pay.")
        pieces.append(
            "So this page does not claim that being paid "
            "below typical pay separated the people who "
            f"{left_words} from the people who stayed in "
            "this file.")
    else:
        pieces.append(
            "Salary is one of the columns across "
            "the file when the app looks at what the "
            f"people who {left_words} had in common.")
    pieces.append(
        "See <u>People who left and why people might "
        "leave</u> for the full list, and "
        "<u>Risk Explorer</u> for the columns in one "
        "person's row in the file.")
    pieces.append(
        "People still here who are paid below typical "
        f"pay for their {basis} are the first group to "
        "look at in the full pay audit.")
    pieces.append(
        "Being paid below typical pay on its own does "
        "not mean a person's pay is unfair. The full "
        "audit is where fair reasons are checked before "
        "anyone calls a gap unfair.")
    st.markdown("\n\n".join(pieces))
