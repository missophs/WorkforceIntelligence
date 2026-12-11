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

The detailed band tables, group workings and fix lists that used
to live here duplicated the other app and are gone. Everything
shown is computed live from the records. Typical pay for a
job level is the middle salary of the people at that job
level in these records; internally ``CompaRatio`` is a
person's salary divided by that middle figure, and the
middle figure is what HR calls the middle of the pay band.
Employees do not know their pay bands, so the page leads
with salary and typical pay and defines the band term once,
plainly.

The measures used here (compa-ratio, band position) were inspired by
the open-source hr-people-analytics-pipeline by gastonjrodriguez
(GitHub); the implementation is original to this codebase.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st


def pay_fix_numbers(df: pd.DataFrame) -> dict:
    """The headline cost-to-fix figures, computed from the frame.

    For each person paid a salary below typical pay for
    their job level (the middle salary at that level in
    these records), the yearly cost of a salary increase up
    to that typical figure is the monthly gap times 12. Also returns the whole yearly pay bill so
    the cost can be read as a share of it. The Pay & Equity tab and
    the Ask the Data chat both read from here, so the two can never
    quote different figures.
    """
    current = df[df["Attrition"] != 1] if "Attrition" in df else df
    below_mid = current[current["CompaRatio"] < 1.0]
    monthly_gap = below_mid["BandMidpoint"] - below_mid["MonthlyIncome"]
    cost = float((monthly_gap * 12).sum())
    payroll = float((current["MonthlyIncome"] * 12).sum())
    pct = cost / payroll * 100 if payroll else 0.0
    return {
        "cost": cost,
        "people": int(len(below_mid)),
        "payroll": payroll,
        "pct_of_payroll": pct,
    }


def render_pay_equity(frames: dict) -> None:
    """Render the Pay & Equity tab into the current Streamlit container."""
    df = frames["df"]

    st.markdown(
        "Where each person's salary sits compared with "
        "typical pay for their job level — one of the hard "
        "facts behind who left voluntarily. Typical pay "
        "means the middle salary of the people at that job "
        "level in these records: half the people at the "
        "level earn more than it, half earn less. HR calls "
        "that middle figure the middle of the pay band; "
        "employees are not usually told their band, which "
        "is why this page talks about salary and typical "
        "pay. The salaries and job levels come from the "
        "records file, one row per person.")
    _render_band_position(df)

    _render_pay_and_leaving()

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

def _render_band_position(df: pd.DataFrame) -> None:
    """Where people's salary sits against typical pay for
    their job level — the leaving-risk signal this page
    keeps (Dec 9 fix round, H).

    The count and share of people still here whose salary
    is below the middle salary at their job level in these
    records. No dollars: what a salary increase would cost
    is worked out in the Pay Equity app, and showing it
    here as well was redundant.
    """
    st.subheader(
        "Salary compared with typical pay for their job level")
    numbers = pay_fix_numbers(df)
    people = numbers["people"]
    total = int((df["Attrition"] != 1).sum()) if "Attrition" in df else len(df)
    share = people / total * 100 if total else 0.0

    st.metric(
        "People still here paid below typical pay for their "
        "job level",
        f"{people:,}")
    st.markdown(
        f"That is {share:.1f}% of the {total:,} people "
        "still here. How it is counted: each person still "
        "here has their salary in the records compared with "
        "the middle salary of everyone at their job level "
        "in these records, and this counts the people whose "
        "salary is under that middle figure. Being paid "
        "below typical pay for their job level is one of "
        "the facts that separated the people who left "
        "voluntarily from the people who stayed — salary "
        "is on the leaving side, which is why it is checked "
        "here.")

def _render_pay_and_leaving() -> None:
    """Pay's role as part of why people left — the summary version.

    Plain lines only, reusing what the app already establishes on
    the Why People Leave and Risk Explorer pages; no new numbers. The
    detailed audit workings live in the other app (see the bottom
    of this page).
    """
    st.subheader("Salary is part of why people left")
    st.markdown(
        "People may be asked why they are leaving, but "
        "most don't say, and the reason is not in these "
        "records — so nothing here comes from what people "
        "said. Worked out from patterns in the records, a "
        "salary below typical pay for their job level is "
        "one of the facts the people who left voluntarily "
        "had in common — see Why People Leave for the full "
        "list, and Risk Explorer for the facts in one "
        "person's HR record. People paid below typical "
        "pay for their job level are the first group to "
        "review for a salary increase.")
