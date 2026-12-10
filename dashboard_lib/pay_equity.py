"""Pay & Equity tab — the summary page.

Pay gets a full audit of its own in the separate Pay Equity &
Compensation Intelligence app, so this page deliberately keeps
only the summary:

  1. Where people sit against their pay band — how many are
     paid below the middle of their band, as a leaving-risk
     signal. (What fixing pay would cost is NOT here: that
     lives in the Pay Equity app, and Melissa called the
     duplicate redundant — Dec 9 fix round, H.)
  2. A short section on pay's role as part of why people left —
     because in this app, that is why pay is here at all.
  3. A pointer to the full audit, worded exactly as agreed, at the
     bottom of the page.

The detailed band tables, group workings and fix lists that used
to live here duplicated the other app and are gone. Everything
shown is computed live from the processed frame — each employee's
pay band (set by their department and job level) was recorded when
the example data was generated, and ``CompaRatio`` is their monthly
pay divided by the middle of that band.

The measures used here (compa-ratio, band position) were inspired by
the open-source hr-people-analytics-pipeline by gastonjrodriguez
(GitHub); the implementation is original to this codebase.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st


def pay_fix_numbers(df: pd.DataFrame) -> dict:
    """The headline cost-to-fix figures, computed from the frame.

    For each person paid below the middle of their band (compa-ratio
    under 1.00), the yearly cost of the fix is the monthly gap to the
    band's middle times 12. Also returns the whole yearly pay bill so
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
        "Where pay sits against the middle of each pay band "
        "— one of the hard facts behind who left voluntarily. "
        "Below the middle means paid less than the middle "
        "figure the company set for that job and level.")
    _render_band_position(df)

    st.divider()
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
    """Where people sit against their pay band — the
    leaving-risk signal this page keeps (Dec 9 fix round, H).

    The share of people paid below the middle of their band
    (compa-ratio under 1.00). No dollars: what it would cost
    to fix pay is worked out in the Pay Equity app, and
    showing it here as well was redundant.
    """
    st.subheader("Where people sit against their pay band")
    numbers = pay_fix_numbers(df)
    people = numbers["people"]
    total = int((df["Attrition"] != 1).sum()) if "Attrition" in df else len(df)
    share = people / total * 100 if total else 0.0

    st.metric("People still here paid below the middle of their band",
              f"{people:,}")
    st.markdown(
        f"That is {share:.1f}% of everyone still here. "
        "Sitting below the middle of the band is one of the "
        "facts that separated the people who left voluntarily "
        "from the people who stayed.")

def _render_pay_and_leaving() -> None:
    """Pay's role as part of why people left — the summary version.

    Plain lines only, reusing what the app already establishes on
    the Why People Leave and Risk Explorer pages; no new numbers. The
    detailed audit workings live in the other app (see the bottom
    of this page).
    """
    st.subheader("Pay is part of why people left")
    st.markdown(
        "Nobody was asked why they left. In the records, "
        "pay below the band middle is one of the facts the "
        "people who left voluntarily had in common — see "
        "Why People Leave for the full list, and Risk "
        "Explorer for one person's facts. People paid "
        "below their band are the first group to review.")
