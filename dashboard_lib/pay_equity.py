"""Pay & Equity tab — the summary page.

Pay gets a full audit of its own in the separate Pay Equity &
Compensation Intelligence app, so this page deliberately keeps
only the summary:

  1. The headline cost-to-fix figures — what it would cost to lift
     everyone paid below the middle of their band up to that
     middle, how many people that covers, and the cost as a share
     of the whole pay bill.
  2. A short section on pay's role as a reason people leave —
     because in this app, that is why pay is here at all.
  3. A pointer to the full audit, worded exactly as agreed, at the
     bottom of the page.

The detailed band tables, group workings and fix lists that used
to live here duplicated the other app and are gone. Everything
shown is computed live from the processed frame — each employee's
pay band (set by their department and job level) was recorded when
the example data was generated, and ``CompaRatio`` is their monthly
pay divided by the middle of that band.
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
    below_mid = df[df["CompaRatio"] < 1.0]
    monthly_gap = below_mid["BandMidpoint"] - below_mid["MonthlyIncome"]
    cost = float((monthly_gap * 12).sum())
    payroll = float((df["MonthlyIncome"] * 12).sum())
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
        "This page checks **where pay sits against the pay bands** — "
        "the pay band the company sets for each department and job level. "
        "It is the pay-position companion to the Fairness Audit: that "
        "page checks the *model*, this page checks the *pay itself*."
    )
    st.info(
        "**Compa-ratio, in plain words:** compa-ratio compares a "
        "person's pay to the middle of their pay band. **1.00 means "
        "exactly at the middle.** 0.90 means paid 10% below the middle; "
        "1.10 means 10% above it. A healthy workforce clusters around "
        "1.00, with most people inside their band."
    )

    _render_cost_to_fix(df)

    st.divider()
    _render_pay_and_leaving()

    st.caption(
        "The measures on this page — compa-ratio and below / within / "
        "above band — are standard HR practice. Their use here was "
        "inspired by the open-source hr-people-analytics-pipeline by "
        "gastonjrodriguez (GitHub); the implementation is original to "
        f"this codebase and runs on {frames['tenant']['name']}'s "
        "data."
    )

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

def _render_cost_to_fix(df: pd.DataFrame) -> None:
    """The headline figures: what it would cost to fix pay.

    For each person paid below the middle of their band (compa-ratio
    under 1.00), the yearly cost of the fix is the monthly gap to the
    band's middle times 12. The total is also shown as a share of the
    company's whole yearly pay bill, so the board can judge its size.
    """
    st.subheader("What would it cost to fix pay?")
    st.caption(
        "This is the yearly cost of raising everyone who is paid "
        "**below the middle of their pay band** (compa-ratio under "
        "1.00) up to exactly that middle — no one is moved above the "
        "middle, and no one's pay is cut. It is the standard first "
        "number in a pay-equity fix plan."
    )

    numbers = pay_fix_numbers(df)
    cost = numbers["cost"]
    pct = numbers["pct_of_payroll"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Yearly cost to fix pay", f"${cost:,.0f}")
    c2.metric("People lifted to the middle", f"{numbers['people']:,}")
    c3.metric("Share of the total pay bill", f"{pct:.1f}%")
    st.caption(
        "Read against the Overview page: fixing pay for everyone "
        "below the middle costs a small share of the pay bill, while "
        "replacing the people who leave costs far more — and low pay "
        "is one of the strongest reasons people leave (see the "
        "Why People Leave page)."
    )


def _render_pay_and_leaving() -> None:
    """Pay's role as a reason people leave — the summary version.

    Plain lines only, reusing what the app already establishes on
    the Why People Leave and Risk Explorer pages; no new numbers. The
    detailed audit workings live in the other app (see the bottom
    of this page).
    """
    st.subheader("Pay is one of the reasons people leave")
    st.markdown(
        "Where a person sits against their pay band is one of the "
        "facts the models weigh when they judge who is likely to "
        "leave. On the Why People Leave page, pay sits among the strongest "
        "drivers of leaving the models found, and in the Risk "
        "Explorer, a person's pay is one of the reasons shown "
        "behind their risk.\n\n"
        "People paid below their band are the first group to "
        "review: they are paid under the minimum the company itself "
        "set for their job, which is both a fairness concern and — "
        "as the Why People Leave page shows — a leaving risk."
    )
