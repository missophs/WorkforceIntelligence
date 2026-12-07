"""Pay & Equity tab.

Answers the pay-fairness questions an HR team asks first:

  1. Where does pay sit against the pay bands? (compa-ratio, and the
     share of people paid below / within / above their band)
  2. Does that differ by department?
  3. Does that differ for women and men?

Everything is computed live from the processed frame — each employee's
pay band (set by their department and job level) was recorded when the
example data was generated, and ``CompaRatio`` is their monthly pay
divided by the middle of that band.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from .config import PALETTE


def render_pay_equity(frames: dict) -> None:
    """Render the Pay & Equity tab into the current Streamlit container."""
    df = frames["df"]

    st.markdown(
        "This page checks **where pay sits against the pay bands** — "
        "the ranges the company sets for each department and job level. "
        "It is the pay-position companion to the Fairness Audit: that "
        "page checks the *model*, this page checks the *pay itself*."
    )
    st.info(
        "**Compa-ratio, in plain words:** compa-ratio compares a "
        "person's pay to the middle of their pay band. **1.00 means "
        "exactly at the middle.** 0.90 means paid 10% below the middle; "
        "1.10 means 10% above it. A healthy workforce clusters around "
        "1.00, with most people inside their band (between 0.80 and "
        "1.20 of the middle here)."
    )

    _render_company_summary(df)

    st.divider()
    _render_by_department(df)

    st.divider()
    _render_by_gender(df)

    st.divider()
    _render_cost_to_fix(df)

    st.caption(
        "The measures on this page — compa-ratio and below / within / "
        "above band — are standard HR practice. Their use here was "
        "inspired by the open-source hr-people-analytics-pipeline by "
        "gastonjrodriguez (GitHub); the implementation is original to "
        f"this codebase and runs on {frames['tenant']['name']}'s "
        "fictional data."
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _department_labels(df: pd.DataFrame) -> pd.Series:
    """Reconstruct each employee's department from the one-hot columns."""
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    return df[dept_cols].idxmax(axis=1).str.replace("Department_", "", regex=False)


def _render_company_summary(df: pd.DataFrame) -> None:
    """Whole-company averages: mean compa-ratio and the band split."""
    st.subheader("The whole company")

    counts = df["BandPosition"].value_counts()
    total = len(df)
    below = int(counts.get("Below band", 0))
    within = int(counts.get("Within band", 0))
    above = int(counts.get("Above band", 0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average compa-ratio", f"{df['CompaRatio'].mean():.2f}")
    c2.metric("Below their band", f"{below:,}", f"{below / total * 100:.1f}% of people")
    c3.metric("Within their band", f"{within:,}", f"{within / total * 100:.1f}% of people")
    c4.metric("Above their band", f"{above:,}", f"{above / total * 100:.1f}% of people")
    st.caption(
        "People below their band are the first group to review: they "
        "are paid under the minimum the company itself set for their "
        "job, which is both a fairness concern and — as the Overview "
        "page shows — a leaving risk."
    )


def _render_by_department(df: pd.DataFrame) -> None:
    """Average compa-ratio and % below band per department, worst first."""
    st.subheader("By department")
    st.caption(
        "Sorted with the department that has the largest share of "
        "people below their band at the top — start reviews there."
    )

    work = pd.DataFrame(
        {
            "Department": _department_labels(df),
            "CompaRatio": df["CompaRatio"],
            "below": (df["BandPosition"] == "Below band").astype(int),
        }
    )
    agg = (
        work.groupby("Department")
        .agg(
            people=("CompaRatio", "size"),
            avg_compa=("CompaRatio", "mean"),
            pct_below=("below", "mean"),
        )
        .reset_index()
        .sort_values("pct_below", ascending=False)
    )

    table = pd.DataFrame(
        {
            "Department": agg["Department"],
            "People": agg["people"].astype(int).map("{:,}".format),
            "Average compa-ratio": agg["avg_compa"].map("{:.2f}".format),
            "Below their band": (agg["pct_below"] * 100).map("{:.1f}%".format),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(agg))))
    plot = agg.sort_values("pct_below", ascending=True)
    ax.barh(plot["Department"], plot["pct_below"] * 100, color=PALETTE[1], alpha=0.85)
    ax.set(
        xlabel="Share of the department paid below their band (%)",
        title="Paid below band, by department",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_by_gender(df: pd.DataFrame) -> None:
    """Average compa-ratio and % below band for women and men."""
    st.subheader("Women and men")
    st.caption(
        "The same two numbers split by gender. A gap here does not by "
        "itself prove unfair treatment — job mix plays a part — but it "
        "is exactly the gap a pay-equity review exists to explain."
    )

    work = pd.DataFrame(
        {
            "Group": df["GenderLabel"],
            "CompaRatio": df["CompaRatio"],
            "below": (df["BandPosition"] == "Below band").astype(int),
        }
    )
    agg = (
        work.groupby("Group")
        .agg(
            people=("CompaRatio", "size"),
            avg_compa=("CompaRatio", "mean"),
            pct_below=("below", "mean"),
        )
        .reindex(["Female", "Male"])
        .reset_index()
    )

    table = pd.DataFrame(
        {
            "Group": agg["Group"].replace({"Female": "Women", "Male": "Men"}),
            "People": agg["people"].astype(int).map("{:,}".format),
            "Average compa-ratio": agg["avg_compa"].map("{:.2f}".format),
            "Below their band": (agg["pct_below"] * 100).map("{:.1f}%".format),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)


def _render_cost_to_fix(df: pd.DataFrame) -> None:
    """What it would cost to lift everyone to the middle of their band.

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

    below_mid = df[df["CompaRatio"] < 1.0]
    monthly_gap = below_mid["BandMidpoint"] - below_mid["MonthlyIncome"]
    cost = float((monthly_gap * 12).sum())
    payroll = float((df["MonthlyIncome"] * 12).sum())
    pct = cost / payroll * 100 if payroll else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Yearly cost to fix pay", f"${cost:,.0f}")
    c2.metric("People lifted to the middle", f"{len(below_mid):,}")
    c3.metric("Share of the total pay bill", f"{pct:.1f}%")
    st.caption(
        "Read against the Board View page: fixing pay for everyone "
        "below the middle costs a small share of the pay bill, while "
        "replacing the people who leave costs far more — and low pay "
        "is one of the strongest reasons people leave (see the "
        "Overview page)."
    )
