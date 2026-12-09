"""Export page (Dec 9 fix round, K).

The one place in the app with download buttons: the app's own
lists and summaries, taken out as spreadsheets (CSV) and a
one-page summary document. Every file is built from the same
data paths the pages themselves use — the Risk Explorer's
risk frame for the people list, the Overview's skyline
aggregation for the department summary, the Why People Leave
group tables, and board_numbers plus the findings headlines
for the summary — so a download can never quote a figure the
app doesn't show.

Role scoping matches the rest of the app: the person-level
list is HR-only.
"""
from __future__ import annotations

import html as _html
import io

import pandas as pd
import streamlit as st

from .board import board_numbers, skyline_data
from .overview import findings_points, group_leaving_table
from .ui import decode_onehot


def high_risk_frame(frames: dict) -> pd.DataFrame:
    """The current-employee High Risk list: name, department,
    role, manager, and chance of leaving within 1 year,
    highest chance first — the Risk Explorer's own cohort
    rule (people still here, High Risk group)."""
    df, risk = frames["df"], frames["risk"]
    current = risk[(risk["Attrition"] == 0)
                   & (risk["RiskTier"] == "High Risk")]
    current = current.sort_values(
        "AttritionProb1Yr", ascending=False)
    rows = []
    for emp_id, row in current.iterrows():
        emp = df.loc[int(emp_id)]
        rows.append({
            "Name": str(emp["Name"]),
            "Department": decode_onehot(emp, "Department"),
            "Role": decode_onehot(emp, "JobRole"),
            "Manager": str(emp["ManagerName"]),
            "Chance of leaving within 1 year": (
                f"{float(row['AttritionProb1Yr']) * 100:.1f}%"),
        })
    return pd.DataFrame(rows, columns=[
        "Name", "Department", "Role", "Manager",
        "Chance of leaving within 1 year",
    ])


def department_summary_frame(frames: dict) -> pd.DataFrame:
    """One row per department: people, left, share who left,
    and the replacement money at risk — the Overview's own
    per-department aggregation (skyline_data)."""
    rows = skyline_data(frames["df"], frames["risk"])
    return pd.DataFrame({
        "Department": [r["name"] for r in rows],
        "People": [r["people"] for r in rows],
        "People who left": [r["left"] for r in rows],
        "Share who left": [
            f"{r['rate'] * 100:.1f}%" for r in rows],
        "Replacement money at risk": [
            f"${r['dollars']:,.0f}" for r in rows],
    })


def group_tables_frame(frames: dict) -> pd.DataFrame:
    """Who left, by group — the Why People Leave page's group
    tables (gender and race), as one spreadsheet."""
    table = group_leaving_table(frames["df"])
    out = table.copy()
    out["Share who left"] = out["Share who left"].map(
        "{:.1f}%".format)
    return out


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def summary_document(frames: dict) -> str:
    """The one-page summary as a simple HTML document the
    browser can print: the headline numbers from
    board_numbers and the findings headlines, nothing else."""
    df, risk = frames["df"], frames["risk"]
    n = board_numbers(df, risk)
    total = len(df)
    left = int(df["Attrition"].sum())
    share = left / total * 100 if total else 0.0
    headlines = [headline for headline, _body
                 in findings_points(frames["findings"])]
    headline_items = "".join(
        f"<li>{_html.escape(h.replace('**', ''))}</li>"
        for h in headlines)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Workforce Intelligence — one-page summary</title>
<style>
  body {{ font-family: sans-serif; color: #10243E;
         max-width: 720px; margin: 24px auto; line-height: 1.5; }}
  h1 {{ font-size: 22px; }}
  .figure {{ font-size: 18px; font-weight: 700; }}
  li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<h1>Workforce Intelligence — one-page summary</h1>
<p><span class="figure">{total:,}</span> people;
<span class="figure">{left:,}</span> have left
({share:.1f}% of the workforce).</p>
<p>People leaving has cost about
<span class="figure">${n['total_cost']:,.0f}</span> in
replacement costs. The model expects about
<span class="figure">{n['forecast_leavers']:.0f} leavers</span>
in the next 12 months, putting about
<span class="figure">${n['dollars_at_risk']:,.0f}</span> of
replacement cost at risk.</p>
<h2>Headline findings</h2>
<ul>{headline_items}</ul>
</body>
</html>"""


def render_export_page(frames: dict, role: str = "hr") -> None:
    """Render the Export page: the four downloads, each with a
    plain line saying what it holds."""
    st.markdown(
        "Take the app's lists and summaries out as "
        "spreadsheets. Every file is worked out from the same "
        "figures the pages show."
    )

    if role == "hr":
        people = high_risk_frame(frames)
        st.subheader("People at high risk")
        st.markdown(
            "Everyone still here who is in the High Risk group "
            "— name, department, role, manager, and their chance "
            "of leaving within 1 year."
        )
        st.download_button(
            "Download the people-at-high-risk list",
            data=_csv_bytes(people),
            file_name="people-at-high-risk.csv",
            mime="text/csv",
        )
        st.caption(f"{len(people):,} people on the list.")
    else:
        st.subheader("People at high risk")
        st.markdown(
            "Person-by-person details are HR-only in this view, "
            "so this list is not part of this view's exports."
        )

    st.divider()
    st.subheader("Department summary")
    st.markdown(
        "One row per department: how many people it has, how "
        "many left, the share who left, and the replacement "
        "money at risk."
    )
    departments = department_summary_frame(frames)
    st.download_button(
        "Download the department summary",
        data=_csv_bytes(departments),
        file_name="department-summary.csv",
        mime="text/csv",
    )
    st.caption(f"{len(departments):,} departments.")

    st.divider()
    st.subheader("Who left, by group")
    st.markdown(
        "The group tables from the Why People Leave page: who "
        "left, by gender and by race."
    )
    groups = group_tables_frame(frames)
    st.download_button(
        "Download who left, by group",
        data=_csv_bytes(groups),
        file_name="who-left-by-group.csv",
        mime="text/csv",
    )
    st.caption(f"{len(groups):,} group rows.")

    st.divider()
    st.subheader("One-page summary")
    st.markdown(
        "The headline numbers and the findings headlines on "
        "one page — a simple document your browser can print."
    )
    st.download_button(
        "Download the one-page summary",
        data=summary_document(frames).encode("utf-8"),
        file_name="one-page-summary.html",
        mime="text/html",
    )
