"""Export page (Dec 9 fix round, K).

The one place in the app with download buttons: the app's own
lists and summaries, taken out as spreadsheets (CSV) and a
one-page summary document. Every file is built from the same
data paths the pages themselves use — the Risk Explorer's
risk frame for the people list, the Overview's skyline
aggregation for the department summary, the People who left and why people might leave
group tables, and board_numbers plus the findings headlines
for the summary — so a download can never quote a figure the
app doesn't show.

Every invited person sees everything (Dec 11, 2026), so
the person-level list is part of every invited view.
"""
from __future__ import annotations

import html as _html
import io

import pandas as pd
import streamlit as st

from .board import board_numbers, leaver_period_clause, skyline_data
from .overview import findings_points, group_leaving_table
from .reasons import reasons_column_sentence
from .ui import decode_onehot, page_intro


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
    # An uploaded file has no job-role column, so its list
    # simply has no Role column — never a placeholder.
    has_role = any(str(c).startswith("JobRole_")
                   for c in df.columns)
    rows = []
    for emp_id, risk_row in current.iterrows():
        emp = df.loc[int(emp_id)]
        from .reasons import manager_rate_text
        row = {
            "Name": str(emp["Name"]),
            "Department": decode_onehot(emp, "Department"),
            "Manager": str(emp["ManagerName"]),
            "Share of their manager's other people who left "
            "voluntarily": manager_rate_text(emp),
            "Chance of leaving voluntarily within 1 year": (
                f"{float(risk_row['AttritionProb1Yr']) * 100:.1f}%"),
        }
        if has_role:
            row["Role"] = decode_onehot(emp, "JobRole")
        rows.append(row)
    columns = ["Name", "Department"]
    if has_role:
        columns.append("Role")
    columns += ["Manager",
                "Share of their manager's other people who left "
                "voluntarily",
                "Chance of leaving voluntarily within 1 year"]
    return pd.DataFrame(rows, columns=columns)


def department_summary_frame(frames: dict) -> pd.DataFrame:
    """One row per department: people, left, share who left,
    and the replacement money at risk — the Overview's own
    per-department aggregation (skyline_data)."""
    rows = skyline_data(frames["df"], frames["risk"])
    return pd.DataFrame({
        "Department": [r["name"] for r in rows],
        "People in department": [r["people"] for r in rows],
        "People who left voluntarily": [r["left"] for r in rows],
        "Percentage of the department who left voluntarily": [
            f"{r['rate'] * 100:.1f}%" for r in rows],
        "Replacement money at risk over the next 12 months": [
            f"${r['dollars']:,.0f}" for r in rows],
    })


def group_tables_frame(frames: dict) -> pd.DataFrame:
    """Who left by group — age, race and gender: the
    People who left and why people might leave page's group
    tables, as one spreadsheet."""
    table = group_leaving_table(frames["df"])
    out = table.copy()
    # Plain spreadsheet headings: no raw field names.
    out = out.rename(columns={
        "Group": "Grouped by",
        "Who": "Group",
        "People": "People in group",
        "Voluntary": "Left voluntarily",
        "Involuntary": "Left involuntarily",
    })
    out["Percentage who left"] = out["Percentage who left"].map(
        "{:.1f}%".format)
    for _split_col in ("Left voluntarily", "Left involuntarily"):
        if _split_col in out:
            out[_split_col] = out[_split_col].map(
                "{:,}".format)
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
    if frames.get("counts_only"):
        return _counts_summary_document(frames)
    if frames.get("upload_mode"):
        # The upload dataset carries its own board numbers
        # (the full board_numbers reads columns a people file
        # never carries).
        from .upload_model import upload_board_numbers
        n = upload_board_numbers(frames)
    else:
        n = board_numbers(df, risk)
    total = len(df)
    left = int(df["Attrition"].sum())
    share = left / total * 100 if total else 0.0
    _period = leaver_period_clause(
        df, from_file=bool(frames.get("upload_mode")))
    _period_bit = f", {_period}" if _period else ""
    headlines = [headline for headline, _body
                 in findings_points(
                     frames["findings"],
                     has_reasons=bool(
                         reasons_column_sentence(df.columns)))]
    headline_items = "".join(
        f"<li>{_html.escape(h.replace('**', ''))}</li>"
        for h in headlines)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Workforce Intelligence — one-page summary</title>
<style>
  body {{ font-family: sans-serif; color: #31333F;
         max-width: 720px; margin: 24px auto; line-height: 1.5; }}
  h1 {{ font-size: 22px; }}
  .figure {{ font-size: 18px; font-weight: 700; }}
  li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<h1>Workforce Intelligence — one-page summary</h1>
<p><span class="figure">{total:,}</span> people;
<span class="figure">{left:,}</span> have left{_period_bit}
({share:.1f}% of everyone) — {n.get('n_voluntary', 0):,} voluntary
and {n.get('n_involuntary', 0):,} involuntary.</p>
<p>People who left have cost about
<span class="figure">${n['total_cost']:,.0f}</span> in
replacement costs. About
<span class="figure">{n['forecast_leavers']:.0f} people still here</span>
are expected to leave voluntarily
in the next 12 months, putting about
<span class="figure">${n['dollars_at_risk']:,.0f}</span> of
replacement cost at risk.</p>
<p>The statistics point to why people leave. The findings
are counted patterns across the file: everyone who left
voluntarily, everyone who stayed, and what the leavers
had in common.</p>
<p>The columns counted are the ones in each person's row
in the file: salary compared with typical pay for their
job level, regular overtime, years in the job, benefits
cost in dollars, and how many of each manager's other
people left voluntarily.</p>
<p>Applying a counted pattern to one person is an
assumption about that person, not a known reason. There
are no ratings and no survey scores behind any of it.</p>
<p>How the numbers above are counted: the people and
leaver counts are counted from the file, one row per
person, split voluntary and involuntary from the How they
left column where the file has one.</p>
<p>Replacement cost is priced at one year's salary for
each person who left, from the salary column in their row
in the file.</p>
<p>The forecast adds up the chance of leaving voluntarily
within a year of everyone still here. The money at risk
weights each person's chance by their yearly salary.</p>
<h2>Headline findings</h2>
<ul>{headline_items}</ul>
</body>
</html>"""


def _counts_summary_document(frames: dict) -> str:
    """The one-page summary for a counts-only file: the file's
    counts and their replacement cost — no forecast, because
    no model was built from the file."""
    from .upload_model import upload_board_numbers

    df = frames["df"]
    n = upload_board_numbers(frames)
    total = len(df)
    left = int(df["Attrition"].sum())
    share = left / total * 100 if total else 0.0
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Workforce Intelligence — one-page summary</title>
<style>
  body {{ font-family: sans-serif; color: #31333F;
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
({share:.1f}% of everyone).</p>
<p>People who left have cost about
<span class="figure">${n['total_cost']:,.0f}</span> in
replacement costs.</p>
<p>This file is too small to build the prediction model
from (under 50 people, or under 10 leavers), so this
summary shows the counts from the file only — no forecast
and no risk percentages, because there are not enough
people in the file to work them out honestly.</p>
<p>How the numbers above are counted: the people and
leaver counts are counted from the file, one row per
person.</p>
<p>Replacement cost is priced at one year's salary for
each person who left, from the monthly pay column in
their row in the file.</p>
</body>
</html>"""


def _counts_department_frame(frames: dict) -> pd.DataFrame:
    """The department summary for a counts-only file: people,
    left and share — no money-at-risk column, because that
    figure comes from the model this file is too small to
    build."""
    from .board import _department_labels

    df = frames["df"]
    labels = _department_labels(df)
    agg = (
        pd.DataFrame({"Department": labels,
                      "Attrition": df["Attrition"]})
        .groupby("Department")["Attrition"]
        .agg(people="size", left="sum")
        .reset_index())
    agg["pct"] = agg["left"] / agg["people"] * 100
    agg = agg.sort_values("pct", ascending=False)
    return pd.DataFrame({
        "Department": agg["Department"],
        "People in department": agg["people"].astype(int),
        "People who left": agg["left"].astype(int),
        "Percentage of the department who left":
            agg["pct"].map("{:.1f}%".format),
    })


def render_export_page(frames: dict, role: str = "hr") -> None:
    """Render the Export page: the four downloads, each with a
    plain line saying what it holds."""
    page_intro(
        "Take the app's lists and summaries out as "
        "spreadsheets.")
    st.markdown(
        "Every download is worked out from the same file "
        "and the same figures the pages show.\n\n"
        "Nothing is worked out a second way for the "
        "download, so a download can never quote a number "
        "the app does not show.\n\n"
        "The statistics point to why people leave: the "
        "reasons in these downloads are counted patterns "
        "across the file — everyone who left voluntarily, "
        "everyone who stayed, and what the leavers had in "
        "common. Applying a pattern to one person is an "
        "assumption about that person, not a known "
        "reason.")
    _reasons = reasons_column_sentence(frames["df"].columns)
    if _reasons:
        st.markdown(_reasons)

    if frames.get("counts_only"):
        # No model was built from this file, so there is no
        # high-risk list to download — the section carries the
        # counts line instead, and the remaining downloads are
        # the file's counts.
        from .upload_model import COUNTS_ONLY_LINE

        st.subheader("People at high risk")
        st.markdown(COUNTS_ONLY_LINE)

        st.subheader("Department summary")
        st.markdown(
            "One row per department: how many people are in "
            "the department in this file, how many of them "
            "left, and the percentage of the department who "
            "left. Counted straight from the file's rows — "
            "department from the Department column, leaving "
            "from the Left column."
        )
        departments = _counts_department_frame(frames)
        st.download_button(
            "Download the department summary",
            data=_csv_bytes(departments),
            file_name="department-summary.csv",
            mime="text/csv",
        )
        st.markdown(f"{len(departments):,} departments.")

        st.subheader("Who left by group — age, race and gender")
        st.markdown(
            "Group here means age, race and gender — "
            "nothing else. The same group tables as the "
            "People who left and why people might leave "
            "page.\n\n"
            "Age, race and gender come from those columns "
            "in the file. Each row counts the people in "
            "the group, how many left, and the percentage "
            "who left — the people who left in the group "
            "divided by everyone in the group — split "
            "voluntary and involuntary where the file has "
            "a How they left column."
        )
        groups = group_tables_frame(frames)
        st.download_button(
            "Download who left, by group",
            data=_csv_bytes(groups),
            file_name="who-left-by-group.csv",
            mime="text/csv",
        )
        st.markdown(f"{len(groups):,} group rows.")

        st.subheader("One-page summary")
        st.markdown(
            "The file's counts on one page — how many people, "
            "how many left, and what replacing them costs — "
            "with a plain note on how each number was counted "
            "and where it came from. A simple document your "
            "browser can print."
        )
        st.download_button(
            "Download the one-page summary",
            data=summary_document(frames).encode("utf-8"),
            file_name="one-page-summary.html",
            mime="text/html",
        )
        return

    if True:  # every invited role sees everything
        people = high_risk_frame(frames)
        st.subheader("People at high risk")
        st.markdown(
            "Everyone still here who is in the High Risk group "
            "on the Risk Explorer page, highest chance first: "
            "name, department, role, manager, what share of "
            "their manager's other people left voluntarily "
            "(counted from the file — how many of that "
            "manager's other people actually left), and their "
            "chance of leaving voluntarily within 1 year. "
            "That chance applies a pattern counted across "
            "the file — everyone who left voluntarily and "
            "everyone who stayed — to the columns in their "
            "row in the file. For one person that is an "
            "assumption, not a known reason."
        )
        st.download_button(
            "Download the people-at-high-risk list",
            data=_csv_bytes(people),
            file_name="people-at-high-risk.csv",
            mime="text/csv",
        )
        st.markdown(f"{len(people):,} people on the list.")
    st.subheader("Department summary")
    st.markdown(
        "One row per department: how many people are in the "
        "department, how many of them left voluntarily, the "
        "percentage of the department who left voluntarily, "
        "and the replacement money at risk over the next 12 "
        "months. The counts come from the file; the "
        "money adds up, for everyone still here in the "
        "department, their chance of leaving voluntarily "
        "within a year weighted by their yearly salary."
    )
    departments = department_summary_frame(frames)
    st.download_button(
        "Download the department summary",
        data=_csv_bytes(departments),
        file_name="department-summary.csv",
        mime="text/csv",
    )
    st.markdown(f"{len(departments):,} departments.")

    st.subheader("Who left by group — age, race and gender")
    st.markdown(
        "Group here means age, race and gender — nothing "
        "else. The same group tables as the People who "
        "left and why people might leave page.\n\n"
        "Age, race and gender come from those columns in "
        "the file. Each row counts the people in the "
        "group, how many left, and the percentage who "
        "left — the people who left in the group divided "
        "by everyone in the group."
    )
    groups = group_tables_frame(frames)
    st.download_button(
        "Download who left, by group",
        data=_csv_bytes(groups),
        file_name="who-left-by-group.csv",
        mime="text/csv",
    )
    st.markdown(f"{len(groups):,} group rows.")

    st.subheader("One-page summary")
    st.markdown(
        "The headline numbers and the findings headlines on "
        "one page, with plain notes on how each number was "
        "counted and where it came from — a simple document "
        "your browser can print."
    )
    st.download_button(
        "Download the one-page summary",
        data=summary_document(frames).encode("utf-8"),
        file_name="one-page-summary.html",
        mime="text/html",
    )
