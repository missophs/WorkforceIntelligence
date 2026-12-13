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

Wording follows the file: the voluntary/involuntary split
is only ever shown when the file has a How they left
column, and then blank answers in that column are worked out
and stated. Without that column every number counts
everyone who left. Spreadsheet cells that are numbers stay
numbers, so they sort and add up in a spreadsheet.

Every invited person sees everything (Dec 11, 2026), so
the person-level list is part of every invited view.
"""
from __future__ import annotations

import html as _html
import io

import pandas as pd
import streamlit as st

from .board import (
    _department_labels, board_numbers, skyline_data,
)
from .overview import findings_points, group_leaving_table
from .reasons import reasons_column_sentence
from .ui import decode_onehot, page_intro

FORECAST_ASSUMPTION = (
    "if people keep leaving at the same rate as in the "
    "file and nothing changes; if fewer people leave, "
    "the money is less. It is an assumption about next "
    "year, not a promise.")


def _has_how(df: pd.DataFrame) -> bool:
    """True when the file says how people left (a How they
    left column was in the file). Only then may any wording
    split leavers voluntary / involuntary."""
    return "VoluntaryExit" in df.columns


def _blank_how_count(df: pd.DataFrame) -> int:
    """Leavers whose How they left answer is blank."""
    if not _has_how(df) or "LeftKind" not in df.columns:
        return 0
    leavers = df[df["Attrition"] == 1]
    return int((leavers["LeftKind"].astype(str) == "").sum())


def _split_text(df: pd.DataFrame) -> str:
    """The voluntary/involuntary split in plain words, or
    the plain no-split sentence when the file does not say
    how people left. Blank answers are worked out."""
    if not _has_how(df):
        return (
            "This file has no How they left column, so it "
            "does not say whether people left voluntarily "
            "or involuntarily, and no split is shown — "
            "every number here counts everyone who left.")
    leavers = df[df["Attrition"] == 1]
    vol = int((leavers["LeftKind"] == "Voluntary").sum()) \
        if "LeftKind" in df.columns else 0
    invol = int((leavers["LeftKind"] == "Involuntary").sum()) \
        if "LeftKind" in df.columns else 0
    blank = _blank_how_count(df)
    text = (f"Of the people who left, {vol:,} left "
            f"voluntarily and {invol:,} left "
            f"involuntarily, from the How they left "
            f"column in the file.")
    if blank:
        text += (
            f" For {blank:,} "
            f"{'person' if blank == 1 else 'people'} who "
            f"left, the How they left column is blank, "
            f"so those leavers are in the total but in "
            f"neither the voluntary nor the involuntary "
            f"count.")
    return text


def _year_entries(df: pd.DataFrame) -> list[dict]:
    """Leavers by leaving year, each year on its own, from
    the Year left column. Empty when the file gives no
    leaving years."""
    if "ExitYear" not in df.columns:
        return []
    leavers = df[df["Attrition"] == 1]
    years = pd.to_numeric(leavers["ExitYear"], errors="coerce")
    entries = []
    for year in sorted(years.dropna().unique()):
        in_year = leavers[years == year]
        entry = {"year": int(year), "count": int(len(in_year))}
        if _has_how(df) and "LeftKind" in df.columns:
            entry["voluntary"] = int(
                (in_year["LeftKind"] == "Voluntary").sum())
            entry["involuntary"] = int(
                (in_year["LeftKind"] == "Involuntary").sum())
            entry["blank"] = int(
                len(in_year) - entry["voluntary"]
                - entry["involuntary"])
        entries.append(entry)
    return entries


def _undated_leavers(df: pd.DataFrame) -> int:
    if "ExitYear" not in df.columns:
        return int((df["Attrition"] == 1).sum())
    leavers = df[df["Attrition"] == 1]
    return int(pd.to_numeric(
        leavers["ExitYear"], errors="coerce").isna().sum())


def _years_text(df: pd.DataFrame) -> str:
    """Leavers each year first, then all the years together
    with the span named. No leaving years in the file: say
    the file doesn't say which years people left in."""
    entries = _year_entries(df)
    if not entries:
        return (
            "The file doesn't say which years people "
            "left in — there is no Year left column "
            "with a year for the people who left — so "
            "the leaver counts carry no period.")
    parts = []
    for entry in entries:
        noun = "person" if entry["count"] == 1 else "people"
        bit = f"{entry['year']}: {entry['count']:,} {noun} left"
        if "voluntary" in entry:
            bit += (f" — {entry['voluntary']:,} voluntary "
                    f"and {entry['involuntary']:,} "
                    f"involuntary")
            if entry.get("blank"):
                bit += (f", and for {entry['blank']:,} the "
                        f"How they left column is blank")
        parts.append(bit)
    text = ("Each year on its own, worked out from the Year "
            "left column in the file: "
            + "; ".join(parts) + ".")
    undated = _undated_leavers(df)
    if len(entries) > 1:
        dated = sum(e["count"] for e in entries)
        span = f"{entries[0]['year']}–{entries[-1]['year']}"
        text += (
            f"\n\nAll the years together ({span}): "
            f"{dated:,} people left in those years.")
    else:
        text += (
            f"\n\n{entries[0]['year']} is the only "
            f"leaving year the file gives.")
    if undated:
        text += (
            f" For {undated:,} "
            f"{'person' if undated == 1 else 'people'} "
            f"who left, the Year left column is blank, "
            f"so they are in the total count of leavers "
            f"but in no single year above.")
    return text


def _period_phrase(df: pd.DataFrame) -> str:
    """The period the leaver counts cover, named by its
    years, or the plain no-years sentence."""
    entries = _year_entries(df)
    if not entries:
        return ("the file doesn't say which years people "
                "left in, so these counts carry no period")
    if len(entries) == 1:
        return f"in {entries[0]['year']}, the only leaving year in the file"
    return (f"across {entries[0]['year']}–"
            f"{entries[-1]['year']}, the leaving years "
            f"in the file, each year on its own "
            f"in the one-page summary")


def _columns_present(df: pd.DataFrame) -> list[str]:
    """The plain names of the columns this file actually
    carries — never a column the file does not have."""
    cols = df.columns
    present = []
    if "Name" in cols:
        present.append("Name")
    if any(str(c).startswith("Department_") for c in cols):
        present.append("Department")
    if any(str(c).startswith("JobRole_") for c in cols):
        present.append("Job role")
    if "JobLevel" in cols:
        present.append("Job level")
    if ("ManagerLeaveRate" in cols
            or ("ManagerName" in cols
                and df["ManagerName"].astype(str)
                .str.strip().ne("").any())):
        present.append("Manager")
    if "MonthlyIncome" in cols:
        present.append("Monthly pay")
    if "Bonus" in cols:
        present.append("Bonus")
    if "YearsAtCompany" in cols:
        present.append("Years at company")
    if "Attrition" in cols:
        present.append("Left")
    if _has_how(df):
        present.append("How they left")
    if _year_entries(df):
        present.append("Year left")
    if ("ExitQuarter" in cols
            and pd.to_numeric(df["ExitQuarter"],
                              errors="coerce").notna().any()):
        present.append("Quarter left")
    if "OverTime" in cols:
        present.append("Works overtime")
    if "BenefitsCost" in cols:
        present.append("Benefits cost")
    if "GenderLabel" in cols or "Gender" in cols:
        present.append("Gender")
    if "Age" in cols or "AgeBracket" in cols:
        present.append("Age")
    if ("RaceLabel" in cols
            or any(str(c).startswith("Race_") for c in cols)):
        present.append("Race")
    return present


def _columns_text(df: pd.DataFrame) -> str:
    present = _columns_present(df)
    if not present:
        return "the columns in the file"
    if len(present) == 1:
        return f"the {present[0]} column"
    return ("the " + ", ".join(present[:-1])
            + f" and {present[-1]} columns")


def _missing_groups(df: pd.DataFrame) -> list[str]:
    missing = []
    if "AgeBracket" not in df.columns and "Age" not in df.columns:
        missing.append("Age")
    if "RaceLabel" not in df.columns:
        missing.append("Race")
    if "GenderLabel" not in df.columns:
        missing.append("Gender")
    return missing


def _group_text(df: pd.DataFrame) -> str:
    """The who-left-by-group download explained to match
    what the download actually holds."""
    present = [g for g in ("Age", "Race", "Gender")
               if g not in _missing_groups(df)]
    missing = _missing_groups(df)
    if present:
        text = (
            "Group here means "
            + ", ".join(g.lower() for g in present)
            + ". The same group tables as "
            "the People who left and why people might "
            "leave page.\n\n"
            + ", ".join(present)
            + " come from those columns in the file. ")
    else:
        text = (
            "This file has no Age, Race or Gender "
            "column, so there are no group rows to "
            "download.\n\n")
    if missing and present:
        text += (
            "This file has no "
            + " or ".join(missing)
            + " column, so "
            + ("that grouping is" if len(missing) == 1
               else "those groupings are")
            + " not in the download. ")
    text += (
        "Each row counts the people in the group, how "
        "many left, and the percentage who left — the "
        "people who left in the group divided by "
        "everyone in the group. The leavers included "
        "are the people who left "
        + _period_phrase(df) + ".")
    if _has_how(df) and present:
        blank = _blank_how_count(df)
        text += (
            "\n\nEach row also splits the leavers "
            "voluntary and involuntary, from the How "
            "they left column.")
        if blank:
            text += (
                f" For {blank:,} people who left that "
                f"column is blank, so they are in the "
                f"row's total who left but in neither "
                f"split count.")
    elif present:
        text += (
            "\n\nThis file has no How they left column, "
            "so the rows count everyone who left, with "
            "no voluntary/involuntary split.")
    return text


def _counts_only_line(df: pd.DataFrame) -> str:
    """The counts-only line in plain words, with the gate
    stated the way it actually works for this file."""
    gate = ("under 10 voluntary leavers, because this "
            "file says how people left and the "
            "prediction is learned from the voluntary "
            "leavers"
            if _has_how(df) else
            "under 10 leavers")
    return (
        "This file is too small to work chances of "
        "leaving out from — under 50 people, or "
        + gate
        + " — so these pages show the counts from the "
        "file only.\n\n"
        "No chances of leaving are shown, because "
        "there are not enough people in the file to "
        "work them out honestly.")


def high_risk_frame(frames: dict) -> pd.DataFrame:
    """The current-employee High Risk list: the columns the
    file carries, and the chance of leaving within 1 year
    as a number, highest chance first — the Risk
    Explorer's own cohort rule (people still here, High
    Risk group: a chance above 35% within a year)."""
    df, risk = frames["df"], frames["risk"]
    has_how = _has_how(df)
    current = risk[(risk["Attrition"] == 0)
                   & (risk["RiskTier"] == "High Risk")]
    current = current.sort_values(
        "AttritionProb1Yr", ascending=False)
    has_role = any(str(c).startswith("JobRole_")
                   for c in df.columns)
    has_manager = (
        "ManagerName" in df.columns
        and df["ManagerName"].astype(str)
        .str.strip().ne("").any())
    has_manager_rate = "ManagerLeaveRate" in df.columns
    chance_col = ("Chance of leaving voluntarily within "
                  "1 year (%)" if has_how else
                  "Chance of leaving within 1 year (%)")
    share_col = ("Share of their manager's other people "
                 "who left"
                 + (" voluntarily" if has_how else ""))
    rows = []
    for emp_id, risk_row in current.iterrows():
        emp = df.loc[int(emp_id)]
        row = {
            "Name": str(emp["Name"]),
            "Department": decode_onehot(emp, "Department"),
        }
        if has_role:
            row["Role"] = decode_onehot(emp, "JobRole")
        if has_manager:
            row["Manager"] = str(emp["ManagerName"])
        if has_manager_rate:
            from .reasons import manager_rate_text
            share = manager_rate_text(emp)
            if not has_how:
                share = share.replace(
                    "left voluntarily", "left")
            row[share_col] = share
        row[chance_col] = round(
            float(risk_row["AttritionProb1Yr"]) * 100, 1)
        rows.append(row)
    columns = ["Name", "Department"]
    if has_role:
        columns.append("Role")
    if has_manager:
        columns.append("Manager")
    if has_manager_rate:
        columns.append(share_col)
    columns.append(chance_col)
    return pd.DataFrame(rows, columns=columns)


def department_summary_frame(frames: dict) -> pd.DataFrame:
    """One row per department: people, left, percentage who
    left, and the replacement money at risk — the
    Overview's own per-department aggregation
    (skyline_data), with numbers kept as numbers. When
    the file does not say how people left, the left count
    is everyone who left, worked out from the Left column,
    and the headings say so."""
    df, risk = frames["df"], frames["risk"]
    rows = skyline_data(df, risk)
    if _has_how(df):
        return pd.DataFrame({
            "Department": [r["name"] for r in rows],
            "People in department": [r["people"]
                                     for r in rows],
            "People who left": [r["total_left"]
                                for r in rows],
            "Left voluntarily": [r["vol_left"]
                                 for r in rows],
            "Left involuntarily": [r["invol_left"]
                                   for r in rows],
            "Percentage of the department who left "
            "voluntarily (%)": [
                round(r["rate"] * 100, 1) for r in rows],
            "Percentage of the department who left "
            "involuntarily (%)": [
                round((r["invol_rate"] or 0.0) * 100, 1)
                for r in rows],
            "Replacement money at risk over the next "
            "12 months ($)": [
                round(r["dollars"]) for r in rows],
        })
    labels = _department_labels(df)
    totals = (
        pd.DataFrame({"Department": labels,
                      "left": (df["Attrition"] == 1)
                      .astype(int)})
        .groupby("Department")["left"].sum())
    out_rows = []
    for r in rows:
        left = int(totals.get(r["name"], 0))
        people = int(r["people"])
        out_rows.append({
            "Department": r["name"],
            "People in department": people,
            "People who left": left,
            "Percentage of the department who left (%)":
                round(left / people * 100, 1)
                if people else 0.0,
            "Replacement money at risk over the next "
            "12 months ($)": round(r["dollars"]),
        })
    return pd.DataFrame(out_rows)


def group_tables_frame(frames: dict) -> pd.DataFrame:
    """Who left by group — the groups the file carries:
    the People who left and why people might leave page's
    group tables, as one spreadsheet, numbers as numbers.
    The voluntary/involuntary split columns appear only
    when the file says how people left."""
    table = group_leaving_table(frames["df"])
    out = table.copy()
    out = out.rename(columns={
        "Group": "Grouped by",
        "Who": "Group",
        "People": "People in group",
        "Voluntary": "Left voluntarily",
        "Involuntary": "Left involuntarily",
        "Percentage who left": "Percentage who left (%)",
        "Percentage who left voluntarily":
            "Percentage who left voluntarily (%)",
        "Percentage who left involuntarily":
            "Percentage who left involuntarily (%)",
    })
    for col in ("Percentage who left (%)",
                "Percentage who left voluntarily (%)",
                "Percentage who left involuntarily (%)"):
        if col in out:
            out[col] = out[col].round(1)
    return out


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def _fair_plain(text: str) -> str:
    """Findings wording with the fair-model shorthand said
    plainly; every figure and the scale stay as written."""
    return (text
            .replace("The fair model loses nothing",
                     "Leaving gender, age and race out of "
                     "the prediction loses nothing")
            .replace("the fair model",
                     "the prediction that leaves gender, "
                     "age and race out")
            .replace("the full model",
                     "the prediction that includes them")
            .replace("the when-will-they-leave model",
                     "the prediction")
            .replace("fair model",
                     "prediction that leaves gender, age "
                     "and race out"))


def summary_document(frames: dict) -> str:
    """The one-page summary as a simple HTML document the
    browser can print: the headline numbers, the leavers
    year by year, how each number was worked out, and the
    findings with their supporting figures."""
    df, risk = frames["df"], frames["risk"]
    if frames.get("counts_only"):
        return _counts_summary_document(frames)
    if frames.get("upload_mode"):
        from .upload_model import upload_board_numbers
        n = upload_board_numbers(frames)
    else:
        n = board_numbers(df, risk)
    has_how = _has_how(df)
    vol = " voluntarily" if has_how else ""
    total = len(df)
    left = int(df["Attrition"].sum())
    share = left / total * 100 if total else 0.0
    points = findings_points(
        frames["findings"],
        has_reasons=bool(
            reasons_column_sentence(df.columns)))
    items = []
    for headline, body in points:
        headline = _fair_plain(
            headline.replace("**", ""))
        body = _fair_plain(body.replace("**", ""))
        item = (f"<li><strong>"
                f"{_html.escape(headline)}</strong>")
        if body:
            item += f"<br>{_html.escape(body)}"
        if ("gender, age and race out" in headline
                or "gender, age and race out" in body):
            item += (
                "<br>How that score is read: it says "
                "how well people are put in the right "
                "order by risk, on a scale where 0.5 "
                "is guessing and 1.0 is perfect. The "
                "same held-out people are ranked twice "
                "— once with the Gender, Age and Race "
                "columns left out, and once with them "
                "in — and the two scores are compared. "
                "Gender, age and race are never part "
                "of a person's percentage; they are "
                "checked on the Fairness Audit page.")
        item += "</li>"
        items.append(item)
    headline_items = "".join(items)
    years_html = "".join(
        f"<p>{_html.escape(part)}</p>"
        for part in _years_text(df).split("\n\n"))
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
  li {{ margin-bottom: 10px; }}
</style>
</head>
<body>
<h1>Workforce Intelligence — one-page summary</h1>
<p><span class="figure">{total:,}</span> people in the
file; <span class="figure">{left:,}</span> have left
({share:.1f}% of everyone in the file — the people who
left divided by everyone in the file).</p>
{years_html}
<p>{_html.escape(_split_text(df))}</p>
<p>People who left have cost about
<span class="figure">${n['total_cost']:,.0f}</span> in
replacement costs.</p>
<p>About
<span class="figure">{n['forecast_leavers']:.0f} people still here</span>
are expected to leave{vol}
in the next 12 months, putting about
<span class="figure">${n['dollars_at_risk']:,.0f}</span> of
replacement cost at risk.</p>
<p>That is what the money looks like {FORECAST_ASSUMPTION}</p>
<p>The statistics point to why people leave. Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion. The findings
are what the people who left had in common: everyone who left{vol},
everyone who stayed, and what the leavers
had in common.</p>
<p>The columns used are the ones this file carries:
{_html.escape(_columns_text(df))}.</p>
<p>Applying a pattern to one person is an
assumption about that person, not a known reason. There
are no ratings and no survey scores behind any of it.</p>
<p>How the numbers above are worked out: the people and
leaver counts are from the rows in the file, one row per
person{", split voluntary and involuntary from the How they left column" if has_how else ", including everyone who left because the file has no How they left column"}.</p>
<p>Replacement cost is priced at one year's salary for
each person who left, from the Monthly pay column in
their row in the file. That one year's salary is a
guess, labelled as one — replacing a person may cost
more or less than that.</p>
<p>The forecast adds up the chance of leaving{vol}
within a year of everyone still here. The money at risk
weights each person's chance by their yearly salary,
at that same one-year's-salary guess.</p>
<h2>Headline findings</h2>
<ul>{headline_items}</ul>
</body>
</html>"""


def _counts_summary_document(frames: dict) -> str:
    """The one-page summary for a counts-only file: the
    file's counts and their replacement cost — no
    forecast, because no chances were worked out from
    the file."""
    from .upload_model import upload_board_numbers

    df = frames["df"]
    n = upload_board_numbers(frames)
    total = len(df)
    left = int(df["Attrition"].sum())
    share = left / total * 100 if total else 0.0
    years_html = "".join(
        f"<p>{_html.escape(part)}</p>"
        for part in _years_text(df).split("\n\n"))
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
<p><span class="figure">{total:,}</span> people in the
file; <span class="figure">{left:,}</span> have left
({share:.1f}% of everyone in the file — the people who
left divided by everyone in the file).</p>
{years_html}
<p>{_html.escape(_split_text(df))}</p>
<p>People who left have cost about
<span class="figure">${n['total_cost']:,.0f}</span> in
replacement costs.</p>
<p>{_html.escape(_counts_only_line(df).replace(chr(10) + chr(10), ' '))}</p>
<p>How the numbers above are worked out: the people and
leaver counts are from the rows in the file, one row per
person, from {_html.escape(_columns_text(df))}. The
percentage who left is the people who left divided by
everyone in the file.</p>
<p>Replacement cost is priced at one year's salary for
each person who left, from the Monthly pay column in
their row in the file. That one year's salary is a
guess, labelled as one — replacing a person may cost
more or less than that.</p>
</body>
</html>"""


def _counts_department_frame(frames: dict) -> pd.DataFrame:
    """The department summary for a counts-only file:
    people, left and percentage who left, numbers as
    numbers — no money-at-risk column, because that
    figure needs chances this file is too small to work
    out."""
    df = frames["df"]
    labels = _department_labels(df)
    has_kind = ("LeftKind" in df.columns and bool(
        ((df["Attrition"] == 1)
         & (df["LeftKind"].astype(str) != "")).any()))
    agg = (
        pd.DataFrame({
            "Department": labels,
            "Attrition": df["Attrition"],
            "vol": ((df["Attrition"] == 1)
                    & (df["LeftKind"] == "Voluntary")
                    ).astype(int) if has_kind else 0,
            "invol": ((df["Attrition"] == 1)
                      & (df["LeftKind"] == "Involuntary")
                      ).astype(int) if has_kind else 0,
        })
        .groupby("Department")
        .agg(people=("Attrition", "size"),
             left=("Attrition", "sum"),
             vol_left=("vol", "sum"),
             invol_left=("invol", "sum"))
        .reset_index())
    agg["pct"] = agg["left"] / agg["people"] * 100
    agg = agg.sort_values("pct", ascending=False)
    return pd.DataFrame({
        "Department": agg["Department"],
        "People in department": agg["people"].astype(int),
        "People who left": agg["left"].astype(int),
        **({
            "Left voluntarily": agg["vol_left"].astype(int),
            "Left involuntarily":
                agg["invol_left"].astype(int),
            "Percentage of the department who left "
            "voluntarily (%)": (
                agg["vol_left"] / agg["people"] * 100
            ).round(1),
            "Percentage of the department who left "
            "involuntarily (%)": (
                agg["invol_left"] / agg["people"] * 100
            ).round(1),
        } if has_kind else {}),
        "Percentage of the department who left (%)":
            agg["pct"].round(1),
    })


def render_export_page(frames: dict, role: str = "hr") -> None:
    """Render the Export page: the four downloads, each
    with a plain explanation of what it holds, the period
    and columns its numbers come from, and how they were
    counted."""
    df = frames["df"]
    has_how = _has_how(df)
    vol = " voluntarily" if has_how else ""
    page_intro(
        "Take the app's lists and summaries out as "
        "spreadsheets.")
    st.markdown(
        "Every download is worked out from the same file "
        "and the same figures the pages show.\n\n"
        "Nothing is worked out a second way for the "
        "download, so a download can never quote a "
        "number the app does not show. Numbers in the "
        "spreadsheets stay numbers, so they sort and "
        "add up.\n\n"
        "The statistics point to why people leave: the "
        "reasons in these downloads are worked out "
        "patterns across the file — everyone who left"
        + vol + ", everyone who stayed, and what the "
        "leavers had in common. Applying a pattern to "
        "one person is an assumption about that "
        "person, not a known reason.\n\n"
        "Statistics here means looking at everyone who left and everyone who stayed, and what the people who left had in common. Nobody was surveyed and nobody gave an opinion.\n\n"
        + _split_text(df))
    _reasons = reasons_column_sentence(df.columns)
    if _reasons:
        st.markdown(_reasons)

    if frames.get("counts_only"):
        st.subheader("People at high risk")
        st.markdown(_counts_only_line(df))

        st.subheader("Department summary")
        st.markdown(
            "One row per department: how many people "
            "are in the department in this file, how "
            "many of them left"
            + (", how many left voluntarily and how "
               "many left involuntarily, and each of "
               "those counts as a percentage of the "
               "department"
               if has_how else
               " and the percentage of the department "
               "who left — the people who left in the "
               "department divided by everyone in the "
               "department. This file has no How they "
               "left column, so leavers cannot be split "
               "into voluntary and involuntary")
            + ".\n\n"
            "Straight from the rows in the file: "
            "department from the Department column, "
            "leaving from the Left column"
            + (", and how they left from the How they "
               "left column" if has_how else "")
            + ". The "
            "leavers included are the people who left "
            + _period_phrase(df) + "."
        )
        departments = _counts_department_frame(frames)
        st.download_button(
            "Download the department summary",
            data=_csv_bytes(departments),
            file_name="department-summary.csv",
            mime="text/csv",
        )
        st.markdown(f"{len(departments):,} departments.")

        st.subheader("Who left by group")
        st.markdown(_group_text(df))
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
            "The file's counts on one page — how many "
            "people, how many left each year and all "
            "the years together with the span named, "
            "the voluntary/involuntary split where "
            "the file says how people left, and what "
            "replacing them costs — with a plain note "
            "on how each number was worked out and where "
            "it came from.\n\n"
            "A simple document your browser can print."
        )
        st.download_button(
            "Download the one-page summary",
            data=summary_document(frames).encode("utf-8"),
            file_name="one-page-summary.html",
            mime="text/html",
        )
        return

    people = high_risk_frame(frames)
    st.subheader("People at high risk")
    _list_columns = ", ".join(
        c.lower() if c != "Name" else "name"
        for c in people.columns)
    st.markdown(
        "Everyone still here who is in the High Risk "
        "group on the Risk Explorer page — a chance of "
        "leaving" + vol + " above 35% within a year — "
        "highest chance first.\n\n"
        "The download holds exactly these columns, "
        "from the columns this file carries: "
        + _list_columns + ". The chance column is "
        "named \u201cChance of leaving" + vol + " "
        "within 1 year (%)\u201d and holds the "
        "percentage as a number.\n\n"
        "That chance applies a pattern across "
        "the file — everyone who left" + vol + " and "
        "everyone who stayed — to the columns in "
        "their row in the file. For one person that "
        "is an assumption, not a known reason."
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
        "One row per department: how many people are "
        "in the department, how many of them left"
        + (", how many left voluntarily and how many "
           "left involuntarily, each of those counts "
           "as a percentage of the department — those "
           "leavers divided by everyone in the "
           "department —"
           if has_how else
           ", the percentage of the department who "
           "left — those leavers divided by everyone "
           "in the department —")
        + " and the replacement money at risk over "
        "the next 12 months.\n\n"
        "The counts come from the Department and Left "
        "columns"
        + (", with voluntary and involuntary worked out "
           "from the How they left column" if has_how else
           "; this file has no How they left column, "
           "so the counts count everyone who left and "
           "cannot be split into voluntary and "
           "involuntary")
        + ". The leavers included are the people who "
        "left " + _period_phrase(df) + ".\n\n"
        "The money adds up, for everyone still here "
        "in the department, their chance of leaving"
        + vol + " within a year weighted by their "
        "yearly salary from the Monthly pay column. "
        "That prices replacing each person at one "
        "year's salary, which is a guess, labelled "
        "as one. That is what the money looks like "
        + FORECAST_ASSUMPTION
    )
    departments = department_summary_frame(frames)
    st.download_button(
        "Download the department summary",
        data=_csv_bytes(departments),
        file_name="department-summary.csv",
        mime="text/csv",
    )
    st.markdown(f"{len(departments):,} departments.")

    st.subheader("Who left by group")
    st.markdown(_group_text(df))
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
        "The headline numbers and the findings, with "
        "the figures behind each finding, on one "
        "page.\n\n"
        "Leavers are shown each year first, then all "
        "the years together with the span named; "
        "where the file does not say which years "
        "people left in, the summary says so. Plain "
        "notes say how each number was worked out and "
        "where it came from.\n\n"
        "A simple document your browser can print."
    )
    st.download_button(
        "Download the one-page summary",
        data=summary_document(frames).encode("utf-8"),
        file_name="one-page-summary.html",
        mime="text/html",
    )
