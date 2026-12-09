"""Hiring Funnel tab.

Shows Meridian Group's hiring:

  1. The funnel itself — how many candidates reach each stage, and the
     conversion rate between stages.
  2. By source — where candidates came from (LinkedIn, referrals, job
     boards, ...), how many were hired, and how long hiring took.
  3. By department — postings, applicants, hires, and time-to-fill.

The candidate and posting tables are generated alongside the workforce
data (``artifacts/hiring_funnel.parquet`` / ``hiring_postings.parquet``)
and are labelled as made-up example data, like the rest of Meridian.

The measures used here (funnel yield, time-to-fill, time-to-hire) were
inspired by the open-source hr-people-analytics-pipeline by
gastonjrodriguez (GitHub); the implementation is original to this
codebase.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from .config import CHART_HIGHLIGHT, PALETTE
from .ui import echarts_document, echarts_html, js_fn

STAGES = ["Applied", "Screened", "Interviewed", "Offer", "Hired"]

# The label blank or missing sources are grouped under (Dec 9
# fix round, I3): a candidate whose source was never recorded
# still counts, under their own honest label.
SOURCE_NOT_RECORDED = "Source not recorded"


def source_labels(hiring: pd.DataFrame) -> pd.Series:
    """Each candidate's source, with blanks grouped.

    A source that is missing, empty or only spaces becomes
    "Source not recorded"; every recorded source keeps its own
    name. Used by the takeaway, the sources chart and the
    sources table alike, so the three can never disagree.
    """
    src = hiring["Source"]
    cleaned = src.where(
        src.notna() & (src.astype(str).str.strip() != ""),
        SOURCE_NOT_RECORDED,
    )
    return cleaned.astype(str)


def hiring_takeaway(hiring: pd.DataFrame) -> str:
    """The app-written takeaway at the top of the Hiring Funnel tab.

    Template text, computed numbers — the same figures the funnel
    and source tables below show: how many applied, how many were
    hired, and which source sent the people most likely to be hired
    (contrasted with job boards, the weakest source here).
    """
    counts = _stage_counts(hiring)
    total = int(counts["Applied"])
    hires = int(counts["Hired"])
    yield_pct = hires / total * 100 if total else 0.0
    by_source = (
        hiring.assign(Source=source_labels(hiring))
        .groupby("Source")
        .agg(
            applicants=("Source", "size"),
            hires=("StageReached",
                   lambda s: int((s == "Hired").sum())),
        )
    )
    by_source["yield"] = by_source["hires"] / by_source["applicants"] * 100
    best = str(by_source["yield"].idxmax())
    best_yield = float(by_source["yield"].max())
    if "Job Board" in by_source.index and best != "Job Board":
        contrast = (
            f", while only "
            f"{float(by_source.loc['Job Board', 'yield']):.1f}% of "
            f"job-board applicants were hired"
        )
    else:
        worst = str(by_source["yield"].idxmin())
        contrast = (
            f", while only "
            f"{float(by_source['yield'].min()):.1f}% of {worst} "
            f"applicants were hired"
        )
    return (
        f"Of {total:,} applicants, {hires:,} were hired — a yield "
        f"of {yield_pct:.1f}%. Where candidates come from matters: "
        f"**{best}** sent the people most likely to be hired "
        f"({best_yield:.1f}% of its applicants were hired)"
        f"{contrast}."
    )


def render_hiring_funnel(frames: dict) -> None:
    """Render the Hiring Funnel tab into the current Streamlit container."""
    hiring = frames["hiring"]
    postings = frames["postings"]

    st.markdown(
        "The other pages are about people *leaving*; this one is about "
        "people *joining*. It follows every candidate for a "
        "job here through the hiring stages — applied, screened, "
        "interviewed, offered, hired — and shows where they drop out "
        "and which sources send the people who actually get hired."
    )
    if frames.get("upload_mode"):
        # The one page an upload does NOT rebuild (Dec 9, the
        # upload-drives-everything build): a people file holds
        # no postings data, so this page keeps the hiring
        # records loaded in the app, and says so.
        from .upload_model import HIRING_UPLOAD_LINE
        st.info(HIRING_UPLOAD_LINE)
    st.markdown(
        f"{len(postings)} job postings in the data "
        "(the data does not record posting dates)"
    )
    st.info(
        "These hiring numbers come straight from the hiring system."
    )
    st.info(hiring_takeaway(hiring))

    _render_funnel_totals(hiring)

    st.divider()
    _render_by_source(hiring)

    st.divider()
    _render_by_department(hiring, postings)

    st.caption(
        "The measures on this page — funnel yield, time-to-fill, and "
        "time-to-hire — are standard HR practice."
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _stage_counts(hiring: pd.DataFrame) -> pd.Series:
    """How many candidates reached *at least* each stage, in stage order."""
    reached = hiring["StageReached"].map(
        {stage: i for i, stage in enumerate(STAGES)}
    )
    return pd.Series(
        {stage: int((reached >= i).sum()) for i, stage in enumerate(STAGES)}
    )


def _funnel_echarts_options(counts: pd.Series) -> dict:
    """The hiring funnel as an interactive ECharts bar chart.

    One horizontal bar per stage, in funnel order (Applied at
    the top), the count printed at the end of every bar (D3
    skill: direct labels), and a hover tooltip carrying the
    count and its share of all applicants. Replaces a static
    figure the reader could neither hover nor question; the
    numbers are the same stage counts the table above shows.
    """
    total = int(counts.iloc[0])
    return {
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { return p.name + ': ' + "
                "Number(p.value).toLocaleString('en-US') + "
                "' candidates (' + (Number(p.value) / "
                f"{total}" + " * 100).toFixed(1) + '% of "
                "applicants)'; }"),
        },
        "grid": {
            "left": "3%", "right": "8%", "top": 24, "bottom": 40,
            "containLabel": True,
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "name": "Candidates who reached this stage",
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"fontSize": 12},
            "nameTextStyle": {"fontSize": 13},
        },
        "yAxis": {
            "type": "category",
            "inverse": True,
            "data": [str(s) for s in counts.index],
            "axisLabel": {"fontSize": 12, "color": "#31333F"},
            "axisTick": {"show": False},
        },
        "series": [{
            "type": "bar",
            "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
            # Each datum carries its own click detail line
            # (Dec 9, I1) alongside the count.
            "data": [
                {"value": int(c),
                 "detail": _funnel_detail_text(str(s), int(c),
                                               total)}
                for s, c in counts.items()
            ],
            "barWidth": "58%",
            "itemStyle": {"color": PALETTE[0]},
            "label": {
                "show": True,
                "position": "right",
                "fontSize": 12,
                "color": "#333333",
                "formatter": js_fn(
                    "function (p) { return Number(p.value)"
                    ".toLocaleString('en-US'); }"),
            },
        }],
    }


def _funnel_detail_text(stage: str, count: int, total: int) -> str:
    """The line a funnel-bar click pins under the chart: the
    stage's candidates and their share of everyone who
    applied."""
    share = count / total * 100 if total else 0.0
    return (
        f"{stage}: {count:,} candidates reached this stage — "
        f"{share:.1f}% of everyone who applied."
    )


def _funnel_echarts_document(counts: pd.Series, height_px: int,
                               detail_id: str) -> str:
    """The funnel chart's document, plus its pinned detail
    line (Dec 9 fix round, I1): clicking a stage bar writes
    that stage's numbers into the div under the chart — the
    same click-to-pin pattern as the Overview's charts."""
    options = _funnel_echarts_options(counts)
    doc = echarts_document(options, height_px)
    detail = (
        f'<div id="{detail_id}" style="font-family: '
        f"'Source Sans Pro', sans-serif; font-size: 14px; "
        f'color: #31333F; padding: 6px 4px 2px 4px;">'
        f"Click each bar to look at it.</div>"
        f"<script>\n"
        f"  chart.on('click', function (p) {{\n"
        f"    if (p.data && p.data.detail) {{\n"
        f"      document.getElementById(\"{detail_id}\")"
        f".textContent = p.data.detail;\n"
        f"    }}\n"
        f"  }});\n"
        f"</script>\n"
    )
    return doc.replace("</body>", detail + "</body>")


def _render_funnel_totals(hiring: pd.DataFrame) -> None:
    """Stage-by-stage funnel: counts, share of applicants, conversion."""
    st.subheader("The funnel, stage by stage")

    counts = _stage_counts(hiring)
    total = int(counts["Applied"])
    conversion = counts / counts.shift(1)
    table = pd.DataFrame(
        {
            "Stage": [f"{s} (or further)" for s in STAGES],
            "Candidates": counts.values,
            "Percentage of all applicants": [
                f"{n / total * 100:.1f}%" for n in counts.values
            ],
            "Made it from the stage before": [
                "—" if pd.isna(c) else f"{c * 100:.0f}%" for c in conversion.values
            ],
        }
    )
    table["Candidates"] = table["Candidates"].astype(int).map("{:,}".format)
    st.dataframe(table, hide_index=True, use_container_width=True)

    st.markdown("Click each bar to look at it.")
    st.markdown(
        "The count beside each bar is how many candidates "
        "reached that stage; the percentage is their percentage "
        "of everyone who applied."
    )
    components.html(
        _funnel_echarts_document(counts, 320, "hi-funnel-detail"),
        height=360)

    hires = int(counts["Hired"])
    st.caption(
        f"Overall, {hires:,} of {total:,} applicants were hired — a "
        f"yield of {hires / total * 100:.1f}%. The biggest drop-off "
        "between two stages is where the process loses the most "
        "people; a very sharp drop early usually means the job advert "
        "and the screening are not aimed at the same people."
    )


def _sources_echarts_options(agg: pd.DataFrame) -> dict:
    """Applicants by source as an interactive bar chart.

    One horizontal bar per source (most applicants at the
    top), the count printed at the end of every bar and a
    hover tooltip with the hires and yield. Blank sources are
    already grouped under "Source not recorded" by
    :func:`source_labels` before the aggregation reaches here.
    """
    chart_agg = agg.sort_values("applicants", ascending=True)
    return {
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { return p.name + ': ' + "
                "Number(p.value).toLocaleString('en-US') + "
                "' applicants'; }"),
        },
        "grid": {
            "left": "3%", "right": "8%", "top": 24, "bottom": 40,
            "containLabel": True,
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "name": "Applicants from this source",
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"fontSize": 12},
            "nameTextStyle": {"fontSize": 13},
        },
        "yAxis": {
            "type": "category",
            "data": [str(s) for s in chart_agg["Source"]],
            "axisLabel": {"fontSize": 12, "color": "#31333F"},
            "axisTick": {"show": False},
        },
        "series": [{
            "type": "bar",
            "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
            "data": [int(v) for v in chart_agg["applicants"]],
            "barWidth": "58%",
            "itemStyle": {"color": PALETTE[0]},
            "label": {
                "show": True,
                "position": "right",
                "fontSize": 12,
                "color": "#333333",
                "formatter": js_fn(
                    "function (p) { return Number(p.value)"
                    ".toLocaleString('en-US'); }"),
            },
        }],
    }


def _render_by_source(hiring: pd.DataFrame) -> None:
    """Per-source applicants, hires, yield, and average time-to-hire."""
    st.subheader("Where candidates come from")
    st.caption(
        "**Yield** means: of every 100 applicants from that source, "
        "how many were hired. **Time-to-hire** is the number of days "
        "from a hired person's application to their start decision — "
        "it is only counted for people who were hired."
    )
    st.markdown(
        "Where a source wasn't recorded, it shows as "
        "'Source not recorded'."
    )
    st.markdown(
        "Hover over a bar to find out how many people applied "
        "from that source.")

    agg = (
        hiring.assign(Source=source_labels(hiring))
        .groupby("Source")
        .agg(
            applicants=("Source", "size"),
            hires=("StageReached", lambda s: int((s == "Hired").sum())),
            avg_tth=("TimeToHireDays", "mean"),
        )
        .reset_index()
    )
    agg["yield"] = agg["hires"] / agg["applicants"]
    agg = agg.sort_values("yield", ascending=False)

    echarts_html(_sources_echarts_options(agg), 300)

    table = pd.DataFrame(
        {
            "Source": agg["Source"],
            "Applicants": agg["applicants"].astype(int).map("{:,}".format),
            "Hired": agg["hires"].astype(int).map("{:,}".format),
            "Yield": (agg["yield"] * 100).map("{:.1f}%".format),
            "Average time-to-hire (days)": agg["avg_tth"].map("{:.0f}".format),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        "A source can send many applicants and still be poor value if "
        "almost none are hired. Compare sources on yield and "
        "time-to-hire, not on applicant volume alone."
    )


def _render_by_department(hiring: pd.DataFrame, postings: pd.DataFrame) -> None:
    """Per-department postings, applicants, hires, and time-to-fill."""
    st.subheader("By department")
    st.caption(
        "**Time-to-fill** is the number of days a posting stayed open "
        "before it was filled, averaged over the postings that were "
        "filled. One posting can lead to more than one hire when the "
        "same role is needed in several seats."
    )

    cand = (
        hiring.groupby("Department")
        .agg(
            applicants=("Department", "size"),
            hires=("StageReached", lambda s: int((s == "Hired").sum())),
        )
        .reset_index()
    )
    posts = (
        postings.groupby("Department")
        .agg(
            postings=("PostingId", "size"),
            avg_ttf=("TimeToFillDays", "mean"),
        )
        .reset_index()
    )
    agg = posts.merge(cand, on="Department").sort_values(
        "applicants", ascending=False
    )

    table = pd.DataFrame(
        {
            "Department": agg["Department"],
            "Job postings": agg["postings"].astype(int).map("{:,}".format),
            "Applicants": agg["applicants"].astype(int).map("{:,}".format),
            "Hired": agg["hires"].astype(int).map("{:,}".format),
            "Average time-to-fill (days)": agg["avg_ttf"].map("{:.0f}".format),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        "Days open = the average number of days a posting stayed "
        "open before it was filled or closed."
    )
