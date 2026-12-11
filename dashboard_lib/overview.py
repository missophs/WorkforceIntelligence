"""Why People Leave tab.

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
from .board import leaver_period_clause
from .config import CHART_ACCENT, CHART_GRID, CHART_HIGHLIGHT
from .reasons import (
    MANAGER_GROUP_KEY,
    PROTECTED_KEYS,
    _ONEHOT_FAMILY_LABELS,
    _REASON_LABELS,
    grouped_mean_abs,
)
from .ui import (
    count_up_metric, direction_line, echarts_document, echarts_html,
    echarts_timeline, group_heading, js_fn, tier_threshold_rows,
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
    None for all years together / records with no year left.
    A quarter pick only counts when the records carry the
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
    """The records as they stood in the picked period: the
    people employed then (everyone still here, plus everyone
    who left in that period or later), with Attrition and
    VoluntaryExit counting only the people who left in the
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


def overview_context_line(df: pd.DataFrame,
                          from_file: bool = False,
                          period_label: str | None = None) -> str:
    """The one plain context line at the top of Why People
    Leave (Dec 9, Additions 1 + 2): how many people have
    left, with the period those totals cover — the how-many
    is context for the page, not a finding. The period comes
    from the data's own exit years; a file with no Year left
    makes no period claim."""
    total = len(df)
    left = int(df["Attrition"].sum())
    clause = leaver_period_clause(df, from_file=from_file)
    split = ""
    if "LeftKind" in df.columns:
        vol = int((df["LeftKind"] == "Voluntary").sum())
        invol = int((df["LeftKind"] == "Involuntary").sum())
        if vol or invol:
            split = (f" Of those, {vol:,} left voluntarily "
                     f"and {invol:,} left involuntarily, as "
                     f"recorded in the file.")
    asked = (
        "People may be asked why they are leaving, but most "
        "don't say, and the reason is not in these records — "
        "so nothing on this page comes from what people said. "
        "What follows is what the people who left had in "
        "common, worked out from patterns in the records: the "
        "facts in their HR records, such as salary, overtime, "
        "years in the job, benefits cost, and how many of "
        "their manager's other people left voluntarily.")
    if period_label:
        return (f"In {period_label}, {left:,} of the "
                f"{total:,} people employed then left, "
                f"counted from the year-left"
                f"{' and quarter-left' if 'quarter' in period_label else ''} "
                f"columns in the records.{split} {asked}")
    if clause:
        return (f"{left:,} of the {total:,} people in the "
                f"records have left, {clause}.{split} {asked}")
    where = " in this file" if from_file else " in the records"
    return (f"{left:,} of the {total:,} people{where} have "
            f"left.{split} {asked}")

def render_overview(frames: dict, models: dict) -> None:
    """Render the Why People Leave tab into the current Streamlit container.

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
    # totals, departments, job roles, groups and early
    # leavers count that period's leavers against the
    # people employed then. The headline findings and the
    # drivers chart are learned from all the years together
    # and say so; they are never silently re-based.
    picked = _picked_period(df)
    period_label = picked[2] if picked else None
    pdf = (_period_frame(df, picked[0], picked[1])
           if picked else df)
    prisk = risk.loc[pdf.index] if picked else risk

    st.markdown(
        "Who has left, and what they had in common. "
        "Everything about who might leave next is on the "
        "Risk Explorer page."
        + (f" Showing **{period_label}** (picked in the "
           f"sidebar): the totals, departments, job roles, "
           f"groups and early leavers below count that "
           f"period. Pick All years together in the sidebar "
           f"for the whole period." if picked else "")
    )

    # --- The past: who left ---------------------------------
    st.subheader("Who left — and what they had in common")
    st.markdown(overview_context_line(
        pdf, from_file=bool(frames.get("upload_mode")),
        period_label=period_label))

    _render_headline_findings(frames["findings"])
    if picked:
        st.markdown(
            "The headline findings above cover all the years "
            "in the records together — they are worked out "
            "from the whole period, not from "
            f"{period_label} alone. The figures below do "
            "follow the period you picked.")

    st.divider()
    _render_kpis(pdf, prisk, period_label)

    st.divider()
    _render_segment_breakdowns(pdf, period_label)

    _render_department_turnover(pdf, frames["tenant"],
                                period_label)

    st.divider()
    _render_who_left_by_group(pdf, period_label)

    st.divider()
    _render_leaving_early(df)

    st.divider()
    _render_global_feature_importance(frames, models)
    if picked:
        st.markdown(
            "That drivers chart is learned from all the "
            "years in the records together — a single "
            "quarter or year has too few leavers to learn "
            "the pattern from on its own — so it does not "
            f"change with the {period_label} pick.")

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


def findings_points(findings_text: str) -> list[tuple[str, str]]:
    """The headline findings as clickable-card parts.

    The findings text is a bold heading line plus numbered
    points; each point becomes one ``(headline, body)`` pair —
    its first (bold) sentence as the headline, the remaining
    sentences as the supporting figures behind the click.
    """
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
        points.append((_plain_framing(headline), _plain_framing(card_body)))
    return points


def _plain_framing(text: str) -> str:
    """Findings text with the banned framings put right at
    render time (Dec 10 evening round, items 1 and 3): the
    findings file is written elsewhere, so a stale sentence
    there can never put the old asked-framing or pay-band
    language back on this page. Only those exact framings
    are replaced; every figure stays as written."""
    text = re.sub(
        r"Nobody was " + r"asked why they left\.",
        "People may be asked why they are leaving, but most "
        "don't say, and the reason is not in these records — "
        "so this is worked out from patterns in the records.",
        text)
    text = re.sub(
        r"[Nn]obody (?:was|is) " + r"asked[^.]*\.",
        "People may be asked why they are leaving, but most "
        "don't say, and the reason is not in these records.",
        text)
    text = text.replace(
        "the middle of their pay " + "band",
        "typical pay for their job level")
    text = text.replace(
        "below their pay " + "band",
        "well below typical pay for their job level")
    text = text.replace(
        "band " + "middle", "typical pay for the job level")
    return text


def finding_card_body(headline: str, body: str) -> str:
    """One findings card's expanded text: the finding's own
    sentences, with only the banned framings put right."""
    return _plain_framing(body)


def _render_headline_findings(findings_text: str) -> None:
    """The headline findings as clickable cards (Dec 9 fix
    round, D1) — one card per numbered finding, its headline
    line showing and its supporting figures behind the click.

    The text is per-tenant: the build writes each company's own
    findings (from its own numbers) to ``findings.txt`` in that
    tenant's artifact folder, and the loader puts it in
    ``frames["findings"]``. It only changes when the underlying
    modelling changes, not per-session. Sentences are moved,
    not rewritten.
    """
    points = findings_points(findings_text)
    if not points:
        return
    st.subheader("Headline findings")
    st.markdown(
        "Counted from the people records. Each percentage "
        "is the share of the group it names who left "
        "voluntarily; the manager figure is counted — how "
        "many of that manager's other people actually left "
        "voluntarily — not a rating. Click a finding to see "
        "the figures behind it.")
    for headline, body in points:
        with st.expander(headline):
            body = finding_card_body(headline, body)
            if body:
                st.markdown(body)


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
        f"Counted from the people records — everyone who "
        f"worked here {_when}, including the "
        f"people who left. **Employees** is everyone "
        f"employed then. **Percentage who left** is the {left_n:,} "
        f"people who left {_when} divided by those {total:,} people. "
        f"**Typical time here** is the middle (median) years "
        f"at the company across everyone in the records. "
        f"**High Risk, still here** counts people still here "
        f"whose chance of leaving voluntarily within a year "
        f"is above 35%, as a percentage of the {n_current:,} "
        f"people still here.")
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


def _render_risk_tier_legend(risk: pd.DataFrame) -> None:
    """Show how risk tiers are assigned alongside the live per-tier headcount.

    Pairs the abstract probability cut-offs with concrete data — the count
    of employees in each band and the actual attrition rate observed within
    that band — so HR can sanity-check that the bands track real outcomes.
    The threshold strings come from ``tier_threshold_rows`` so this table
    stays in sync with the notebook's cut-offs.
    """
    st.subheader("Risk groups")
    st.markdown(
        "Each person still here gets a percentage chance of "
        "leaving voluntarily within one year. It is worked "
        "out from patterns in the records: the app learned "
        "what the people who left voluntarily had in common, "
        "compared with the people who stayed, and the "
        "percentage says how closely the facts in this "
        "person's HR record match that pattern — their "
        "salary, their overtime, how long they have been in "
        "the job, their benefits cost, and how many of their "
        "manager's other people left voluntarily. People may "
        "be asked why they are leaving, but most don't say, "
        "and the reason is not in these records, so the "
        "percentage comes from those record facts, never from "
        "what anyone said, and never from a rating or a "
        "survey score. Gender, age and race are never part "
        "of a person's percentage.\n\n"
        "The percentage puts each person in a risk group: "
        "**above 35%** is High Risk, **above 15% up to 35%** "
        "is Moderate Risk, and **15% or below** is Low Risk. "
        "The table below checks those groups against what "
        "really happened: everyone in the records is put in "
        "a group by their percentage, and each row shows how "
        "many people are in the group, that count as a "
        "percentage of everyone in the records, the "
        "percentage of the group who actually left "
        "voluntarily, and the group's average predicted "
        "chance. All of it is counted from the records, over "
        "all the years together.")
    # Aggregate per tier. Using a fixed reindex keeps the table in High → Low
    # order regardless of the alphabetical sort the groupby would default to.
    summary = (
        risk.groupby("RiskTier")
        .agg(
            count=("RiskTier", "size"),
            actual=(("VoluntaryExit" if "VoluntaryExit" in risk
                     else "Attrition"), "mean"),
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
            "Percentage who left voluntarily": (
                summary["actual"] * 100).map(
                "{:.1f}%".format
            ),
            "Average predicted chance": (summary["avg_pred"] * 100).map(
                "{:.1f}%".format
            ),
        }
    )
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
        return pd.DataFrame(columns=["group", "mean", "size"])
    label = df[onehot_cols].idxmax(axis=1).str.replace(
        f"{prefix}_", "", regex=False)
    basis = (df["VoluntaryExit"] if "VoluntaryExit" in df
             else df["Attrition"])
    agg = (
        pd.DataFrame({"group": label, "Attrition": basis})
        .groupby("group")["Attrition"]
        .agg(["mean", "size"])
        .reset_index()
    )
    agg = agg.sort_values(
        ["mean", "group"], ascending=[False, True])
    return agg.reset_index(drop=True)


def _segment_detail_text(name: str, share_pct: float, people: int,
                         left: int, kind: str = "group") -> str:
    """The line a bar click pins under a segment chart, in
    full: how many of the group's people left voluntarily,
    out of how many people in the group altogether."""
    return (
        f"{name} — {left:,} of the {people:,} people in this "
        f"{kind} left voluntarily — {share_pct:.1f}%."
    )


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
    max_share = max(shares) if shares else 0.0
    kind = "department" if title.lower() == "department" else "job role"
    data = [
        {
            "value": share,
            "groupName": name,
            "people": count,
            "left": left,
            "kind": kind,
            "detail": _segment_detail_text(
                name, share, count, left, kind),
            "itemStyle": {"color": CHART_ACCENT},
        }
        for name, share, count, left in zip(names, shares, counts, lefts)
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
                f"and people still here, counted from the records."),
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
                "function (p) { var d = p.data; return d.groupName "
                "+ '<br/>' + d.left.toLocaleString('en-US') + ' of the ' "
                "+ d.people.toLocaleString('en-US') + ' people in this ' "
                "+ d.kind + ' left voluntarily — ' "
                "+ d.value.toFixed(1) + '%'; }"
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
                             people: int) -> dict:
    """ECharts options for one department, year by year.

    Bars are the running total — how many people had left
    that department by the end of each year, the same
    cumulative counts the 3D race steps through — with the
    count on each bar. Hovering a bar says the running
    total, how many left in that year alone, and how many
    people the department has altogether, so the count is
    never left to guess at.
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
            "text": f"{department} — people who had left, "
                    f"adding up year by year",
            "subtext": (
                f"{department} has {people:,} people in the "
                f"records altogether; {totals[-1]:,} of them "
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
                "function (p) { var d = p.data; return 'By the "
                "end of ' + d.year + ', ' + d.value + ' people "
                "had left this department (' + d.inYear + ' of "
                "them in ' + d.year + ' alone).'; }"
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
            "name": "People who had left by the end of the year",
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


def _render_segment_breakdowns(df: pd.DataFrame,
                               period_label: str | None = None) -> None:
    """Where voluntary departures are concentrated.

    Departments are ONE piece with a drop-down to switch
    views (item 10): the interactive percentage bars, the
    3D adding-up race for all departments, and one chosen
    department year by year. Job roles keep their own
    percentage bars underneath. Every figure is the segment
    aggregation the page has always shown
    (:func:`segment_breakdown`) or the cumulative counts
    behind the race (:func:`cumulative_department_leavers`).
    """
    st.subheader("Where are voluntary departures concentrated?")
    # The years are the data's own exit years (2021–2025 in the
    # built-in frames and in the demo files), so the caption
    # can never name years the data doesn't cover.
    _exit_years = df["ExitYear"].dropna() \
        if "ExitYear" in df.columns else pd.Series(dtype=float)
    _leaver_years = (
        df.loc[df["Attrition"] == 1, "ExitYear"].dropna()
        if "ExitYear" in df.columns else pd.Series(dtype=float))
    if period_label:
        _years_txt = f"In {period_label}. "
    elif len(_exit_years):
        _years_txt = (f"All years in the data, "
                      f"{int(_exit_years.min())}–"
                      f"{int(_exit_years.max())}. ")
    else:
        _years_txt = ""
    st.markdown(
        f"{_years_txt}For each department, the percentage of "
        "its people who left voluntarily — the people who "
        "left voluntarily"
        + (f" in {period_label}" if period_label else "")
        + " divided by everyone employed in that department "
        "then, people still here included. The number beside "
        "each department name is how many people were in "
        "that department then. Start with the departments "
        "that have both a high percentage and a large number "
        "of people."
        + ("" if period_label else
           " Use the drop-down to switch between the "
           "percentage view and the year-by-year views of the "
           "same departments."))

    dept_agg = segment_breakdown(df, "Department")
    has_years = bool(len(_leaver_years))
    views = [_DEPT_VIEW_PCT]
    if has_years and not dept_agg.empty and not period_label:
        views += [_DEPT_VIEW_RACE, _DEPT_VIEW_ONE]
    if period_label:
        st.markdown(
            "The year-by-year department views add up all "
            "the years, so they are not shown for a single "
            "picked period — pick All years together in the "
            "sidebar to see them.")
    view = st.selectbox(
        "Department view — pick how to look at the departments",
        views, key="wi_dept_view")

    if view == _DEPT_VIEW_RACE:
        cum = cumulative_department_leavers(df)
        st.markdown(
            "Each bar is the total number of people who had "
            "left that department by the end of the year "
            "shown above the chart — voluntary and involuntary "
            "departures together, counted from the year each "
            "leaver left in the records. The bars add up year "
            "by year and swap places as the totals grow; the "
            "orange bar is that year's biggest total.")
        direction_line(
            "Watch the year above the chart: the bars step "
            "through the years and add up as they go.")
        race_html(cum)
    elif view == _DEPT_VIEW_ONE:
        cum = cumulative_department_leavers(df)
        people_by_dept = {
            str(r["group"]): int(r["size"])
            for _, r in dept_agg.iterrows()}
        choices = [d for d in people_by_dept if d in cum.index]
        department = st.selectbox(
            "Which department do you want to see, year by year?",
            choices, key="wi_dept_year_pick")
        people = people_by_dept[department]
        total_left = int(cum.loc[department, cum.columns[-1]])
        st.markdown(
            f"**{department}** has {people:,} people in the "
            f"records altogether, and {total_left:,} of them "
            f"had left by the end of {int(cum.columns[-1])} "
            f"(voluntary and involuntary together, counted "
            f"from the year each leaver left). Each bar below "
            f"is that running total at the end of its year.")
        direction_line(
            "Hover over a bar to see the running total and "
            "how many left in that year alone.")
        echarts_html(
            _department_year_options(cum, department, people),
            380)
    elif not dept_agg.empty:
        group_heading("By department")
        direction_line(
            "Hover over a bar — or click it — to see exactly "
            "how many of that department's people left "
            "voluntarily, out of how many people.")
        height_px = int(max(280, 36 * len(dept_agg) + 90))
        components.html(
            _segment_echarts_document(
                _segment_echarts_options(dept_agg, "Department"),
                height_px, "wi-seg-detail-department"),
            height=height_px + 40,
        )
    if not has_years:
        st.markdown(
            "The year-by-year department views need the year "
            "each person left, which these records do not "
            "include, so only the percentage view is shown.")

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
        + " divided by everyone employed in that job role "
        "then. The number beside each role name is how many "
        "people were in that role then. Job roles where "
        "nobody left voluntarily"
        + (f" in {period_label}" if period_label else "")
        + " are not shown.")
    group_heading("By job role")
    direction_line(
        "Hover over a bar — or click it — to see exactly how "
        "many of that job role's people left voluntarily, "
        "out of how many people.")
    height_px = int(max(280, 36 * len(agg) + 90))
    components.html(
        _segment_echarts_document(
            _segment_echarts_options(agg, "Job role"),
            height_px, "wi-seg-detail-job-role"),
        height=height_px + 40,
    )


def cumulative_department_leavers(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative leavers per department, by exit year.

    Wide frame: one row per department, one column per year in
    ``EXIT_YEARS``; each cell is the total number of people who had
    left that department by the end of that year. The last column
    therefore equals each department's total leavers. Rows are sorted
    smallest-to-largest by the final year, so the animated bar chart
    puts the biggest department at the top.
    """
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    if not dept_cols:
        return pd.DataFrame()
    label = df[dept_cols].idxmax(axis=1).str.replace(
        "Department_", "", regex=False)
    is_leaver = df["Attrition"] == 1
    leavers = pd.DataFrame({
        "Department": label[is_leaver],
        "ExitYear": df.loc[is_leaver, "ExitYear"],
    })
    counts = leavers.groupby(["Department", "ExitYear"]).size().unstack(
        fill_value=0)
    for year in EXIT_YEARS:
        if year not in counts.columns:
            counts[year] = 0
    cum = counts[EXIT_YEARS].cumsum(axis=1)
    return cum.sort_values(EXIT_YEARS[-1])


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


def _render_department_turnover(df: pd.DataFrame, tenant: dict,
                                period_label: str | None = None) -> None:
    """Snapshot table by department, built live from the data.

    The department piece above (percentage bars / year-by-year
    views, item 10) shows the same departments visually; this
    table gives the exact numbers behind the percentage view —
    how many people each department has, how many left
    voluntarily, and the percentage — sorted worst first, with
    the whole-company line at the bottom for comparison.
    """
    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    if not dept_cols:
        return
    # Reconstruct the department label from the one-hot columns, as in the
    # segment charts above.
    label = df[dept_cols].idxmax(axis=1).str.replace("Department_", "", regex=False)
    basis = (df["VoluntaryExit"] if "VoluntaryExit" in df
             else df["Attrition"])
    agg = (
        pd.DataFrame({"Department": label, "Attrition": basis})
        .groupby("Department")["Attrition"]
        .agg(people="size", left="sum")
        .reset_index()
    )
    agg["turnover"] = agg["left"] / agg["people"] * 100
    agg = agg.sort_values("turnover", ascending=False)

    table = pd.DataFrame(
        {
            "Department": agg["Department"],
            "People": agg["people"].astype(int).map("{:,}".format),
            "People who left voluntarily": agg["left"].astype(int).map("{:,}".format),
            "Percentage who left voluntarily": agg["turnover"].map("{:.1f}%".format),
        }
    )

    # Whole-company line, kept at the bottom rather than sorted in with the
    # departments, so it reads as the comparison figure.
    total_people = int(len(df))
    total_left = int(basis.sum())
    total_row = pd.DataFrame(
        {
            "Department": ["All departments (whole company)"],
            "People": [f"{total_people:,}"],
            "People who left voluntarily": [f"{total_left:,}"],
            "Percentage who left voluntarily": [
                f"{total_left / total_people * 100:.1f}%"
            ],
        }
    )
    table = pd.concat([table, total_row], ignore_index=True)

    # The snapshot table starts hidden (Dec 9 fix round, D4):
    # the chart comes first; the table is there on demand,
    # behind a plain control that says what it opens.
    with st.expander(
            "Click here to see a snapshot of department sizes "
            "and who left"):
        st.markdown(
            "Counted from the records, "
            + (f"in {period_label}. " if period_label
               else "all years together. ")
            + "**People** is everyone employed in that "
            "department then, people still here included. "
            "**People who left voluntarily** is how many of "
            "them left voluntarily"
            + (f" in {period_label}" if period_label else "")
            + ". The percentage is that count divided by the "
            "department's people. Departments are sorted with "
            "the highest percentage at the top, and the "
            "whole-company line at the bottom is the same "
            "figures for everyone employed then.")
        st.dataframe(table, hide_index=True, use_container_width=True)

def _early_leaver_selection(df: pd.DataFrame):
    """Which leavers the Leaving early snapshot counts.

    Follows the sidebar Year pick (``overview_year``): "All
    years together" counts everyone who left in the whole
    period; a single year counts only the people who left
    that year, from the year-left column in the records.
    When a year is picked but the records carry no year
    left, the whole period is counted and the label says so
    plainly. Returns ``(leavers, period_label)``.
    """
    all_leavers = df[df["Attrition"] == 1]
    years = (pd.to_numeric(all_leavers["ExitYear"], errors="coerce")
             if "ExitYear" in df.columns
             else pd.Series(dtype=float))
    known_years = sorted({int(y) for y in years.dropna()})
    if len(known_years) > 1:
        whole = (f"all years together "
                 f"({known_years[0]}–{known_years[-1]})")
    elif known_years:
        whole = f"all years together ({known_years[0]})"
    else:
        whole = "all years together"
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
            f"but these records do not include the year each "
            f"person left, so this snapshot cannot be split "
            f"by year and shows the whole period")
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
            return in_quarter, (
                f"{picked}, quarter {quarter} only — the "
                f"people who left in that quarter, from the "
                f"year-left and quarter-left columns in the "
                f"records (picked in the sidebar; pick Whole "
                f"year there for the whole of {picked})")
    return in_year, (
        f"{picked} only — the people who left in {picked}, "
        f"from the year-left column in the records (picked "
        f"in the sidebar; pick All years together there for "
        f"the whole period)")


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
        f"**Showing: {period_label}.** Of the people who "
        f"left in that period, how many went **in their "
        f"first year**, and how many **within their first "
        f"two years**? Counted from the records: the years "
        f"at the company in each leaver's HR record (0 years "
        f"means they left before finishing a year; 1 year or "
        f"less means within two years), voluntary and "
        f"involuntary departures together. Each percentage "
        f"under the cards is that count divided by everyone "
        f"who left in the period shown. Early leavers are "
        f"the most expensive kind: the company has paid to "
        f"hire and train them but barely had their work in "
        f"return."
    )
    if total_leavers == 0:
        st.markdown(
            "Nobody in the records left in the period shown, "
            "so there are no early leavers to count.")
        return
    first_year = int((leavers["YearsAtCompany"] == 0).sum())
    first_two = int((leavers["YearsAtCompany"] <= 1).sum())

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
        }
    )
    agg = (
        work.groupby("Department")
        .agg(
            left=("Attrition", "size"),
            first_year=("YearsAtCompany", lambda s: int((s == 0).sum())),
            first_two=("YearsAtCompany", lambda s: int((s <= 1).sum())),
        )
        .reset_index()
    )
    agg["share_two"] = agg["first_two"] / agg["left"] * 100
    agg = agg.sort_values("share_two", ascending=False)

    st.markdown(
        f"**How to read this table** (same period as the "
        f"cards above: {period_label}): *People who left* is "
        "everyone in that department who left in the period "
        "shown. *Left in first year* is how many of them "
        "left before finishing a year here. *Left within "
        "two years* is how many left before finishing two "
        "years. *Percentage of leavers who left within two "
        "years* is that two-year count divided by the "
        "department's leavers in the period shown — 50% "
        "would mean half of the people who left went within "
        "two years. Sorted with the department whose leavers "
        "are most concentrated in the first two years at the "
        "top — those are the departments where onboarding "
        "and early support need the closest look."
    )
    table = pd.DataFrame(
        {
            "Department": agg["Department"],
            "People who left": agg["left"].astype(int).map("{:,}".format),
            "Left in first year": agg["first_year"].astype(int).map("{:,}".format),
            "Left within two years": agg["first_two"].astype(int).map("{:,}".format),
            "Percentage of leavers who left within two years": agg["share_two"].map(
                "{:.1f}%".format
            ),
        }
    )
    # A static table, not a dataframe grid (Dec 9 fix round,
    # D5): the grid clipped the long headers and cells behind
    # ellipses; a table wraps every word in full.
    st.table(table.style.hide(axis="index"))

def group_leaving_table(df: pd.DataFrame) -> pd.DataFrame:
    """Percentage who left, by gender and by race — the actual
    outcomes.

    One row per group, computed straight from the processed
    frame. These are the real percentages who left; whether
    the *model's predictions* treat the groups fairly is a
    separate question, checked on the Fairness Audit tab.
    When the data records how each leaver left (an uploaded
    file's "How they left" column), each row also carries
    the split — how many left voluntarily and how many were
    involuntary (Addition 4B); the built-in frames carry no such
    column, so their table is unchanged.
    """
    has_kind = (
        "LeftKind" in df.columns
        and bool(((df["Attrition"] == 1)
                  & (df["LeftKind"] != "")).any()))
    rows = []
    for col in ("GenderLabel", "RaceLabel"):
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
        for _, r in agg.iterrows():
            row = {
                "Group": "Gender" if col == "GenderLabel" else "Race",
                "Who": str(r[col]),
                "People": int(r["size"]),
                "People who left": int(r["sum"]),
                "Percentage who left": float(r["mean"]) * 100,
            }
            if has_kind:
                kinds = df.loc[
                    (df[col] == r[col]) & (df["Attrition"] == 1),
                    "LeftKind"]
                row["Voluntary"] = int(
                    (kinds == "Voluntary").sum())
                row["Involuntary"] = int(
                    (kinds == "Involuntary").sum())
            rows.append(row)
    if "GenderLabel" in df.columns and "RaceLabel" in df.columns:
        combo = df["RaceLabel"].astype(str) + " " + df[
            "GenderLabel"].astype(str).str.lower()
        agg = (df.groupby(combo)["Attrition"]
               .agg(["size", "sum", "mean"]).reset_index())
        agg.columns = ["Who", "size", "sum", "mean"]
        for _, r in agg.iterrows():
            row = {
                "Group": "Race and gender",
                "Who": str(r["Who"]),
                "People": int(r["size"]),
                "People who left": int(r["sum"]),
                "Percentage who left": float(r["mean"]) * 100,
            }
            if has_kind:
                kinds = df.loc[
                    (combo == r["Who"]) & (df["Attrition"] == 1),
                    "LeftKind"]
                row["Voluntary"] = int(
                    (kinds == "Voluntary").sum())
                row["Involuntary"] = int(
                    (kinds == "Involuntary").sum())
            rows.append(row)
    return pd.DataFrame(rows)


def _render_who_left_by_group(df: pd.DataFrame,
                              period_label: str | None = None) -> None:
    """Who left, by group: % who left by gender and by race."""
    table = group_leaving_table(df)
    if table.empty:
        # No group columns in this data (an uploaded file
        # without Gender or Race) — the section has nothing
        # honest to show.
        return
    st.subheader("Who left, by group")
    _has_split = "Voluntary" in table.columns
    st.markdown(
        "Each percentage is the people in that group who "
        "left"
        + (f" in {period_label}" if period_label else "")
        + ", divided by everyone employed in the group then "
        "— counted from the records, "
        + (f"in {period_label}. " if period_label
           else "all years together. ")
        + "Gender and race come from the Gender and "
        "Race columns in the records file; nobody is grouped "
        "by anything the file does not carry."
        + (" The Voluntary and Involuntary columns split "
           "each group's leavers by how they left, from the "
           "file's How they left column." if _has_split else "")
        + " These are real outcomes in the records — the "
        "Fairness Audit page separately checks whether the "
        "*predictions* treat every group fairly, and gender "
        "and race are never part of a person's percentage "
        "chance of leaving.")
    display = table.copy()
    display["Percentage who left"] = display[
        "Percentage who left"].map("{:.1f}%".format)
    display["People"] = display["People"].map("{:,}".format)
    display["People who left"] = display["People who left"].map(
        "{:,}".format)
    for _split_col in ("Voluntary", "Involuntary"):
        if _split_col in display:
            display[_split_col] = display[_split_col].map(
                "{:,}".format)
    st.table(display.style.hide(axis="index"))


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
    "bars.** Each bar is one fact from people's HR records "
    "— for example their salary, their salary compared with "
    "typical pay for their job level (typical pay is the "
    "middle, median, salary among people at that job level "
    "in these records), their overtime, how long they have "
    "been in the job, their benefits cost in dollars, and "
    "how many of their manager's other people left "
    "voluntarily. The bars are **not** percentages of "
    "people, and they do not add up to 100%. A longer bar "
    "simply means that fact separated the people who left "
    "voluntarily from the people who stayed more strongly "
    "than a shorter bar did; the strongest fact is at the "
    "top. The length of each bar is worked out from the "
    "records like this: the app checks, person by person, "
    "how much each fact pushed the prediction toward "
    "leaving or toward staying, then averages that push "
    "across people — a bigger average push makes a longer "
    "bar. People may be asked why they are leaving, but "
    "most don't say, and the reason is not in these records "
    "— so nothing here comes from what people said; it is "
    "worked out from patterns in the hard records. There "
    "are no ratings and no survey scores anywhere in it, "
    "and gender, age and race are never shown as reasons.")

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
    direction_line(
        "Hover over a bar to see that fact named with how "
        "strongly it separated leavers from stayers.")
    importance = grouped_global_importance(frames, models)
    height_px = int(max(320, 34 * len(importance) + 90))
    echarts_html(
        _global_importance_echarts_options(importance), height_px)

def _render_classifier_metrics(frames: dict, models: dict) -> None:
    """The honest test, in plain sentences (item 13/15).

    Self-contained wherever it is rendered (Risk Explorer):
    what was tested, how, and why picking a year in the
    sidebar does not change these numbers.
    """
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
    st.markdown(
        f"Yes — here is the test, in full. Before the app "
        f"learned anything, {len(y_true):,} people were set "
        f"aside from the records and never used while it was "
        f"learning the patterns. The app then predicted, for "
        f"each of those {len(y_true):,} people it had never "
        f"seen, whether they would leave"
        f"{' voluntarily' if voluntary else ''}, using only "
        f"the facts in their HR records. In real life, "
        f"{actual:,} of them actually {chose}. The app "
        f"flagged {flagged:,} of the {len(y_true):,} as "
        f"likely to leave, and {caught:,} of the {actual:,} "
        f"people who actually {chose} were among those "
        f"flagged"
        + (f" — {caught / actual * 100:.0f}% of the actual "
           f"leavers caught" if actual else "")
        + (f", and {caught / flagged * 100:.0f}% of the "
           f"people flagged really did leave; the rest of "
           f"the flagged people stayed, which is the cost of "
           f"flagging early" if flagged else "")
        + ". That is the honest check: people the prediction "
        "had never seen, judged on what really happened, "
        "not on the people it learned from.")
    st.markdown(
        "This is one test, run once on all the years in the "
        "records together. Picking a year in the sidebar "
        "does not change these numbers, and it is not meant "
        "to: the year pick changes the Overview figures and "
        "the early-leaver snapshot on Why People Leave, but "
        "the prediction was learned from, and tested on, the "
        "whole period at once — re-testing it year by year "
        "would leave too few people in each test to mean "
        "anything.")
    if voluntary:
        st.markdown(
            "The predictions are about voluntary departures, "
            "so the app learned from the voluntary leavers "
            "only, and this test counts voluntary leavers "
            "only. Involuntary departures are not part of "
            "either side of the test.")
