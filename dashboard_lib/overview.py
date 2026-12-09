"""Why People Leave tab.

Lands the user with:
  1. A *Headline findings* callout summarising the analysis in four bullets.
  2. KPI cards for the workforce.
  3. Attrition rate by department and job role (where should HR focus first?).
  4. A "Leaving early" table — how many leavers went in their first year
     or first two years, overall and by department.
  5. Global feature importance — which attributes drive attrition overall.
  6. Classifier performance on the held-out test split.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from .bars3d import race_html
from .board import leaver_period_clause
from .config import CHART_ACCENT, CHART_GRID, CHART_HIGHLIGHT
from .reasons import (
    MANAGER_GROUP_KEY,
    PERCENTAGE_REASONS_SENTENCE,
    PROTECTED_KEYS,
    _ONEHOT_FAMILY_LABELS,
    _REASON_LABELS,
    grouped_mean_abs,
)
from .ui import (
    count_up_metric, echarts_document, echarts_html, echarts_timeline,
    js_fn, tier_threshold_rows,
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


def overview_context_line(df: pd.DataFrame,
                          from_file: bool = False) -> str:
    """The one plain context line at the top of Why People
    Leave (Dec 9, Additions 1 + 2): how many people have
    left, with the period those totals cover — the how-many
    is context for the page, not a finding. The period comes
    from the data's own exit years; a file with no Year left
    makes no period claim."""
    total = len(df)
    left = int(df["Attrition"].sum())
    clause = leaver_period_clause(df, from_file=from_file)
    if clause:
        return (
            f"{left:,} of {total:,} people have left, "
            f"{clause}. This page is about the reasons why.")
    if from_file:
        return (
            f"{left:,} of {total:,} people in this file have "
            "left. This page is about the reasons why.")
    return (
        f"{left:,} of {total:,} people have left. "
        "This page is about the reasons why.")


def render_overview(frames: dict, models: dict) -> None:
    """Render the Why People Leave tab into the current Streamlit container.

    The page does two jobs and keeps them visibly separate
    (Dec 9, Addition 8): Part 1 is the PAST — who left, and
    what they had in common. Part 2 is the PREDICTION — who
    might leave next. Headings and labels keep the same
    tense discipline: past surfaces say LEFT, prediction
    surfaces say LEAVING / AT RISK OF LEAVING.
    """
    df = frames["df"]
    risk = frames["risk"]

    st.markdown(
        "Start here for the big picture: *who* has left, "
        "*where* they are concentrated, and *how good* the "
        "predictions are."
    )

    # --- Part 1: the past -----------------------------------
    st.subheader("Who left — and what they had in common")
    st.markdown(overview_context_line(
        df, from_file=bool(frames.get("upload_mode"))))

    _render_headline_findings(frames["findings"])

    st.divider()
    _render_kpis(df, risk)

    st.divider()
    _render_segment_breakdowns(df)

    st.divider()
    _render_who_left_by_group(df)

    _render_department_turnover(df, frames["tenant"])

    st.divider()
    _render_leaving_early(df)

    st.divider()
    _render_global_feature_importance(frames, models)

    # --- Part 2: the prediction -----------------------------
    st.divider()
    st.subheader("Who might leave next")
    st.markdown(PERCENTAGE_REASONS_SENTENCE)

    _render_risk_tier_legend(risk)

    st.divider()
    _render_classifier_metrics(frames, models)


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
        points.append((headline, card_body))
    return points


def finding_card_body(headline: str, body: str) -> str:
    """One findings card's expanded text: the finding's own
    sentences, untouched."""
    return body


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
    for headline, body in points:
        with st.expander(headline):
            body = finding_card_body(headline, body)
            if body:
                st.markdown(body)


def _render_kpis(df: pd.DataFrame, risk: pd.DataFrame) -> None:
    """Top-line counts: workforce size, attrition rate, median tenure, high-risk."""
    total = len(df)
    attrition_rate = df["Attrition"].mean()
    median_tenure = float(np.median(df["SurvivalTime"]))
    high_risk = int((risk["RiskTier"] == "High Risk").sum())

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
            "High-risk employees",
            high_risk, "int",
            f"{high_risk / total * 100:.1f}% of workforce",
        )


def _render_risk_tier_legend(risk: pd.DataFrame) -> None:
    """Show how risk tiers are assigned alongside the live per-tier headcount.

    Pairs the abstract probability cut-offs with concrete data — the count
    of employees in each band and the actual attrition rate observed within
    that band — so HR can sanity-check that the bands track real outcomes.
    The threshold strings come from ``tier_threshold_rows`` so this table
    stays in sync with the notebook's cut-offs.
    """
    st.subheader("How risk tiers are assigned")
    st.caption(
        "Groups come from the **fair Cox model** (the model that predicts "
        "*when* someone will leave, built *without* using gender, age "
        "or race). "
        "It gives each person a chance of leaving within 1 year, and that "
        "chance decides their group. A different model — the LASSO model "
        "(the one that predicts *who* will leave) — provides the reasons "
        "behind each risk, worked out by the explainer (called SHAP) and "
        "shown further down this page."
    )

    # The plain explainer, directly above the table (Dec 9 fix
    # round, D2): how the tiers are set, in one breath.
    st.markdown(
        "The model gives each person a percentage chance of "
        "leaving within a year. **Above 35%** is High Risk, "
        "**above 15% up to 35%** is Moderate Risk, and **15% or "
        "below** is Low Risk."
    )

    # Aggregate per tier. Using a fixed reindex keeps the table in High → Low
    # order regardless of the alphabetical sort the groupby would default to.
    summary = (
        risk.groupby("RiskTier")
        .agg(
            count=("RiskTier", "size"),
            actual=("Attrition", "mean"),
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
            "Tier": summary.index,
            "Chance of leaving within 1 year": [
                threshold_lookup[t] for t in summary.index
            ],
            "Employees": summary["count"].astype(int).map("{:,}".format),
            "Percentage of workforce": (
                summary["count"] / total * 100).map(
                "{:.1f}%".format
            ),
            "Percentage who actually left": (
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
    st.caption(
        "If the groups are set well, the percentage who actually left "
        "should rise steadily from Low → Moderate → High Risk. That is "
        "also what \"well calibrated\" means: the model's numbers match "
        "what really happened."
    )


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
    agg = (
        pd.DataFrame({"group": label, "Attrition": df["Attrition"]})
        .groupby("group")["Attrition"]
        .agg(["mean", "size"])
        .reset_index()
    )
    agg = agg.sort_values(
        ["mean", "group"], ascending=[False, True])
    return agg.reset_index(drop=True)


def _segment_detail_text(name: str, share_pct: float, people: int,
                         left: int) -> str:
    """The line a bar click pins under a segment chart: the
    group's size, how many of them left, and the share."""
    return (
        f"{name} — {people:,} people in this group; "
        f"{left:,} of them left ({share_pct:.1f}%)"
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
    data = [
        {
            "value": share,
            "groupName": name,
            "people": count,
            "detail": _segment_detail_text(name, share, count, left),
            "itemStyle": {"color": CHART_ACCENT},
        }
        for name, share, count, left in zip(names, shares, counts, lefts)
    ]
    return {
        "animation": True,
        "animationDuration": 900,
        "animationEasing": "cubicOut",
        "title": {
            "text": f"Percentage who left, by {title.lower()}",
            "left": "3%",
            "top": 0,
            "textStyle": {
                "color": CHART_ACCENT,
                "fontSize": 16,
                "fontWeight": "bold",
            },
        },
        "grid": {
            "left": "3%",
            "right": "8%",
            "top": 44,
            "bottom": "4%",
            "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { var d = p.data; return d.groupName "
                "+ '<br/>' + d.value.toFixed(1) + '% left · ' "
                "+ d.people.toLocaleString('en-US') + ' people'; }"
            ),
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": round(max_share * 1.22, 1) if max_share else 1,
            "name": "Percentage who left (%)",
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
                f"{name}\t{count:,}"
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
                        "width": 58,
                        "align": "right",
                        "fontSize": 11,
                        "color": "#555555",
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
            "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT}},
            "label": {
                "show": True,
                "position": "right",
                "fontSize": 11,
                "color": "#333333",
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
        f"Hover over a bar to find out how many people left.</div>"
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


def _render_segment_breakdowns(df: pd.DataFrame) -> None:
    """Interactive bar charts of attrition rate by department and
    job role — who left, by group.

    The figures are the segment aggregation the page has always
    shown (:func:`segment_breakdown`); only the rendering changed,
    from static figures to ECharts charts the reader can hover
    and click.
    """
    st.subheader("Where is attrition concentrated?")
    # The years are the data's own exit years (2021–2025 in the
    # built-in frames and in the demo files), so the caption
    # can never name years the data doesn't cover.
    _exit_years = df["ExitYear"].dropna() \
        if "ExitYear" in df.columns else pd.Series(dtype=float)
    if len(_exit_years):
        _years_txt = (f"All years in the data, "
                      f"{int(_exit_years.min())}–"
                      f"{int(_exit_years.max())}. ")
    else:
        _years_txt = ""
    st.caption(
        f"{_years_txt}Worked out from the "
        "data: for each group, the percentage of its people "
        "who have left. Start with the groups that have both "
        "a high bar and a large count."
    )

    for prefix, title, detail_id in [
        ("Department", "Department", "wi-seg-detail-department"),
        ("JobRole", "Job role", "wi-seg-detail-job-role"),
    ]:
        agg = segment_breakdown(df, prefix)
        if agg.empty:
            continue
        # The direction line sits directly above its chart
        # (Dec 9, Addition 7): hovering is what reveals this
        # chart's figures, so the line says hover — exactly
        # "Hover over a bar to find out how many people left."
        st.markdown(
            "Hover over a bar to find out how many people "
            "left. The number beside each bar is how many "
            "people are in that group, and the percentage is "
            "the percentage of the group who left."
        )
        # Height grows with the number of groups so bar labels
        # stay readable, as the static figures' height did.
        height_px = int(max(280, 36 * len(agg) + 70))
        components.html(
            _segment_echarts_document(
                _segment_echarts_options(agg, title),
                height_px, detail_id),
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
                    "color": "#333333",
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


def _render_department_turnover(df: pd.DataFrame, tenant: dict) -> None:
    """Turnover table by department, built live from the runtime data.

    The companion bar chart above shows the same rates visually; this table
    gives the exact numbers — how many people each department has, how many
    left, and the share who left (its turnover) — sorted worst first, with
    the whole-company line at the bottom for comparison.
    """
    st.subheader("Turnover by department")

    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    if not dept_cols:
        return

    cum = cumulative_department_leavers(df)
    if not cum.empty:
        st.markdown("**People who left, adding up year by year**")
        st.markdown("Click a bar to pin its figures.")
        # v15: the race is a 3D scene now (Melissa's scope: 3D only
        # for the big bar charts) — bars3d.race_html renders the
        # same cumulative frame through a self-sizing HTML frame,
        # the v11-proven path for this hidden tab. The ECharts
        # options builder above stays as the reference series the
        # figures tests assert the 3D payload against.
        race_html(cum)
        st.caption(
            "Each bar is the total number of people who had left "
            "that department by the end of the year shown above "
            "the chart, and the bars swap places as the totals "
            "grow: the orange bar is that year's biggest."
        )

    # Reconstruct the department label from the one-hot columns, as in the
    # segment charts above.
    label = df[dept_cols].idxmax(axis=1).str.replace("Department_", "", regex=False)
    agg = (
        pd.DataFrame({"Department": label, "Attrition": df["Attrition"]})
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
            "People who left": agg["left"].astype(int).map("{:,}".format),
            "Turnover (percentage who left)": agg["turnover"].map("{:.1f}%".format),
        }
    )

    # Whole-company line, kept at the bottom rather than sorted in with the
    # departments, so it reads as the comparison figure.
    total_people = int(len(df))
    total_left = int(df["Attrition"].sum())
    total_row = pd.DataFrame(
        {
            "Department": ["All departments (whole company)"],
            "People": [f"{total_people:,}"],
            "People who left": [f"{total_left:,}"],
            "Turnover (percentage who left)": [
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
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption(
            "Turnover here means the percentage of that "
            "department's people who left, across all "
            f"{tenant['n_departments']} departments."
        )


def _render_leaving_early(df: pd.DataFrame) -> None:
    """How many leavers went early — in year one, or within two years.

    Headline finding #2 says the first two years are the danger zone;
    this section gives the exact counts behind it, overall and per
    department, computed live from the runtime data. "First year" means
    YearsAtCompany == 0 (they left before completing a year) and "first
    two years" means YearsAtCompany <= 1.
    """
    st.subheader("Leaving early")
    st.caption(
        "Of everyone who left, how many went **in their first year**, "
        "and how many **within their first two years**? Early leavers "
        "are the most expensive kind: the company has paid to hire and "
        "train them but barely had their work in return."
    )

    leavers = df[df["Attrition"] == 1]
    total_leavers = len(leavers)
    if total_leavers == 0:
        return
    first_year = int((leavers["YearsAtCompany"] == 0).sum())
    first_two = int((leavers["YearsAtCompany"] <= 1).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("People who left", f"{total_leavers:,}")
    c2.metric(
        "Left in their first year",
        f"{first_year:,}",
        f"{first_year / total_leavers * 100:.1f}% of all leavers",
    )
    c3.metric(
        "Left within two years",
        f"{first_two:,}",
        f"{first_two / total_leavers * 100:.1f}% of all leavers",
    )

    dept_cols = [c for c in df.columns if c.startswith("Department_")]
    if not dept_cols:
        return
    label = df[dept_cols].idxmax(axis=1).str.replace("Department_", "", regex=False)
    work = pd.DataFrame(
        {
            "Department": label,
            "Attrition": df["Attrition"],
            "YearsAtCompany": df["YearsAtCompany"],
        }
    )
    dept_leavers = work[work["Attrition"] == 1]
    agg = (
        dept_leavers.groupby("Department")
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
        "**How to read this table:** *People who left* is "
        "everyone in that department who has left. *Left in "
        "first year* is how many of them left before finishing "
        "a year here. *Left within two years* is how many left "
        "before finishing two years. *Percentage of leavers "
        "who left within two years* is that two-year count as "
        "a percentage of the department's leavers — 50% would "
        "mean half of the people who left went within two "
        "years."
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
    st.table(table)
    st.caption(
        "Sorted with the department whose leavers are most concentrated "
        "in the first two years at the top — those are the departments "
        "where onboarding and early support need the closest look."
    )


def group_leaving_table(df: pd.DataFrame) -> pd.DataFrame:
    """Percentage who left, by gender and by race — the actual
    outcomes.

    One row per group, computed straight from the processed
    frame. These are the real percentages who left; whether
    the *model's predictions* treat the groups fairly is a
    separate question, checked on the Fairness Audit tab.
    When the data records how each leaver left (an uploaded
    file's "How they left" column), each row also carries
    the split — how many chose to leave and how many were
    let go (Addition 4B); the built-in frames carry no such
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
                row["Chose to leave"] = int(
                    (kinds == "Voluntary").sum())
                row["Were let go"] = int(
                    (kinds == "Involuntary").sum())
            rows.append(row)
    return pd.DataFrame(rows)


def _render_who_left_by_group(df: pd.DataFrame) -> None:
    """Who left, by group: % who left by gender and by race."""
    if group_leaving_table(df).empty:
        # No group columns in this data (an uploaded file
        # without Gender or Race) — the section has nothing
        # honest to show.
        return
    st.subheader("Who left, by group")
    st.caption(
        "The percentage of each group who actually left. "
        "Worked out from the data: for each group, the "
        "percentage of its people who have left. These are "
        "real outcomes in the data — the Fairness Audit page "
        "separately checks whether the model's *predictions* "
        "treat every group fairly."
    )
    table = group_leaving_table(df)
    display = table.copy()
    display["Percentage who left"] = display[
        "Percentage who left"].map("{:.1f}%".format)
    display["People"] = display["People"].map("{:,}".format)
    display["People who left"] = display["People who left"].map(
        "{:,}".format)
    for _split_col in ("Chose to leave", "Were let go"):
        if _split_col in display:
            display[_split_col] = display[_split_col].map(
                "{:,}".format)
    st.dataframe(display, hide_index=True, use_container_width=True)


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
    """The top grouped reasons people leave, across the test set.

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
        "title": {
            "text": (f"Top {len(importance)} reasons people leave, "
                     "across the whole workforce"),
            "left": "3%",
            "top": 0,
            "textStyle": {
                "color": CHART_ACCENT,
                "fontSize": 16,
                "fontWeight": "bold",
            },
        },
        "grid": {
            "left": "3%",
            "right": "8%",
            "top": 44,
            "bottom": "4%",
            "containLabel": True,
        },
        "tooltip": {
            "trigger": "item",
            "formatter": js_fn(
                "function (p) { return p.data.groupName + '<br/>' "
                "+ 'Average push toward or away from leaving: ' "
                "+ p.value; }"
            ),
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": round(max_value * 1.22, 4) if max_value else 1,
            "name": (
                "Average push toward or away from leaving "
                "(bigger = stronger reason)"
            ),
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
            "label": {
                "show": True,
                "position": "right",
                "fontSize": 11,
                "color": "#333333",
                "formatter": js_fn(
                    "function (p) { return "
                    "Number(p.value).toFixed(3); }"
                ),
            },
        }],
    }


DRIVERS_PROVENANCE = (
    "The model weighs every reason across everyone who left "
    "and everyone who stayed — a longer bar is a stronger "
    "push toward leaving. Nobody was asked why they might "
    "leave: the app works the reasons out from patterns in "
    "the data. Some reasons use ratings the company holds "
    "about each person (their manager, their benefits, their "
    "team, how appreciated they feel) — the kind of scores "
    "that come from employee surveys. If a company doesn't "
    "collect ratings like those, those reasons simply aren't "
    "used — the app never makes them up."
)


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
    st.caption(
        "For each fact about an employee (pay, overtime, and so on), this "
        "adds up how much that fact moved the model's predictions across "
        "everyone in the test group — the 20% of employees the model had "
        "never seen, used to check it honestly. The explainer that works "
        "this out is called SHAP. A fact at the top moved the *who-will-"
        "leave* model the most, whichever way it pushed each person."
    )
    st.markdown(
        "Hover over a bar to find out how strongly that "
        "reason pushed people toward leaving.")

    importance = grouped_global_importance(frames, models)
    # Height grows with the number of bars, as the static figure's did.
    height_px = int(max(320, 34 * len(importance) + 90))
    echarts_html(
        _global_importance_echarts_options(importance), height_px)
    st.markdown(DRIVERS_PROVENANCE)
    st.markdown(
        "**What the words mean:** *Their team* is the people "
        "someone works with day to day — different from their "
        "department, which is the bigger unit."
    )


def _render_classifier_metrics(frames: dict, models: dict) -> None:
    """Headline metrics for the class-weighted LASSO classifier."""
    st.subheader("How good is the \"who will leave\" model? (the LASSO model)")
    st.caption(
        "These scores come from the 20% of employees the model had never "
        "seen during training, so they are an honest test. In plain "
        "words: **Accuracy** — how often it was right overall. "
        "**Precision** — when it said \"will leave,\" how often it was "
        "right. **Recall** — of everyone who actually left, how many did "
        "it catch? Recall matters most here: missing a leaver costs far "
        "more than a false alarm. **F1** — one combined score for "
        "precision and recall. **AUROC** (also called ROC AUC) — how well "
        "it separates leavers from stayers overall; 0.5 is no better than "
        "guessing and 1.0 is perfect. The model is \"class-weighted,\" "
        "which means leavers counted extra during training because there "
        "are fewer of them."
    )

    lasso = models["lasso"]
    scaler = models["scaler"]
    X_test, y_test = frames["X_test"], frames["y_test"]

    # LASSO was fit on standardised features, so the held-out split has to be
    # transformed with the *training-time* scaler before scoring. Using a
    # freshly-fit scaler here would re-leak test statistics into the model.
    X_test_scaled = scaler.transform(X_test)

    y_pred = lasso.predict(X_test_scaled)
    y_prob = lasso.predict_proba(X_test_scaled)[:, 1]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
    m4.metric("F1", f"{f1_score(y_test, y_pred):.3f}")
    m5.metric("AUROC", f"{roc_auc_score(y_test, y_prob):.3f}")

    if frames.get("voluntary_basis"):
        # The model was trained on the voluntary leavers
        # only (Addition 4B): say so where the model is
        # explained, in one plain line.
        st.markdown(
            "The predictions are about people choosing to "
            "leave, so they are worked out from the voluntary "
            "leavers only.")
        st.caption(
            f"Tested on {len(y_test)} employees the model had "
            f"never seen — {int(y_test.sum())} of them "
            "actually chose to leave.")
    else:
        st.caption(
            f"Tested on {len(y_test)} employees the model had "
            f"never seen — {int(y_test.sum())} of them "
            "actually left."
        )
