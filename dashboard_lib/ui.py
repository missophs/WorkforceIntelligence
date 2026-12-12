"""Shared UI primitives: coloured risk badges, one-hot decoding, the Kaplan-
Meier plotting helper, the ECharts document builders, and the shared card
styles (count-up headline numbers, info cards, the noticed box).
"""
from __future__ import annotations

import html as _html
import itertools
import json as _json
import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from lifelines import KaplanMeierFitter
from streamlit_echarts import JsCode

from .config import (
    CHART_ACCENT,
    CHART_GRID,
    HIGH_RISK_THRESHOLD,
    MODERATE_RISK_THRESHOLD,
    PALETTE,
    TIER_COLORS,
)


# Pre-format the percentage cut-offs once. The constants live in config so the
# notebook (which writes the actual tier labels) and the dashboard text stay
# in lockstep — change them in one place and every UI string refreshes.
_HIGH_PCT = int(round(HIGH_RISK_THRESHOLD * 100))
_MOD_PCT = int(round(MODERATE_RISK_THRESHOLD * 100))


def tier_thresholds_markdown() -> str:
    """Plain-English summary of how risk tiers are assigned.

    Returned as a markdown string so each tab can render it inside whatever
    container fits (info box, expander, caption). The wording is generated
    from the ``HIGH_RISK_THRESHOLD`` / ``MODERATE_RISK_THRESHOLD`` constants,
    so it never drifts from the cut-offs the notebook actually uses when it
    writes ``risk_scores.parquet``.
    """
    return (
        "Each person still here gets a percentage chance of "
        "leaving voluntarily within one year, worked out from "
        "what the people who already left voluntarily had in "
        "common. Gender, age and race are never part of it. "
        "The percentage puts each person in one of three "
        "groups:\n\n"
        f"- **High Risk** — chance of leaving within 1 year "
        f"**above {_HIGH_PCT}%**\n"
        f"- **Moderate Risk** — chance of leaving within 1 year "
        f"**above {_MOD_PCT}% up to {_HIGH_PCT}%**\n"
        f"- **Low Risk** — chance of leaving within 1 year "
        f"**at or below {_MOD_PCT}%**"
    )


def tier_threshold_rows() -> list[tuple[str, str]]:
    """Return ``(tier, threshold_text)`` pairs, in High → Low order.

    Used by the People who left and why people might leave tab to build a side-by-side reference table that
    pairs each tier with its actual headcount. Kept separate from
    ``tier_thresholds_markdown`` because tables and prose need slightly
    different phrasings of the same cut-off.
    """
    return [
        ("High Risk", f"Above {_HIGH_PCT}%"),
        ("Moderate Risk",
         f"Above {_MOD_PCT}%, up to {_HIGH_PCT}%"),
        ("Low Risk", f"{_MOD_PCT}% or below"),
    ]


def group_heading(text: str) -> None:
    """A group heading inside a section (Dec 9 fix round, B1):
    app blue, bold, ruled underneath — the second level of the
    app's one heading treatment (section headings wear the navy
    band; see the app-wide CSS in dashboard.py). ``text`` is
    plain text and is escaped here."""
    st.html(
        "<div class='wi-group-head' "
        "style='margin:10px 0 4px 0;padding-bottom:2px'>"
        f"{_html.escape(text)}</div>")


def page_intro(text: str) -> None:
    """A page intro paragraph that stands out (Dec 11 midday
    round, item 10): bigger than body text, in the one text
    colour, with room around it. ``text`` is plain words;
    ``**bold**`` pieces are honoured and everything else is
    escaped, so a figure or a name can never inject markup.
    Blank lines in ``text`` become separate paragraphs."""
    paragraphs = []
    for chunk in str(text).split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        escaped = _html.escape(chunk)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>",
                         escaped)
        paragraphs.append(f"<p style='margin:0 0 8px 0'>{escaped}</p>")
    st.html(
        "<div style='font-size:1.18rem;line-height:1.5;"
        "color:#31333F;margin:6px 0 14px 0'>"
        + "".join(paragraphs) + "</div>")


def direction_line(text: str) -> None:
    """The one chart-direction style (Dec 10 round, items
    4/17/27): italic, same size and color everywhere, always
    rendered directly ABOVE its chart. Hover wording where
    hovering reveals figures; click only where a click opens
    something. Exactly one per chart."""
    st.html(
        "<div style='font-style:italic;color:#31333F;"
        "font-size:0.95rem;line-height:1.35;margin:0 0 4px 0'>"
        f"{_html.escape(text)}</div>")


SORT_TABLE_LINE = (
    "Click a column name to sort the table by that column. "
    "Click it again to reverse the order.")


def sortable_table(table: pd.DataFrame) -> None:
    """A leaver table the reader can sort (Melissa, Dec 11,
    2026: "we're going to need to be able to sort it if we
    want. How do we do that?"). The direction line sits
    directly above the table and says how. Rendered with
    ``st.dataframe`` — clicking a column name sorts by it,
    clicking again reverses — and the number columns stay
    numbers (formatted for display only, via column config)
    so percentages and counts sort by size, not as text.
    Percentage columns hold 0–100 values and show one
    decimal place with a % sign."""
    direction_line(SORT_TABLE_LINE)
    st.dataframe(table, hide_index=True,
                 use_container_width=True,
                 column_config=sortable_table_config(table))


def sortable_table_config(table: pd.DataFrame) -> dict:
    """Column settings for a sortable table.

    Every column gets a set width (Dec 12, 2026): with no
    widths, a wide table ran past the right edge of the
    page and the right-aligned percentage values sat off
    screen, so the percentage columns looked blank. Widths
    keep every column — percentages included — inside the
    page. Percentage columns hold 0–100 values and show
    one decimal place with a % sign."""
    config = {}
    for col in table.columns:
        name = str(col)
        if not pd.api.types.is_numeric_dtype(table[col]):
            config[col] = st.column_config.TextColumn(
                width=min(190, max(95, len(name) * 9)))
        elif "percentage" in name.lower():
            config[col] = st.column_config.NumberColumn(
                format="%.1f%%", width=132)
        elif "money" in name.lower() or "$" in name:
            config[col] = st.column_config.NumberColumn(
                format="$%,.0f", width=142)
        else:
            config[col] = st.column_config.NumberColumn(
                format="%,d",
                width=min(132, max(80, len(name) * 8)))
    return config


def table_style() -> None:
    """Table CSS that keeps every column fully visible
    (Dec 10 evening, item 27): headings and cells wrap onto
    the next line instead of running off the right edge, the
    table fits the page width, and text stays the one colour.
    Call once above an ``st.table`` (the HTML table — the
    canvas dataframe cannot wrap its headings, which is how
    the fairness columns were truncated)."""
    st.html(
        """<style>
  div[data-testid="stTable"] { overflow-x: auto; }
  div[data-testid="stTable"] table {
    width: 100%; table-layout: auto; color: #31333F; }
  div[data-testid="stTable"] th,
  div[data-testid="stTable"] td {
    white-space: normal !important;
    overflow-wrap: break-word;
    word-break: normal;
    vertical-align: top;
    padding: 6px 10px !important;
    color: #31333F !important;
  }
  div[data-testid="stTable"] th {
    text-align: left; line-height: 1.3; }
</style>""")


def tier_badge(tier: str) -> str:
    """Return an inline HTML pill coloured by risk tier.

    We use inline HTML (and ``unsafe_allow_html=True`` at the render site)
    because Streamlit's built-in widgets don't provide coloured badges.
    """
    color = TIER_COLORS.get(tier, "#607D8B")
    return (
        f"<span style='background:{color};color:white;padding:4px 12px;"
        f"border-radius:12px;font-weight:600;font-size:0.9rem'>{tier}</span>"
    )


def decode_onehot(row: pd.Series, prefix: str) -> str:
    """Reconstruct a categorical value from the one-hot columns for a single row.

    Example: given ``prefix='Department'`` and a row where
    ``Department_Sales == 1``, returns ``'Sales'``. Returns ``'—'`` if nothing
    is set (shouldn't happen for a properly one-hot-encoded frame, but keeps
    the UI robust).
    """
    cols = [c for c in row.index if c.startswith(f"{prefix}_")]
    hit = [c[len(prefix) + 1:] for c in cols if row[c] == 1]
    return hit[0] if hit else "—"


def km_plot(ax, df: pd.DataFrame, group_col: str, label_map: dict | None = None) -> None:
    """Draw Kaplan-Meier survival curves for each level of ``group_col``.

    ``label_map`` supplies human-readable labels for encoded values
    (e.g. ``{0: 'No Overtime', 1: 'Overtime'}``). The 50% reference line marks
    where half the cohort has left, giving a visual anchor for median tenure.
    """
    label_map = label_map or {}
    groups = sorted(df[group_col].dropna().unique())
    for i, g in enumerate(groups):
        sub = df[df[group_col] == g]
        label = f"{label_map.get(g, g)} ({len(sub):,} people)"
        KaplanMeierFitter(label=label).fit(
            sub["SurvivalTime"].to_numpy(),
            event_observed=sub["EventObserved"].to_numpy(),
        ).plot_survival_function(
            ax=ax, color=PALETTE[i % len(PALETTE)], ci_show=True, ci_alpha=0.10
        )
    ax.axhline(0.5, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.set(xlabel="Years here", ylabel="Percentage still here", ylim=(0, 1.05))
    ax.legend(fontsize=8)


# ---------------------------------------------------------------------------
# v9 moving charts: ECharts timelines + rolling headline numbers
#
# The three animated charts (Board trend, Overview department bars,
# Survival curves) are ECharts figures whose year-by-year TIMELINE is
# native to the chart itself (``baseOption.timeline`` with autoPlay +
# loop — see :func:`echarts_timeline`). Two Plotly attempts failed
# live on Streamlit Cloud: a separate component reaching across
# frames to drive the chart was silently blocked (v8), and a
# self-contained Plotly component still never animated and cropped
# its own slider (v8.1). The timeline needs no driver script at
# all — the chart plays itself.
# ---------------------------------------------------------------------------

def js_fn(code: str) -> str:
    """A JavaScript function for an ECharts option value.

    streamlit-echarts 0.4.0 does not convert ``JsCode`` objects —
    option values must be the placeholder-wrapped *string*
    (``JsCode(code).js_code``); the component's frontend unwraps and
    evaluates it. Passing the object itself dies with "Object of
    type JsCode is not JSON serializable" when Streamlit converts
    the component arguments.
    """
    return JsCode(code).js_code


def echarts_timeline(labels, play_interval_ms: int) -> dict:
    """The shared ECharts timeline block for the three moving charts.

    ``labels`` are the step names along the bottom (years for the
    Board/Overview charts, year-marks for Survival). The timeline
    auto-plays and loops at ``play_interval_ms`` per step, opens on
    the *last* step (every chart first appears complete, with its
    verified final values; the timeline cycles on from there), and
    shows no play/previous/next buttons — the chart runs itself, so
    there is nothing to press. The step labels are large and bold so
    "which year am I looking at?" is answerable at a glance.
    """
    labels = [str(label) for label in labels]
    return {
        "axisType": "category",
        "autoPlay": True,
        "loop": True,
        "playInterval": int(play_interval_ms),
        "data": labels,
        "currentIndex": len(labels) - 1,
        "controlStyle": {
            "showPlayBtn": False,
            "showPrevBtn": False,
            "showNextBtn": False,
        },
        "label": {
            "fontSize": 13,
            "fontWeight": "bold",
            # One text colour everywhere (Dec 10 evening);
            # the checkpoint dot keeps the chart blue.
            "color": "#31333F",
        },
        "symbol": "circle",
        "symbolSize": 10,
        "itemStyle": {"color": "#B9CFEF"},
        "checkpointStyle": {
            "color": CHART_ACCENT,
            "borderColor": CHART_ACCENT,
        },
        "lineStyle": {"color": CHART_GRID},
        "left": "3%",
        "right": "3%",
        "bottom": 4,
    }


# ---------------------------------------------------------------------------
# v11: self-sizing ECharts frames for the charts on hidden tabs
#
# streamlit-echarts 0.4.0 sizes its iframe once, when the component
# mounts. The Overview and Survival tabs' content mounts while the
# tab is still hidden, so those two charts measured a collapsed
# container (~130px instead of their full height) and never
# recovered — live, their iframes sat blank even after the tab was
# opened and scrolled into view. (A control change that forced a
# rerun while the tab was visible remounted the component and it
# drew correctly, which pinned the cause on mount-time sizing.)
# ``components.v1.html`` honours its declared height argument
# regardless of tab visibility, so the two hidden-tab charts render
# through :func:`echarts_html` instead: one self-contained document
# with an explicit pixel height, ECharts loaded from CDN, the
# options inlined, and a resize handler. The Board chart sits on
# the default (visible) tab and works as-is — it keeps using
# ``st_echarts`` untouched.
# ---------------------------------------------------------------------------

_ECHARTS_CDN = (
    "https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"
)

# streamlit-echarts wraps every JS function value in this marker
# pair (``JsCode(code).js_code``); its frontend strips the markers
# and evaluates the code between them. The HTML path below performs
# the same substitution itself, in the generated script text.
_JS_PLACEHOLDER = "--x_x--0_0--"
_JS_PLACEHOLDER_RE = re.compile(
    '"' + _JS_PLACEHOLDER + "(.*?)" + _JS_PLACEHOLDER + '"',
    re.DOTALL,
)


def _options_script(options: dict) -> str:
    """The options as JavaScript source for an inline ``<script>``.

    ``json.dumps`` first — the department-bars options are pure JSON,
    and the survival options carry their JS functions as
    placeholder-wrapped strings. Each placeholder string is then
    swapped, in the script text, for the raw function source it
    wraps (JSON-decoded first, so any escaping put the code back
    exactly as written). The result is a JavaScript object literal,
    not JSON: functions sit unquoted where ECharts expects them.
    """
    def _confine(node):
        """Layout guard applied to every chart this helper draws.

        Two live defects (Dec 10 verification) are fixed here, in
        one place, so no chart can reintroduce them:

        * Popups ran off the page edge. ``confine`` alone cannot
          help when the tooltip text is one long unwrapped line
          wider than the chart — the box must also wrap, capped
          at 340px, so confinement has a box that fits.
        * Y-axis titles were clipped on the left ("ercentage…").
          ECharts' ``containLabel`` reserves room for tick labels
          but not for the axis *name*, and a name at the default
          end position extends left past the container edge.
          Names therefore sit centred along their axis (rotated
          on the y-axis) with a gap that clears the tick labels,
          and the grid keeps enough margin outside the labels
          for the name to live in.
        """
        if isinstance(node, dict):
            tooltip = node.get("tooltip")
            if isinstance(tooltip, dict):
                tooltip.setdefault("confine", True)
                tooltip.setdefault(
                    "extraCssText",
                    "max-width:340px;white-space:normal;"
                    "word-break:break-word;")
            for axis_key, rotate, gap in (
                    ("yAxis", 90, 52), ("xAxis", None, 34)):
                axes = node.get(axis_key)
                if isinstance(axes, dict):
                    axes = [axes]
                if isinstance(axes, list):
                    for axis in axes:
                        if isinstance(axis, dict) and axis.get("name"):
                            axis["nameLocation"] = "middle"
                            if rotate is not None:
                                axis["nameRotate"] = rotate
                            axis["nameGap"] = max(
                                gap, int(axis.get("nameGap") or 0))
            grid = node.get("grid")
            if isinstance(grid, dict):
                # Room left of the tick labels for the rotated
                # y-axis name, and below the tick labels for the
                # x-axis name. Percentage margins shrink with
                # the container (the fairness mini-charts are
                # half-width), so the floors are in pixels.
                # The left floor is sized from the name's own
                # geometry (Dec 10 round 2, measured by rendering
                # the charts headlessly): with containLabel the
                # axis line sits at left + tick-label width + ~8,
                # and the rotated name's centre sits nameGap
                # (52) left of the axis line. When tick labels
                # are narrow (the reasons chart's single digits,
                # ~7px) a 44px floor put the name's centre at
                # x=6.7px — its glyphs clipped at the container
                # edge live. 64px puts that centre at ~27px,
                # clear of the edge at any tick-label width.
                if isinstance(node.get("yAxis"), (dict, list)):
                    left = grid.get("left")
                    if not isinstance(left, (int, float)) \
                            or left < 64:
                        grid["left"] = 64
                if isinstance(node.get("xAxis"), (dict, list)):
                    bottom = grid.get("bottom")
                    if not isinstance(bottom, (int, float)) \
                            or bottom < 48:
                        grid["bottom"] = 48
            for value in node.values():
                _confine(value)
        elif isinstance(node, list):
            for value in node:
                _confine(value)
    _confine(options)
    options.setdefault("textStyle", {"color": "#31333F",
                                     "fontSize": 12})
    blob = _json.dumps(options)

    def _unwrap(match: re.Match) -> str:
        return _json.loads(f'"{match.group(1)}"')

    return _JS_PLACEHOLDER_RE.sub(_unwrap, blob)


def echarts_document(options: dict, height_px: int) -> str:
    """One self-contained HTML document drawing a single ECharts
    figure at an explicit pixel height.

    Kept separate from :func:`echarts_html` so the tests can assert
    on the exact document (CDN, height, ``setOption``, resize
    handler, resolved JS functions) without rendering anything.
    """
    height_px = int(height_px)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="{_ECHARTS_CDN}"></script>
<style>
  html, body {{ margin: 0; padding: 0; }}
  #chart {{ width: 100%; height: {height_px}px; }}
</style>
</head>
<body>
<div id="chart"></div>
<script>
  var chart = echarts.init(document.getElementById("chart"));
  chart.setOption({_options_script(options)});
  window.addEventListener("resize", function () {{ chart.resize(); }});
</script>
</body>
</html>"""


def echarts_html(options: dict, height_px: int) -> None:
    """Render an ECharts figure through a self-sizing frame.

    The drop-in replacement for ``st_echarts`` on tabs whose content
    mounts while hidden (see the section note above): the frame's
    height is the declared ``height_px`` whatever the tab's
    visibility, so the chart measures a real container at mount and
    draws immediately. Timeline autoPlay/loop behaviour lives in
    the options themselves and is unchanged.
    """
    components.html(
        echarts_document(options, height_px),
        height=int(height_px),
        scrolling=False,
    )


def echarts_multi_document(charts: list[dict],
                           chart_height_px: int = 300,
                           per_row: int = 3) -> str:
    """One self-contained document holding several small ECharts
    figures side by side (flex rows of ``per_row``).

    ``charts`` is a list of ``{"options": ...}`` dicts. Small
    multiples — the same chart drawn once per group — are how
    the Fairness Audit's calibration panels are built: one
    document (one iframe) per grouping, one mini-chart per group
    value, each with its own hover tooltip and direct labels.
    Kept separate from rendering so the tests can assert on the
    exact document, like :func:`echarts_document`.
    """
    chart_height_px = int(chart_height_px)
    divs, inits = [], []
    for i, chart in enumerate(charts):
        divs.append(
            f'<div id="chart{i}" style="flex:1 1 260px; '
            f'height:{chart_height_px}px;"></div>')
        inits.append(
            f'  var c{i} = echarts.init('
            f'document.getElementById("chart{i}"));\n'
            f'  c{i}.setOption({_options_script(chart["options"])});')
    rows = max(1, -(-len(charts) // int(per_row)))
    total_height = rows * chart_height_px + (rows - 1) * 6
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="{_ECHARTS_CDN}"></script>
<style>
  html, body {{ margin: 0; padding: 0; }}
  #wrap {{ display: flex; flex-wrap: wrap; gap: 6px; }}
</style>
</head>
<body>
<div id="wrap">
{chr(10).join(divs)}
</div>
<script>
{chr(10).join(inits)}
  window.addEventListener("resize", function () {{
    {chr(10).join(f"    c{i}.resize();" for i in range(len(charts)))}
  }});
</script>
</body>
</html>"""


def echarts_multi_html(charts: list[dict],
                       chart_height_px: int = 300,
                       per_row: int = 3) -> None:
    """Render several small ECharts figures as one frame.

    The frame height matches the document's own arithmetic
    (rows of ``per_row`` charts at ``chart_height_px``), so
    nothing is clipped whatever the page's visibility.
    """
    chart_height_px = int(chart_height_px)
    rows = max(1, -(-len(charts) // int(per_row)))
    total_height = rows * chart_height_px + (rows - 1) * 6
    components.html(
        echarts_multi_document(charts, chart_height_px, per_row),
        height=int(total_height),
        scrolling=False,
    )


# ---------------------------------------------------------------------------
# The one card style (AI UI Generation / Chart.js Dashboards
# skills): every card in the app — the rolling headline numbers,
# the ROI projected-impact cards, the Overview summary cards —
# shares this frame: white paper, the app's hairline border,
# 12px corners, the same padding. A card title is 0.95rem bold
# ink; the body is the app's body size and line height.
# ---------------------------------------------------------------------------

CARD_BORDER = "1px solid #C9D4E4"
CARD_RADIUS = "12px"
CARD_PADDING = "10px 14px"
CARD_BACKGROUND = "#FFFFFF"
CARD_INK = "#10243E"
CARD_TEXT = "#31333F"


def info_card(title: str, body_html: str) -> None:
    """A titled text card in the app's one card style.

    ``body_html`` is HTML (the caller converts any markdown it
    carries); ``title`` is plain text and is escaped here. Used
    for the Overview page's four headline-findings cards, so
    they read as the same objects as the number cards above
    them instead of loose paragraphs.
    """
    st.html(
        f"""<style>
  .wi-card {{ font-family: "Source Sans Pro", sans-serif;
              color: {CARD_TEXT}; background: {CARD_BACKGROUND};
              border: {CARD_BORDER}; border-radius: {CARD_RADIUS};
              padding: {CARD_PADDING}; }}
  .wi-card-title {{ font-size: 0.95rem; font-weight: 700;
                    color: {CARD_INK}; margin-bottom: 6px; }}
  .wi-card-body {{ font-size: 0.95rem; line-height: 1.5; }}
</style>
<div class="wi-card">
  <div class="wi-card-title">{_html.escape(title)}</div>
  <div class="wi-card-body">{body_html}</div>
</div>"""
    )


def noticed_html(bullets: list[str]) -> str:
    """The "What the system noticed" box as HTML.

    One recognisable callout (the pattern Melissa pointed at in
    the sister app): a pale-blue wash with a strong left rule,
    a bold title, and the bullets as a real list — real text,
    never colour-alone. ``bullets`` are markdown-flavoured
    strings (``**bold**`` spans); they are escaped, then the
    bold spans become <strong>, exactly like the summary cards.
    Kept separate from rendering so the tests can assert on the
    exact HTML.
    """
    items = ""
    for bullet in bullets:
        text = _html.escape(str(bullet))
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        items += f"<li>{text}</li>"
    return f"""<style>
  .wi-noticed {{ font-family: "Source Sans Pro", sans-serif;
                color: {CARD_TEXT}; background: #EFF4FB;
                border: {CARD_BORDER}; border-left: 6px solid #1F6FD6;
                border-radius: {CARD_RADIUS};
                padding: {CARD_PADDING}; margin: 4px 0 8px 0; }}
  .wi-noticed-title {{ font-size: 1.02rem; font-weight: 700;
                       color: {CARD_INK}; margin-bottom: 4px; }}
  .wi-noticed ul {{ margin: 0; padding-left: 1.15rem; }}
  .wi-noticed li {{ margin-bottom: 2px; line-height: 1.45; }}
  .wi-noticed-seq {{ animation: wiNoticedIn .24s cubic-bezier(0.23, 1, 0.32, 1) .32s both; }}
  @keyframes wiNoticedIn {{ from {{ opacity: 0; transform: translateY(6px); }}
                           to {{ opacity: 1; transform: none; }} }}
  @media (prefers-reduced-motion: reduce) {{
    .wi-noticed-seq {{ animation: wiNoticedFade .2s ease .32s both; }}
  }}
  @keyframes wiNoticedFade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
</style>
<script>
(function () {{
  // Last step of the Overview's first-view sequence (hero,
  // then the KPI count-ups, then this box): the hero's script
  // sets the session flag; this box animates only while the
  // flag was freshly set on this render — checked by seeing
  // the hero strip carrying its sequence class. On any later
  // rerun the box is static.
  try {{
    var hero = document.getElementById("wi-hero");
    if (hero && hero.classList.contains("wi-hero-seq")) {{
      document.getElementById("wi-noticed")
        .classList.add("wi-noticed-seq");
    }}
  }} catch (e) {{ /* the box simply shows */ }}
}})();
</script>
<div class="wi-noticed" id="wi-noticed">
  <div class="wi-noticed-title">What the system noticed</div>
  <ul>{items}</ul>
</div>"""


def noticed_box(bullets: list[str]) -> None:
    """Render the "What the system noticed" box (see
    :func:`noticed_html`). A page with nothing to say shows no
    box at all rather than filler."""
    bullets = [b for b in bullets if b]
    if not bullets:
        return
    st.html(noticed_html(bullets), unsafe_allow_javascript=True)


_COUNT_UP_MS = 1600
_COUNT_UP_DELAY_MS = 250
_COUNT_UP_STAGGER_MS = 70

# Count-up value sizing (v12): the four Board/Overview cards sit in
# quarter-width columns (~250-260px at desktop widths), and the
# longest final string, "$23,801,964", is 11 glyphs. Width math:
# Source Sans Pro semibold advances — digits and "$" are tabular at
# 0.600em, "," is 0.278em — give 9 x 0.600 + 2 x 0.278 = 5.96em;
# letter-spacing -0.02em over 11 glyphs takes off ~0.22em, leaving
# ~5.74em, i.e. ~207px at 36px and ~229px at 40px. A conservative
# cross-check with DejaVu Sans Bold (wider digits, 0.636em, and a
# heavier weight than the live semibold) measures ~245px at 36px —
# inside the column — but ~272px at 40px, which is NOT. So the cap
# is 36px, not 40px: clamp(24px, 2.4vw, 36px). The 2.4vw term
# shrinks the value on narrower windows (30.7px at a 1280px
# viewport, the 24px floor below ~1000px, where the string is
# ~138px and fits any realistic column). Mid-roll values are
# shorter than the final string, so the final state is the binding
# case. The value is nowrap + block + width 100% and sized to fit
# whole — never overflow:hidden, which could cut digits off.

# Each card needs its own element id: since v9 the cards are inlined
# into the app's main document (``st.html``), not sealed one-per-
# iframe as the v8 components were, so ids must never repeat on a
# page. A process-wide counter keeps them unique within every render.
_count_up_ids = itertools.count()

_COUNT_UP_FORMATS = {
    "money": lambda v: f"${v:,.0f}",
    "int": lambda v: f"{v:,.0f}",
    "pct": lambda v: f"{v:.1f}%",
    "yrs": lambda v: f"{v:.1f} yrs",
}

_COUNT_UP_JS_FORMAT = {
    "money": "return '$' + Math.round(v).toLocaleString('en-US');",
    "int": "return Math.round(v).toLocaleString('en-US');",
    "pct": "return v.toFixed(1) + '%';",
    "yrs": "return v.toFixed(1) + ' yrs';",
}


def _count_up_html(label: str, target: float, kind: str,
                   sub: str | None = None,
                   element_id: str | None = None) -> str:
    """The rolling-number card's HTML (see :func:`count_up_metric`).

    The final formatted value is in the markup from the start, so
    the card is correct with no JavaScript at all — and it is the
    exact string the count-up lands on. When motion is allowed, the
    script restarts the number at zero and eases it up to that same
    string. ``element_id`` defaults to a fresh unique id (the cards
    share the app's main document, so no two may reuse an id).
    """
    if element_id is None:
        element_id = f"wi-value-{next(_count_up_ids)}"
    final = _COUNT_UP_FORMATS[kind](float(target))
    sub_html = (
        f"<div class='wi-sub'>{_html.escape(sub)}</div>" if sub else ""
    )
    return f"""<style>
  .wi-metric {{ font-family: "Source Sans Pro", sans-serif; color: #31333F;
               border: 1px solid #C9D4E4; border-radius: 12px;
               background: #FFFFFF; padding: 12px 14px; }}
  .wi-label {{ font-size: 0.875rem; color: #31333F;
              line-height: 1.35; min-height: 2.7em;
              margin-bottom: 0.25rem; }}
  .wi-value {{ display: block; width: 100%; white-space: nowrap;
              font-size: clamp(24px, 2.4vw, 36px); font-weight: 600;
              letter-spacing: -0.02em; line-height: 1.15; }}
  .wi-sub {{ font-size: 0.875rem; color: #31333F;
            margin-top: 0.15rem; }}
</style>
<div class="wi-metric">
  <div class="wi-label">{_html.escape(label)}</div>
  <div class="wi-value" id="{element_id}">{final}</div>
  {sub_html}
</div>
<script>
(function () {{
  "use strict";
  try {{
    if (window.matchMedia &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches) {{
      return;  // final value is already on screen
    }}
    var TARGET = {float(target)!r};
    var FINAL = {_json.dumps(final)};
    var DURATION = {_COUNT_UP_MS};
    var el = document.getElementById({_json.dumps(element_id)});
    if (!el) return;
    // Animate-skill interruption rule: a headline number rolls
    // ONCE per session. Streamlit reruns (an upload, a widget
    // interaction, a company switch back and forth) re-emit this
    // script; without the guard the number would restart from
    // zero every time, which reads as flicker, not information.
    // The roll is keyed by the card's label + final value, so a
    // genuinely new figure (an uploaded file's numbers) still
    // rolls once, while the same figure never rolls twice.
    var KEY = "wi-countup|" + {_json.dumps(label)} + "|" + FINAL;
    try {{
      if (window.sessionStorage &&
          window.sessionStorage.getItem(KEY)) {{ return; }}
      if (window.sessionStorage) {{
        window.sessionStorage.setItem(KEY, "1");
      }}
    }} catch (e2) {{ /* no storage: roll anyway */ }}
    // Imperative-sequence stagger (Motion Advanced): cards on
    // the same page roll in turn, ~70 ms apart, in render order
    // — one short sequence, not four numbers shouting at once.
    var seq = window.__wiCountUpSeq || 0;
    window.__wiCountUpSeq = seq + 1;
    var START_DELAY = {_COUNT_UP_DELAY_MS} + seq * {_COUNT_UP_STAGGER_MS};
    function fmt(v) {{ {_COUNT_UP_JS_FORMAT[kind]} }}
    var t0 = null;
    function tick(now) {{
      if (t0 === null) t0 = now;
      var t = Math.min((now - t0) / DURATION, 1);
      var eased = 1 - Math.pow(1 - t, 3);  // ease-out: fast, then settles
      if (t >= 1) {{ el.textContent = FINAL; return; }}
      el.textContent = fmt(TARGET * eased);
      requestAnimationFrame(tick);
    }}
    // A short beat first, then roll — the pause makes the start of
    // the roll (and the roll itself) easier to catch.
    setTimeout(function () {{ requestAnimationFrame(tick); }},
               START_DELAY);
  }} catch (e) {{ /* the final value in the markup stays */ }}
}})();
</script>"""


def count_up_metric(label: str, target: float, kind: str,
                    sub: str | None = None) -> None:
    """A headline number that rolls up from zero, like the website's.

    A drop-in replacement for ``st.metric`` for the few numbers that
    headline a page (the Overview page's top row, the People who left and why people might leave KPI row): same
    label, same value, same small sub-line — but after a short beat
    (250 ms) the value counts up over 1.6 seconds with an ease-out and
    lands exactly on the formatted target. ``kind`` is one of
    ``"money"`` ($ + commas), ``"int"`` (commas), ``"pct"`` (1 decimal
    + %) or ``"yrs"`` (1 decimal + " yrs"). Visitors who prefer
    reduced motion — and anyone without JavaScript — simply see the
    final value.

    Since v9 the card is inlined into the app's main document with
    ``st.html(..., unsafe_allow_javascript=True)`` (Streamlit 1.68
    supports the flag): the v8 version lived in its own
    ``components.v1`` iframe, one more sealed box between the script
    and the page. Inline, the script and its number share one
    document and the roll starts when the page itself renders.
    """
    st.html(
        _count_up_html(label, target, kind, sub),
        unsafe_allow_javascript=True,
    )
