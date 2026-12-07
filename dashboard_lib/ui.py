"""Shared UI primitives: coloured risk badges, one-hot decoding, the Kaplan-
Meier plotting helper, and the persistent sidebar with a plain-English glossary.

The sidebar is rendered once from the entry point so it stays visible across
tab switches (Streamlit's sidebar is global — rendering it from inside a tab
would make it disappear when the user navigates away).
"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from lifelines import KaplanMeierFitter

from .config import (
    CHART_ACCENT,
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
        "Each employee's group — High, Moderate, or Low Risk — comes from "
        "the **fair Cox model** (the model that predicts *when* someone "
        "will leave). \"Fair\" means it was built *without* using gender "
        "or age. It gives each person a chance of leaving within 1 year, "
        "and the group depends on how high that chance is. A different "
        "model, the **LASSO model** (the one that predicts *who* will "
        "leave), is used only to work out the reasons behind a person's "
        "risk and to suggest actions.\n\n"
        f"- **High Risk** — chance of leaving within 1 year "
        f"**above {_HIGH_PCT}%**\n"
        f"- **Moderate Risk** — chance of leaving within 1 year "
        f"**above {_MOD_PCT}% up to {_HIGH_PCT}%**\n"
        f"- **Low Risk** — chance of leaving within 1 year "
        f"**at or below {_MOD_PCT}%**"
    )


def tier_threshold_rows() -> list[tuple[str, str]]:
    """Return ``(tier, threshold_text)`` pairs, in High → Low order.

    Used by the Overview tab to build a side-by-side reference table that
    pairs each tier with its actual headcount. Kept separate from
    ``tier_thresholds_markdown`` because tables and prose need slightly
    different phrasings of the same cut-off.
    """
    return [
        ("High Risk", f"> {_HIGH_PCT}%"),
        ("Moderate Risk", f"> {_MOD_PCT}% and ≤ {_HIGH_PCT}%"),
        ("Low Risk", f"≤ {_MOD_PCT}%"),
    ]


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
        label = f"{label_map.get(g, g)} (n={len(sub)})"
        KaplanMeierFitter(label=label).fit(
            sub["SurvivalTime"].to_numpy(),
            event_observed=sub["EventObserved"].to_numpy(),
        ).plot_survival_function(
            ax=ax, color=PALETTE[i % len(PALETTE)], ci_show=True, ci_alpha=0.10
        )
    ax.axhline(0.5, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.set(xlabel="Years at Company", ylabel="Share still at the company", ylim=(0, 1.05))
    ax.legend(fontsize=8)


# Layout room the animated figures must reserve: a tall top margin for the
# big per-frame label (see ``frame_annotation``) and a deep bottom margin
# for the axis labels plus the Play/Pause buttons and slider, which now
# live *below* the plot area instead of on top of it.
ANIMATION_TOP_MARGIN = 88
ANIMATION_BOTTOM_MARGIN = 190

# Pixel budget below the plot area, top to bottom: axis tick labels and
# title, a gap, the Play/Pause buttons, the slider's current-value readout,
# then the slider track and its step labels. The controls helper turns
# these into paper-coordinate offsets for a given plot height.
_AXIS_PX = 50
_BUTTONS_PX = 38
_READOUT_PX = 30


def frame_annotation(text: str) -> dict:
    """The big per-frame label for an animated chart (e.g. the year).

    Sits in the top margin, above the plot, in the accent colour at a
    size nobody can miss — it answers "which year am I looking at?"
    without squinting at the slider. Each animation frame carries its
    own copy with its own text; the figure's base layout carries the
    final frame's, matching the data the chart opens on.
    """
    return {
        "x": 0.0, "y": 1.04, "xref": "paper", "yref": "paper",
        "xanchor": "left", "yanchor": "bottom",
        "text": text, "showarrow": False,
        "font": {"size": 30, "color": CHART_ACCENT},
    }


def plotly_animation_controls(frame_names, step_labels=None, prefix="",
                              suffix="", frame_ms: int = 700,
                              transition_ms: int = 450,
                              plot_height: int | None = None):
    """Play/Pause buttons + a slider for an animated Plotly figure.

    Returns ``(updatemenus, sliders)`` layout fragments with one slider
    step per frame. The slider starts on the *last* frame, so the chart
    first appears complete (and prints sensibly); pressing Play replays
    the build-up from the first frame. Shared by the Board View trend,
    the Overview department chart, and the Survival Curves tab so the
    controls behave identically everywhere.

    Both controls sit *below* the plot area (negative paper y) so they
    can never cover the chart or its labels; ``plot_height`` (the plot
    area's height in pixels) converts the pixel budget above into paper
    offsets that clear the axis labels at any figure size. Frame
    transitions are eased over ``transition_ms`` so bars and lines
    visibly grow instead of jumping between frames. The slider's
    current-value readout is large and accent-coloured so the year (or
    time reached) is readable at the slider too.
    """
    labels = list(step_labels) if step_labels is not None else list(frame_names)
    if plot_height:
        buttons_y = -(_AXIS_PX + 8) / plot_height
        slider_y = -(_AXIS_PX + 8 + _BUTTONS_PX + _READOUT_PX) / plot_height
    else:
        buttons_y, slider_y = -0.18, -0.42
    updatemenus = [{
        "type": "buttons", "direction": "left", "showactive": False,
        "x": 0.0, "y": buttons_y, "xanchor": "left", "yanchor": "top",
        "buttons": [
            {"label": "▶ Play", "method": "animate",
             "args": [None, {"frame": {"duration": frame_ms, "redraw": True},
                             "transition": {"duration": transition_ms,
                                            "easing": "cubic-in-out"},
                             "fromcurrent": True, "mode": "immediate"}]},
            {"label": "⏸ Pause", "method": "animate",
             "args": [[None], {"frame": {"duration": 0, "redraw": False},
                               "transition": {"duration": 0},
                               "mode": "immediate"}]},
        ],
    }]
    sliders = [{
        "active": len(frame_names) - 1,
        "x": 0.0, "y": slider_y, "len": 0.95,
        "xanchor": "left", "yanchor": "top",
        "currentvalue": {"prefix": prefix, "suffix": suffix, "visible": True,
                         "xanchor": "left",
                         "font": {"size": 17, "color": CHART_ACCENT}},
        "transition": {"duration": transition_ms, "easing": "cubic-in-out"},
        "steps": [
            {"label": str(label), "method": "animate",
             "args": [[name], {"frame": {"duration": 300, "redraw": True},
                               "transition": {"duration": 0},
                               "mode": "immediate"}]}
            for name, label in zip(frame_names, labels)
        ],
    }]
    return updatemenus, sliders


# Glossary content kept as a module-level constant so the sidebar function
# stays compact. Terms are phrased for an HR/business reader, not a statistician.
# The threshold sentence is interpolated from the config constants so it never
# drifts from the actual cut-offs the notebook applies to ``risk_scores.parquet``.
_GLOSSARY = f"""
**Attrition** — an employee leaves the company.

**Flight risk / risk group** — how likely someone is to leave in the next
year, as estimated by the fair Cox model (see below). *High Risk* means a
chance of **> {_HIGH_PCT}%**, *Moderate Risk* **> {_MOD_PCT}% up to
{_HIGH_PCT}%**, *Low Risk* **≤ {_MOD_PCT}%**.

**Cox model (full name: Cox Proportional Hazards)** — the model that
estimates *when* each employee is likely to leave, not just whether.

**Kaplan-Meier curve** — a chart showing the share of employees still at the
company as time passes. A line that drops faster means that group leaves
sooner.

**Log-rank test** — a check that asks: "is the gap between two of those
lines real, or could it just be chance?" *p < 0.05* means the gap is
unlikely to be chance.

**SHAP** — the explainer. For each employee it shows how much each fact
about them (pay, overtime, and so on) pushed their risk up or down. For
example, a positive SHAP value for *OverTime* means overtime is pushing
this employee toward leaving.

**C-index** — how well the model puts employees in the right order, from
most likely to least likely to leave. 0.5 = no better than guessing,
1.0 = perfect. Above 0.70 is useful.

**Calibration** — do the model's numbers match reality? When it says
"30% chance," do about 30% of those employees actually leave? If yes,
it is well calibrated.

**Disparity ratio** — the highest group's average predicted risk divided
by the lowest group's. Above 1.25 is the usual warning sign for unfairness.

**Fair model** — the Cox model built *without* using gender or age. We
still check it for bias, because other facts (pay, job level) are linked
to things like gender and age and can carry the same patterns in quietly.
"""


def render_sidebar(tenant: dict, access_note: str | None = None) -> None:
    """Render the persistent sidebar: About + glossary + footer caption.

    Kept deliberately short — the glossary lives inside an expander so the
    default view is not overwhelming. ``tenant`` is the active company's
    metadata (name, headcount, department count) so the About text always
    describes the company whose data is on screen. ``access_note``, when
    given, is a short line about who is viewing (demo mode / signed-in
    identity and role) rendered above the About text.
    """
    with st.sidebar:
        if access_note:
            st.markdown(access_note)
            st.divider()
        st.markdown("### About this dashboard")
        st.markdown(
            "A tool that predicts which employees are at risk of leaving, "
            "explains *why* in plain reasons, suggests what to do about it, "
            "checks the model treats every group fairly, and works out "
            "whether acting is worth the money."
        )
        st.markdown(
            f"**Data:** {int(tenant.get('employees', 0)):,} employees of "
            f"{tenant['name']}, a fictional "
            "example company invented for this demo — every employee is "
            "made up, generated to behave like a real workforce across "
            f"{int(tenant.get('n_departments', 0))} departments. No real "
            "individuals are involved."
        )
        with st.expander("Glossary — plain English"):
            st.markdown(_GLOSSARY)
        st.caption(
            "A live demo built with Streamlit. Every number comes from "
            "models trained in advance on the dataset above — the app "
            "loads those saved results, it does not learn as you click."
        )
