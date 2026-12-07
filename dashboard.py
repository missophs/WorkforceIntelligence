"""Workforce Intelligence dashboard — entry point.

Run from the repo root::

    streamlit run dashboard.py

The actual UI code lives in the ``dashboard_lib`` package so each tab stays
small and easy to navigate:

    dashboard_lib/
        config.py          — colour palette, artifact path, fairness thresholds
        artifacts.py       — cached loaders for pickled models and frames
        ui.py              — shared UI helpers and the persistent sidebar
        features.py        — the build pipeline's feature engineering,
                             shared by the offline build and the
                             Best-Fix Finder so they can never drift
        recommendations.py — rule-based retention action engine
        exit_story.py      — per-employee narrative (pressures vs
                             anchors, peer context) for Risk Explorer
        best_fix.py        — Best-Fix Finder: re-scores the selected
                             employee under four single changes
        board.py           — "Board View" tab
        overview.py        — "Overview" tab
        risk_explorer.py   — "Risk Explorer" tab
        survival.py        — "Survival Curves" tab
        fairness.py        — "Fairness Audit" tab
        pay_equity.py      — "Pay & Equity" tab
        hiring.py          — "Hiring Funnel" tab
        roi.py             — "ROI Calculator" tab

This entry point only wires things together — no business logic lives here.
"""
from __future__ import annotations

import streamlit as st

from dashboard_lib.artifacts import load_frames, load_models
from dashboard_lib.board import render_board_view
from dashboard_lib.fairness import render_fairness_audit
from dashboard_lib.hiring import render_hiring_funnel
from dashboard_lib.overview import render_overview
from dashboard_lib.pay_equity import render_pay_equity
from dashboard_lib.risk_explorer import render_risk_explorer
from dashboard_lib.roi import render_roi_calculator
from dashboard_lib.survival import render_survival_curves
from dashboard_lib.ui import render_sidebar


# Streamlit page configuration must be called *before* any other Streamlit
# command, which is why it lives here at module scope.
st.set_page_config(
    page_title="Workforce Intelligence",
    page_icon="📊",
    layout="wide",
)


def _render_intro() -> None:
    """Demonstration intro box — rendered inside the Board View tab.

    Frames this replication for visitors without claiming the original
    research or model development as new work.
    """
    st.info(
        "**A demonstration of AI in HR — presented by Melissa Weiss, "
        "Principal HR Consultant.**\n\n"
        "This live dashboard shows, in practical terms, what modern people "
        "analytics can do: predict who is likely to leave, explain that "
        "risk for an individual employee in plain reasons (the explainer "
        "is called SHAP), show *when* someone is likely to leave, and "
        "check the model treats every group fairly — before any action "
        "is taken.\n\n"
        "Explore the eight tabs at the top of this page: **Board View** "
        "for the one-page summary for the top of the company — what "
        "leaving costs, what is coming next, and whether the company "
        "is losing its best people — **Overview** "
        "for the big picture, "
        "**Risk Explorer** for one employee at a time and the reasons "
        "behind their risk, **Survival Curves** for *when* people leave, "
        "**Fairness Audit** for the check that the model is fair, "
        "**Pay & Equity** for where pay sits against the pay bands, "
        "**Hiring Funnel** for how hiring works — who applies, who is "
        "hired, and how long it takes — and "
        "**ROI Calculator** for what it costs to act — and what it saves.\n\n"
        "*Demonstration / replication of the open-source (MIT-licensed) "
        "Workforce Intelligence project. The company in this demo — "
        "Meridian Group, with 2,500 employees across 20 departments — is "
        "fictional: every employee is made up for this demonstration, "
        "generated to behave like a real workforce, and the models were "
        "trained on that made-up data. No real people are involved, and "
        "no performance metrics beyond those shown in the app are claimed.*"
    )


def _render_start_here() -> None:
    """'Start here' guide box — rendered inside the Board View tab.

    Visible by default, directly under the intro, so a first-time
    visitor knows what to click, in what order.
    """
    st.info(
        "**Start here — how to use this dashboard**\n\n"
        "Use the eight tabs at the top of this page, in order. You are "
        "on **Board View** now:\n\n"
        "1. **Board View** — the one-page summary for the top of the "
        "company: what people leaving costs, what is coming in the "
        "next 12 months, whether the company is losing its best "
        "people, the trend over the last five years, and three "
        "watch-outs picked automatically from the data. Just read "
        "it — the app even writes the summary paragraph for you.\n\n"
        "2. **Overview** — read the headline findings box first, then the "
        "four numbers at the top. Scroll down to see which departments "
        "and jobs lose the most people, how many leavers went early, "
        "and what drives people to leave overall.\n\n"
        "3. **Risk Explorer** — look at one employee at a time. First use "
        "the filters in the **left sidebar**: *Risk tier* (High, Moderate, "
        "or Low), *Department* (you can pick one or more — this "
        "fictional company has 20 departments, from Engineering and "
        "Sales & Business Development to Legal & Compliance and "
        "Health, Safety & Environment), *Gender (women / men)*, "
        "*Age group*, "
        "*Overtime*, *Years at company*, and "
        "the sort order. Then pick a person from the **Select an "
        "employee** list in the main area to see why they are at risk "
        "and what to do about it — and, at the bottom, their Exit "
        "Story and the Best-Fix Finder, which tests four single "
        "changes (pay, benefits, overtime, promotion) and shows which "
        "one the model says would help most.\n\n"
        "4. **Survival Curves** — use the **Split people by** list to "
        "compare groups (for example, people who work overtime vs. "
        "people who don't) and see *when* each group tends to leave.\n\n"
        "5. **Fairness Audit** — nothing to click here. Just read the "
        "tables: they check that the model does not treat any group "
        "unfairly.\n\n"
        "6. **Pay & Equity** — also just reading: where pay sits "
        "against the pay bands (the compa-ratio), by department and "
        "for women and men — and, at the bottom, what it would cost "
        "to lift everyone to the middle of their band.\n\n"
        "7. **Hiring Funnel** — how hiring works: follow candidates "
        "from applying to being hired, see which sources send the "
        "people who get hired, and how long filling a job takes.\n\n"
        "8. **ROI Calculator** — pick the risk groups to act on, then "
        "move the sliders: how well the help works, what it costs per "
        "person, and what it costs to replace someone who leaves. The "
        "money result updates as you move them."
    )


def main() -> None:
    """Wire the title, sidebar + eight tabs together.

    The tab bar comes straight after the title and caption, at the very
    top of the page, so visitors can see where to click without
    scrolling. The intro and "Start here" boxes live inside the
    Board View tab (the tab shown first), before the board content.
    """
    st.title("Workforce Intelligence")
    st.caption(
        "Who is likely to leave, why, and when — and what it is worth "
        "doing about it. Built on a fictional example company — "
        "Meridian Group, 2,500 made-up employees in 20 departments. "
        "No real people."
    )

    # The sidebar is global across tabs, so it's rendered once here.
    render_sidebar()

    # Cached loaders — heavy work runs at most once per session.
    frames = load_frames()
    models = load_models()

    (
        board_tab,
        overview_tab,
        risk_tab,
        survival_tab,
        fairness_tab,
        pay_tab,
        hiring_tab,
        roi_tab,
    ) = st.tabs(
        [
            "Board View",
            "Overview",
            "Risk Explorer",
            "Survival Curves",
            "Fairness Audit",
            "Pay & Equity",
            "Hiring Funnel",
            "ROI Calculator",
        ]
    )
    with board_tab:
        _render_intro()
        _render_start_here()
        render_board_view(frames)
    with overview_tab:
        render_overview(frames, models)
    with risk_tab:
        render_risk_explorer(frames, models)
    with survival_tab:
        render_survival_curves(frames)
    with fairness_tab:
        render_fairness_audit(frames)
    with pay_tab:
        render_pay_equity(frames)
    with hiring_tab:
        render_hiring_funnel(frames)
    with roi_tab:
        render_roi_calculator(frames)


if __name__ == "__main__":
    main()
