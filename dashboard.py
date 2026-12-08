"""Workforce Intelligence dashboard — entry point.

Run from the repo root::

    streamlit run dashboard.py

The actual UI code lives in the ``dashboard_lib`` package so each tab stays
small and easy to navigate:

    dashboard_lib/
        config.py          — colour palette, artifact paths, fairness thresholds
        tenancy.py         — tenant registry, role → tab map, user mapping
                             (pure logic for multi-tenancy + OAuth access)
        artifacts.py       — cached per-tenant loaders for models and frames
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
        ask.py             — "Ask the Data" tab: a deterministic
                             chat (no language model, no API key)
                             answering questions from the same data
                             paths the other tabs use

This entry point wires things together: it resolves *who is viewing*
(demo mode, or the OAuth sign-in once ``[auth]`` secrets are
configured — see ``dashboard_lib.tenancy``), *which company* they may
see, and *which tabs their role allows*, then renders exactly those
tabs for that tenant's sealed artifact folder. No business logic
lives here.
"""
from __future__ import annotations

import streamlit as st

from dashboard_lib.artifacts import load_frames, load_models, load_tenant_meta
from dashboard_lib.ask import render_ask_the_data
from dashboard_lib.board import render_board_view
from dashboard_lib.fairness import render_fairness_audit
from dashboard_lib.hiring import render_hiring_funnel
from dashboard_lib.overview import render_overview
from dashboard_lib.pay_equity import render_pay_equity
from dashboard_lib.risk_explorer import render_risk_explorer
from dashboard_lib.roi import render_roi_calculator
from dashboard_lib.survival import render_survival_curves
from dashboard_lib.tenancy import (
    ROLE_LABELS,
    ROLES,
    TAB_LABELS,
    TENANTS,
    resolve_access,
    tabs_for_role,
    tenant_by_id,
)
from dashboard_lib.ui import render_sidebar


# Streamlit page configuration must be called *before* any other Streamlit
# command, which is why it lives here at module scope.
st.set_page_config(
    page_title="Workforce Intelligence",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Auth state — the thin Streamlit glue around tenancy.resolve_access.
# The mapping rules themselves are pure functions in tenancy.py; this
# section only reads st.secrets / st.user and passes plain values in.
# ---------------------------------------------------------------------------

def _auth_configured() -> bool:
    """True when ``[auth]`` secrets exist (login switched on).

    ``st.secrets`` raises when no secrets are configured at all, so
    any failure simply means "not configured" — demo mode.
    """
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def _sign_in_state() -> tuple[bool, str | None]:
    """(logged_in, email) for the current visitor, defensively read.

    Only called when auth is configured. Any error reading ``st.user``
    is treated as "not signed in" — the visitor then gets the login
    screen rather than a crash or, worse, data.
    """
    try:
        user = st.user
        if user is None or not bool(getattr(user, "is_logged_in", False)):
            return False, None
        return True, getattr(user, "email", None)
    except Exception:
        return False, None


def _render_login_screen() -> None:
    """Login wall: shown instead of any data when login is on."""
    st.title("Workforce Intelligence")
    st.info(
        "**This dashboard is private.** Please log in to see your "
        "company's pages. You will be sent to the sign-in provider "
        "and brought straight back here."
    )
    if hasattr(st, "login"):
        st.button("Log in", on_click=st.login)
    else:
        st.error(
            "Sign-in is configured but this Streamlit version has no "
            "login support. Please contact the app owner."
        )
    st.stop()


def _render_unmapped_screen(email: str | None) -> None:
    """Holding screen for a signed-in account with no company assigned."""
    st.title("Workforce Intelligence")
    st.warning(
        "**No company is assigned to this account yet.**\n\n"
        f"You are signed in as **{email or 'an unknown account'}**, "
        "but that account has not been linked to a company in this "
        "dashboard, so there is nothing to show. If this is a mistake, "
        "ask the person who sent you this link to add your account."
    )
    if hasattr(st, "logout"):
        st.button("Log out", on_click=st.logout)
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar access controls (demo pickers / tenant switcher / identity)
# ---------------------------------------------------------------------------

def _sidebar_demo_pickers() -> tuple[str, str]:
    """Demo-mode Company + Role pickers. Returns (tenant_id, role)."""
    with st.sidebar:
        st.markdown("### Demo mode — login is not switched on yet")
        st.caption(
            "Pick a company and a viewpoint to explore the demo. When "
            "login is switched on, these pickers disappear and each "
            "signed-in person sees only their own company, in the "
            "view their role allows."
        )
        tenant_id = st.selectbox(
            "Company",
            options=[t["id"] for t in TENANTS],
            format_func=lambda tid: tenant_by_id(tid)["name"],
            index=0,
            key="demo_tenant",
        )
        role = st.selectbox(
            "Role",
            options=ROLES,
            format_func=lambda r: ROLE_LABELS[r],
            index=ROLES.index("hr"),
            key="demo_role",
        )
    return str(tenant_id), str(role)


def _sidebar_granted_controls(access) -> str:
    """Identity block (+ logout) and, for switchers, the tenant picker.

    Returns the active tenant id.
    """
    with st.sidebar:
        st.markdown(f"**Signed in as** {access.email}")
        st.markdown(f"**View:** {ROLE_LABELS[access.role]}")
        if hasattr(st, "logout"):
            st.button("Log out", on_click=st.logout)
        if access.can_switch:
            st.divider()
            tenant_id = st.selectbox(
                "Company",
                options=list(access.tenants),
                format_func=lambda tid: tenant_by_id(tid)["name"],
                index=list(access.tenants).index(access.default_tenant),
                key="tenant_picker",
            )
            return str(tenant_id)
    return access.default_tenant


# ---------------------------------------------------------------------------
# Intro + "Start here" guide (inside the Board View tab)
# ---------------------------------------------------------------------------

_TAB_BLURBS = {
    "board": (
        "for the one-page summary for the top of the company — what "
        "leaving costs, what is coming next, and whether the company "
        "is losing its best people"
    ),
    "overview": "for the big picture",
    "risk": "for one employee at a time and the reasons behind their risk",
    "survival": "for *when* people leave",
    "fairness": "for the check that the model is fair",
    "pay_equity": "for where pay sits against the pay bands",
    "hiring": (
        "for how hiring works — who applies, who is hired, and how "
        "long it takes"
    ),
    "roi": "for what it costs to act — and what it saves",
    "ask": (
        "for asking questions about this company's numbers in "
        "plain words — the app answers from the same figures on "
        "these pages"
    ),
}

_COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                6: "six", 7: "seven", 8: "eight", 9: "nine"}


def _render_intro(meta: dict, visible: list[str]) -> None:
    """Demonstration intro box — rendered inside the Board View tab.

    Frames this replication for visitors without claiming the original
    research or model development as new work. The tab list reflects
    the tabs this visitor's role can actually see.
    """
    parts = [
        f"**{TAB_LABELS[key]}** {_TAB_BLURBS[key]}" for key in visible
    ]
    if len(parts) > 1:
        tab_list = ", ".join(parts[:-1]) + f" — and {parts[-1]}"
        explore = (
            f"Explore the {_COUNT_WORDS[len(parts)]} tabs at the top "
            f"of this page: {tab_list}."
        )
    else:
        explore = (
            f"The tab at the top of this page is {parts[0]}."
        )
    st.info(
        "**A demonstration of AI in HR — presented by Melissa Weiss, "
        "Principal HR Consultant.**\n\n"
        "This live dashboard shows, in practical terms, what modern people "
        "analytics can do: predict who is likely to leave, explain that "
        "risk for an individual employee in plain reasons (the explainer "
        "is called SHAP), show *when* someone is likely to leave, and "
        "check the model treats every group fairly — before any action "
        f"is taken.\n\n{explore}\n\n"
        "*Demonstration / replication of the open-source (MIT-licensed) "
        "Workforce Intelligence project. The company in this demo — "
        f"{meta['name']}, with {int(meta['employees']):,} employees "
        f"across {int(meta['n_departments'])} departments — is "
        "fictional: every employee is made up for this demonstration, "
        "generated to behave like a real workforce, and the models were "
        "trained on that made-up data. No real people are involved, and "
        "no performance metrics beyond those shown in the app are claimed.*"
    )


def _start_here_steps(meta: dict) -> dict[str, str]:
    """The per-tab guide steps, worded for the active tenant."""
    depts = meta.get("departments", [])
    dept_examples = ""
    if depts:
        dept_examples = f", from {depts[0]} to {depts[-1]}"
    return {
        "board": (
            "**Board View** — the one-page summary for the top of the "
            "company: what people leaving costs, what is coming in the "
            "next 12 months, whether the company is losing its best "
            "people, the trend over the last five years, and three "
            "watch-outs picked automatically from the data. Just read "
            "it — the app even writes the summary paragraph for you."
        ),
        "overview": (
            "**Overview** — read the headline findings box first, then the "
            "four numbers at the top. Scroll down to see which departments "
            "and jobs lose the most people, how many leavers went early, "
            "and what drives people to leave overall."
        ),
        "risk": (
            "**Risk Explorer** — look at one employee at a time. First use "
            "the filters in the **left sidebar**: *Risk tier* (High, Moderate, "
            "or Low), *Department* (you can pick one or more — this "
            f"fictional company has {int(meta['n_departments'])} departments"
            f"{dept_examples}), *Gender (women / men)*, "
            "*Age group*, "
            "*Overtime*, *Years at company*, and "
            "the sort order. Then pick a person from the **Select an "
            "employee** list in the main area to see why they are at risk "
            "and what to do about it — and, at the bottom, their Exit "
            "Story and the Best-Fix Finder, which tests five single "
            "changes (pay, benefits, overtime, promotion, a stronger "
            "manager) and shows which one the model says would help "
            "most."
        ),
        "survival": (
            "**Survival Curves** — use the **Compare two groups of "
            "people** list to compare groups (for example, people who "
            "work overtime vs. people who don't) and see *when* each "
            "group tends to leave."
        ),
        "fairness": (
            "**Fairness Audit** — nothing to click here. Just read the "
            "tables: they check that the model does not treat any group "
            "unfairly."
        ),
        "pay_equity": (
            "**Pay & Equity** — also just reading: the headline cost "
            "of lifting everyone paid below the middle of their band "
            "up to that middle, why pay is one of the reasons people "
            "leave, and a link at the bottom to the full pay audit."
        ),
        "hiring": (
            "**Hiring Funnel** — how hiring works: follow candidates "
            "from applying to being hired, see which sources send the "
            "people who get hired, and how long filling a job takes."
        ),
        "roi": (
            "**ROI Calculator** — pick the risk groups to act on, then "
            "move the sliders: how well the help works, what it costs per "
            "person, and what it costs to replace someone who leaves. The "
            "money result updates as you move them."
        ),
        "ask": (
            "**Ask the Data** — type a question about this company's "
            "numbers, or tap one of the suggested questions, and the "
            "app answers from the same figures on these pages."
        ),
    }


def _render_start_here(meta: dict, visible: list[str]) -> None:
    """'Start here' guide box — rendered inside the Board View tab.

    Visible by default, directly under the intro, so a first-time
    visitor knows what to click, in what order. Only the tabs this
    visitor's role can see are listed, renumbered in display order.
    """
    steps = _start_here_steps(meta)
    body = "\n\n".join(
        f"{i}. {steps[key]}" for i, key in enumerate(visible, start=1)
    )
    st.info(
        "**Start here — how to use this dashboard**\n\n"
        "Use the tabs at the top of this page, in order. You are "
        f"on **Board View** now:\n\n{body}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Resolve viewer + company + role, then render the allowed tabs.

    The tab bar comes straight after the title and caption, at the very
    top of the page, so visitors can see where to click without
    scrolling. The intro and "Start here" boxes live inside the
    Board View tab (the tab shown first), before the board content.
    """
    auth_on = _auth_configured()
    logged_in, email = _sign_in_state() if auth_on else (False, None)
    decision = resolve_access(
        auth_configured=auth_on, logged_in=logged_in, email=email
    )

    if decision.mode == "login_required":
        _render_login_screen()
        return
    if decision.mode == "unmapped":
        _render_unmapped_screen(email)
        return

    if decision.mode == "granted":
        access = decision.access
        assert access is not None  # resolve_access guarantees this
        role = access.role
        tenant_id = _sidebar_granted_controls(access)
        access_note = (
            f"**Company:** {tenant_by_id(tenant_id)['name']}  \n"
            f"**View:** {ROLE_LABELS[role]}"
        )
    else:  # demo mode — no login configured
        tenant_id, role = _sidebar_demo_pickers()
        access_note = (
            "**Demo mode** — login is not switched on yet.  \n"
            f"**Company:** {tenant_by_id(tenant_id)['name']}  \n"
            f"**View:** {ROLE_LABELS[role]}"
        )

    meta = load_tenant_meta(tenant_id)

    st.title("Workforce Intelligence")
    st.caption(
        "Who is likely to leave, why, and when — and what it is worth "
        "doing about it. Built on a fictional example company — "
        f"{meta['name']}, {int(meta['employees']):,} made-up employees "
        f"in {int(meta['n_departments'])} departments. "
        "No real people."
    )

    # The sidebar is global across tabs, so it's rendered once here.
    render_sidebar(meta, access_note)

    # Cached per-tenant loaders — heavy work runs at most once per
    # tenant per session.
    frames = load_frames(tenant_id)
    models = load_models(tenant_id)

    visible = tabs_for_role(role)
    tabs = st.tabs([TAB_LABELS[key] for key in visible])
    tab_by_key = dict(zip(visible, tabs))

    if "board" in tab_by_key:
        with tab_by_key["board"]:
            _render_intro(meta, visible)
            _render_start_here(meta, visible)
            render_board_view(frames)
    if "overview" in tab_by_key:
        with tab_by_key["overview"]:
            render_overview(frames, models)
    if "risk" in tab_by_key:
        with tab_by_key["risk"]:
            render_risk_explorer(frames, models)
    if "survival" in tab_by_key:
        with tab_by_key["survival"]:
            render_survival_curves(frames)
    if "fairness" in tab_by_key:
        with tab_by_key["fairness"]:
            render_fairness_audit(frames)
    if "pay_equity" in tab_by_key:
        with tab_by_key["pay_equity"]:
            render_pay_equity(frames)
    if "hiring" in tab_by_key:
        with tab_by_key["hiring"]:
            render_hiring_funnel(frames)
    if "roi" in tab_by_key:
        with tab_by_key["roi"]:
            render_roi_calculator(frames)
    if "ask" in tab_by_key:
        with tab_by_key["ask"]:
            render_ask_the_data(frames, models, role)


if __name__ == "__main__":
    main()
