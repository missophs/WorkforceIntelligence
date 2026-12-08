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
        board.py           — "Overview" tab (the board summary)
        overview.py        — "Why People Leave" tab
        risk_explorer.py   — "Risk Explorer" tab
        survival.py        — "Survival Curves" tab
        fairness.py        — "Fairness Audit" tab
        pay_equity.py      — "Pay & Equity" tab
        hiring.py          — "Hiring Funnel" tab
        roi.py             — "ROI Calculator" tab
        ask.py             — the chat widget's fact pack and
                             reference answerer (deterministic —
                             no language model, no API key)
        chat_widget.py     — the one floating chat widget,
                             rendered on every page

This entry point wires things together: it resolves *who is viewing*
(demo mode, or the OAuth sign-in once ``[auth]`` secrets are
configured — see ``dashboard_lib.tenancy``), *which company* they may
see, and *which pages their role allows*, then renders those pages
one at a time (paged navigation) for that tenant's sealed artifact
folder. No business logic lives here.
"""
from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from dashboard_lib.artifacts import load_frames, load_models, load_tenant_meta
from dashboard_lib.chat_widget import render_chat_widget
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
# Intro + "Start here" guide (on the Overview page)
# ---------------------------------------------------------------------------

_TAB_BLURBS = {
    "board": (
        "the one-page summary for the top of the company: what "
        "leaving costs, what is coming next, and whether the company "
        "is losing its best people"
    ),
    "overview": (
        "why people leave: which departments and groups lose the "
        "most people, and what drives leaving overall"
    ),
    "risk": "one employee at a time and the reasons behind their risk",
    "survival": "when people leave",
    "fairness": "the check that the model is fair",
    "pay_equity": "where pay sits against the pay bands",
    "hiring": (
        "how hiring works: who applies, who is hired, and how "
        "long it takes"
    ),
    "roi": "what it costs to act, and what it saves",
}

_COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                6: "six", 7: "seven", 8: "eight", 9: "nine"}

# The chat line used by both the intro and the "Start here" guide.
_ASK_LINE = (
    "**Any questions?** — the button at the bottom right of every "
    "page: ask questions about this company's numbers in "
    "plain words, and it answers from the same figures on "
    "these pages."
)


def _render_intro(meta: dict, visible: list[str]) -> None:
    """Intro box — rendered on the Overview page.

    A plain description of what the dashboard does, then one bullet
    per tab this visitor's role can see, saying what each tab is
    for. (Melissa, Dec 8, 2026: no presenter line, no replication
    paragraph, and the tab list as bullets, not a running sentence.)
    """
    bullets = "\n".join(
        f"- **{TAB_LABELS[key]}** — {_TAB_BLURBS[key]}"
        for key in visible
    )
    bullets += f"\n- {_ASK_LINE}"
    st.info(
        "This live dashboard shows, in practical terms, what modern "
        "people analytics can do: predict who is likely to leave, "
        "explain that risk for an individual employee in plain "
        "reasons (the explainer is called SHAP), show *when* someone "
        "is likely to leave, and check the model treats every group "
        "fairly — before any action is taken.\n\n"
        f"Explore the {_COUNT_WORDS[len(visible)]} pages at the top "
        f"of this page:\n\n{bullets}"
    )


def _start_here_steps(meta: dict) -> dict[str, str]:
    """The per-tab guide steps, worded for the active tenant."""
    depts = meta.get("departments", [])
    dept_examples = ""
    if depts:
        dept_examples = f", from {depts[0]} to {depts[-1]}"
    return {
        "board": (
            "**Overview** — the one-page summary for the top of the "
            "company: what people leaving costs, what is coming in the "
            "next 12 months, whether the company is losing its best "
            "people, the trend over the last five years, and three "
            "watch-outs drawn automatically from the data. Just read "
            "it."
        ),
        "overview": (
            "**Why People Leave** — read the headline findings box first, then the "
            "four numbers at the top. Scroll down to see which departments "
            "and jobs lose the most people, how many leavers went early, "
            "and what drives people to leave overall."
        ),
        "risk": (
            "**Risk Explorer** — look at one employee at a time. First use "
            "the filters in the **left sidebar**: *Risk tier* (High, Moderate, "
            "or Low), *Department* (you can pick one or more — this "
            f"company has {int(meta['n_departments'])} departments"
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
    }


def _render_start_here(meta: dict, visible: list[str]) -> None:
    """'Start here' guide box — rendered on the Overview page.

    Sits at the BOTTOM of the Overview page (Melissa's 5,000-foot
    rule: the page's first screen is the company summary, not
    instructions). Only the pages this visitor's role can see
    are listed, as bullets (Melissa, Dec 8, 2026: bullets, not
    a numbered list), plus the Ask line.
    """
    steps = _start_here_steps(meta)
    lines = [f"• {steps[key]}" for key in visible]
    lines.append(f"• {_ASK_LINE}")
    body = "\n\n".join(lines)
    st.info(
        "**Start here — how to use this dashboard**\n\n"
        "Use the page buttons at the top of this page, in order. "
        f"You are on **Overview** now:\n\n{body}"
    )


# ---------------------------------------------------------------------------
# Paged navigation — a pills selector styled as the tab bar, one
# page rendered at a time, and native Back / Continue buttons at
# the foot of each page.
#
# This replaces st.tabs plus the old flow component. The
# component's parent-document tab click worked in a local replica
# but not on Streamlit Cloud, whose sandboxed component iframes
# cannot reach the parent document — the button degraded to its
# hint text and the flow went nowhere. Plain Streamlit state has
# no such boundary: the selector, the buttons and the rendered
# page all read and write the same session state (the pattern
# the sister app uses). flow.py is retired and deleted.
# ---------------------------------------------------------------------------

_PAGE_KEY = "page"
_PILLS_KEY = "page_pills"

# The page selector, styled as the tab bar it replaces: a quiet
# row of page names with a rule under it, the current page filled
# in the app's blue. Selectors verified against Streamlit 1.68's
# pills markup in the local Chromium rig. The same block carries
# the app-wide accessibility rules (Web Accessibility skill):
# captions dark enough to read (4.5:1 on white) and a visible
# focus ring on the page selector and the native buttons.
_NAV_CSS = """
<style>
div[data-testid="stPills"] {
  border-bottom: 2px solid #C9D4E4;
  padding-bottom: 8px;
  margin-bottom: 4px;
}
div[data-testid="stCaptionContainer"] p {
  color: #4A4D57;
}
div[data-testid="stPills"] button:focus-visible,
div[data-testid="stButton"] button:focus-visible {
  outline: 3px solid #E8833A;
  outline-offset: 2px;
}
</style>
"""

# Scroll to the top of the new page whenever the page changes.
# A Streamlit rerun otherwise keeps the old scroll position, so
# Continue could land the reader at the bottom of the next page.
# Emitted as a tiny components.html (height 0), rendered only on
# page-change renders: its script reaches the parent window —
# the same route the chat widget uses to style its own frame via
# frameElement, which works in this deployment — and scrolls
# both the parent window and Streamlit's main scroll container
# to the top. The scroll runs immediately and again after short
# delays, to beat any scroll restoration Streamlit applies
# after the render.
#
# The document MUST differ on every emission — it carries the
# page key and the emission count — because the frontend does
# not reload a component iframe whose document is unchanged:
# an identical script ran only on the app's first load and
# never again on page changes. That, not sandboxing, is why
# the previous st.html emission never moved the deployed page
# (verified live, Dec 8, 2026: the pills selector landed at
# the top, the footer buttons did not; root cause pinned in
# the local Chromium rig, scroll_rig/, where a probe sampled
# the main container's scrollTop through a real Continue click
# and never saw it reach 0, while the same scroll calls made
# from inside the component iframe worked at once).
#
# The emission is recorded in session state
# (``_SCROLL_COUNT_KEY``) so the tests can prove the component
# goes out exactly on page-change renders and on no others —
# AppTest cannot observe scroll itself; the Chromium rig can,
# and does (scroll_rig/, measured scroll positions of 0 after
# real Continue and Back clicks, both directions).
_SCROLL_PAGE_KEY = "_scroll_top_page"
_SCROLL_COUNT_KEY = "_scroll_top_count"
_SCROLL_TOP_HTML = """
<script>
(function () {
  var PAGE = __PAGE_JSON__;
  var EMISSION = __EMISSION__;
  function toTop() {
    try {
      var parent = window.parent;
      if (!parent) { return; }
      try { parent.scrollTo(0, 0); } catch (e) {}
      try {
        var doc = parent.document;
        var selectors = [
          '[data-testid="stMain"]',
          "section.main",
          '[data-testid="stAppViewContainer"]',
          '[data-testid="stMainBlockContainer"]'
        ];
        for (var i = 0; i < selectors.length; i++) {
          var els = doc.querySelectorAll(selectors[i]);
          for (var j = 0; j < els.length; j++) {
            try { els[j].scrollTop = 0; } catch (e) {}
          }
        }
        if (doc.scrollingElement) {
          doc.scrollingElement.scrollTop = 0;
        }
        if (doc.documentElement) { doc.documentElement.scrollTop = 0; }
        if (doc.body) { doc.body.scrollTop = 0; }
      } catch (e) {}
    } catch (e) { /* the page simply keeps its scroll position */ }
  }
  toTop();
  setTimeout(toTop, 120);
  setTimeout(toTop, 450);
})();
</script>
"""


def _scroll_to_top_on_page_change(page: str) -> None:
    """Emit the scroll-to-top component if ``page`` just changed.

    Called once per render, before the page's content: the first
    render of a page (including the app's first load) scrolls to
    the top; a rerun on the same page (a slider move, a filter
    change) emits nothing, so the reader is never yanked back
    up mid-task.
    """
    if st.session_state.get(_SCROLL_PAGE_KEY) == page:
        return
    st.session_state[_SCROLL_PAGE_KEY] = page
    count = int(st.session_state.get(_SCROLL_COUNT_KEY, 0)) + 1
    st.session_state[_SCROLL_COUNT_KEY] = count
    components.html(
        _SCROLL_TOP_HTML
        .replace("__PAGE_JSON__", json.dumps(page))
        .replace("__EMISSION__", str(count)),
        height=0,
    )


def _go_to_page(key: str) -> None:
    """Button callback: make ``key`` the current page.

    Sets both the page state and the selector's widget state, so
    after the rerun the selector shows the page the button chose.
    """
    st.session_state[_PAGE_KEY] = key
    st.session_state[_PILLS_KEY] = key


def _render_page_nav(visible: list[str]) -> str:
    """Render the page selector; return the current page key.

    The selector's value and the Back / Continue callbacks share
    one session-state pair, so the selector, the buttons and the
    rendered page can never disagree. A stored page the current
    role cannot see (the role changed) falls back to the first
    visible page.
    """
    current = st.session_state.get(_PAGE_KEY)
    if current not in visible:
        current = visible[0]
        st.session_state[_PAGE_KEY] = current
    if st.session_state.get(_PILLS_KEY) not in visible:
        st.session_state[_PILLS_KEY] = current
    chosen = st.pills(
        "Pages",
        options=visible,
        format_func=lambda key: TAB_LABELS[key],
        key=_PILLS_KEY,
        label_visibility="collapsed",
    )
    if chosen is not None and chosen != current:
        current = chosen
        st.session_state[_PAGE_KEY] = current
    return current


def _render_page_footer(visible: list[str], current: str) -> None:
    """Native Back / Continue buttons at the foot of a page.

    The first page gets Continue only, the last Back only, the
    rest both. Clicking one sets the page state (see
    :func:`_go_to_page`) and Streamlit reruns on the new page.
    """
    index = visible.index(current)
    previous_key = visible[index - 1] if index > 0 else None
    next_key = (visible[index + 1]
                if index + 1 < len(visible) else None)
    if previous_key is None and next_key is None:
        return
    # Nothing else lives at the foot of a page (Melissa, Dec 8,
    # 2026): just the two native buttons, side by side.
    columns = st.columns(2)
    if previous_key is not None:
        with columns[0]:
            st.button(
                f"← Back to {TAB_LABELS[previous_key]}",
                key=f"nav_back_{current}",
                on_click=_go_to_page, args=(previous_key,),
            )
    if next_key is not None:
        with columns[1 if previous_key is not None else 0]:
            st.button(
                f"Continue to {TAB_LABELS[next_key]} →",
                key=f"nav_next_{current}",
                on_click=_go_to_page, args=(next_key,),
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Resolve viewer + company + role, then render one page.

    The page selector comes straight after the title and caption,
    at the very top of the page, so visitors can see where to
    click without scrolling. Exactly one page renders at a time;
    the intro and "Start here" boxes live on the Overview page
    (the page shown first). The sidebar is global, and the
    floating chat widget renders outside the navigation, so both
    are present on every page.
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
        f"doing about it. Showing {meta['name']}, "
        f"{int(meta['employees']):,} employees in "
        f"{int(meta['n_departments'])} departments."
    )

    # The sidebar is global across pages, so it's rendered once here.
    render_sidebar(meta, access_note)

    # Cached per-tenant loaders — heavy work runs at most once per
    # tenant per session.
    frames = load_frames(tenant_id)
    models = load_models(tenant_id)

    visible = tabs_for_role(role)
    st.markdown(_NAV_CSS, unsafe_allow_html=True)
    page = _render_page_nav(visible)
    _scroll_to_top_on_page_change(page)

    if page == "board":
        _render_intro(meta, visible)
        render_board_view(frames)
        _render_start_here(meta, visible)
    elif page == "overview":
        render_overview(frames, models)
    elif page == "risk":
        render_risk_explorer(frames, models)
    elif page == "survival":
        render_survival_curves(frames)
    elif page == "fairness":
        render_fairness_audit(frames)
    elif page == "pay_equity":
        render_pay_equity(frames)
    elif page == "hiring":
        render_hiring_funnel(frames)
    elif page == "roi":
        render_roi_calculator(frames)
    _render_page_footer(visible, page)

    # The one floating chat widget — outside the page navigation,
    # so it is on every page (dashboard_lib.chat_widget).
    render_chat_widget(frames, models, role)


if __name__ == "__main__":
    main()
