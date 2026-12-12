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
        ui.py              — shared UI helpers (cards, charts)
        features.py        — the build pipeline's feature engineering,
                             shared by the offline build and the
                             Best-Fix Finder so they can never drift
        recommendations.py — rule-based retention action engine
        exit_story.py      — per-employee narrative (pressures vs
                             anchors, peer context) for Risk Explorer
        best_fix.py        — Best-Fix Finder: re-scores the selected
                             employee under four single changes
        board.py           — "Overview" tab (the board summary)
        overview.py        — "People who left and why people
                             might leave" tab
        risk_explorer.py   — "Risk Explorer" tab
        survival.py        — "Survival Curves" tab
        fairness.py        — "Fairness Audit" tab
        pay_equity.py      — "Pay & Equity" tab
        roi.py             — "What we can do to save it" tab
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
from dashboard_lib.board import (
    ONE_LIST_LINE,
    VOLUNTARY_KIND_LINE,
    current_upload,
    ensure_main_snapshot_loaded,
    render_board_view,
    render_year_picker,
)
from dashboard_lib.export_page import render_export_page
from dashboard_lib.fairness import render_fairness_audit
from dashboard_lib.overview import (
    _every_year_label, render_overview)
from dashboard_lib.pay_equity import render_pay_equity
from dashboard_lib.risk_explorer import render_risk_explorer
from dashboard_lib.roi import render_roi_calculator
from dashboard_lib.survival import render_survival_curves
from dashboard_lib.upload_model import render_counts_page, upload_dataset
from dashboard_lib.tenancy import (
    ROLES,
    TAB_LABELS,
    TENANTS,
    resolve_access,
    tabs_for_role,
)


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
        "**This dashboard is private.** Please log in to see the "
        "pages. You will be sent to the sign-in provider "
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
# Access resolution (no sidebar furniture: no identity block, no
# view picker, no log-out button — Melissa, Dec 8, 2026. The
# sidebar holds only the Year picker; see main().)
# ---------------------------------------------------------------------------

def _demo_access() -> tuple[str, str]:
    """No-login mode: (tenant_id, role) from session state.

    Nothing is rendered: there is no company switcher and no
    role picker in the UI (Melissa, Dec 8, 2026). The app
    opens on the main company with the full HR view; the
    tenancy machinery stays underneath — ``demo_tenant`` /
    ``demo_role`` values already in session state (the test
    harness sets them) are honoured, but nothing in the UI
    offers them.
    """
    wanted_tenant = str(st.session_state.get(
        "demo_tenant", TENANTS[0]["id"]))
    tenant_id = (wanted_tenant
                 if any(t["id"] == wanted_tenant for t in TENANTS)
                 else TENANTS[0]["id"])
    wanted_role = str(st.session_state.get("demo_role", "hr"))
    role = wanted_role if wanted_role in ROLES else "hr"
    return tenant_id, role


# ---------------------------------------------------------------------------
# "How to use this dashboard" guide (Overview page)
# ---------------------------------------------------------------------------
# There is no guide section for the question button (Melissa,
# Dec 11, 2026 midday round, item 4): the small pill at the
# bottom right carries its own one-line scope inside its panel.

# The guide's first bullet: it points at the input block at the
# top of the Overview page, before the page tour bullets.
_INPUT_LINE = (
    "**Your people file** — drop a people file with one "
    "row per person into the upload box at the top of "
    "this page, and every page works its numbers out "
    "from that file instead.\n\n"
    "The people file has one row per person, and its "
    "columns are the information in the file about "
    "them — nothing is in the file unless the company "
    "put that column there.\n\n"
    "The columns the app reads are Name, Department, "
    "Monthly pay (their salary), Years at company, and "
    "Left (whether they left).\n\n"
    "When the people file has them, the app also reads "
    "Job role, Job level, Manager, Gender, Age, Race, "
    "Works overtime, Benefits cost in dollars a year, "
    "Year left, Quarter left (Q1, Q2, Q3 or Q4, or "
    "just the number), and How they left (voluntary: "
    "they decided to go; involuntary: the company "
    "ended it).\n\n"
    "Gender, age and race come from those columns "
    "when the file has them. They are only ever "
    "checked on the Fairness Audit page — they are "
    "never reasons for a person's risk."
)


def _start_here_steps(meta: dict) -> dict[str, str]:
    """The per-tab guide steps.

    The guide renders on the clean Overview — before the
    reader has uploaded anything — so its wording must carry
    no built-in company's specifics (no headcounts, no
    department names, no money) and no presenter phrasing.
    It also cannot know which optional columns the file
    that gets dropped in will carry, so every column that
    may be missing is named conditionally. ``meta`` is
    accepted for signature stability and unused.
    """
    return {
        "board": (
            "**Overview** — the one-page summary for the "
            "top of the company: what people leaving "
            "costs, what is coming in the next 12 "
            "months, whether experienced people are "
            "leaving, and the trend. Just read it.\n\n"
            "How many left voluntarily and how many "
            "involuntarily is shown only when the "
            "people file has a How they left column; "
            "without that column, the counts count "
            "everyone who left. Leavers are shown each "
            "year on its own first, then all the years "
            "together with the span named (for "
            "example, 2021–2025) — never a combined "
            "figure with no years named.\n\n"
            "Every number there says where it came "
            "from: leaver counts are counted from the "
            "Left column, replacement cost is priced "
            "from each leaver's salary in the Monthly "
            "pay column at one year's salary per "
            "person who left (a guess, labelled as "
            "one), and the forecast adds up the "
            "chances of leaving voluntarily — or of "
            "leaving, where the file does not say how "
            "people left — of everyone still here. "
            "That is what the money looks like if "
            "people keep leaving at the same rate as "
            "in the file and nothing changes; if "
            "fewer people leave, the money is less. "
            "It is an assumption about next year, not "
            "a promise.\n\n"
            "Three watch-outs are worked out "
            "automatically from the file: the "
            "department where the percentage who left "
            "rose fastest, the department that lost "
            "the most experienced people, and the "
            "department where salary sits furthest "
            "below typical pay. Each watch-out says "
            "which columns its figure was counted "
            "from."
        ),
        "overview": (
            "**People who left and why people might "
            "leave** — who already left, and what they "
            "had in common.\n\n"
            "Read the headline findings box first, "
            "then the four numbers at the top: "
            "Employees, Percentage who left, Typical "
            "time here, and High Risk, still here.\n\n"
            "Scroll down to see which departments "
            "lost the most people, and — when the "
            "people file has a Job role column — "
            "which jobs lost the most people. Early "
            "leavers means people who left in their "
            "first two years, counted from the Years "
            "at company column.\n\n"
            "The statistics point to why: counted "
            "patterns across the file. Where the file "
            "has a How they left column, everyone "
            "marked as left voluntarily is compared "
            "with everyone who stayed; where it does "
            "not, everyone who left is compared with "
            "everyone who stayed, and the page says "
            "so. Either way, what the leavers had in "
            "common comes from the columns the file "
            "carries.\n\n"
            "All of the risk material — who might "
            "leave next — is on the Risk Explorer "
            "page."
        ),
        "risk": (
            "**Risk Explorer** — all of the risk "
            "material is on this page: the risk "
            "groups, how well the prediction did on "
            "people it had never seen, and one person "
            "still here at a time.\n\n"
            "A person's risk percentage is their "
            "chance of leaving voluntarily within a "
            "year where the file says how people "
            "left, and their chance of leaving within "
            "a year where it does not. It is worked "
            "out from their row in the file, using "
            "the columns the file carries.\n\n"
            "Those columns can include Monthly pay "
            "(their salary, compared with typical pay "
            "for their job level where the file has a "
            "Job level column, or typical pay in "
            "their department where it does not — "
            "typical pay is the middle salary among "
            "the people in that group in the file), "
            "Works overtime, Years at company, and "
            "Benefits cost in dollars a year, each "
            "only when the file has that column. "
            "Where the file has a Manager column, it "
            "also counts how many of their manager's "
            "other people left — voluntarily, where "
            "the file says how people left.\n\n"
            "Their row is matched against the counted "
            "patterns of everyone who left and "
            "everyone who stayed. Applying that "
            "pattern to one person is an assumption, "
            "not a known reason they will leave.\n\n"
            "The check on the prediction is said "
            "plainly: the app learns the pattern from "
            "some of the people in the file, then "
            "tests it on the rest — people it had "
            "never seen — and shows whether the "
            "people it put in the highest risk group "
            "really did leave most.\n\n"
            "Narrow the list with the filters at the "
            "top of that page, then pick a person to "
            "see their percentage, the reasons the "
            "statistics point to for them, what to "
            "do, and the what-if tests.\n\n"
            "The what-if tests are a salary increase "
            "up to typical pay, better benefits (a "
            "richer package worth more dollars a "
            "year), no regular overtime, and a "
            "manager who does not micromanage, shows "
            "appreciation, and takes an interest in "
            "their team and how everyone is doing — "
            "each shown only where the file carries "
            "the column it needs. Each what-if "
            "changes one thing in their row and works "
            "the percentage out again, so you can see "
            "which single change would help most."
        ),
        "survival": (
            "**Survival Curves** — use the **Compare "
            "two groups of people** list to compare "
            "groups (for example, people who work "
            "regular overtime vs. people who don't, "
            "where the file has a Works overtime "
            "column) and see *when* each group tends "
            "to leave.\n\n"
            "The basis is stated on the page: each "
            "line is the percentage of the group "
            "still here after each year, counted from "
            "the Years at company and Left columns. "
            "Where the file says how people left, "
            "the leaving counted is leaving "
            "voluntarily; where it does not, the "
            "leaving counted is everyone who left.\n\n"
            "Where a split uses Gender, Age or Race, "
            "it uses those columns when the file has "
            "them, and that split is not offered when "
            "it does not."
        ),
        "fairness": (
            "**Fairness Audit** — nothing to click "
            "here. Just read the tables: they check, "
            "group by group, that the prediction does "
            "not treat any group unfairly.\n\n"
            "The audit groups people by the Gender, "
            "Age and Race columns when the file has "
            "them. A grouping the file does not carry "
            "is not checked, and the page says so "
            "where that check would go.\n\n"
            "Gender, age and race are never used as "
            "reasons for a person's risk, only "
            "checked here."
        ),
        "pay_equity": (
            "**Pay & Equity** — also just reading: "
            "how many people still here are paid a "
            "salary below typical pay — for their job "
            "level where the file has a Job level "
            "column, or in their department where it "
            "does not; typical pay is the middle "
            "salary among the people in that group in "
            "the file.\n\n"
            "It also shows how salary sits in the "
            "counted pattern of who left, and a link "
            "at the bottom to the full pay audit."
        ),
        "roi": (
            "**What we can do to save it** — the "
            "money at risk over the next 12 months, "
            "then the changes ranked by the dollars "
            "each one protects over the next 12 "
            "months, most dollars first.\n\n"
            "The changes are fixing the worst "
            "managers first, stopping regular "
            "overtime, better benefits, a salary "
            "increase for people paid below typical "
            "pay, and support in the first two "
            "years. Each change is shown only where "
            "the file carries the column it needs — "
            "Manager, Works overtime, Benefits cost, "
            "Monthly pay, or Years at company — and "
            "where a change cannot be worked out, "
            "the page names the missing column.\n\n"
            "Each change is worked out by taking the "
            "real people it touches, changing one "
            "thing in their row, and working their "
            "chance of leaving out again. Where a "
            "number rests on a guess, the guess is "
            "labelled and you can move it.\n\n"
            "That is what the money looks like if "
            "people keep leaving at the same rate as "
            "in the file and nothing changes; if "
            "fewer people leave, the money is less. "
            "It is an assumption about next year, not "
            "a promise."
        ),
        "export": (
            "**Export** — take the app's lists and "
            "summaries out as spreadsheets: the "
            "people at high risk, the department "
            "summary, who left by group, and a "
            "one-page summary.\n\n"
            "Each download says what it contains, "
            "which columns and period its numbers "
            "come from, and how they were counted. "
            "The voluntary/involuntary split appears "
            "only where the people file says how "
            "people left, and blank answers in that "
            "column are counted and stated."
        ),
    }


def _render_start_here(meta: dict, visible: list[str]) -> None:
    """'How to use this dashboard' guide — Overview page.

    Melissa, Dec 11, 2026 midday round, item 3: the guide
    belongs up under "What this is", together with it and
    before the numbers. That placement is inside
    dashboard_lib.board.render_board_view (intro paragraph,
    "How this works" expander, upload block, then numbers),
    so this function only builds the guide; main() renders
    it after the board until the board renders it in place.
    Only the pages this visitor's role can see are listed.
    Each section is its own
    spaced block with a bold heading (Melissa, Dec 11, 2026:
    the sections had collapsed into one long paragraph —
    single newlines in markdown do not start a new paragraph,
    so sections are joined with blank lines, never "\\n").
    """
    steps = _start_here_steps(meta)
    lines = [_INPUT_LINE, ONE_LIST_LINE,
             VOLUNTARY_KIND_LINE,
             "**Saved files** — one saved people file "
             "for each year. Save the same year again "
             "whenever the file changes: the newer "
             "file replaces the older one.\n\n"
             "Your people file is saved in the "
             "cloud, privately: sign in and your "
             "numbers are where you left them, and "
             "nothing is stored on your computer.\n\n"
             "Only people invited by name can sign "
             "in, and everyone invited — CEO, Finance "
             "and HR — sees everything. The most "
             "recently saved year's people file is "
             "the one that loads when they sign "
             "in.\n\n"
             "The quarters are part of that saved "
             "people file. If the people file carries "
             "a Quarter left column — Q1, Q2, Q3 or "
             "Q4, or just the number — the app works "
             "the quarters out from the saved file.\n\n"
             "Pick the year in the sidebar, then the "
             "whole year or Q1, Q2, Q3 or Q4, and the "
             "Overview and People who left and why "
             "people might leave figures re-work "
             "themselves for that quarter. A quarter "
             "lines up against the quarter before "
             "it, and a year against the year "
             "before.\n\n"
             "If the people file has no Quarter left "
             "column, you just see the year — "
             "quarters appear when the people file "
             "carries that column.\n\n"
             "The prediction and the other pages use "
             "every leaving year in the people file "
             "together, with the span named where "
             "they sit (for example, 2021–2025), "
             "because one year on its own has too "
             "few people to learn the pattern "
             "from.\n\n"
             "A saved year can be deleted in Saved "
             "files on the Overview: pick the year, "
             "press Delete a saved year, then "
             "confirm. Only saved years can be "
             "deleted."]
    lines += [steps[key] for key in visible]
    # How the prediction itself works, in plain words (Dec 9,
    # the upload-drives-everything build): the model goes by
    # what happened, not by what people say.
    lines.append(
        "**How can it predict this?** The statistics "
        "point to why.\n\n"
        "The people file has one row per person, and "
        "the app counts patterns across those rows: "
        "everyone who left, everyone who stayed, and "
        "what the leavers had in common in the "
        "columns the file carries. Where the file "
        "has a How they left column, the leavers "
        "counted are the people who left "
        "voluntarily; where it does not, they are "
        "everyone who left, and the pages say so.\n\n"
        "The columns counted are the ones the file "
        "carries. They can include Monthly pay "
        "(salary compared with typical pay for "
        "their job level, or typical pay in their "
        "department where the file has no Job level "
        "column), Department, and Years at "
        "company.\n\n"
        "When the file has them, they can also "
        "include Works overtime, Benefits cost in "
        "dollars a year, Job level, and how many of "
        "each manager's other people left, counted "
        "from the Manager column. A column the file "
        "does not carry is never counted and never "
        "invented.\n\n"
        "The Gender, Age and Race columns, when the "
        "file has them, are never reasons for a "
        "person's percentage. They are only checked "
        "on the Fairness Audit page.\n\n"
        "A person's percentage is how strongly "
        "their row in the file matches the leavers' "
        "pattern. Applying that pattern to one "
        "person is an assumption, not a known "
        "reason they will leave.\n\n"
        "That is why the Risk Explorer page, where "
        "all the risk material lives, shows the "
        "plain test: the pattern is learned from "
        "some people in the file and tested on "
        "people it had never seen, and the page "
        "shows whether the people put in the "
        "highest risk group really did leave "
        "most.\n\n"
        "There are no ratings and no survey scores "
        "anywhere in this. The percentage tells you "
        "how likely someone is to leave within one "
        "year — voluntarily, where the file says "
        "how people left.\n\n"
        "The reasons tell you why the statistics "
        "point that way for that person. The "
        "reasons differ from person to person, "
        "because they are worked out from each "
        "person's own row in the file: their "
        "salary, how long they have been in the "
        "job, and — where the file carries those "
        "columns — their overtime, their benefits "
        "cost, and how many of their manager's "
        "other people left."
    )
    # Blank line between sections: a single "\n" in markdown
    # is a space, not a paragraph break — that is what
    # collapsed the guide into one wall of text.
    body = "\n\n".join(lines)
    with st.container(key="how_to_use_guide"):
        st.info(
            "**How to use this dashboard**\n\n"
            "Use the page buttons at the top of this page, in "
            f"order. You are on **Overview** now:\n\n{body}"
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
# in navy. Selectors read off Streamlit 1.68's shipped frontend
# (ButtonGroup chunk): st.pills renders a React Aria toggle
# group inside div[data-testid="stButtonGroup"], each page a
# <button data-variant="pills">, the chosen one carrying
# data-selected plus role="radio" aria-checked="true". There is
# no stPills container and no stBaseButton-pillsActive button —
# the earlier selectors matched nothing, so the current page
# wore Streamlit's default light-pink fill and red outline
# (seen live Dec 11, 2026). Rules are scoped to the nav widget
# key (st-key-page_pills) with the stButtonGroup container as
# the same-widget fallback; this is the app's only pills widget.
# The same block carries the app-wide accessibility rules (Web
# Accessibility skill): captions dark enough to read (4.5:1 on
# white) and a visible focus ring on the page selector and the
# native buttons.
_NAV_CSS = """
<style>
div.st-key-page_pills div[data-testid="stButtonGroup"],
div[data-testid="stButtonGroup"] {
  border-bottom: 2px solid #C9D4E4;
  padding-bottom: 8px;
  margin-bottom: 4px;
}
/* Nav (Dec 11 midday round, item 18): the current page
   lights up — bold white words on the navy fill with an
   orange bar under them, so it reads by weight, fill and
   bar, not by colour alone. The other pages stay quiet.
   The chosen pill is button[data-variant="pills"]
   [data-selected] (aria-checked="true" covered too). */
div.st-key-page_pills button[data-variant="pills"],
div[data-testid="stButtonGroup"] button[data-variant="pills"] {
  background: #EEF3FA !important;
  border: 1.5px solid #C9D4E4 !important;
  color: #31333F !important;
  font-weight: 600 !important;
}
div.st-key-page_pills button[data-variant="pills"] *,
div[data-testid="stButtonGroup"] button[data-variant="pills"] * {
  color: #31333F !important;
  font-weight: 600 !important;
}
div.st-key-page_pills button[data-variant="pills"][data-selected],
div.st-key-page_pills button[data-variant="pills"][aria-checked="true"],
div[data-testid="stButtonGroup"] button[data-variant="pills"][data-selected],
div[data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"] {
  background: #10243E !important;
  border: 2px solid #10243E !important;
  color: #FFFFFF !important;
  font-weight: 800 !important;
  box-shadow: inset 0 -4px 0 #E8833A !important;
}
div.st-key-page_pills button[data-variant="pills"][data-selected] *,
div.st-key-page_pills button[data-variant="pills"][aria-checked="true"] *,
div[data-testid="stButtonGroup"] button[data-variant="pills"][data-selected] *,
div[data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"] * {
  color: #FFFFFF !important;
  font-weight: 800 !important;
}
/* Intro paragraphs stand out (Dec 11 midday round, item
   10): bigger, heavier, more air. Page intros in other
   modules can wear .wi-intro; the header caption and the
   "How to use this dashboard" guide are sized here. */
.wi-intro, .wi-intro p {
  font-size: 1.18rem !important;
  line-height: 1.55 !important;
  font-weight: 550 !important;
  color: #31333F !important;
}
.st-key-app_header div[data-testid="stCaptionContainer"] p {
  font-size: 1.12rem !important;
  line-height: 1.5 !important;
  font-weight: 600 !important;
}
.st-key-how_to_use_guide div[data-testid="stAlert"] p,
.st-key-how_to_use_guide div[data-testid="stAlert"] li {
  font-size: 1.06rem;
  line-height: 1.55;
}
.st-key-how_to_use_guide div[data-testid="stAlert"] p:first-child {
  font-size: 1.3rem;
  line-height: 1.4;
}
/* One text colour (Dec 10 round, item 11; verification fix):
   body, caption, alert and widget-label text are all #31333F.
   Streamlit's defaults fight this in three places — captions
   carry reduced opacity (the light-gray subtitle under the
   title), info/success alerts tint their text blue/green (the
   blue "How to use the dashboard" guide), and widget labels
   fade — so each is pinned here. Links, blue sub-headings and
   buttons keep their colours; the navy h3 band's white text is
   pinned by its own rule below. */
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li {
  color: #31333F;
}
div[data-testid="stCaptionContainer"],
div[data-testid="stCaptionContainer"] p {
  color: #31333F !important;
  opacity: 1 !important;
}
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] li,
div[data-testid="stAlert"] strong {
  color: #31333F !important;
}
div[data-testid="stWidgetLabel"] p,
div[data-testid="stExpander"] summary p {
  color: #31333F !important;
  opacity: 1 !important;
}
/* Room at the foot of every page for the floating
   "Have a question? Ask" pill (fixed right:22px
   bottom:22px, ~42px tall): scrolled to the end, the
   last lines sit clear of it instead of hiding
   underneath. */
div[data-testid="stMainBlockContainer"],
.block-container {
  padding-bottom: 120px;
}
div.st-key-page_pills button[data-variant="pills"]:focus-visible,
div[data-testid="stButtonGroup"] button[data-variant="pills"]:focus-visible,
div[data-testid="stButton"] button:focus-visible {
  outline: 3px solid #E8833A;
  outline-offset: 2px;
}
div[data-testid="stButton"] button:hover {
  border-color: #1F6FD6;
  color: #1F6FD6;
}
/* Section headings (Dec 9 fix round, B1): every section heading
   wears the same treatment — a navy band with white text — on
   every page, instead of plain black text. st.subheader and
   markdown ### both render as h3; #### sub-headings take the
   app blue. */
/* The padding is !important with a container-qualified
   selector (Dec 10 verification): Streamlit's own heading
   styles outrank a bare h3 rule and zero the horizontal
   padding, which left the first letter flush against the
   band's left edge even though this rule asked for 18px. */
div[data-testid="stMarkdownContainer"] h3,
h3 {
  background: #10243E;
  color: #FFFFFF !important;
  padding: 10px 18px !important;
  border-radius: 8px;
  font-size: 1.08rem !important;
  line-height: 1.35;
}
h3 a, h3 span, h3 p { color: #FFFFFF !important; }
h4 { color: #1F6FD6 !important; }
/* Group headings inside a section (the Fairness Audit's
   per-group lines): app blue, bold, ruled underneath. */
.wi-group-head {
  font-size: 1.02rem; font-weight: 700; color: #1F6FD6;
  border-bottom: 2px solid #C9D4E4;
  padding-bottom: 3px; margin: 12px 0 6px 0;
}
/* Clickable findings cards (Dec 9 fix round, D1): expanders
   wear the app's card frame — hairline border, a strong blue
   left rule, rounded corners. */
div[data-testid="stExpander"] {
  border: 1px solid #C9D4E4;
  border-left: 6px solid #1F6FD6;
  border-radius: 12px;
}
/* Back / Continue footer buttons (Dec 9 fix round, B2): big,
   bold and filled blue — visibly buttons, not text links. */
div[class*="st-key-nav_back"] button,
div[class*="st-key-nav_next"] button {
  background: #1F6FD6;
  color: #FFFFFF !important;
  font-weight: 700;
  font-size: 1.05rem;
  padding: 0.8rem 1.8rem;
  border: none;
  border-radius: 10px;
  min-height: 3.2rem;
}
div[class*="st-key-nav_back"] button *,
div[class*="st-key-nav_next"] button * {
  color: #FFFFFF !important;
  font-weight: 700;
}
div[class*="st-key-nav_back"] button:hover,
div[class*="st-key-nav_next"] button:hover {
  background: #1859AC;
  color: #FFFFFF !important;
  border: none;
}
/* No downloads anywhere in the app (Melissa's direction): hide the
   built-in table toolbar, which carries the "Download as CSV" button. */
div[data-testid="stElementToolbar"] {
  display: none;
}
/* Calm loading treatment (Animate + Motion Advanced skills):
   Streamlit's own running indicator is the one loader the app
   cannot replace, so it is restyled into the app palette — a
   quiet pill, no frantic spin (slowed; off entirely for
   reduced motion). Everything else the app loads is instant
   from cache, so no other loader exists. */
div[data-testid="stStatusWidget"] {
  background: #EEF3FA;
  border: 1px solid #C9D4E4;
  border-radius: 999px;
  color: #10243E;
  padding: 2px 10px;
}
div[data-testid="stStatusWidget"] svg {
  animation-duration: 1.8s;
}
@media (prefers-reduced-motion: reduce) {
  div[data-testid="stStatusWidget"] svg {
    animation: none;
  }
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
# The emission is noted in session state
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

    The title and caption sit at the very top of the page, with
    the page selector straight under them, so visitors can see
    where to click without scrolling. Exactly one page renders at a time;
    the intro and "Start here" boxes live on the Overview page
    (the page shown first). The sidebar holds one control —
    the Year picker — and the floating chat widget renders
    outside the navigation, so both are present on every page.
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
        tenant_id = access.default_tenant
    else:  # demo mode — no login configured
        tenant_id, role = _demo_access()

    meta = load_tenant_meta(tenant_id)

    # Cached per-tenant loaders — heavy work runs at most once per
    # tenant per session. Frames load before the sidebar renders:
    # the Year picker's years line states the active dataset's
    # own years, so it needs the loaded company's frame when no
    # file is in.
    frames = load_frames(tenant_id)
    models = load_models(tenant_id)

    # The sidebar's one control: the Year picker for the
    # Overview. Its options and its years line share one
    # source — the active dataset's years (the file's, when
    # a file is in; the loaded company's otherwise) — so the
    # upload is read (and parsed, once) here and handed to
    # the Overview when it renders.
    # Saving in the cloud (Dec 11, 2026): the main saved
    # file loads on sign-in, so invited people see the same
    # numbers without re-uploading. No storage key in the
    # settings: this does nothing and the app behaves as
    # before.
    st.session_state["_saved_by"] = email or ""
    ensure_main_snapshot_loaded()
    parsed_upload, upload_name = current_upload()
    render_year_picker(parsed_upload, frames)
    file_mode = bool(parsed_upload and parsed_upload["ok"])

    visible = tabs_for_role(role)

    # The ACTIVE DATASET: by default the people loaded in the app.
    # When a valid people file is dropped in, a dataset is
    # built FROM THE FILE (cached by the file's hash) and
    # every page, the chat and Export read from it instead.
    # "← Back" on the Overview clears the upload.
    active_frames, active_models = frames, models
    if file_mode:
        bundle = upload_dataset(parsed_upload["frame"])
        if bundle is not None:
            active_frames = dict(bundle["frames"])
            active_models = bundle["models"]

    st.markdown(_NAV_CSS, unsafe_allow_html=True)

    # The page selector renders FIRST and returns the page this
    # run actually shows; the title and caption are written
    # afterwards, into a header container opened before the
    # selector, so they still sit above it on the page. (The
    # caption used to be chosen from the page key the PREVIOUS
    # run had stored, before the selector updated it — so the
    # caption described the page just left, not the one on
    # screen: the people-who-left page opened with the plain Overview
    # caption, and the Overview inherited the "Showing…"
    # suffix on the way back.)
    header = st.container(key="app_header")
    page = _render_page_nav(visible)
    _scroll_to_top_on_page_change(page)
    with header:
        st.title("Workforce Intelligence")
        if page == "board" and not file_mode:
            # The clean Overview carries no numbers the reader
            # hasn't uploaded — including in this caption.
            st.caption(
                "Who is likely to leave voluntarily, why the "
                "statistics point that way, and when — counted "
                "from the file, one row per person — and what "
                "it is worth doing about it."
            )
        elif page == "board":
            # File mode: the caption counts the file on screen,
            # not the data loaded underneath.
            _nums = parsed_upload["numbers"]
            st.caption(
                "Who is likely to leave voluntarily, why the "
                "statistics point that way, and when — counted "
                "from the file, one row per person — and what "
                f"it is worth doing about it. Showing "
                f"{int(_nums['people']):,} people in "
                f"{len(_nums['departments'])} departments, "
                "from the file you dropped in."
            )
        elif file_mode:
            # Upload mode: the caption counts the file on
            # screen — never the built-in dataset's people.
            _nums = parsed_upload["numbers"]
            st.caption(
                "Who is likely to leave voluntarily, why the "
                "statistics point that way, and when — counted "
                "from the file, one row per person — and what "
                f"it is worth doing about it. Showing "
                f"{int(_nums['people']):,} people in "
                f"{len(_nums['departments'])} departments, "
                "from the file you dropped in."
            )
        else:
            st.caption(
                "Who is likely to leave voluntarily, why the "
                "statistics point that way, and when — counted "
                "from the file, one row per person — and what "
                f"it is worth doing about it. Showing "
                f"{int(meta['employees']):,} employees in "
                f"{int(meta['n_departments'])} departments, "
                "from the people loaded in the app."
            )

    # Pages that cannot honestly re-work by quarter or year
    # say so in one plain line when a period is picked —
    # periods are never mixed silently.
    _period_pick = st.session_state.get("overview_year")
    _period_picked = (
        isinstance(_period_pick, str)
        and _period_pick not in ("All years together", ""))
    if _period_picked and page in (
            "risk", "survival", "fairness", "pay_equity",
            "roi", "export"):
        _q = st.session_state.get("overview_quarter")
        _label = (f"{_period_pick}, quarter {_q[1]}"
                  if _q in ("Q1", "Q2", "Q3", "Q4")
                  else str(_period_pick))
        st.markdown(
            f"You picked {_label} in the sidebar. This page "
            f"uses {_every_year_label(active_frames['df'])} "
            f"— the prediction is learned from those "
            f"years, and a single quarter or the whole "
            f"year on its own has too few people to work "
            f"it out from. The Overview and People who "
            f"left and why people might leave pages do "
            f"follow the period you picked.")

    if page == "board":
        render_board_view(
            frames, role,
            upload_state=(parsed_upload, upload_name),
            guide=lambda: _render_start_here(meta, visible))
    elif active_frames.get("counts_only") and page in (
            "overview", "risk", "survival", "fairness", "roi"):
        # A file too small to train from: these pages show the
        # file's counts with the plain line, never fake scores.
        # (Pay & Equity still renders from the file's own pay
        # bands below — band position needs no model — and
        # Export has its own counts handling.)
        render_counts_page(active_frames)
    elif page == "overview":
        render_overview(active_frames, active_models)
    elif page == "risk":
        render_risk_explorer(active_frames, active_models)
    elif page == "survival":
        render_survival_curves(active_frames)
    elif page == "fairness":
        render_fairness_audit(active_frames)
    elif page == "pay_equity":
        render_pay_equity(active_frames)
    elif page == "roi":
        render_roi_calculator(active_frames, active_models)
    elif page == "export":
        render_export_page(active_frames, role)
    _render_page_footer(visible, page)

    # The one floating chat widget — outside the page navigation,
    # so it is on every page (dashboard_lib.chat_widget).
    render_chat_widget(active_frames, active_models, role)


if __name__ == "__main__":
    main()
