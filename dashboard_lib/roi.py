"""ROI Calculator tab.

Estimates the net financial impact of a targeted retention program.

Two cost inputs that are easy to confuse:
  • **Intervention cost per employee** ($) — what HR *spends* on each person
    in the cohort (coaching, training, comp adjustments, etc.). This is a
    flat dollar amount.
  • **Turnover cost per leaver** (× annual salary) — what the company *loses*
    when an employee walks out (recruitment, onboarding, productivity ramp).
    This is a multiplier of the leaver's annual salary, not a flat dollar.

Model
-----
  Let p_i    = predicted 1-year attrition probability for employee i.
      s_i    = annual salary for employee i (MonthlyIncome × 12).
      r      = turnover-cost multiplier (typically 0.5–2.0× annual salary).
      e      = intervention effectiveness (fractional reduction in p_i).
      c      = intervention cost per employee.

  baseline_cost     = Σ p_i · s_i · r                        # cost if we do nothing
  post_cost         = Σ p_i · (1 − e) · s_i · r              # cost after intervention
  intervention_cost = n_cohort · c                           # program budget
  gross_savings     = baseline_cost − post_cost              # turnover averted
                    = e · baseline_cost
  net_savings       = gross_savings − intervention_cost      # after spend
  roi_pct           = net_savings / intervention_cost × 100  # return per dollar
  break_even_cpp    = gross_savings / n_cohort               # max c with ROI ≥ 0

Defaults
--------
  Effectiveness 30% — conservative based on published retention-program
  meta-analyses (actual numbers vary widely by intervention type).
  Turnover cost 1.0× annual salary — middle of the 50–200% range commonly
  cited in HR research.

The numbers are sensitive to the assumption sliders: the purpose of this tab
is *scenario planning*, not a predictive forecast.
"""
from __future__ import annotations

import html as _html

import pandas as pd
import streamlit as st

from .config import (
    CHART_ACCENT,
    CHART_HIGHLIGHT,
    HIGH_RISK_THRESHOLD,
    MODERATE_RISK_THRESHOLD,
)
from .ui import echarts_html, js_fn


# ---------------------------------------------------------------------------
# Benefits by coverage tier (what health coverage adds on top of salary)
#
# Planning assumptions used in this app, set in line with the going rates for
# employer health coverage: what the company pays per employee per
# year for each kind of cover, and the typical share of employees
# on each. The blended average is worked out from the four tiers
# and the mix — it is not a fifth assumption.
# ---------------------------------------------------------------------------

BENEFITS_TIERS = [
    # (coverage, company cost per employee per year, share of employees)
    ("Employee only", 7_800, 0.42),
    ("Employee + spouse", 15_600, 0.18),
    ("Employee + children", 14_200, 0.12),
    ("Family", 19_500, 0.28),
]


def benefits_blended_cost() -> float:
    """The average health-coverage cost per employee per year,
    blending the four tiers by the typical mix."""
    return sum(cost * share for _, cost, share in BENEFITS_TIERS)


def benefits_cohort_cost(cohort_size: int) -> float:
    """Health-coverage cost for a whole group, at the blended rate."""
    return benefits_blended_cost() * int(cohort_size)


def roi_takeaway(risk: pd.DataFrame, df: pd.DataFrame) -> str:
    """The app-written takeaway at the top of the ROI Calculator tab.

    Template text, computed numbers — the page's own maths at its
    starting settings (High + Moderate risk groups, 30%
    effectiveness, $2,000 per person, losing someone costed at 1.0×
    salary), worked out exactly as the calculator below works them
    out, so the paragraph and the page can never disagree.
    """
    cohort = risk.loc[
        risk["RiskTier"].isin(["High Risk", "Moderate Risk"])].copy()
    cohort_full = cohort.join(df[["MonthlyIncome"]], how="left")
    cohort_full["AnnualSalary"] = cohort_full["MonthlyIncome"] * 12
    prob = cohort_full["AttritionProb1Yr"]
    base_leavers = float(prob.sum())
    baseline = float((prob * cohort_full["AnnualSalary"] * 1.0).sum())
    gross = 0.30 * baseline
    spend = len(cohort_full) * 2_000
    net = gross - spend
    roi_pct = (net / spend * 100) if spend else 0.0
    avoided = base_leavers * 0.30
    return (
        f"At the starting settings — acting on the "
        f"{len(cohort_full):,} people in the High and Moderate "
        f"risk groups — the program is expected to stop about "
        f"{avoided:.0f} of the {base_leavers:.0f} people "
        f"expected to leave, and to save about **${net:,.0f}** "
        f"after what "
        f"it costs, a return of **{roi_pct:+.0f}%** on the spend. "
        f"Change the settings below and every number moves with "
        f"them."
    )


def render_roi_calculator(frames: dict) -> None:
    """Render the ROI Calculator tab."""
    risk = frames["risk"]
    df = frames["df"]

    # The short explainer, FIRST (Dec 9 fix round, J1): what a
    # program is, what the reader sets, and the starting
    # guesses stated as guesses — in plain bullets, before any
    # controls.
    st.markdown(
        "**What this page does, in short:**\n\n"
        "- A \"program\" here means anything done to keep "
        "people — pay reviews, coaching for managers, stay "
        "interviews, training.\n"
        "- You set what the program costs for each person and "
        "how much it cuts leaving; the page works out whether "
        "acting pays for itself, in yearly US dollars.\n"
        "- It starts with these guesses: the program cuts each "
        "person's chance of leaving by 30%, costs $2,000 per "
        "person per year, and losing someone costs one year of "
        "their pay — the middle of the half-a-year to two-years "
        "range published HR research gives. Change any of them "
        "and every number moves."
    )

    # The benefits planning figures sit with the explainer, as
    # an Assumptions block (Dec 9 fix round, J3) — not at the
    # foot of the page.
    _render_benefits_assumptions()

    st.info(roi_takeaway(risk, df))

    # ---- Formula reference ---------------------------------------------
    # Surfaces the maths the rest of the tab is computing. Tucked in an
    # expander so it doesn't push the inputs below the fold for the common
    # case where the user just wants to play with sliders.
    _render_formula_reference()

    # ---- Inputs ---------------------------------------------------------
    cohort, effectiveness, cost_per_emp, replacement_mult = _render_inputs(risk)

    if cohort.empty:
        st.warning(
            "No employees match the group you picked. Widen the choices above."
        )
        return

    # ---- Compute financial impact --------------------------------------
    # Join cohort (which carries probabilities + tiers) to df (which carries
    # MonthlyIncome) on the shared row index so we can compute salary-based
    # costs per employee.
    cohort_full = cohort.join(
        df[["MonthlyIncome"]], how="left"
    )
    cohort_full["AnnualSalary"] = cohort_full["MonthlyIncome"] * 12

    baseline = (
        cohort_full["AttritionProb1Yr"]
        * cohort_full["AnnualSalary"]
        * replacement_mult
    )
    post = (
        cohort_full["AttritionProb1Yr"]
        * (1 - effectiveness)
        * cohort_full["AnnualSalary"]
        * replacement_mult
    )

    baseline_cost = float(baseline.sum())
    post_cost = float(post.sum())
    intervention_cost = float(len(cohort_full) * cost_per_emp)
    gross_savings = baseline_cost - post_cost
    net_savings = gross_savings - intervention_cost
    # Guard against divide-by-zero when the user zeros out the budget.
    roi_pct = (net_savings / intervention_cost * 100) if intervention_cost > 0 else 0.0

    # Highest cost-per-employee that still produces non-negative ROI given
    # the current cohort, effectiveness, and turnover-cost assumptions:
    #   net_savings ≥ 0 ⇔ gross_savings ≥ n · c ⇔ c ≤ gross_savings / n
    # This is the headline number a planner needs to know "is my budget
    # realistic?" — surfaced as a KPI tile and a coloured callout below.
    break_even_cpp = (
        gross_savings / len(cohort_full) if len(cohort_full) > 0 else 0.0
    )

    expected_leavers_base = float(cohort_full["AttritionProb1Yr"].sum())
    expected_leavers_post = float(
        (cohort_full["AttritionProb1Yr"] * (1 - effectiveness)).sum()
    )

    # ---- The headline result, big, at the top of the results --
    _render_net_saving_banner(net_savings)

    # ---- KPI row --------------------------------------------------------
    _render_kpi_row(
        cohort_size=len(cohort_full),
        expected_leavers_base=expected_leavers_base,
        expected_leavers_post=expected_leavers_post,
        net_savings=net_savings,
        roi_pct=roi_pct,
        break_even_cpp=break_even_cpp,
        cost_per_emp=cost_per_emp,
    )

    # Plain-English summary of the relationship between current spend and
    # break-even. Renders just below the KPI tiles so the callout's colour
    # (success/warning) reinforces the same signal as the ROI metric above.
    _render_break_even_callout(
        cost_per_emp=cost_per_emp,
        break_even_cpp=break_even_cpp,
        effectiveness=effectiveness,
    )

    st.divider()

    # ---- Cost comparison chart ------------------------------------------
    _render_cost_chart(
        baseline_cost=baseline_cost,
        post_cost=post_cost,
        intervention_cost=intervention_cost,
        net_savings=net_savings,
    )

    st.divider()

    # ---- Sensitivity ---------------------------------------------------
    _render_sensitivity(cohort_full, cost_per_emp, replacement_mult,
                        effectiveness, net_savings)

    st.divider()

    # ---- Benefits, for this group -----------------------------------
    # The planning figures themselves live in the Assumptions
    # block at the top of the page (J3); what remains here is
    # the one line that depends on the group picked above.
    _total_benefits = benefits_cohort_cost(len(cohort_full))
    st.markdown(
        f"For the {len(cohort_full):,} people in the group "
        f"above, health coverage alone comes to about "
        f"**${_total_benefits:,.0f}** a year, at the planning "
        "figures in the Assumptions block at the top of this "
        "page."
    )

    # ---- Assumptions footer --------------------------------------------
    st.caption(
        f"**What this scenario assumes:** "
        f"a group of {len(cohort_full)} employees \u00b7 "
        f"the program cuts each person's chance of leaving by {effectiveness * 100:.0f}% \u00b7 "
        f"program cost \\${cost_per_emp:,.0f} per employee \u00b7 "
        f"losing an employee costs {replacement_mult:.1f}\u00d7 their annual salary. "
        "Published HR research puts the cost of losing an employee between "
        "0.5\u00d7 and 2.0\u00d7 annual salary, depending on how senior the role is. "
        "Treat these results as \"what if\" planning, not a forecast."
    )


# ---------------------------------------------------------------------------
# Formula reference
# ---------------------------------------------------------------------------

def _render_formula_reference() -> None:
    """Collapsible explainer of the ROI formula.

    Mirrors the docstring at the top of this module in user-facing form so
    the dashboard is self-documenting — a stakeholder can see exactly how
    each KPI is computed without opening the source. Closed by default to
    keep the tab compact for the common "tweak the sliders" workflow.
    """
    with st.expander("How is this worked out? (the maths, in plain words)"):
        st.markdown(
            "In plain words first: for each person, take their chance of "
            "leaving, multiply it by their salary and by what losing "
            "someone costs, and add it up for the whole group. Then do the "
            "same sum with the chance of leaving reduced by the program, "
            "and compare. The formulas below say exactly that, using "
            "letters: for each employee $i$ in the group you picked, $p_i$ "
            "is their predicted chance of leaving within a year, $s_i$ is "
            "their annual salary, $r$ is the **turnover-cost multiplier** "
            "(how many times a year's salary it costs when someone "
            "leaves), $e$ is **how much the program cuts the chance of "
            "leaving**, $c$ is the **program cost per employee** (a flat "
            "dollar amount for each person you act on), and $n$ is the "
            "number of people in the group:"
        )

        # One LaTeX block per formula followed by a plain-English gloss.
        # The interleaved format keeps each definition next to its formula
        # so the reader doesn't have to map symbols to names mentally.
        st.latex(r"\text{baseline\_cost} = \sum_{i=1}^{n} p_i \cdot s_i \cdot r")
        st.markdown(
            "**Starting cost (\u201cbaseline\u201d)** — the expected loss "
            "from people leaving if we **do nothing**. Each employee adds "
            "*(their chance of leaving) \u00d7 (their salary) \u00d7 (the "
            "turnover-cost multiplier)*, added up across the whole group."
        )

        st.latex(r"\text{post\_cost} = \sum_{i=1}^{n} p_i \cdot (1 - e) \cdot s_i \cdot r")
        st.markdown(
            "**Cost after the program** — the expected loss from people "
            "leaving **after** the program runs. The same sum as the "
            "starting cost, but every employee's chance of leaving is "
            "reduced by the program's effectiveness, $e$."
        )

        st.latex(r"\text{intervention\_cost} = n \cdot c")
        st.markdown(
            "**Program cost** — the total spend on the program. The "
            "same for everyone in the group: number of employees you act "
            "on \u00d7 cost per employee."
        )

        st.latex(
            r"\text{gross\_savings} = \text{baseline\_cost} - \text{post\_cost} "
            r"= e \cdot \sum_{i=1}^{n} p_i \cdot s_i \cdot r"
        )
        st.markdown(
            "**Total savings before costs (\u201cgross savings\u201d)** "
            "— the leaving costs the program **prevents**, before paying "
            "for the program itself. It is the same as \"effectiveness "
            "\u00d7 starting cost\" — the share of the expected losses "
            "that never happen."
        )

        st.latex(r"\text{net\_savings} = \text{gross\_savings} - \text{intervention\_cost}")
        st.markdown(
            "**Net savings** — what is left after paying for the program. "
            "A positive number means acting created more value than it "
            "cost; a negative number means it did not."
        )

        st.latex(
            r"\text{ROI \%} = \frac{\text{net\_savings}}{\text{intervention\_cost}} "
            r"\times 100"
        )
        st.markdown(
            "**ROI %** (return on investment) — what you get back for each "
            "dollar spent, as a percentage. An ROI of *+200%* means every "
            "\\$1 of program spend prevented \\$2 of leaving costs, on "
            "top of paying for itself. *0%* is the break-even line — "
            "below it, the program loses money."
        )

        st.latex(
            r"\text{break\_even\_cpp} = \frac{\text{gross\_savings}}{n} "
            r"= \frac{e \cdot \sum p_i \cdot s_i \cdot r}{n}"
        )
        st.markdown(
            "**Break-even cost per employee** — the most you could spend "
            "per person ($c$) before the program stops paying for "
            "itself. Above it, the program loses money; below it, every "
            "dollar you are under that line adds straight to the savings."
        )

        st.markdown(
            "The turnover-cost multiplier $r$ sets each leaver's loss at a "
            "typical multiple of annual salary (0.5×–2.0×), to cover "
            "recruiting, onboarding, and the time it takes a new hire to "
            "get fully up to speed. How well the program works ($e$) is "
            "the biggest judgement call — the *What if we are wrong?* "
            "chart below tries every value from 0% to 80% so you can see "
            "how much the answer depends on it."
        )


def _render_benefits_assumptions() -> None:
    """The benefits planning figures, as an Assumptions block
    in the explainer area (Dec 9 fix round, J3).

    Context for the money on this page: the calculator works in
    salaries and program costs, but a person's real cost to the
    company also carries their health coverage. The four tiers
    and the typical mix are planning assumptions (see the note
    in the code at BENEFITS_TIERS); the blended average is
    worked out from them. Nothing here feeds the calculator's
    own sums.
    """
    st.subheader("Assumptions — what benefits add")
    st.markdown(
        "Benefit costs are not in your file — these are "
        "standard planning figures (what employers typically "
        "pay per person for each kind of coverage) that the "
        "app uses until a company puts in its own."
    )
    table = pd.DataFrame(
        {
            "Coverage": [name for name, _, _ in BENEFITS_TIERS],
            "Share of employees": [
                f"{share * 100:.0f}%" for _, _, share in BENEFITS_TIERS
            ],
            "Cost per employee, per year": [
                f"${cost:,.0f}" for _, cost, _ in BENEFITS_TIERS
            ],
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.markdown(
        "With that typical mix, the average comes to about "
        "**$13,250** per employee per year."
    )


def _render_net_saving_banner(net_savings: float) -> None:
    """The headline result, impossible to miss (Dec 9 fix
    round, J2): the net saving, big, at the top of the results.
    It re-renders with the controls, so it always shows the
    current settings' figure. The words carry the verdict —
    the colour only backs them up."""
    positive = net_savings > 0
    verdict = ("the program pays for itself"
               if positive else "the program loses money")
    color = "#1B5E20" if positive else "#B71C1C"
    st.html(
        f"""<style>
  .roi-net {{ font-family: "Source Sans Pro", sans-serif; color: #31333F;
              border: 1px solid #C9D4E4; border-left: 6px solid #1F6FD6;
              border-radius: 12px; background: #EFF4FB;
              padding: 14px 18px; margin: 6px 0 12px 0; }}
  .roi-net-label {{ font-size: 1rem; color: #3C4048;
                    line-height: 1.35; }}
  .roi-net-value {{ display: block; font-size: clamp(30px, 3vw, 44px);
                    font-weight: 700; color: {color};
                    letter-spacing: -0.01em; line-height: 1.15; }}
  .roi-net-sub {{ font-size: 0.95rem; color: #3C4048; }}
</style>
<div class="roi-net">
  <div class="roi-net-label">Money saved after program costs</div>
  <span class="roi-net-value">${net_savings:,.0f}</span>
  <div class="roi-net-sub">Net saving per year — {verdict}.</div>
</div>"""
    )


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _render_inputs(
    risk: pd.DataFrame,
) -> tuple[pd.DataFrame, float, float, float]:
    """Render the four input controls and return the selected cohort + assumptions.

    Returned tuple: (cohort dataframe, effectiveness, cost_per_employee,
    replacement_multiplier).
    """
    st.subheader("Scenario inputs")

    c1, c2 = st.columns(2)

    with c1:
        # Format the tier cut-offs from config so the help string stays in
        # sync with the notebook's actual band edges.
        _high = int(round(HIGH_RISK_THRESHOLD * 100))
        _mod = int(round(MODERATE_RISK_THRESHOLD * 100))
        tiers = st.multiselect(
            "Risk groups to act on",
            options=["High Risk", "Moderate Risk", "Low Risk"],
            default=["High Risk", "Moderate Risk"],
            help=(
                "Which employees the program acts on. The groups are the "
                "fair Cox model's bands for the chance of leaving within "
                "1 year (the Cox model predicts when people leave, and "
                "this one was built without gender, age or race): "
                f"High Risk > {_high}%, "
                f"Moderate Risk > {_mod}% up to {_high}%, "
                f"Low Risk ≤ {_mod}%. "
                "High Risk only is the most focused option; adding "
                "Moderate Risk covers more people."
            ),
        )
        effectiveness = st.slider(
            "How well the program works",
            min_value=0.0,
            max_value=0.8,
            value=0.30,
            step=0.05,
            format="%.0f%%",
            help="How much the program cuts each employee's chance of "
            "leaving. 30% is a cautious starting guess — programs aimed "
            "at a small, specific group can reach 50%, broad ones are "
            "often under 20%.",
        )

    with c2:
        # Two cost inputs deliberately phrased in parallel so the reader can
        # tell them apart at a glance:
        #   • "Intervention cost per employee"  — what we *spend* on each
        #     person targeted (flat dollars).
        #   • "Turnover cost per leaver"        — what we *lose* when someone
        #     who would have left actually leaves (× their annual salary).
        # Earlier copy used "Cost per employee" and "Replacement cost", which
        # users sometimes interpreted as the same thing in different units.
        cost_per_emp = st.number_input(
            "What the program costs for each person in the group (per year)",
            min_value=0,
            max_value=25_000,
            value=2_000,
            step=250,
            help="What HR *spends* per person in the group on the "
            "program to keep them — coaching, training, shares, or pay "
            "adjustments. The same flat dollar amount for every person "
            "you act on, not just the ones who would have left.",
        )
        replacement_mult = st.slider(
            "Cost when someone leaves (× annual salary)",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="What the company *loses* when an employee walks out — "
            "recruiting, onboarding, and the time a replacement takes to "
            "get up to speed — stated as a multiple of their annual "
            "salary. Industry research puts this at 50–200% of annual "
            "salary, depending on how senior the role is.",
        )

    cohort = risk.loc[risk["RiskTier"].isin(tiers)].copy()
    return cohort, float(effectiveness), float(cost_per_emp), float(replacement_mult)


# ---------------------------------------------------------------------------
# Output sections
# ---------------------------------------------------------------------------

def _kpi_card(
    label: str,
    value: str,
    sub: str | None = None,
    sub_color: str | None = None,
) -> None:
    """One Projected impact card, in the Board count-up cards' style.

    ``st.metric`` truncated the long labels and values in this
    six-across row, so the cards are custom HTML in the same visual
    language as :func:`dashboard_lib.ui.count_up_metric` (same
    label / value / sub-line structure and typeface): the label and
    value are shown in full — the value is ``nowrap`` with a
    clamped font size sized to fit the whole string, and nothing
    is hidden behind overflow clipping.
    """
    sub_html = ""
    if sub:
        style = f" style='color:{sub_color}'" if sub_color else ""
        sub_html = (
            f"<div class='roi-kpi-sub'{style}>{_html.escape(sub)}</div>"
        )
    st.html(
        f"""<style>
  .roi-kpi {{ font-family: "Source Sans Pro", sans-serif; color: #31333F;
              border: 1px solid #C9D4E4; border-radius: 12px;
              background: #FFFFFF; padding: 12px 14px; }}
  .roi-kpi-label {{ font-size: 0.875rem; color: #3C4048;
                    line-height: 1.35; min-height: 4.05em;
                    margin-bottom: 0.25rem; }}
  .roi-kpi-value {{ display: block; width: 100%; white-space: nowrap;
                    font-size: clamp(16px, 1.35vw, 24px); font-weight: 600;
                    letter-spacing: -0.01em; line-height: 1.15; }}
  .roi-kpi-sub {{ font-size: 0.875rem; color: #3C4048;
                  margin-top: 0.15rem; line-height: 1.35; }}
</style>
<div class="roi-kpi">
  <div class="roi-kpi-label">{_html.escape(label)}</div>
  <div class="roi-kpi-value">{_html.escape(value)}</div>
  {sub_html}
</div>"""
    )


def _render_kpi_row(
    *,
    cohort_size: int,
    expected_leavers_base: float,
    expected_leavers_post: float,
    net_savings: float,
    roi_pct: float,
    break_even_cpp: float,
    cost_per_emp: float,
) -> None:
    """The main outputs: cohort size, avoided departures, net savings, ROI %,
    and the break-even cost-per-employee at the current assumptions.

    Rendered as custom KPI cards (see :func:`_kpi_card`), not
    ``st.metric``: the metric row truncated the labels and values.
    Every label, value and delta below is the full text of what the
    metric tiles showed, unshortened.
    """
    st.subheader("Projected impact")

    avoided = expected_leavers_base - expected_leavers_post

    # Delta = (current spend − break-even). Positive means the user is
    # over-spending; negative means there's headroom. The sub-line
    # states it in full words and figures, coloured green when the
    # spend sits below break-even and red when above — the colour
    # only reinforces the words, it never carries the meaning alone
    # (the break-even callout below the cards says the same thing in
    # a full sentence).
    delta_dollar = cost_per_emp - break_even_cpp
    delta_sign = "+" if delta_dollar >= 0 else "−"
    delta_text = (
        f"{delta_sign}${abs(delta_dollar):,.0f} vs break-even"
    )
    delta_color = "#B71C1C" if delta_dollar > 0 else "#1B5E20"

    # Six cards fits comfortably on a wide layout and keeps the headline
    # ROI card in the centre, with break-even as the right-most card so
    # it reads like the answer to "how much could I have spent?".
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        _kpi_card("People in the group", f"{cohort_size:,}")
    with c2:
        _kpi_card(
            "Expected to leave without the program",
            f"{expected_leavers_base:.1f}",
        )
    with c3:
        _kpi_card(
            "Expected to leave with the program",
            f"{expected_leavers_post:.1f}",
            sub=f"{avoided:.1f} fewer people leaving",
            sub_color="#1B5E20",
        )
    with c4:
        _kpi_card(
            "Money saved after program costs",
            f"${net_savings:,.0f}",
        )
    with c5:
        _kpi_card(
            "Return on every $1 spent",
            f"{roi_pct:+.0f}%",
        )
    with c6:
        _kpi_card(
            "Break-even program cost per person",
            f"${break_even_cpp:,.0f}",
            sub=delta_text,
            sub_color=delta_color,
        )


def _render_break_even_callout(
    *,
    cost_per_emp: float,
    break_even_cpp: float,
    effectiveness: float,
) -> None:
    """Coloured plain-English summary of where the user sits vs. break-even.

    The KPI tile above shows the *number*; this banner explains the *story*
    in one sentence and gives concrete next steps when the program is
    underwater. Three states:

      • effectiveness == 0 — no program can ever break even (degenerate).
      • cost_per_emp ≤ break_even_cpp — green, program makes money.
      • cost_per_emp >  break_even_cpp — yellow warning, with a remedy list.
    """
    # Streamlit renders ``st.success`` / ``st.warning`` content as markdown,
    # and markdown treats ``$...$`` as inline LaTeX. Bare dollar amounts in
    # the same line therefore get pulled into a math span, italicising the
    # text between them. Escape every literal dollar sign with a backslash
    # so it renders as a $ rather than opening a math block.
    if effectiveness <= 0 or break_even_cpp <= 0:
        # With zero effectiveness, savings = 0 and any positive spend loses
        # money — call this out explicitly rather than showing a $0 break-even
        # which reads ambiguously.
        st.warning(
            "If the program makes **no difference at all (0% "
            "effectiveness)**, it can never pay for itself, however little "
            "you spend. Move the *How well the program works* slider "
            "above 0% to see useful break-even numbers."
        )
        return

    if cost_per_emp <= break_even_cpp:
        headroom = break_even_cpp - cost_per_emp
        st.success(
            f"At these assumptions, break-even cost per employee is "
            f"approximately **\\${break_even_cpp:,.0f}**. Your spend of "
            f"**\\${cost_per_emp:,.0f}** sits **\\${headroom:,.0f} below** "
            f"that line, so the program is in positive-ROI territory."
        )
        return

    overspend = cost_per_emp - break_even_cpp
    st.warning(
        f"At these assumptions, break-even cost per employee is approximately "
        f"**\\${break_even_cpp:,.0f}**. Your spend of **\\${cost_per_emp:,.0f}** "
        f"is **\\${overspend:,.0f} above** that line, so the program loses "
        f"money. To fix that, spend less per employee, make the program "
        f"work better, or limit it to higher-risk employees only."
    )


def _cost_chart_echarts_options(
    *,
    baseline_cost: float,
    post_cost: float,
    intervention_cost: float,
    net_savings: float,
) -> dict:
    """The money chart as interactive ECharts options.

    Two bars — "Do nothing" (all of it the cost of people
    leaving) and "Intervene" (the remaining leaving cost with
    the program cost stacked on top) — in the app palette.
    Every segment carries its dollar value as a direct label,
    each bar's total sits on top of it, and the hover tooltip
    spells the bar out. The net-savings verdict is the chart's
    title, exactly as the static figure's title carried it.
    Replaces a static figure; the figures are unchanged.
    """
    money_label = js_fn(
        "function (p) { return '$' + Number(p.value)"
        ".toLocaleString('en-US'); }")
    total_intervene = post_cost + intervention_cost
    return {
        "title": {
            "text": (
                f"Net savings: ${net_savings:,.0f}"
                + ("  (the program pays for itself)"
                   if net_savings > 0
                   else "  (the program loses money)")),
            "left": "3%",
            "textStyle": {"fontSize": 15, "color": "#31333F"},
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": js_fn(
                "function (ps) { var total = 0; var out = "
                "ps[0].name; ps.forEach(function (p) { if (p.seriesName "
                "!== 'Total') { total += Number(p.value); out += "
                "'<br/>' + p.marker + ' ' + p.seriesName + ': $' + "
                "Number(p.value).toLocaleString('en-US'); } }); "
                "return out + '<br/><strong>Total: $' + "
                "total.toLocaleString('en-US') + '</strong>'; }"),
        },
        "legend": {
            "data": ["Cost of people leaving", "Program cost"],
            "bottom": 0,
            "textStyle": {"fontSize": 12},
        },
        "grid": {
            "left": "3%", "right": "4%", "top": 56, "bottom": 48,
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "data": ["Do nothing", "Intervene"],
            "axisLabel": {"fontSize": 13, "color": "#31333F"},
            "axisTick": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "name": "Cost per year (USD)",
            "nameTextStyle": {"fontSize": 12},
            "axisLabel": {
                "fontSize": 12,
                "formatter": js_fn(
                    "function (v) { return '$' + "
                    "Number(v).toLocaleString('en-US'); }"),
            },
        },
        "series": [
            {
                "name": "Cost of people leaving",
                "type": "bar",
                "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
                "stack": "total",
                "barWidth": "46%",
                "data": [round(baseline_cost), round(post_cost)],
                "itemStyle": {"color": CHART_HIGHLIGHT},
                "label": {
                    "show": True, "position": "inside",
                    "fontSize": 12, "color": "#FFFFFF",
                    "fontWeight": "bold", "formatter": money_label,
                },
            },
            {
                "name": "Program cost",
                "type": "bar",
                "emphasis": {"itemStyle": {"color": CHART_HIGHLIGHT, "borderColor": "#10243E", "borderWidth": 1}},
                "stack": "total",
                "barWidth": "46%",
                "data": [0, round(intervention_cost)],
                "itemStyle": {"color": CHART_ACCENT},
                "label": {
                    "show": True, "position": "inside",
                    "fontSize": 12, "color": "#FFFFFF",
                    "fontWeight": "bold",
                    "formatter": js_fn(
                        "function (p) { return p.value ? '$' + "
                        "Number(p.value).toLocaleString('en-US') "
                        ": ''; }"),
                },
            },
            {
                # Invisible carrier for each bar's total label.
                "name": "Total",
                "type": "bar",
                "barGap": "-100%",
                "barWidth": "46%",
                "data": [round(baseline_cost),
                         round(total_intervene)],
                "itemStyle": {"color": "transparent"},
                "label": {
                    "show": True, "position": "top",
                    "fontSize": 13, "color": "#31333F",
                    "fontWeight": "bold", "formatter": money_label,
                },
                "tooltip": {"show": False},
                "silent": True,
                "z": -1,
            },
        ],
    }


def _render_cost_chart(
    *,
    baseline_cost: float,
    post_cost: float,
    intervention_cost: float,
    net_savings: float,
) -> None:
    """Side-by-side: cost of doing nothing vs cost after the program."""
    st.subheader("Where the money goes")
    st.markdown(
        "Hover over a bar to find out what each part costs.")

    echarts_html(
        _cost_chart_echarts_options(
            baseline_cost=baseline_cost,
            post_cost=post_cost,
            intervention_cost=intervention_cost,
            net_savings=net_savings,
        ),
        380,
    )
    st.caption(
        f"In words: doing nothing costs about "
        f"${baseline_cost:,.0f} a year in people leaving. With "
        f"the program, about ${post_cost:,.0f} of leaving cost "
        f"remains and the program itself costs about "
        f"${intervention_cost:,.0f} — "
        + (f"saving about ${net_savings:,.0f} a year."
           if net_savings > 0
           else f"about ${abs(net_savings):,.0f} a year more "
                f"than doing nothing.")
    )


def _sensitivity_marker(levels, rois, effectiveness,
                        net_savings):
    """The "You are here" pin for the sensitivity chart (Dec 9
    fix round, J2): the sweep point nearest the reader's
    current effectiveness setting, labelled with what that
    setting saves."""
    idx = min(range(len(levels)),
              key=lambda i: abs(levels[i] - effectiveness))
    return {
        "symbol": "pin",
        "symbolSize": 54,
        "itemStyle": {"color": CHART_HIGHLIGHT},
        "label": {
            "show": True,
            "position": "top",
            "distance": 8,
            "fontSize": 12,
            "fontWeight": "bold",
            "color": "#10243E",
            "formatter": (
                "You are here — saves about "
                f"${net_savings:,.0f}"),
        },
        "data": [{"coord": [idx, round(rois[idx], 1)]}],
    }


def _render_sensitivity(
    cohort_full: pd.DataFrame,
    cost_per_emp: float,
    replacement_mult: float,
    effectiveness: float = 0.30,
    net_savings: float = 0.0,
) -> None:
    """How does ROI move if the effectiveness assumption is wrong?"""
    st.subheader("What if we are wrong about how well it works?")
    st.caption(
        "How well the program works is the biggest judgement call here "
        "(this check is called a sensitivity analysis). This chart tries "
        "every value from 0% to 80% while keeping the cost per employee "
        "and the cost of losing someone fixed, so you can see the point "
        "where the program starts to pay for itself."
    )

    # Sweep effectiveness in 5% steps and compute the resulting ROI %.
    levels = [i / 100 for i in range(0, 81, 5)]
    rois = []
    base_turnover = (
        cohort_full["AttritionProb1Yr"]
        * cohort_full["MonthlyIncome"]
        * 12
        * replacement_mult
    ).sum()
    spend = len(cohort_full) * cost_per_emp

    for e in levels:
        saved = base_turnover * e
        net = saved - spend
        rois.append((net / spend * 100) if spend > 0 else 0.0)

    st.markdown(
        "Hover over the line to find out the return at each "
        "level of how well the program works.")
    # Interactive ECharts line (hover reads out the ROI at any
    # effectiveness), with the break-even line drawn and named
    # on the chart — replaces a static figure; the sweep values
    # are unchanged.
    echarts_html(
        {
            "title": {
                "text": ("How well does the program need to work, "
                         "at this spend?"),
                "left": "3%",
                "textStyle": {"fontSize": 15, "color": "#31333F"},
            },
            "tooltip": {
                "trigger": "axis",
                "formatter": js_fn(
                    "function (ps) { var p = ps[0]; return "
                    "'If the program works ' + p.name + "
                    "'<br/>Return on investment: ' + "
                    "Number(p.value).toFixed(1) + '%'; }"),
            },
            "grid": {
                "left": "3%", "right": "4%", "top": 56,
                "bottom": 56, "containLabel": True,
            },
            "xAxis": {
                "type": "category",
                "data": [f"{l * 100:.0f}%" for l in levels],
                "name": "How well the program works (%)",
                "nameLocation": "middle",
                "nameGap": 30,
                "axisLabel": {"fontSize": 12},
                "nameTextStyle": {"fontSize": 13},
            },
            "yAxis": {
                "type": "value",
                "name": "Return on investment, ROI (%)",
                "nameTextStyle": {"fontSize": 12},
                "axisLabel": {
                    "fontSize": 12,
                    "formatter": js_fn(
                        "function (v) { return v + '%'; }"),
                },
            },
            "series": [{
                "type": "line",
                "emphasis": {"focus": "series",
                             "lineStyle": {"width": 4}},
                "data": [round(r, 1) for r in rois],
                "symbol": "circle",
                "symbolSize": 7,
                "lineStyle": {"width": 3, "color": CHART_ACCENT},
                "itemStyle": {"color": CHART_ACCENT},
                # The current setting, marked and labelled
                # (Dec 9 fix round, J2): where the reader's own
                # slider sits on this sweep, and what it saves.
                "markPoint": _sensitivity_marker(
                    levels, rois, effectiveness, net_savings),
                "markLine": {
                    "symbol": "none",
                    "silent": True,
                    "label": {
                        "formatter": "Break-even",
                        "position": "insideEndTop",
                        "fontSize": 12,
                        "color": "#44546A",
                    },
                    "lineStyle": {
                        "color": "#607D8B", "type": "dashed",
                        "width": 1.5,
                    },
                    "data": [{"yAxis": 0}],
                },
            }],
        },
        340,
    )

    # Find and show the break-even effectiveness — the point where ROI crosses 0.
    break_even = next(
        (l * 100 for l, r in zip(levels, rois) if r >= 0),
        None,
    )
    if break_even is not None:
        st.markdown(
            f"**How well it needs to work to break even:** approximately "
            f"**{break_even:.0f}%** at this group size and budget."
        )
    else:
        st.markdown(
            "**How well it needs to work to break even:** not reached "
            "within 0–80% at this spend. Consider limiting the program "
            "to a smaller, higher-risk group or reducing the cost per "
            "employee."
        )
