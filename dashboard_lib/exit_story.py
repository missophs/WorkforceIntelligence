"""Exit Story view — a per-employee narrative for the Risk Explorer.

For the employee already selected in the Risk Explorer, this module builds
three connected views, all in plain English and all generated from that
person's own row, their SHAP values, and simple peer statistics — no
language model is involved at run time, and no number is invented:

  1. **The story** — a short paragraph: who they are, the strongest
     pressures pushing them toward the door (with the actual numbers),
     the strongest anchors still holding them, and a closing line that
     matches their risk tier.
  2. **Pressures vs anchors** — the person's SHAP values split by sign:
     positive contributions are "what's pushing them out", negative ones
     are "what's holding them".
  3. **People like them** — peer context: the employee compared with
     colleagues in the same department, job role, and job-level group
     (the grouping widens only if that cohort is too small to be fair).

The idea — telling one employee's exit as a story of accumulating
pressures and eroding anchors, with peer context — is inspired by the
open-source *Exit Narrative Generator* by Amirhossein Honardoust
(MIT licence). The implementation here is original to this codebase and
runs on the active company's own data and models.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .ui import decode_onehot


# ---------------------------------------------------------------------------
# Plain-English labels for SHAP features
# ---------------------------------------------------------------------------
# The SHAP chart elsewhere in the Risk Explorer shows raw column names.
# The story view is meant to be read by a manager, so every feature gets a
# short human label. Several raw columns can share one label (a feature and
# its log transform, say) — the pressures/anchors lists keep only the
# strongest entry per label so "Pay" never appears twice.
FEATURE_LABELS: dict[str, str] = {
    "MonthlyIncome": "Pay",
    "MonthlyIncome_log": "Pay",
    "DailyRate": "Pay rate",
    "HourlyRate": "Pay rate",
    "MonthlyRate": "Pay rate",
    "PercentSalaryHike": "Last pay rise",
    "OverTime": "Overtime",
    "BenefitsSatisfaction": "Benefits package",
    "YearsSinceLastPromotion": "Wait for a promotion",
    "YearsSinceLastPromotion_log": "Wait for a promotion",
    "PromotionLagRatio": "Wait for a promotion",
    "StockOptionLevel": "Stock options",
    "JobSatisfaction": "How much they like the job",
    "EnvironmentSatisfaction": "Work environment",
    "RelationshipSatisfaction": "Relationships at work",
    "WorkLifeBalance": "Work-life balance",
    "JobInvolvement": "Feeling involved in the work",
    "SatisfactionMean": "Overall satisfaction",
    "SatisfactionMin": "Lowest satisfaction score",
    "SatisfactionStd": "Up-and-down satisfaction scores",
    "LowSatisfactionFlag": "A very low satisfaction score",
    "WLBJobComposite": "Work-life balance and involvement",
    "YearsAtCompany": "Time at the company",
    "YearsAtCompany_log": "Time at the company",
    "YearsInCurrentRole": "Time in the current role",
    "YearsWithCurrManager": "Time with the current manager",
    "TotalWorkingYears": "Total years worked",
    "TotalWorkingYears_log": "Total years worked",
    "TenureCompanyRatio": "Share of career spent here",
    "TenureRoleRatio": "Share of time here spent in this role",
    "TenureManagerRatio": "Share of time here with this manager",
    "AvgTenurePerCompany": "Short stays at past employers",
    "NumCompaniesWorked": "Number of past employers",
    "NumCompaniesWorked_log": "Number of past employers",
    "JobLevel": "Job level",
    "CareerStage": "Career stage",
    "Age": "Age",
    "DistanceFromHome": "Commute distance",
    "TrainingTimesLastYear": "Training last year",
    "PerformanceRating": "Performance rating",
    "Education": "Education level",
    "Gender": "Gender",
    "BusinessTravel_Travel_Frequently": "Frequent business travel",
    "BusinessTravel_Travel_Rarely": "Occasional business travel",
    "BusinessTravel_Non-Travel": "No business travel",
}


def feature_label(feature: str) -> str:
    """Plain-English label for a SHAP feature column name."""
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    # One-hot columns read naturally once the prefix is spelled out.
    for prefix, wording in (
        ("Department_", "Department — "),
        ("JobRole_", "Job — "),
        ("MaritalStatus_", "Marital status — "),
        ("EducationField_", "Field of study — "),
    ):
        if feature.startswith(prefix):
            return wording + feature[len(prefix):]
    return feature.replace("_", " ")


# ---------------------------------------------------------------------------
# Pressures vs anchors (SHAP split by sign)
# ---------------------------------------------------------------------------

def split_pressures_anchors(
    shap_series: pd.Series, top_n: int = 5
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Split one employee's SHAP values into pressures and anchors.

    Returns ``(pressures, anchors)``: lists of ``(label, shap)`` pairs,
    strongest first. Pressures have positive SHAP (push toward leaving);
    anchors have negative SHAP (push toward staying). Entries that share
    a plain-English label are de-duplicated, keeping the strongest.
    """
    by_label: dict[str, float] = {}
    for feature, value in shap_series.items():
        label = feature_label(str(feature))
        if label not in by_label or abs(value) > abs(by_label[label]):
            by_label[label] = float(value)

    pressures = sorted(
        ((lab, v) for lab, v in by_label.items() if v > 0),
        key=lambda t: t[1],
        reverse=True,
    )[:top_n]
    anchors = sorted(
        ((lab, v) for lab, v in by_label.items() if v < 0),
        key=lambda t: t[1],
    )[:top_n]
    return pressures, anchors


# ---------------------------------------------------------------------------
# Peer context ("people like them")
# ---------------------------------------------------------------------------

def peer_group(df: pd.DataFrame, emp_row: pd.Series) -> tuple[pd.Index, str]:
    """Find the peer cohort for an employee, widening only if needed.

    Peers are colleagues in the same department, job role, and job-level
    group. If that cohort has fewer than 10 people, widen to department +
    job-level group, then to the whole department. Returns the peer row
    indices (the employee is one of their own peers) and a plain-English
    description of the grouping actually used.
    """
    dept = decode_onehot(emp_row, "Department")
    role = decode_onehot(emp_row, "JobRole")
    level_group = str(emp_row["JobLevelGroup"])

    dept_mask = df[f"Department_{dept}"] == 1
    role_mask = df[f"JobRole_{role}"] == 1
    level_mask = df["JobLevelGroup"] == level_group

    cohort = df.index[dept_mask & role_mask & level_mask]
    if len(cohort) >= 10:
        return cohort, (
            f"people in {dept} doing the same job ({role}) "
            f"at the same job level ({level_group})"
        )

    cohort = df.index[dept_mask & level_mask]
    if len(cohort) >= 10:
        return cohort, (
            f"people in {dept} at the same job level ({level_group})"
        )

    cohort = df.index[dept_mask]
    return cohort, f"people in {dept}"


def peer_stats(
    df: pd.DataFrame, risk: pd.DataFrame, emp_id: int
) -> dict:
    """Comparison numbers for one employee against their peer cohort."""
    emp_row = df.iloc[emp_id]
    peers, description = peer_group(df, emp_row)
    peer_df = df.loc[peers]
    peer_risk = risk.loc[peers]

    income = float(emp_row["MonthlyIncome"])
    # Pay percentile: the share of peers paid strictly less than them.
    pay_percentile = float((peer_df["MonthlyIncome"] < income).mean() * 100)

    return {
        "description": description,
        "n_peers": int(len(peers)),
        "pay_percentile": pay_percentile,
        "income": income,
        "emp_prob_pct": float(risk.loc[emp_id, "AttritionProb1Yr"] * 100),
        "peer_avg_prob_pct": float(peer_risk["AttritionProb1Yr"].mean() * 100),
        "emp_promotion_years": int(emp_row["YearsSinceLastPromotion"]),
        "peer_promotion_median": float(peer_df["YearsSinceLastPromotion"].median()),
        "emp_benefits": int(emp_row["BenefitsSatisfaction"]),
        "peer_benefits_median": float(peer_df["BenefitsSatisfaction"].median()),
    }


# ---------------------------------------------------------------------------
# The story (template-generated, every number from the person's own data)
# ---------------------------------------------------------------------------

def _years(n: float) -> str:
    """'1 year' / '4 years' — the small grammar detail that makes
    generated text read as written, not filled in."""
    n = int(n)
    return f"{n} year" if n == 1 else f"{n} years"


def _years_or_less(n: float) -> str:
    """Like ``_years`` but a whole-years value of 0 reads 'less than a
    year' instead of the odd '0 years'."""
    return "less than a year" if int(n) == 0 else _years(n)


def _a_or_an(word: str) -> str:
    """'a' / 'an' for the job-role sentence ('an Operations Director')."""
    return "an" if word[:1].lower() in "aeiou" else "a"


def _pressure_clauses(
    emp_row: pd.Series, shap_series: pd.Series, peers: dict
) -> list[str]:
    """Specific pressure clauses that hold for this person, strongest first.

    Each candidate clause is tied to the SHAP feature that represents it,
    so the story names the pressures the model itself ranks highest —
    phrased with the person's real numbers, not generic filler.
    """
    candidates: list[tuple[float, str]] = []

    def strength(*features: str) -> float:
        return max((float(shap_series.get(f, 0.0)) for f in features), default=0.0)

    if peers["pay_percentile"] < 50:
        candidates.append((
            strength("MonthlyIncome", "MonthlyIncome_log"),
            f"their pay of ${peers['income']:,.0f} a month is below the "
            f"middle for people like them — only "
            f"{peers['pay_percentile']:.0f}% of those peers earn less",
        ))
    if int(emp_row["BenefitsSatisfaction"]) <= 2:
        candidates.append((
            strength("BenefitsSatisfaction"),
            f"their benefits package is rated "
            f"{int(emp_row['BenefitsSatisfaction'])} of 4",
        ))
    if int(emp_row["YearsSinceLastPromotion"]) >= 2:
        candidates.append((
            strength(
                "YearsSinceLastPromotion",
                "YearsSinceLastPromotion_log",
                "PromotionLagRatio",
            ),
            f"they have waited "
            f"{_years(emp_row['YearsSinceLastPromotion'])} since their "
            f"last promotion",
        ))
    if int(emp_row["OverTime"]) == 1:
        candidates.append((
            strength("OverTime"),
            "they regularly work overtime",
        ))
    if int(emp_row.get("BusinessTravel_Travel_Frequently", 0)) == 1:
        candidates.append((
            strength("BusinessTravel_Travel_Frequently"),
            "their job involves frequent business travel",
        ))
    if int(emp_row["SatisfactionMin"]) <= 2:
        candidates.append((
            strength("SatisfactionMin", "LowSatisfactionFlag"),
            f"at least one part of their job satisfaction is very low "
            f"(rated {int(emp_row['SatisfactionMin'])} of 4)",
        ))
    if int(emp_row["YearsAtCompany"]) < 2:
        candidates.append((
            strength("YearsAtCompany", "YearsAtCompany_log"),
            "they are still in their first two years here — the period "
            "when people are most likely to leave",
        ))
    if int(emp_row["PerformanceRating"]) == 4 and (
        float(emp_row["CompaRatio"]) < 1.0
        or int(emp_row["BenefitsSatisfaction"]) <= 2
    ):
        reward_bits = []
        if float(emp_row["CompaRatio"]) < 1.0:
            reward_bits.append("their pay sits below the middle of "
                               "their pay band")
        if int(emp_row["BenefitsSatisfaction"]) <= 2:
            reward_bits.append(
                f"their benefits package is rated "
                f"{int(emp_row['BenefitsSatisfaction'])} of 4")
        candidates.append((
            strength("PerformanceRating"),
            "they are a top performer (rated 4 of 4), but "
            + " and ".join(reward_bits)
            + " — exactly the people other employers come looking for",
        ))

    candidates = [c for c in candidates if c[0] > 0] or candidates
    candidates.sort(key=lambda t: t[0], reverse=True)
    return [text for _, text in candidates[:3]]


def _anchor_clauses(
    emp_row: pd.Series, shap_series: pd.Series
) -> list[str]:
    """Specific anchor clauses that hold for this person, strongest first."""
    candidates: list[tuple[float, str]] = []

    def strength(*features: str) -> float:
        # Anchors push risk down, so "strongest" = most negative SHAP.
        return min((float(shap_series.get(f, 0.0)) for f in features), default=0.0)

    satisfaction_names = [
        ("JobSatisfaction", "how much they like the job"),
        ("EnvironmentSatisfaction", "their work environment"),
        ("RelationshipSatisfaction", "their relationships at work"),
    ]
    good_scores = [
        (strength(col), f"they rate {name} {int(emp_row[col])} of 4")
        for col, name in satisfaction_names
        if int(emp_row[col]) >= 3
    ]
    candidates.extend(good_scores)

    if int(emp_row["StockOptionLevel"]) >= 1:
        candidates.append((
            strength("StockOptionLevel"),
            f"they hold stock options (level "
            f"{int(emp_row['StockOptionLevel'])} of 3)",
        ))
    if int(emp_row["YearsAtCompany"]) >= 5:
        candidates.append((
            strength("YearsAtCompany", "YearsAtCompany_log"),
            f"they have been here {_years(emp_row['YearsAtCompany'])}",
        ))
    if int(emp_row["YearsWithCurrManager"]) >= 3:
        candidates.append((
            strength("YearsWithCurrManager"),
            f"they have worked with the same manager for "
            f"{_years(emp_row['YearsWithCurrManager'])}",
        ))
    if int(emp_row["WorkLifeBalance"]) >= 3:
        candidates.append((
            strength("WorkLifeBalance"),
            f"they rate their work-life balance "
            f"{int(emp_row['WorkLifeBalance'])} of 4",
        ))
    if int(emp_row["BenefitsSatisfaction"]) >= 3:
        candidates.append((
            strength("BenefitsSatisfaction"),
            f"their benefits package is rated "
            f"{int(emp_row['BenefitsSatisfaction'])} of 4",
        ))
    if int(emp_row["PerformanceRating"]) == 4 and (
        float(emp_row["CompaRatio"]) >= 1.0
        and int(emp_row["BenefitsSatisfaction"]) >= 3
    ):
        # Strength comes from the reward features (pay, benefits), not
        # from PerformanceRating's own SHAP value: the classifier's
        # rating coefficient is positive overall (under-rewarded stars
        # dominate it), so it can never mark a rewarded star as held —
        # but their pay and benefits demonstrably do hold them.
        reward_strength = min(
            float(shap_series.get(f, 0.0))
            for f in ("MonthlyIncome", "MonthlyIncome_log",
                      "BenefitsSatisfaction")
        )
        candidates.append((
            reward_strength,
            "they are a top performer (rated 4 of 4), and the company "
            "looks after them — pay at or above the middle of their "
            "band and a benefits package they rate well",
        ))

    candidates = [c for c in candidates if c[0] < 0] or candidates
    candidates.sort(key=lambda t: t[0])
    return [text for _, text in candidates[:2]]


def build_exit_story(
    emp_row: pd.Series,
    emp_risk: pd.Series,
    shap_series: pd.Series,
    peers: dict,
    company_name: str,
) -> str:
    """Assemble the one-paragraph exit story for an employee.

    Every number comes from ``emp_row`` / ``emp_risk`` / ``peers`` —
    the template only supplies connective wording and a closing line
    matched to the risk tier.
    """
    dept = decode_onehot(emp_row, "Department")
    role = decode_onehot(emp_row, "JobRole")

    sentences = [
        f"This person works as {_a_or_an(role)} {role} in {dept}, at "
        f"job level {int(emp_row['JobLevel'])}. They have been at "
        f"{company_name} for {_years_or_less(emp_row['YearsAtCompany'])} "
        f"({_years(emp_row['TotalWorkingYears'])} of work in total), and "
        f"the model puts their chance of leaving within a year at "
        f"{float(emp_risk['AttritionProb1Yr']) * 100:.1f}% — "
        f"{emp_risk['RiskTier']}."
    ]

    pressures = _pressure_clauses(emp_row, shap_series, peers)
    if len(pressures) < 2:
        # The specific clauses above need a checkable fact behind them
        # (pay below the peer middle, a wait of 2+ years, ...). If too
        # few fire, name the model's top remaining push in plain terms
        # rather than leaving the story thinner than the chart beside it.
        covered = {
            "Pay", "Benefits package", "Wait for a promotion", "Overtime",
            "Frequent business travel", "Lowest satisfaction score",
            "A very low satisfaction score", "Time at the company",
        }
        top_pressures, _ = split_pressures_anchors(shap_series, top_n=5)
        for label, _value in top_pressures:
            if len(pressures) >= 2:
                break
            if label not in covered:
                pressures.append(f"the model also points to {label.lower()}")
    if pressures:
        lead_in = (
            "A few pushes are worth knowing about: "
            if str(emp_risk["RiskTier"]) == "Low Risk"
            else "The pressure has been building: "
        )
        sentences.append(lead_in + "; ".join(pressures) + ".")
    else:
        top_pressure, _ = split_pressures_anchors(shap_series, top_n=1)
        if top_pressure:
            sentences.append(
                f"The strongest push toward leaving comes from "
                f"{top_pressure[0][0].lower()}."
            )

    anchors = _anchor_clauses(emp_row, shap_series)
    if anchors:
        sentences.append(
            "What still holds them here: " + "; ".join(anchors) + "."
        )
    else:
        sentences.append(
            "On the holding side, nothing stands out — no single part of "
            "the job is pulling them to stay as strongly as the pressures "
            "push them away."
        )

    tier = str(emp_risk["RiskTier"])
    if tier == "High Risk":
        sentences.append(
            "Put together, leaving looks like a real, near-term "
            "possibility for this person — the pressures now clearly "
            "outweigh what is holding them."
        )
    elif tier == "Moderate Risk":
        sentences.append(
            "Put together, the pressure is building. Nothing here says "
            "they are about to walk out, but the pushes now outweigh the "
            "holds — and that gap tends to grow if nothing changes."
        )
    else:
        sentences.append(
            "Put together, staying still makes sense for this person "
            "today — what holds them here is stronger than what pushes "
            "them away."
        )

    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _credit_caption(company_name: str) -> str:
    return (
        "The idea for this story view — one employee's exit told as a "
        "story of pressures building up and anchors wearing down, "
        "compared with people like them — is inspired by the "
        "open-source Exit Narrative Generator by Amirhossein "
        "Honardoust (MIT licence). The words and numbers here are "
        f"generated by this app, from {company_name}'s own data and "
        "models."
    )


def render_exit_story(
    frames: dict,
    emp_id: int,
    emp_row: pd.Series,
    emp_risk: pd.Series,
    shap_series: pd.Series,
) -> None:
    """Render the Exit Story section for the selected employee."""
    df = frames["df"]
    risk = frames["risk"]
    peers = peer_stats(df, risk, emp_id)

    st.subheader("Exit Story — why leaving might start to make sense")
    st.caption(
        "The same facts as the charts above, told as a short story: what "
        "is pushing this person toward the door, what is still holding "
        "them, and how they compare with people like them. Every number "
        "comes from this person's own record."
    )

    st.markdown(build_exit_story(emp_row, emp_risk, shap_series, peers,
                                 frames["tenant"]["name"]))

    pressures, anchors = split_pressures_anchors(shap_series)
    left, right = st.columns(2)
    with left:
        st.markdown("**What's pushing them out**")
        if pressures:
            for label, _value in pressures:
                st.markdown(f"- {label}")
        else:
            st.markdown("- Nothing in the model is pushing them out.")
    with right:
        st.markdown("**What's holding them here**")
        if anchors:
            for label, _value in anchors:
                st.markdown(f"- {label}")
        else:
            st.markdown("- Nothing in the model is holding them here.")

    st.markdown("**People like them**")
    st.markdown(
        f"Compared with {peers['n_peers']} {peers['description']} "
        f"(counting this person as one of them):"
    )
    st.markdown(
        f"- **Pay:** they earn ${peers['income']:,.0f} a month — more "
        f"than {peers['pay_percentile']:.0f}% of these peers.\n"
        f"- **Risk:** their chance of leaving within a year is "
        f"{peers['emp_prob_pct']:.1f}%, against an average of "
        f"{peers['peer_avg_prob_pct']:.1f}% for the group.\n"
        f"- **Wait for a promotion:** they have waited "
        f"{_years_or_less(peers['emp_promotion_years'])}; the typical "
        f"wait in the group is {peers['peer_promotion_median']:.0f} "
        f"{'year' if peers['peer_promotion_median'] == 1 else 'years'}.\n"
        f"- **Benefits package:** they rate theirs "
        f"{peers['emp_benefits']} of 4; the typical rating in the group "
        f"is {peers['peer_benefits_median']:.0f} of 4."
    )

    st.caption(_credit_caption(frames["tenant"]["name"]))
