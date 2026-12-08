"""Rule-based retention action engine.

Each rule is: (trigger fn, driver feature, headline, detail). A rule surfaces
only when its trigger fires for the employee in question, and the resulting
list is ranked by that employee's SHAP contribution for the driver feature —
so the top action targets whatever is actually pushing *their* predicted
flight risk the hardest, not a generic top-N list.

The rules themselves encode domain knowledge from the notebook's Part 5
findings (overtime is the strongest modifiable driver; first 2 years are
highest-risk; satisfaction is the strongest protective factor; etc.).
"""
from __future__ import annotations

import pandas as pd


# Each tuple: (trigger callable, SHAP feature name for priority, headline, detail).
# The trigger is evaluated against a single employee row (pandas Series). We use
# ``row.get(col, default)`` so a missing column never crashes the rule loop —
# the default is set so the rule simply doesn't fire.
RECOMMENDATION_RULES: list[tuple] = [
    (
        # People leave managers: a weak manager is the strongest
        # single driver in the model, and the first thing to look at.
        lambda r: r.get("ManagerQuality", 4) <= 2,
        "ManagerQuality",
        "Look hard at the manager relationship",
        "Their manager is rated in the bottom half. People leave "
        "managers more than they leave companies — a skip-level "
        "conversation, coaching for the manager, or a move to a "
        "stronger manager are the options to weigh first.",
    ),
    (
        # Overtime is the strongest modifiable risk factor in the Cox model.
        lambda r: r.get("OverTime", 0) == 1,
        "OverTime",
        "Reduce overtime load",
        "Share the workload across the team; overtime is the biggest "
        "reason for leaving that a company can actually change, according "
        "to the Cox model (the one that predicts when people leave).",
    ),
    (
        # Feeling unappreciated is its own leaving driver (v13 stay
        # scores) — recognition is cheap and fast to fix.
        lambda r: r.get("AppreciationScore", 4) <= 1,
        "AppreciationScore",
        "Fix the recognition gap",
        "They rate feeling appreciated at the lowest level. Specific, "
        "timely recognition — and checking their work is visible to "
        "the people who decide pay and promotions — is the fastest "
        "lever there is.",
    ),
    (
        lambda r: (min(r.get("AppreciationScore", 4),
                       r.get("CultureScore", 4),
                       r.get("TeamScore", 4)) <= 2
                   and r.get("AppreciationScore", 4) > 1),
        "CultureScore",
        "Schedule engagement conversation",
        "At least one of the things that keep people — feeling "
        "appreciated, the workplace culture, their team — is rated "
        "low. Put career, recognition, and whether the team is a "
        "good fit on the agenda.",
    ),
    (
        lambda r: r.get("YearsSinceLastPromotion", 0) >= 3,
        "YearsSinceLastPromotion",
        "Review promotion timeline",
        "Three or more years without a promotion. Confirm readiness criteria "
        "and communicate a visible path.",
    ),
    (
        # First two years are the highest-risk window per our KM curves.
        lambda r: r.get("YearsAtCompany", 99) < 2,
        "YearsAtCompany",
        "Reinforce onboarding",
        "Employee is in the first two years — the period when people are "
        "most likely to leave. Pair them with a mentor and schedule "
        "check-ins at 90 and 180 days.",
    ),
    (
        lambda r: r.get("TeamScore", 4) <= 2,
        "TeamScore",
        "Look at the team fit",
        "They rate their team low. Consider whether the team's mix, "
        "workload sharing, or a move to a different team would help.",
    ),
    (
        lambda r: r.get("WorkLifeBalance", 4) <= 2,
        "WorkLifeBalance",
        "Offer flexibility",
        "Work-life balance rated poor. Explore remote, compressed, or "
        "staggered schedule options.",
    ),
    (
        lambda r: r.get("DistanceFromHome", 0) >= 20,
        "DistanceFromHome",
        "Hybrid / remote arrangement",
        "Commute is long enough to wear on them every day. A hybrid "
        "schedule often clearly improves retention for people in this "
        "situation.",
    ),
    (
        lambda r: r.get("TrainingTimesLastYear", 99) == 0,
        "TrainingTimesLastYear",
        "Fund training plan",
        "No training sessions in the last year. Budget a certification or "
        "course aligned with their next role.",
    ),
    (
        lambda r: r.get("StockOptionLevel", 99) == 0,
        "StockOptionLevel",
        "Review equity grant",
        "No stock options. Consider an equity refresh at the next "
        "compensation cycle.",
    ),
    (
        # Weak benefits are a standalone leaving driver in the model —
        # the lowest rating means the package looks well below market.
        lambda r: r.get("BenefitsSatisfaction", 99) <= 1,
        "BenefitsSatisfaction",
        "Review benefits package",
        "Benefits are rated at the lowest level. The package may be "
        "below what other employers offer — health cover, retirement, "
        "and leave are the parts people compare first. Benchmark it "
        "against the market and fix the biggest gaps.",
    ),
    (
        # Job-hopper pattern — many past employers for their years of
        # work suggests short stays are their pattern.
        lambda r: (r.get("NumCompaniesWorked", 0) >= 5
                   and r.get("TotalWorkingYears", 99) > 0
                   and r.get("TotalWorkingYears", 99)
                   / max(r.get("NumCompaniesWorked", 1), 1) < 2),
        "NumCompaniesWorked",
        "Understand mobility pattern",
        "They stayed only a short time at each past employer. Ask what "
        "really motivates them, and link growth opportunities to staying "
        "milestones.",
    ),
]


def build_recommendations(
    emp_row: pd.Series,
    shap_contrib: pd.Series,
    df: pd.DataFrame,
) -> list[dict]:
    """Return triggered retention recommendations ranked by SHAP impact.

    Parameters
    ----------
    emp_row : pd.Series
        A single employee row from the processed dataframe.
    shap_contrib : pd.Series
        SHAP values for this employee, indexed by feature name. Missing
        features default to 0 priority.
    df : pd.DataFrame
        The full employee frame, used by peer-comparison rules (e.g. the
        compensation benchmark against the Job Level median).
    """
    recs: list[dict] = []

    # Evaluate the simple single-row rules.
    for trigger, feature, headline, detail in RECOMMENDATION_RULES:
        try:
            if not trigger(emp_row):
                continue
        except Exception:
            # A misbehaving rule shouldn't take down the whole panel.
            continue
        recs.append(
            {
                "headline": headline,
                "detail": detail,
                "feature": feature,
                "priority": float(shap_contrib.get(feature, 0.0)),
            }
        )

    # Peer-comparison rule — handled separately because it needs the full frame,
    # not just the row. We benchmark against the median salary within the same
    # Job Level; 85% of the median is the trigger (≈15 % below peers).
    job_level = emp_row.get("JobLevel")
    income = emp_row.get("MonthlyIncome")
    if job_level is not None and income is not None:
        peers = df.loc[df["JobLevel"] == job_level, "MonthlyIncome"]
        if len(peers) >= 10:  # Require a meaningful peer sample.
            peer_median = float(peers.median())
            if income < 0.85 * peer_median:
                gap_pct = (peer_median - income) / peer_median * 100
                recs.append(
                    {
                        "headline": "Compensation review",
                        "detail": (
                            f"Income is {gap_pct:.0f}% below the typical pay "
                            f"for Job Level {int(job_level)} "
                            f"(${peer_median:,.0f}). "
                            "Flag it for a pay comparison check."
                        ),
                        "feature": "MonthlyIncome",
                        "priority": float(shap_contrib.get("MonthlyIncome", 0.0)),
                    }
                )

    # Highest SHAP push first — the top action targets the strongest driver.
    recs.sort(key=lambda r: r["priority"], reverse=True)
    return recs
