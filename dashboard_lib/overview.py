"""Overview tab.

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import PALETTE
from .ui import tier_threshold_rows


def render_overview(frames: dict, models: dict) -> None:
    """Render the Overview tab into the current Streamlit container."""
    df = frames["df"]
    risk = frames["risk"]

    st.markdown(
        "Start here for the big picture: *who* is leaving, *where* they "
        "are concentrated, and *how good* the predictions are. Two models "
        "do the work. The **LASSO model** (the one that predicts *who* "
        "will leave) tells leavers apart from stayers. The **fair Cox "
        "model** (the one that predicts *when* someone will leave, built "
        "without using gender or age) puts every employee into a risk "
        "group — High, Moderate, or Low. The table below shows exactly "
        "how those groups are set."
    )

    _render_headline_findings()

    st.divider()
    _render_kpis(df, risk)

    st.divider()
    _render_risk_tier_legend(risk)

    st.divider()
    _render_segment_breakdowns(df)

    _render_department_turnover(df)

    st.divider()
    _render_leaving_early(df)

    st.divider()
    _render_global_feature_importance(frames, models)

    st.divider()
    _render_classifier_metrics(frames, models)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _render_headline_findings() -> None:
    """Four-bullet summary of the analysis — the "if you only read one thing" box.

    Content distilled from the notebook's Part 5.8 Conclusion and SHAP drivers.
    Kept as a static string because these findings only change when the
    underlying modelling changes, not per-session.
    """
    st.info(
        "**Headline findings**\n\n"
        "1. **People leave early — and pay and benefits are the biggest "
        "reasons a company can change.** When the explainer (called "
        "SHAP) added up every reason for every employee into one overall "
        "ranking, time came out on top: total working years is the #1 "
        "item and years at the company is #2, because most leaving "
        "happens early. Of the reasons a company can actually change, "
        "pay comes first (3rd overall) — the model's pay measure, "
        "*MonthlyIncome (log)*, is monthly pay on a squished scale, "
        "where a rise from $2,000 to $4,000 counts for more than a rise "
        "from $20,000 to $22,000, because the first changes a life more. "
        "Job level (junior staff leave most) is next, then overtime, and "
        "**benefits are right behind at #6 overall**: people with weak "
        "benefits (rated 1–2 of 4) left at 23%, against 8% for people "
        "with good benefits (rated 3–4) — and the very worst-rated "
        "packages lost 32% of their people, against 5% for the best. "
        "Waiting too long for a promotion also sits high, at #7. So "
        "reviewing pay, benchmarking benefits, and keeping promotions "
        "moving are three of the moves most likely to keep people. "
        "**And the company is losing its best people:** top performers "
        "(rated 4 of 4) left at 20% — the highest rate of any "
        "performance group — and made up 26% of everyone who left, "
        "against 21% of the workforce; the pattern is sharpest for top "
        "performers whose pay or benefits lag behind. Turnover also "
        "varies a lot by department: highest in Customer Success & "
        "Support (29% of 220 people) and Sales & Business Development "
        "(24%); lowest in Strategy & Corporate Development (3%) and "
        "Legal & Compliance (7%).\n\n"
        "2. **The first two years are the danger zone.** About 25% of "
        "people in their first two years left, against 12% of everyone "
        "else, so money spent on onboarding and early-career support "
        "does the most good.\n\n"
        "3. **Happy employees stay.** People flagged as low in overall "
        "satisfaction left at 22%, against 10% for everyone else.\n\n"
        "4. **The fair model loses nothing.** Taking gender and age out "
        "of the *when-will-they-leave* model did not hurt its accuracy "
        "score at all (the C-index, which measures how well it ranks "
        "people by risk: 0.94 for the fair model against 0.94 for the "
        "full model) — so we recommend using the fair model as the "
        "standard one."
    )


def _render_kpis(df: pd.DataFrame, risk: pd.DataFrame) -> None:
    """Top-line counts: workforce size, attrition rate, median tenure, high-risk."""
    total = len(df)
    attrition_rate = df["Attrition"].mean()
    median_tenure = float(np.median(df["SurvivalTime"]))
    high_risk = int((risk["RiskTier"] == "High Risk").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employees", f"{total:,}")
    c2.metric("Share who left", f"{attrition_rate * 100:.1f}%")
    c3.metric("Typical time at company (yrs)", f"{median_tenure:.1f}")
    c4.metric(
        "High-risk employees",
        f"{high_risk}",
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
        "*when* someone will leave, built *without* using gender or age). "
        "It gives each person a chance of leaving within 1 year, and that "
        "chance decides their group. A different model — the LASSO model "
        "(the one that predicts *who* will leave) — provides the reasons "
        "behind each risk, worked out by the explainer (called SHAP) and "
        "shown further down this page."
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

    threshold_lookup = dict(tier_threshold_rows())
    total = int(summary["count"].sum())

    table = pd.DataFrame(
        {
            "Tier": summary.index,
            "Cut-off (chance of leaving within 1 year)": [
                threshold_lookup[t] for t in summary.index
            ],
            "Employees": summary["count"].astype(int).map("{:,}".format),
            "Share of workforce": (summary["count"] / total * 100).map(
                "{:.1f}%".format
            ),
            "Share who actually left": (summary["actual"] * 100).map(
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
        "If the groups are set well, the share who actually left should "
        "rise steadily from Low → Moderate → High Risk. That is also what "
        "\"well calibrated\" means: the model's numbers match what "
        "really happened."
    )


def _render_segment_breakdowns(df: pd.DataFrame) -> None:
    """Horizontal bar charts of attrition rate by department and job role.

    Reconstructs the categorical label from the one-hot columns (our processed
    frame drops the original string columns at encoding time). The bars are
    sorted ascending so the highest-attrition rows sit at the top, the first
    thing the eye lands on.
    """
    st.subheader("Where is attrition concentrated?")
    st.caption(
        "Each bar is the share of employees in that group who have left. "
        "Start with the groups that have both a high bar and a large "
        "*n* — *n* is simply the number of people in the group."
    )

    seg_cols = st.columns(2)
    for ax_col, prefix, title in [
        (seg_cols[0], "Department", "Department"),
        (seg_cols[1], "JobRole", "Job role"),
    ]:
        onehot_cols = [c for c in df.columns if c.startswith(f"{prefix}_")]
        if not onehot_cols:
            continue

        # Reconstruct the categorical label from one-hot columns.
        label = df[onehot_cols].idxmax(axis=1).str.replace(f"{prefix}_", "", regex=False)
        agg = (
            pd.DataFrame({"group": label, "Attrition": df["Attrition"]})
            .groupby("group")["Attrition"]
            .agg(["mean", "size"])
            .sort_values("mean", ascending=True)
        )

        fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(agg))))
        ax.barh(agg.index, agg["mean"] * 100, color=PALETTE[0], alpha=0.85)
        for i, (rate, n) in enumerate(zip(agg["mean"], agg["size"])):
            ax.text(rate * 100 + 0.3, i, f"n={n}", va="center", fontsize=8, color="#555")
        ax.set(xlabel="Share who left (%)", title=f"Share who left, by {title.lower()}")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        ax_col.pyplot(fig)
        plt.close(fig)


def _render_department_turnover(df: pd.DataFrame) -> None:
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
            "Turnover (share who left)": agg["turnover"].map("{:.1f}%".format),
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
            "Turnover (share who left)": [
                f"{total_left / total_people * 100:.1f}%"
            ],
        }
    )
    table = pd.concat([table, total_row], ignore_index=True)

    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        "Turnover here means the share of that department's people who "
        "left. In a real company, this table would list that company's "
        "own departments — these are the 20 departments of Meridian "
        "Group, the fictional example company in this demo."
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

    table = pd.DataFrame(
        {
            "Department": agg["Department"],
            "People who left": agg["left"].astype(int).map("{:,}".format),
            "Left in first year": agg["first_year"].astype(int).map("{:,}".format),
            "Left within two years": agg["first_two"].astype(int).map("{:,}".format),
            "Share of leavers who left within two years": agg["share_two"].map(
                "{:.1f}%".format
            ),
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        "Sorted with the department whose leavers are most concentrated "
        "in the first two years at the top — those are the departments "
        "where onboarding and early support need the closest look."
    )


def _render_global_feature_importance(frames: dict, models: dict) -> None:
    """Global feature importance as mean-|SHAP| across the test set.

    The per-employee Risk Explorer answers "why this person?"; this section
    answers "what drives attrition *overall*?" by averaging absolute SHAP
    values across everyone in the held-out test split. We pre-compute the
    SHAP values at export time, so this panel is just a sort + plot.
    """
    st.subheader("What drives attrition overall?")
    st.caption(
        "For each fact about an employee (pay, overtime, and so on), this "
        "adds up how much that fact moved the model's predictions across "
        "everyone in the test group — the 20% of employees the model had "
        "never seen, used to check it honestly. The explainer that works "
        "this out is called SHAP. A fact at the top moved the *who-will-"
        "leave* model the most, whichever way it pushed each person."
    )

    shap_test = models["shap_test"]
    feature_names = frames["X_test"].columns.tolist()

    # Mean absolute SHAP per feature — standard global-importance summary.
    mean_abs = np.abs(shap_test).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": feature_names, "importance": mean_abs})
        .sort_values("importance", ascending=True)
        .tail(15)
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(importance["feature"], importance["importance"], color=PALETTE[4], alpha=0.85)
    ax.set(
        xlabel="Average push toward or away from leaving (bigger = stronger reason)",
        title="Top 15 reasons people leave, across the whole workforce",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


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

    st.caption(
        f"Tested on the unseen 20% of employees "
        f"(n={len(y_test)} employees, {int(y_test.sum())} of whom left)."
    )
