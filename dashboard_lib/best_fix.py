"""Best-Fix Finder — for the employee selected in the Risk Explorer.

Asks the question a manager actually asks: *"if I could change one
thing for this person, what would help most?"* For each of five single
levers —

  * raise pay to the middle of their pay band,
  * improve the benefits package by one level,
  * stop the regular overtime,
  * promote them now (time since last promotion back to zero),
  * move them to a stronger manager (manager quality to the top
    rating) —

the finder rebuilds the employee's raw record with just that one
change, re-runs the build pipeline's own feature engineering
(``dashboard_lib.features`` — the same code that produced the training
data), and re-scores them with the trained LASSO model (the model that
predicts *who* will leave).

Safety gate: before any lever is scored, the finder re-scores the
employee *unchanged* through the same rebuild path and compares it
with the score from their stored feature row. If the two disagree by
more than ±0.02, the rebuild cannot be trusted for this person and the
finder shows a plain note instead of numbers.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .features import raw_row_to_X, reconstruct_raw_row

# How closely the rebuilt-unchanged score must match the stored-row
# score before any lever result is shown.
GATE_TOLERANCE = 0.02


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit — the offline build imports these too, to
# verify the gate and produce a worked example for its sanity report)
# ---------------------------------------------------------------------------

def _score(models: dict, X_row: pd.DataFrame) -> float:
    """LASSO probability of leaving for one engineered feature row."""
    scaled = models["scaler"].transform(X_row)
    return float(models["lasso"].predict_proba(scaled)[0, 1])


def applicable_levers(emp_row: pd.Series) -> list[tuple[str, str]]:
    """The single changes that make sense for this employee.

    A lever is skipped when it cannot apply: pay already at or above
    the middle of the band (raising it *to* the middle would be a pay
    cut), benefits already at the top level, no regular overtime to
    stop, or a promotion already just happened.
    """
    levers: list[tuple[str, str]] = []
    if float(emp_row["CompaRatio"]) < 1.0:
        levers.append((
            "pay",
            "Raise pay to the middle of their pay band",
        ))
    if int(emp_row["BenefitsSatisfaction"]) < 4:
        levers.append((
            "benefits",
            "Improve the benefits package by one level",
        ))
    if int(emp_row["OverTime"]) == 1:
        levers.append((
            "overtime",
            "Stop the regular overtime",
        ))
    if int(emp_row["YearsSinceLastPromotion"]) > 0:
        levers.append((
            "promotion",
            "Promote them now (time since last promotion back to zero)",
        ))
    if int(emp_row["ManagerQuality"]) < 4:
        levers.append((
            "manager",
            "Move to a stronger manager",
        ))
    return levers


def _apply_lever(raw: pd.DataFrame, lever: str,
                 emp_row: pd.Series) -> pd.DataFrame:
    """Return a copy of the raw record with one field changed."""
    changed = raw.copy()
    # Work on a float copy of every numeric column. The raw record
    # keeps whole-number fields (pay, years, ratings) as integers, and
    # pandas 3 refuses outright to write a float into an integer
    # column (older pandas only warned) — the pay lever's band
    # midpoint is a float such as 3672.0000000000005. Casting first
    # makes every lever assignment legal on any pandas version, and
    # the feature engineering downstream casts to float anyway, so
    # the engineered features are unchanged.
    for col in changed.columns:
        if pd.api.types.is_numeric_dtype(changed[col]):
            changed[col] = changed[col].astype(float)
    row = changed.index[0]
    if lever == "pay":
        # Pay is whole dollars: round the band midpoint to the
        # nearest dollar (3672.0000000000005 -> 3672).
        changed.loc[row, "MonthlyIncome"] = float(
            round(float(emp_row["BandMidpoint"])))
    elif lever == "benefits":
        changed.loc[row, "BenefitsSatisfaction"] = float(
            int(emp_row["BenefitsSatisfaction"]) + 1)
    elif lever == "overtime":
        changed.loc[row, "OverTime"] = "No"
    elif lever == "promotion":
        changed.loc[row, "YearsSinceLastPromotion"] = 0.0
    elif lever == "manager":
        changed.loc[row, "ManagerQuality"] = 4.0
    return changed


def evaluate_levers(models: dict, X_full: pd.DataFrame, emp_id: int,
                    emp_row: pd.Series) -> dict:
    """Score the unchanged employee both ways, then score each lever.

    Returns a dict with the direct score (from the stored feature row),
    the rebuilt baseline score, their absolute difference (the gate),
    and one row per applicable lever with before/after/change — all as
    probabilities (0–1). Lever rows are only computed when the gate
    passes.
    """
    x_columns = list(X_full.columns)
    direct = _score(models, X_full.iloc[[emp_id]])
    raw = reconstruct_raw_row(emp_row)
    baseline = _score(models, raw_row_to_X(raw, x_columns))
    result = {
        "direct": direct,
        "baseline": baseline,
        "gate_delta": abs(direct - baseline),
        "rows": [],
    }
    if result["gate_delta"] > GATE_TOLERANCE:
        return result
    for lever, label in applicable_levers(emp_row):
        after = _score(
            models, raw_row_to_X(_apply_lever(raw, lever, emp_row),
                                 x_columns))
        result["rows"].append({
            "fix": label,
            "before": baseline,
            "after": after,
            "change": after - baseline,
        })
    # Biggest drop in leaving score first.
    result["rows"].sort(key=lambda r: r["change"])
    return result


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_best_fix(frames: dict, models: dict, emp_id: int,
                    emp_row: pd.Series) -> None:
    """Render the Best-Fix Finder section for the selected employee."""
    st.subheader("Best-Fix Finder — if you could change one thing")
    st.caption(
        "For this employee only, the app tries five single changes, one "
        "at a time, and re-scores them with the LASSO model (the model "
        "that predicts *who* will leave) after each one. Nothing else "
        "about the person changes. The fix at the top is the one the "
        "model says would lower their leaving score the most."
    )

    result = evaluate_levers(models, frames["X_full"], emp_id, emp_row)

    if result["gate_delta"] > GATE_TOLERANCE:
        st.info(
            "The Best-Fix Finder is not available for this employee: "
            "when the app rebuilt their record to test the fixes, the "
            "check score did not match their stored score closely "
            "enough, so showing fix numbers would be misleading. Their "
            "risk, reasons, and recommended actions above are unaffected."
        )
        return

    if not result["rows"]:
        st.info(
            "None of the five standard single fixes applies to this "
            "employee: their pay is already at or above the middle of "
            "their band, their benefits are already at the top level, "
            "they do not work regular overtime, they have only just "
            "been promoted, and their manager is already top-rated."
        )
        return

    table = pd.DataFrame(
        {
            "One change, on its own": [r["fix"] for r in result["rows"]],
            "Leaving score now": [
                f"{r['before'] * 100:.1f}%" for r in result["rows"]
            ],
            "Leaving score after the fix": [
                f"{r['after'] * 100:.1f}%" for r in result["rows"]
            ],
            "Change": [
                f"{r['change'] * 100:+.1f} points" for r in result["rows"]
            ],
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        "These are model estimates, not promises: they show what the "
        "model has learned from patterns across the whole workforce, "
        "applied to this one person's record. A real decision also "
        "needs the conversation with the person."
    )
