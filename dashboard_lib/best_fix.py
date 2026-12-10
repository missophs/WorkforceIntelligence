"""Best-Fix Finder — one person, four single changes.

Each change is a hard record: pay to the band middle, the
next benefits step in dollars, no regular overtime, or a
manager whose other people stay (a low counted leaving
rate). The person's record is rebuilt with one fact changed
and re-scored. No ratings, no promotion wait, no stock.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .features import BENEFITS_TIERS, MIN_MANAGER_OTHERS, raw_row_to_X, reconstruct_raw_row

GATE_TOLERANCE = 0.02
# A manager whose people stay: 4% of their other people
# left voluntarily. Callers may pass the workforce's own
# stronger-manager rate instead.
DEFAULT_MANAGER_TARGET = 0.04


def _score(models: dict, X_row: pd.DataFrame) -> float:
    scaled = models["scaler"].transform(X_row)
    return float(models["lasso"].predict_proba(scaled)[0, 1])


def next_benefits_tier(value: float) -> float | None:
    for tier in BENEFITS_TIERS:
        if float(value) < tier:
            return float(tier)
    return None


def applicable_levers(emp_row: pd.Series) -> list[tuple[str, str]]:
    levers: list[tuple[str, str]] = []
    if float(emp_row.get("CompaRatio", 1.0)) < 1.0:
        levers.append(("pay", "Raise pay to the middle of their pay band"))
    if "BenefitsCost" in emp_row.index and next_benefits_tier(
            float(emp_row["BenefitsCost"])) is not None:
        levers.append(("benefits", "Move benefits to the next step up"))
    if int(emp_row.get("OverTime", 0)) == 1:
        levers.append(("overtime", "Stop the regular overtime"))
    team = int(emp_row.get("ManagerTeamSize", 0) or 0)
    rate = float(emp_row.get("ManagerLeaveRate", 0.0) or 0.0)
    target = float(emp_row.get("_manager_target",
                               DEFAULT_MANAGER_TARGET))
    if team - 1 >= MIN_MANAGER_OTHERS and rate > target:
        levers.append(("manager", "Move to a manager whose people stay"))
    return levers


def _apply_lever(raw: pd.DataFrame, lever: str,
                 emp_row: pd.Series) -> pd.DataFrame:
    changed = raw.copy()
    for col in changed.columns:
        if pd.api.types.is_numeric_dtype(changed[col]):
            changed[col] = changed[col].astype(float)
    row = changed.index[0]
    if lever == "pay":
        changed.loc[row, "MonthlyIncome"] = float(
            round(float(emp_row["BandMidpoint"])))
    elif lever == "benefits":
        changed.loc[row, "BenefitsCost"] = float(
            next_benefits_tier(float(emp_row["BenefitsCost"])))
    elif lever == "overtime":
        changed.loc[row, "OverTime"] = "No"
    elif lever == "manager":
        changed.loc[row, "ManagerLeaveRate"] = float(
            emp_row.get("_manager_target", DEFAULT_MANAGER_TARGET))
    return changed


def evaluate_levers(models: dict, X_full: pd.DataFrame, emp_id: int,
                    emp_row: pd.Series,
                    manager_target: float | None = None) -> dict:
    if manager_target is not None:
        emp_row = emp_row.copy()
        emp_row["_manager_target"] = float(manager_target)
    x_columns = list(X_full.columns)
    direct = _score(models, X_full.iloc[[emp_id]])
    raw = reconstruct_raw_row(emp_row)
    baseline = _score(models, raw_row_to_X(raw, x_columns))
    result = {"direct": direct, "baseline": baseline,
              "gate_delta": abs(direct - baseline), "rows": []}
    if result["gate_delta"] > GATE_TOLERANCE:
        return result
    for lever, label in applicable_levers(emp_row):
        after = _score(models, raw_row_to_X(
            _apply_lever(raw, lever, emp_row), x_columns))
        result["rows"].append({
            "lever": lever, "fix": label, "before": baseline,
            "after": after, "change": after - baseline})
    result["rows"].sort(key=lambda r: r["change"])
    return result


def stronger_manager_rate(df: pd.DataFrame) -> float:
    """The counted leaving rate of stronger managers: the
    lower quartile among people in countable teams."""
    if "ManagerLeaveRate" not in df or "ManagerTeamSize" not in df:
        return DEFAULT_MANAGER_TARGET
    big = df[df["ManagerTeamSize"] - 1 >= MIN_MANAGER_OTHERS]
    if big.empty:
        return DEFAULT_MANAGER_TARGET
    return float(big["ManagerLeaveRate"].quantile(0.25))



def cox_person_fix(frames: dict, models: dict, emp_id: int) -> dict:
    """One person's four single changes, re-scored as the same
    percentage chance of leaving voluntarily within one year the
    rest of the app shows — never a different score. Works for
    the built-in records and an uploaded file alike."""
    df = frames["df"].reset_index(drop=True)
    risk = frames["risk"].reset_index(drop=True)
    cox = frames["cox_fair"].reset_index(drop=True)
    emp_row = df.iloc[emp_id]
    before = float(risk.iloc[emp_id]["AttritionProb1Yr"])
    target = stronger_manager_rate(df)
    emp2 = emp_row.copy()
    emp2["_manager_target"] = target
    from .roi import _prob_1yr, _scaled_change
    rows = []
    for lever, label in applicable_levers(emp2):
        changed = cox.copy()
        if lever == "pay":
            vals = df["MonthlyIncome"].copy()
            vals.iloc[emp_id] = float(emp_row["BandMidpoint"])
            changed = _scaled_change(changed, df, "MonthlyIncome", vals)
            vals = df["CompaRatio"].copy()
            vals.iloc[emp_id] = 1.0
            changed = _scaled_change(changed, df, "CompaRatio", vals)
        elif lever == "benefits":
            vals = df["BenefitsCost"].copy()
            vals.iloc[emp_id] = float(
                next_benefits_tier(float(emp_row["BenefitsCost"])))
            changed = _scaled_change(changed, df, "BenefitsCost", vals)
        elif lever == "overtime":
            vals = df["OverTime"].copy()
            vals.iloc[emp_id] = 0
            changed = _scaled_change(changed, df, "OverTime", vals)
        elif lever == "manager":
            vals = df["ManagerLeaveRate"].copy()
            vals.iloc[emp_id] = float(target)
            changed = _scaled_change(
                changed, df, "ManagerLeaveRate", vals)
        after = float(_prob_1yr(models["cph_fair"], changed)[emp_id])
        rows.append({"lever": lever, "fix": label,
                     "before": before, "after": after,
                     "change": after - before})
    rows.sort(key=lambda r: r["change"])
    return {"direct": before, "baseline": before,
            "gate_delta": 0.0, "rows": rows}


def render_best_fix(frames: dict, models: dict, emp_id: int,
                    emp_row: pd.Series) -> None:
    st.subheader("Best-Fix Finder — if you could change one thing")
    st.markdown(
        "For this person only, the app tries four single "
        "changes, one at a time — pay to the band middle, "
        "the next benefits step, no regular overtime, a "
        "manager whose people stay — and works out their "
        "chance of leaving voluntarily again after each one. "
        "Nothing else about the person changes.")
    result = cox_person_fix(frames, models, emp_id)
    if result["gate_delta"] > GATE_TOLERANCE:
        st.info(
            "The Best-Fix Finder is not available for this "
            "person: the check score did not match closely "
            "enough, so showing fix numbers would be "
            "misleading. Their percentage, reasons and "
            "actions above are unaffected.")
        return
    if not result["rows"]:
        st.info(
            "None of the four single fixes applies to this "
            "person: pay is already at or above the band "
            "middle, benefits are at the top step, there is "
            "no regular overtime to stop, and their manager's "
            "people already stay.")
        return
    table = pd.DataFrame({
        "One change, on its own": [r["fix"] for r in result["rows"]],
        "Chance of leaving voluntarily now": [
            f"{r['before'] * 100:.1f}%" for r in result["rows"]],
        "After the change": [
            f"{r['after'] * 100:.1f}%" for r in result["rows"]],
        "Change": [f"{r['change'] * 100:+.1f} points"
                   for r in result["rows"]],
    })
    st.table(table)
    st.markdown(
        "These are estimates from patterns across everyone, "
        "not promises. A real decision also needs the "
        "conversation with the person.")
