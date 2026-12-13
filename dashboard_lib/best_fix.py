"""What-if single changes — one person, one fact changed.

Each change is a fact in the person's row in the file: a salary
increase to typical pay for their job level (typical pay is
the middle, or median, salary among people at that job level
in this file), better benefits (richer cover, worth more
dollars a year), no regular overtime, or a manager who does
not micromanage, shows appreciation, and takes an interest
in their team — modelled as a manager whose other people
mostly stay, using the leaving rate of stronger
managers in this file. The person's row in the file is rebuilt
with one fact changed and their percentage chance of leaving
voluntarily in the next 12 months is worked out again the same
way. No ratings, no promotion wait, no stock.

Benefits, honestly: the file only carries the dollar value
of the package, and a higher dollar value means richer
cover. Lowering that dollar value would mean a poorer
package, so it is never shown as an improvement. What can
help the employee — richer cover, or the same cover costing
them less — is shown as the better-benefits change, and the
limit is stated plainly where the table sits.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .features import BENEFITS_TIERS, MIN_MANAGER_OTHERS, raw_row_to_X, reconstruct_raw_row
from .reasons import typical_pay, typical_pay_basis
from .ui import direction_line

GATE_TOLERANCE = 0.02
# A manager whose people stay: 4% of their other people
# left voluntarily. Callers may pass the workforce's own
# stronger-manager rate instead.
DEFAULT_MANAGER_TARGET = 0.04

MANAGER_LEVER_LABEL = (
    "A manager who does not micromanage, shows appreciation, "
    "and takes an interest in their team"
)

BENEFITS_LIMIT_NOTE = (
    "One thing this file cannot show: lowering what "
    "benefits cost the employee.\n\n"
    "The file only carries the dollar value of the "
    "package, and a higher dollar value means richer "
    "cover — so lowering that figure would mean a poorer "
    "package, not a saving for the employee.\n\n"
    "That is why the change shown is better benefits: "
    "richer cover, worth more dollars a year.\n\n"
    "The same cover costing the employee less would help "
    "in the same direction, but there is no figure for it "
    "in this file, so no percentage is invented for it."
)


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
        typical = typical_pay(emp_row)
        if typical:
            levers.append((
                "pay",
                f"Salary increase to ${typical * 12:,.0f} "
                f"a year — typical pay for "
                f"{typical_pay_basis(emp_row)}"
                + (" (salary plus bonus brought up to "
                   "typical pay)"
                   if "Bonus" in emp_row.index else "")))
        else:
            levers.append((
                "pay",
                "Salary increase to typical pay for "
                f"{typical_pay_basis(emp_row)}"))
    if "BenefitsCost" in emp_row.index and next_benefits_tier(
            float(emp_row["BenefitsCost"])) is not None:
        current = float(emp_row["BenefitsCost"])
        richer = next_benefits_tier(current)
        levers.append((
            "benefits",
            f"Better benefits — richer cover worth "
            f"${richer:,.0f} a year, up from "
            f"${current:,.0f} a year"))
    if int(emp_row.get("OverTime", 0)) == 1:
        levers.append(("overtime",
                      "Better work-life balance — "
                      "stop the regular overtime"))
    team = int(emp_row.get("ManagerTeamSize", 0) or 0)
    rate = float(emp_row.get("ManagerLeaveRate", 0.0) or 0.0)
    target = float(emp_row.get("_manager_target",
                               DEFAULT_MANAGER_TARGET))
    if team - 1 >= MIN_MANAGER_OTHERS and rate > target:
        levers.append(("manager", MANAGER_LEVER_LABEL))
    return levers


def lever_note(lever: str, emp_row: pd.Series) -> str:
    """How one single change was worked out, in plain words —
    shown where the what-if table sits."""
    if lever == "pay":
        typical = typical_pay(emp_row)
        income = emp_row.get("MonthlyIncome")
        if typical and income is not None:
            basis = typical_pay_basis(emp_row)
            group = ("people at that job level"
                     if basis == "their job level"
                     else "people in that department")
            bonus = float(emp_row.get("Bonus", 0) or 0)
            total_year = float(income) * 12 + bonus
            return (
                f"Salary increase: their "
                f"{'salary plus bonus goes' if 'Bonus' in emp_row.index else 'salary goes'} "
                f"from ${total_year:,.0f} to "
                f"${typical * 12:,.0f} a year. "
                f"${typical * 12:,.0f} a year is typical "
                f"pay for {basis} — the middle (median) "
                f"salary a year among {group} in this "
                f"file, people still here and people who "
                f"left alike.")
        basis = typical_pay_basis(emp_row)
        group = ("people at that job level"
                 if basis == "their job level"
                 else "people in that department")
        return (f"Salary increase: their salary a year "
                f"rises to typical pay for {basis}, the "
                f"middle (median) salary a year among "
                f"{group} in this file.")
    if lever == "benefits":
        current = float(emp_row.get("BenefitsCost", 0) or 0)
        richer = next_benefits_tier(current)
        if richer is not None:
            return (
                f"Better benefits: richer cover worth "
                f"${richer:,.0f} a year instead of "
                f"${current:,.0f} a year — "
                f"${richer - current:,.0f} a year more in "
                f"the dollar value of the package, which is "
                f"how benefits are written in the file here.")
        return ""
    if lever == "overtime":
        return ("Better work-life balance — stop the regular "
                "overtime: their row in the file "
                "changes from regular overtime to none. Good "
                "work-life balance is a reason employees "
                "stay; regular overtime is its opposite in "
                "the file.")
    if lever == "manager":
        target = float(emp_row.get("_manager_target",
                                   DEFAULT_MANAGER_TARGET))
        if emp_row.get("_manager_target_basis") == "file":
            basis = (
                "That target figure is worked out from this "
                "file: it is the lower-quarter figure among "
                "people whose manager had at least five "
                "other people — in plain words, a leaving "
                "rate that stronger managers in this file "
                "already achieve.")
        else:
            basis = (
                "That target figure is set at "
                f"{target * 100:.0f}% for this what-if check.")
        return (
            f"A better manager: in plain words, this "
            f"change swaps in a manager whose other people "
            f"mostly stay — {target * 100:.0f}% of their "
            f"other people left voluntarily, instead of "
            f"this manager's figure. {basis} "
            f"The file cannot see micromanaging or "
            f"appreciation directly; what can be worked out "
            f"is how many of a manager's people actually "
            f"left voluntarily, so that figure is "
            f"what changes. Applying it to this person is "
            f"an assumption, not a promise.")
    return ""


def _apply_lever(raw: pd.DataFrame, lever: str,
                 emp_row: pd.Series) -> pd.DataFrame:
    changed = raw.copy()
    for col in changed.columns:
        if pd.api.types.is_numeric_dtype(changed[col]):
            changed[col] = changed[col].astype(float)
    row = changed.index[0]
    if lever == "pay":
        changed.loc[row, "MonthlyIncome"] = float(
            round(float(typical_pay(emp_row))))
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
            "after": after, "change": after - baseline,
            "note": lever_note(lever, emp_row)})
    result["rows"].sort(key=lambda r: r["change"])
    return result


def stronger_manager_rate(df: pd.DataFrame) -> float:
    """The leaving rate of stronger managers: the
    lower quartile among people in countable teams."""
    if "ManagerLeaveRate" not in df or "ManagerTeamSize" not in df:
        return DEFAULT_MANAGER_TARGET
    big = df[df["ManagerTeamSize"] - 1 >= MIN_MANAGER_OTHERS]
    if big.empty:
        return DEFAULT_MANAGER_TARGET
    return float(big["ManagerLeaveRate"].quantile(0.25))



def cox_person_fix(frames: dict, models: dict, emp_id: int) -> dict:
    """One person's single changes, re-scored as the same
    percentage chance of leaving voluntarily in the
    next 12 months, the same chance of the app shows — never a different score.
    Works for the built-in file and an uploaded file
    alike."""
    df = frames["df"].reset_index(drop=True)
    risk = frames["risk"].reset_index(drop=True)
    cox = frames["cox_fair"].reset_index(drop=True)
    emp_row = df.iloc[emp_id]
    before = float(risk.iloc[emp_id]["AttritionProb1Yr"])
    target = stronger_manager_rate(df)
    emp2 = emp_row.copy()
    emp2["_manager_target"] = target
    emp2["_manager_target_basis"] = "file"
    from .roi import _prob_1yr, _scaled_change
    rows = []
    for lever, label in applicable_levers(emp2):
        changed = cox.copy()
        if lever == "pay":
            vals = df["MonthlyIncome"].copy()
            _bonus_m = float(emp_row.get("Bonus", 0) or 0) / 12.0
            vals.iloc[emp_id] = max(
                float(emp_row["MonthlyIncome"]),
                float(typical_pay(emp_row)) - _bonus_m)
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
                     "change": after - before,
                     "note": lever_note(lever, emp2)})
    rows.sort(key=lambda r: r["change"])
    return {"direct": before, "baseline": before,
            "gate_delta": 0.0, "rows": rows}


def render_best_fix(frames: dict, models: dict, emp_id: int,
                    emp_row: pd.Series) -> None:
    st.subheader("What if one thing changed?")
    st.markdown(
        "For this person only, each row changes one fact "
        "in their row in the file and nothing else.\n\n"
        "Their percentage chance of leaving voluntarily "
        "in the next 12 months is then worked out again, "
        "the same way it was worked out above.\n\n"
        "The \"after the change\" percentage is that "
        "reworked figure for the same person with that one "
        "fact changed — so the rows can be compared "
        "directly, biggest drop first. The change column "
        "is in percentage points: a change from 40% to "
        "35% is a drop of 5 percentage points.")
    result = cox_person_fix(frames, models, emp_id)
    if result["gate_delta"] > GATE_TOLERANCE:
        st.info(
            "This what-if check is not available for this "
            "person: the check score did not match closely "
            "enough, so showing changed percentages would be "
            "misleading. Their percentage, reasons and "
            "actions above are unaffected.")
        return
    if not result["rows"]:
        reasons = []
        if "CompaRatio" in emp_row.index:
            reasons.append(
                "their salary is already at or above "
                f"typical pay for {typical_pay_basis(emp_row)}")
        if "BenefitsCost" in emp_row.index:
            reasons.append(
                "there is no richer benefits package to "
                "move to in these figures")
        if "OverTime" in emp_row.index:
            reasons.append(
                "they do not regularly work overtime")
        if "ManagerLeaveRate" in emp_row.index:
            reasons.append(
                "their manager's people already mostly stay")
        from .reasons import join_plain
        st.info(
            "None of these single changes applies to this "
            "person: " + join_plain(reasons) + ".")
        if "BenefitsCost" in emp_row.index:
            st.markdown(BENEFITS_LIMIT_NOTE)
        return
    table = pd.DataFrame({
        "One change, on its own": [r["fix"] for r in result["rows"]],
        "Chance of leaving voluntarily in the next "
        "12 months, now": [
            r["before"] * 100 for r in result["rows"]],
        "After the change": [
            r["after"] * 100 for r in result["rows"]],
        "Change (percentage points)": [
            r["change"] * 100 for r in result["rows"]],
    })
    # Sortable, with the numbers kept as numbers so sorting
    # is by size. Formatted here rather than through
    # ui.sortable_table so the change column can say
    # percentage points, not percent.
    direction_line(
        "Click a column name to sort the table by that "
        "column. Click it again to reverse the order.")
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={
            "Chance of leaving voluntarily in the next "
            "12 months, now":
                st.column_config.NumberColumn(format="%.1f%%"),
            "After the change":
                st.column_config.NumberColumn(format="%.1f%%"),
            "Change (percentage points)":
                st.column_config.NumberColumn(
                    format="%+.1f percentage points"),
        })
    st.markdown("**How each change was worked out**")
    for r in result["rows"]:
        if r.get("note"):
            st.markdown(f"- {r['note']}")
    if "BenefitsCost" in emp_row.index:
        st.markdown(BENEFITS_LIMIT_NOTE)
    st.markdown(
        "The statistics point to why these changes might "
        "help: each one applies a pattern across "
        "everyone in the file to this one person with one "
        "fact changed.\n\n"
        "That is an assumption about this person, not a "
        "promise. A real decision also needs the "
        "conversation with the person.")
