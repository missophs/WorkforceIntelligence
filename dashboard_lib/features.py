"""Feature engineering — the file's columns only (Dec 10, 2026 round).

Melissa's rule: companies do not hold ratings for managers,
benefits, work-life balance or happiness. They hold years in
the job, pay, department, role, level, who reports to whom,
overtime, benefits cost in dollars, and who left, when, and
whether it was voluntary. Those are the only facts this app may
use. There are no rating or score columns anywhere.

The manager signal is a counted fact, not a rating: for each
person, the percentage of their manager's OTHER people who
left voluntarily (leave-one-out). The rate is only used and
shown when at least ``MIN_MANAGER_OTHERS`` other people
report to the same manager; below that the model gets the
company-wide voluntary leaving rate instead, and pages say
the team is too small to count.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

MIN_MANAGER_OTHERS = 5
BENEFITS_TIERS = [7800, 14200, 15600, 19500]

DROP_X = [
    "EventObserved", "SurvivalTime", "IsCensored", "Attrition",
    "VoluntaryExit", "LeftKind", "JobLevelGroup", "AgeBracket",
    "GenderLabel", "RaceLabel", "Name", "ManagerName",
    "ManagerTeamSize", "BandMidpoint", "BandPosition", "ExitYear",
]
NUMERIC_RAW = [
    "Age", "JobLevel", "MonthlyIncome", "BenefitsCost",
    "YearsAtCompany", "ManagerLeaveRate", "ManagerTeamSize",
    "BandMidpoint", "ExitYear",
]
ONEHOT_RAW = ["Department", "JobRole", "Race"]


def add_manager_leave_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Add ManagerTeamSize + ManagerLeaveRate (leave-one-out
    voluntary leaving rate among the manager's other people;
    small teams get the company-wide rate)."""
    out = df.copy()
    voluntary = (
        (pd.to_numeric(out["Attrition"], errors="coerce") == 1)
        & (out["LeftKind"].astype(str) == "Voluntary")
    ).astype(float)
    overall = float(voluntary.mean()) if len(out) else 0.0
    mgr = out["ManagerName"].astype(str)
    team = mgr.map(mgr.value_counts()).astype(float)
    vol_by_mgr = voluntary.groupby(mgr).transform("sum")
    others = team - 1.0
    rate = (vol_by_mgr - voluntary) / others.replace(0, np.nan)
    out["ManagerTeamSize"] = team.astype(int)
    out["ManagerLeaveRate"] = np.where(
        others >= MIN_MANAGER_OTHERS, rate.fillna(overall), overall)
    return out


def engineer_features(raw: pd.DataFrame) -> pl.DataFrame:
    """Raw file-column rows -> processed frame. Raw schema:
    Name, ManagerName, Age, Gender, Race, Department, JobRole,
    JobLevel, MonthlyIncome, OverTime (Yes/No), BenefitsCost,
    YearsAtCompany, ManagerLeaveRate, ManagerTeamSize,
    Attrition (Yes/No), LeftKind, ExitYear, BandMidpoint."""
    df = pl.from_pandas(raw)
    for col, mapping in {
            "Attrition": {"No": 0, "Yes": 1},
            "OverTime": {"No": 0, "Yes": 1},
            "Gender": {"Female": 0, "Male": 1}}.items():
        df = df.with_columns(
            pl.col(col).replace(mapping).cast(pl.Int64).alias(col))
    df = df.with_columns(pl.col("Race").alias("RaceLabel"))
    df = df.to_dummies(columns=ONEHOT_RAW)
    for col in ["YearsAtCompany", "MonthlyIncome"]:
        df = df.with_columns(
            pl.col(col).cast(pl.Float64).log1p().alias(f"{col}_log"))
    df = df.with_columns([
        ((pl.col("Attrition") == 1)
         & (pl.col("LeftKind") == "Voluntary"))
        .cast(pl.Int64).alias("VoluntaryExit"),
        (pl.col("MonthlyIncome") / pl.col("BandMidpoint"))
        .alias("CompaRatio"),
    ])
    df = df.with_columns([
        pl.col("VoluntaryExit").alias("EventObserved"),
        pl.col("YearsAtCompany").alias("SurvivalTime"),
        (pl.col("VoluntaryExit") == 0).cast(pl.Int8).alias("IsCensored"),
        pl.when(pl.col("CompaRatio") < 0.80).then(pl.lit("Below band"))
          .when(pl.col("CompaRatio") > 1.20).then(pl.lit("Above band"))
          .otherwise(pl.lit("Within band")).alias("BandPosition"),
        pl.when(pl.col("JobLevel") == 1).then(pl.lit("Job Level 1"))
          .when(pl.col("JobLevel") == 2).then(pl.lit("Job Level 2"))
          .when(pl.col("JobLevel") == 3).then(pl.lit("Job Level 3"))
          .when(pl.col("JobLevel") == 4).then(pl.lit("Job Level 4"))
          .otherwise(pl.lit("Job Level 5")).alias("JobLevelGroup"),
        pl.when(pl.col("Age") < 35).then(pl.lit("Young (<35)"))
          .when(pl.col("Age") < 50).then(pl.lit("Mid (35-49)"))
          .otherwise(pl.lit("Senior (50+)")).alias("AgeBracket"),
        pl.when(pl.col("Gender") == 0).then(pl.lit("Female"))
          .otherwise(pl.lit("Male")).alias("GenderLabel"),
    ])
    return df


def _decode_onehot(row: pd.Series, prefix: str) -> str | None:
    for col in row.index:
        if col.startswith(f"{prefix}_") and row[col] == 1:
            return col[len(prefix) + 1:]
    return None


def reconstruct_raw_row(emp_row: pd.Series) -> pd.DataFrame:
    raw: dict[str, object] = {
        "Name": str(emp_row["Name"]),
        "ManagerName": str(emp_row["ManagerName"]),
        "Attrition": "Yes" if int(emp_row["Attrition"]) == 1 else "No",
        "Gender": str(emp_row["GenderLabel"]),
        "Race": str(emp_row["RaceLabel"]),
        "OverTime": "Yes" if int(emp_row["OverTime"]) == 1 else "No",
        "LeftKind": str(emp_row.get("LeftKind", "") or ""),
    }
    for col in ONEHOT_RAW:
        if col != "Race":
            raw[col] = _decode_onehot(emp_row, col)
    for col in NUMERIC_RAW:
        value = emp_row[col]
        raw[col] = float(value) if isinstance(value, float) else value
    return pd.DataFrame([raw])


def raw_row_to_X(raw: pd.DataFrame, x_columns: list[str]) -> pd.DataFrame:
    proc = engineer_features(raw).to_pandas()
    X = proc.reindex(columns=list(x_columns), fill_value=0)
    return X.apply(pd.to_numeric)
