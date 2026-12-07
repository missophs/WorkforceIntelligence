"""Feature engineering — the single source of truth for turning a raw
Meridian employee record into the processed frame the models consume.

This module is imported by BOTH:

  * ``build_bigco.py`` (the offline build that generates the fictional
    workforce and trains every model), which runs :func:`engineer_features`
    over all 2,500 raw records at once, and
  * the dashboard's Best-Fix Finder (``best_fix.py``), which rebuilds one
    employee's raw record from the processed frame, changes a single
    field (a "lever" such as pay or benefits), and runs the exact same
    function over that one row before re-scoring it with the trained
    LASSO model.

Keeping the engineering in one place is what makes the finder's numbers
trustworthy: a lever is never scored with hand-approximated features.
Every transformation here is row-local (no dataset-level statistics),
so running it on one row gives the same result as running it on the
full workforce and picking that row out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

# Columns that describe the outcome, are display labels, or are
# reporting-only (pay bands, exit year). They live in the processed
# frame for the dashboard's tables but are never model features.
DROP_X = [
    "EventObserved", "SurvivalTime", "IsCensored", "Attrition",
    "JobLevelGroup", "SatisfactionLevel", "AgeBracket", "GenderLabel",
    # Pay-band reporting columns (Pay & Equity tab) — never features.
    "BandMidpoint", "CompaRatio", "BandPosition",
    # Exit year (Board View trend) — reporting only, never a feature.
    "ExitYear",
]

# Raw columns whose values are plain numbers in both the raw record and
# the processed frame (so a processed row can be turned back into a raw
# record by copying them across).
NUMERIC_RAW = [
    "Age", "DailyRate", "DistanceFromHome", "Education",
    "BenefitsSatisfaction", "EnvironmentSatisfaction", "HourlyRate",
    "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike",
    "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel",
    "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "YearsWithCurrManager", "BandMidpoint", "CompaRatio", "ExitYear",
]

# Raw columns stored as one-hot groups in the processed frame.
ONEHOT_RAW = ["BusinessTravel", "Department", "EducationField",
              "JobRole", "MaritalStatus"]


def engineer_features(raw: pd.DataFrame) -> pl.DataFrame:
    """Run the full processing pipeline over raw employee records.

    Mirrors Parts 1–2 of the original notebook pipeline: binary
    encoding, one-hot encoding, log transforms, tenure ratios,
    satisfaction composites, the CareerStage ordinal, the survival
    columns, and the display-label columns the dashboard tables use.
    """
    df = pl.from_pandas(raw)

    binary_maps = {"Attrition": {"No": 0, "Yes": 1},
                   "OverTime": {"No": 0, "Yes": 1},
                   "Gender": {"Female": 0, "Male": 1}}
    for col, mapping in binary_maps.items():
        df = df.with_columns(
            pl.col(col).replace(mapping).cast(pl.Int64).alias(col))

    df = df.to_dummies(columns=["BusinessTravel", "Department",
                                "EducationField", "JobRole",
                                "MaritalStatus"])

    # Log transforms — the same five columns the notebook's skew rule
    # produced.
    for col in ["YearsSinceLastPromotion", "YearsAtCompany",
                "MonthlyIncome", "TotalWorkingYears", "NumCompaniesWorked"]:
        df = df.with_columns(
            pl.col(col).cast(pl.Float64).log1p().alias(f"{col}_log"))

    df = df.with_columns([
        (pl.col("YearsAtCompany") / (pl.col("TotalWorkingYears") + 1)).alias("TenureCompanyRatio"),
        (pl.col("YearsInCurrentRole") / (pl.col("YearsAtCompany") + 1)).alias("TenureRoleRatio"),
        (pl.col("YearsWithCurrManager") / (pl.col("YearsAtCompany") + 1)).alias("TenureManagerRatio"),
        (pl.col("TotalWorkingYears") / (pl.col("NumCompaniesWorked") + 1)).alias("AvgTenurePerCompany"),
        (pl.col("YearsSinceLastPromotion") / (pl.col("YearsAtCompany") + 1)).alias("PromotionLagRatio"),
    ])

    # CareerStage: cut TWY at [2,5,10,20] -> entry/early/mid/senior/
    # veteran -> 0..4
    twy_np = df["TotalWorkingYears"].to_numpy()
    stage = np.select([twy_np <= 2, twy_np <= 5, twy_np <= 10,
                       twy_np <= 20],
                      [0, 1, 2, 3], default=4)
    df = df.with_columns(pl.Series("CareerStage", stage.astype(np.int64)))

    sat_cols = ["JobSatisfaction", "EnvironmentSatisfaction",
                "RelationshipSatisfaction", "WorkLifeBalance",
                "JobInvolvement"]
    sat_np = df.select(sat_cols).to_numpy().astype(float)
    df = df.with_columns([
        pl.Series("SatisfactionMean", sat_np.mean(axis=1)),
        pl.Series("SatisfactionMin", sat_np.min(axis=1)),
        pl.Series("SatisfactionStd", sat_np.std(axis=1)),
        pl.Series("LowSatisfactionFlag",
                  (sat_np.mean(axis=1) < 2.5).astype(np.int8)),
        pl.Series("WLBJobComposite",
                  (df["WorkLifeBalance"].to_numpy()
                   + df["JobSatisfaction"].to_numpy()) / 2),
    ])

    df = df.with_columns([
        pl.col("Attrition").alias("EventObserved"),
        pl.col("YearsAtCompany").alias("SurvivalTime"),
        (pl.col("Attrition") == 0).cast(pl.Int8).alias("IsCensored"),
        pl.when(pl.col("JobLevel") == 1).then(pl.lit("Job Level 1"))
          .when(pl.col("JobLevel") == 2).then(pl.lit("Job Level 2"))
          .when(pl.col("JobLevel") == 3).then(pl.lit("Job Level 3"))
          .when(pl.col("JobLevel") == 4).then(pl.lit("Job Level 4"))
          .otherwise(pl.lit("Job Level 5")).alias("JobLevelGroup"),
        pl.when(pl.col("SatisfactionMean") <= 2.5).then(pl.lit(1))
          .otherwise(pl.lit(0)).alias("SatisfactionLevel"),
        pl.when(pl.col("Age") < 35).then(pl.lit("Young (<35)"))
          .when(pl.col("Age") < 50).then(pl.lit("Mid (35-49)"))
          .otherwise(pl.lit("Senior (50+)")).alias("AgeBracket"),
        pl.when(pl.col("Gender") == 0).then(pl.lit("Female"))
          .otherwise(pl.lit("Male")).alias("GenderLabel"),
    ])
    return df


def _decode_onehot(row: pd.Series, prefix: str) -> str | None:
    """Read a categorical value back out of a processed row's one-hots."""
    for col in row.index:
        if col.startswith(f"{prefix}_") and row[col] == 1:
            return col[len(prefix) + 1:]
    return None


def reconstruct_raw_row(emp_row: pd.Series) -> pd.DataFrame:
    """Rebuild one employee's raw record from their processed row.

    The processed frame keeps every raw numeric field, the band columns,
    and the categorical values (as one-hot groups / label columns), so
    the raw record the build pipeline originally consumed can be
    reassembled exactly. Returns a one-row DataFrame with the raw
    schema :func:`engineer_features` expects.
    """
    raw: dict[str, object] = {}
    raw["Attrition"] = "Yes" if int(emp_row["EventObserved"]) == 1 else "No"
    raw["Gender"] = str(emp_row["GenderLabel"])
    raw["OverTime"] = "Yes" if int(emp_row["OverTime"]) == 1 else "No"
    for col in ONEHOT_RAW:
        raw[col] = _decode_onehot(emp_row, col)
    for col in NUMERIC_RAW:
        value = emp_row[col]
        raw[col] = float(value) if isinstance(value, float) else value
    raw["BandPosition"] = str(emp_row["BandPosition"])
    return pd.DataFrame([raw])


def raw_row_to_X(raw: pd.DataFrame, x_columns: list[str]) -> pd.DataFrame:
    """Engineer a raw record (one or more rows) into a model-ready X
    frame aligned to the training schema ``x_columns``.

    One-hot columns for categories absent from ``raw`` (inevitable when
    engineering a single row) are filled with 0 — which is exactly the
    value those columns have for this employee in the full frame.
    """
    proc = engineer_features(raw).to_pandas()
    X = proc.reindex(columns=list(x_columns), fill_value=0)
    return X.apply(pd.to_numeric)
