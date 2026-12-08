"""Feature engineering — the single source of truth for turning a raw
employee record into the processed frame the models consume.

This module is imported by BOTH:

  * ``build_v13.py`` (the offline build that generates the fictional
    workforce and trains every model), which runs
    :func:`engineer_features` over all raw records at once, and
  * the dashboard's Best-Fix Finder (``best_fix.py``), which rebuilds
    one employee's raw record from the processed frame, changes a
    single field (a "lever" such as pay or benefits), and runs the
    exact same function over that one row before re-scoring it with
    the trained LASSO model.

Keeping the engineering in one place is what makes the finder's
numbers trustworthy: a lever is never scored with hand-approximated
features. Every transformation here is row-local (no dataset-level
statistics), so running it on one row gives the same result as
running it on the full workforce and picking that row out.

v13 feature policy — the model only uses things a person can
understand: no marital status, no ratio/composite features, no
satisfaction averages, no daily/hourly/monthly rate duplicates, no
education-field or job/satisfaction one-hots of the old kind. The
old satisfaction questions are carried instead by three plain
scores a manager recognises — AppreciationScore (feeling
appreciated), CultureScore (workplace culture) and TeamScore
(their team) — plus the manager facts (ManagerQuality, and years
with the current manager). Race is a classifier feature only: it
is never an input to the fair Cox model (see the build), and it is
never shown as a "reason" in the Risk Explorer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

# Columns that describe the outcome, are display labels, or are
# reporting-only (pay bands, exit year, names). They live in the
# processed frame for the dashboard's tables but are never model
# features.
DROP_X = [
    "EventObserved", "SurvivalTime", "IsCensored", "Attrition",
    "JobLevelGroup", "SatisfactionLevel", "AgeBracket", "GenderLabel",
    "RaceLabel",
    # Names are display only — a person's name is never a reason.
    "Name", "ManagerName",
    # Time in the current role is kept in the record (the promotion
    # wait is derived from it at generation time) but is not itself
    # a model feature in v13.
    "YearsInCurrentRole",
    # Pay-band reporting columns (Pay & Equity tab) — never features.
    "BandMidpoint", "CompaRatio", "BandPosition",
    # Exit year (Board View trend) — reporting only, never a feature.
    "ExitYear",
]

# Raw columns whose values are plain numbers in both the raw record and
# the processed frame (so a processed row can be turned back into a raw
# record by copying them across).
NUMERIC_RAW = [
    "Age", "DistanceFromHome", "Education",
    "BenefitsSatisfaction", "JobLevel", "MonthlyIncome",
    "NumCompaniesWorked", "PercentSalaryHike",
    "PerformanceRating", "StockOptionLevel",
    "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    # v13: the manager and the three stay scores.
    "ManagerQuality", "AppreciationScore", "CultureScore", "TeamScore",
    "BandMidpoint", "CompaRatio", "ExitYear",
]

# Raw columns stored as one-hot groups in the processed frame.
ONEHOT_RAW = ["BusinessTravel", "Department", "JobRole", "Race"]


def engineer_features(raw: pd.DataFrame) -> pl.DataFrame:
    """Run the full processing pipeline over raw employee records.

    Binary encoding, one-hot encoding, the log transforms, the
    survival columns, and the display-label columns the dashboard
    tables use. No ratios, no composites, no career-stage ordinal
    (v13 policy — see the module docstring).
    """
    df = pl.from_pandas(raw)

    binary_maps = {"Attrition": {"No": 0, "Yes": 1},
                   "OverTime": {"No": 0, "Yes": 1},
                   "Gender": {"Female": 0, "Male": 1}}
    for col, mapping in binary_maps.items():
        df = df.with_columns(
            pl.col(col).replace(mapping).cast(pl.Int64).alias(col))

    # RaceLabel is the plain group name the Fairness Audit and the
    # risk scores carry — capture it before the one-hot step
    # consumes the Race column itself.
    df = df.with_columns(pl.col("Race").alias("RaceLabel"))

    df = df.to_dummies(columns=["BusinessTravel", "Department",
                                "JobRole", "Race"])

    # Log transforms — the same five columns the notebook's skew rule
    # produced.
    for col in ["YearsSinceLastPromotion", "YearsAtCompany",
                "MonthlyIncome", "TotalWorkingYears", "NumCompaniesWorked"]:
        df = df.with_columns(
            pl.col(col).cast(pl.Float64).log1p().alias(f"{col}_log"))

    # SatisfactionLevel (the Survival tab's "satisfaction" split and
    # one log-rank row) is now read off the three stay scores: a
    # person whose appreciation, culture and team scores average
    # under 2.5 counts as broadly unsatisfied. It is a display /
    # grouping column only — never a model feature (see DROP_X).
    stay_np = df.select(
        ["AppreciationScore", "CultureScore", "TeamScore"]
    ).to_numpy().astype(float)
    df = df.with_columns(
        pl.Series(
            "SatisfactionLevel",
            (stay_np.mean(axis=1) < 2.5).astype(np.int64),
        )
    )

    df = df.with_columns([
        pl.col("Attrition").alias("EventObserved"),
        pl.col("YearsAtCompany").alias("SurvivalTime"),
        (pl.col("Attrition") == 0).cast(pl.Int8).alias("IsCensored"),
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
    """Read a categorical value back out of a processed row's one-hots."""
    for col in row.index:
        if col.startswith(f"{prefix}_") and row[col] == 1:
            return col[len(prefix) + 1:]
    return None


def reconstruct_raw_row(emp_row: pd.Series) -> pd.DataFrame:
    """Rebuild one employee's raw record from their processed row.

    The processed frame keeps every raw numeric field, the band
    columns, and the categorical values (as one-hot groups / label
    columns), so the raw record the build pipeline originally
    consumed can be reassembled exactly. Returns a one-row
    DataFrame with the raw schema :func:`engineer_features` expects.
    """
    raw: dict[str, object] = {}
    raw["Attrition"] = "Yes" if int(emp_row["EventObserved"]) == 1 else "No"
    raw["Gender"] = str(emp_row["GenderLabel"])
    raw["Race"] = str(emp_row["RaceLabel"])
    raw["OverTime"] = "Yes" if int(emp_row["OverTime"]) == 1 else "No"
    for col in ONEHOT_RAW:
        if col == "Race":
            continue  # already set from the label column above
        raw[col] = _decode_onehot(emp_row, col)
    for col in NUMERIC_RAW:
        value = emp_row[col]
        raw[col] = float(value) if isinstance(value, float) else value
    raw["BandPosition"] = str(emp_row["BandPosition"])
    return pd.DataFrame([raw])


def raw_row_to_X(raw: pd.DataFrame, x_columns: list[str]) -> pd.DataFrame:
    """Engineer a raw record (one or more rows) into a model-ready X
    frame aligned to the training schema ``x_columns``.

    One-hot columns for categories absent from ``raw`` (inevitable
    when engineering a single row) are filled with 0 — which is
    exactly the value those columns have for this employee in the
    full frame.
    """
    proc = engineer_features(raw).to_pandas()
    X = proc.reindex(columns=list(x_columns), fill_value=0)
    return X.apply(pd.to_numeric)
