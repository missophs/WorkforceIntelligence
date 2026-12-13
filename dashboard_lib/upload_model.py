"""The ACTIVE DATASET built from an uploaded people file.

Melissa's direction (Dec 9, 2026): the app opens on the general
dataset, "and when we upload the information, those numbers
change" — the WHOLE app follows the file, the way the Pay
Equity app works. So when a valid people file is in, this
module builds a complete dataset FROM THE FILE, in-session:
the same ``frames`` / ``models`` shapes the pages, the chat
fact pack and the Export page already consume, trained on the
file's own rows. The x on the upload box clears it,
and the whole app returns to the general dataset (the entry
point simply stops calling this module).

Honesty rules, enforced here:

  * Only the columns the file actually carries become
    features. A missing column is never invented — the model
    is trained on what is present, group checks run only for
    group columns present, and typical pay for each job
    level is built from the file's own pay (the middle
    salary per job level, or per department when the file
    has no job level).
  * A file with fewer than 50 people or fewer than 10 leavers
    is too small to train on: no model is built, and the
    analysis pages show the file's counts instead (see
    :func:`render_counts_page`).
  * The training recipe mirrors the built-in build
    (``build_v13.py``): an 80/20 stratified split, a
    class-weighted LASSO logistic model for *who* leaves, and
    Cox models for *when* — a full one and a fair one that
    leaves gender, age and race out when the file carries
    them. Risk tiers use the app's usual 35% / 15% cut-offs,
    and reasons use the shared grouped plain-English language
    (``dashboard_lib.reasons``), so no removed reason ("Total
    years worked", "Companies worked at before",
    "Performance rating") can appear: those columns are never
    features here at all.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import shap
import streamlit as st
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .board import _left_mask, left_kind
from .config import HIGH_RISK_THRESHOLD, MODERATE_RISK_THRESHOLD
from .reasons import grouped_mean_abs

# Below either floor the file is counts-only (see module docstring).
MIN_PEOPLE_FOR_MODEL = 50
MIN_LEAVERS_FOR_MODEL = 10


class UploadModelError(RuntimeError):
    """An uploaded file passed the size gate but its model
    could not be built. That is a build failure, never a
    "too small" file: :func:`upload_dataset` lets it
    propagate, so it surfaces as a failure instead of
    silently dressing up as the counts-only path. (The
    Dec 9 live check found exactly that masquerade: a
    scikit-learn API removal made every classifier fit
    fail on Streamlit Cloud, the build's None returns were
    converted to counts, and a 300-person file was told it
    was too small.)"""

# The one plain line the counts-only pages carry where the
# model's outputs would go (Melissa's wording, Dec 9 task).
COUNTS_ONLY_LINE = (
    "This file is too small to work out chances of "
    "leaving from — under 50 people, or under 10 people "
    "who left voluntarily where the file says how they "
    "left — so these pages show the counts from the file "
    "only. No risk percentages are shown, because there "
    "are not enough people in the file to work them out "
    "honestly."
)

# Rating columns in a file are ignored silently: companies
# do not hold ratings, so they are never features here.

# Numeric features the classifier and the Cox models may use,
# in a fixed order — each only when the file carries it.
_CLASSIFIER_FEATURES = [
    "Age", "Gender", "JobLevel", "MonthlyIncome",
    "MonthlyIncome_log", "OverTime", "BenefitsCost",
    "ManagerLeaveRate", "CompaRatio", "YearsAtCompany",
    "YearsAtCompany_log",
]
_COX_FEATURES = [
    "Age", "Gender", "OverTime", "MonthlyIncome", "JobLevel",
    "BenefitsCost", "ManagerLeaveRate", "CompaRatio",
]
_PROTECTED_COX = ("Age", "Gender")


def _yes_mask(series: pd.Series) -> pd.Series:
    """Which rows of a file column read as "yes" (the upload
    parser's own rule for the Left column, reused for Works
    overtime)."""
    return _left_mask(series)


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _age_bracket(age: float) -> str:
    if pd.isna(age):
        return "Mid (35-49)"
    if age < 35:
        return "Young (<35)"
    if age < 50:
        return "Mid (35-49)"
    return "Senior (50+)"


def processed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The uploaded file as a processed frame, in the built-in
    frame's column language — but carrying ONLY the columns the
    file itself supports. Nothing is invented: no job role, no
    promotion history, no travel, no performance rating.

    Always present: Name, ManagerName ("" when the file has no
    Manager column), Attrition, the Department one-hots,
    MonthlyIncome, YearsAtCompany, EventObserved, SurvivalTime,
    IsCensored, ExitYear (blank when the file has no Year left),
    and the typical-pay columns (BandMidpoint / CompaRatio /
    BandPosition) built from the file's own pay: typical pay
    for a job level is the middle salary at that level.
    """
    df = pd.DataFrame(index=frame.index)
    df["Name"] = frame["Name"].astype(str)
    df["ManagerName"] = (
        frame["Manager"].astype(str) if "Manager" in frame
        else "")
    df["Attrition"] = _left_mask(frame["Left"]).astype(int)
    # How each leaver left (Dec 9, Addition 4B): the parsed
    # kind for leavers ("" for people still here and for
    # leavers with no kind written in the file), and the voluntary-exit
    # mask the model trains on when the file carries the
    # column — predictions are then about people leaving
    # voluntarily, and people who were involuntary count as censored at
    # the time they went, never as leaving voluntarily.
    if "How they left" in frame:
        kinds = frame["How they left"].map(left_kind)
        df["LeftKind"] = kinds.where(df["Attrition"] == 1, "")
        df["VoluntaryExit"] = (
            (df["Attrition"] == 1)
            & (df["LeftKind"] == "Voluntary")).astype(int)
    else:
        df["LeftKind"] = ""
    departments = frame["Department"].astype(str)
    for dept in sorted(departments.unique()):
        df[f"Department_{dept}"] = (departments == dept).astype(int)
    df["MonthlyIncome"] = _numeric(frame["Monthly pay"]).fillna(0.0)
    # Bonus, dollars a year, only when the file carries it
    # (Melissa, Dec 13, 2026). Blank reads as no bonus.
    if "Bonus" in frame:
        bonus = _numeric(frame["Bonus"])
        if bonus.notna().any():
            df["Bonus"] = bonus.fillna(0.0)
    df["YearsAtCompany"] = _numeric(
        frame["Years at company"]).fillna(0.0)
    df["EventObserved"] = df["Attrition"]
    df["SurvivalTime"] = df["YearsAtCompany"].astype(float)
    df["IsCensored"] = (df["Attrition"] == 0).astype(int)
    if "Year left" in frame:
        df["ExitYear"] = _numeric(frame["Year left"])
    else:
        df["ExitYear"] = np.nan
    if "Quarter left" in frame:
        from .board import parse_quarter
        df["ExitQuarter"] = frame["Quarter left"].map(
            lambda v: parse_quarter(v) or np.nan)
    else:
        df["ExitQuarter"] = np.nan

    if "Job level" in frame:
        level = _numeric(frame["Job level"])
        if level.notna().any():
            df["JobLevel"] = level.fillna(level.median()).astype(int)
            df["JobLevelGroup"] = df["JobLevel"].map(
                lambda v: f"Job Level {int(v)}")
    if "Gender" in frame:
        raw = frame["Gender"].astype(str).str.strip()
        lowered = raw.str.lower()
        labels = pd.Series(
            np.where(lowered.str.startswith("f"), "Female",
                     np.where(lowered.str.startswith("m"), "Male",
                              raw)),
            index=frame.index)
        df["GenderLabel"] = labels
        df["Gender"] = (labels == "Male").astype(int)
    if "Age" in frame:
        age = _numeric(frame["Age"])
        if age.notna().any():
            df["Age"] = age.fillna(age.median())
            df["AgeBracket"] = df["Age"].map(_age_bracket)
    if "Race" in frame:
        race = frame["Race"].astype(str)
        df["RaceLabel"] = race
        for value in sorted(race.unique()):
            df[f"Race_{value}"] = (race == value).astype(int)
    if "Job role" in frame:
        roles = frame["Job role"].astype(str)
        for value in sorted(roles.unique()):
            if value.strip():
                df[f"JobRole_{value}"] = (roles == value).astype(int)
    if "Benefits cost" in frame:
        values = _numeric(frame["Benefits cost"])
        if values.notna().any():
            df["BenefitsCost"] = values.fillna(values.median())
    if "Works overtime" in frame:
        df["OverTime"] = _yes_mask(frame["Works overtime"]).astype(int)
    # Counted manager leaving rate (leave-one-out), only when
    # the file names managers. No Manager column: no manager
    # feature, no manager reason — never invented.
    if "Manager" in frame and df["ManagerName"].str.strip().ne("").any():
        from .features import MIN_MANAGER_OTHERS
        if "VoluntaryExit" in df:
            vol = df["VoluntaryExit"].astype(float)
        else:
            vol = df["Attrition"].astype(float)
        mgr = df["ManagerName"].astype(str)
        team = mgr.map(mgr.value_counts()).astype(float)
        others = team - 1.0
        rate = (vol.groupby(mgr).transform("sum") - vol) / \
            others.replace(0, np.nan)
        df["ManagerTeamSize"] = team.astype(int)
        df["ManagerLeaveRate"] = np.where(
            others >= MIN_MANAGER_OTHERS,
            rate.fillna(float(vol.mean())), float(vol.mean()))
    df["MonthlyIncome_log"] = np.log1p(df["MonthlyIncome"])
    df["YearsAtCompany_log"] = np.log1p(df["YearsAtCompany"])
    # Typical pay from the file's own pay: the middle salary
    # a year per job level when the file has job levels, else
    # per department. Where the file carries a Bonus column,
    # salary plus bonus (dollars a year) is compared with
    # typical pay; where it does not, salary alone is, and
    # nothing about bonus is claimed. BandMidpoint stays in
    # monthly-equivalent dollars (a year's pay divided by
    # 12) so every figure built on it keeps its meaning;
    # wording states salaries a year. Position uses the
    # app's own convention (below 80% of that middle
    # figure, above 120% of it).
    total_monthly = df["MonthlyIncome"] + (
        df["Bonus"] / 12.0 if "Bonus" in df else 0.0)
    df["TotalMonthlyPay"] = total_monthly
    if "JobLevel" in df:
        mid = total_monthly.groupby(df["JobLevel"]).transform(
            "median")
    else:
        mid = total_monthly.groupby(departments).transform(
            "median")
    df["BandMidpoint"] = mid
    df["CompaRatio"] = np.where(
        mid > 0, total_monthly / mid, 1.0)
    df["BandPosition"] = np.select(
        [total_monthly < 0.80 * mid,
         total_monthly > 1.20 * mid],
        ["Below band", "Above band"], default="Within band")
    return df.reset_index(drop=True)


def _classifier_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """The classifier's feature matrix: the numeric features
    the file carries, plus the Department and Race one-hots."""
    cols = [c for c in _CLASSIFIER_FEATURES if c in df.columns]
    cols += sorted(c for c in df.columns
                   if c.startswith("Department_"))
    cols += sorted(c for c in df.columns if c.startswith("Race_"))
    return df[cols].astype(float)


def _fit_cox(df: pd.DataFrame, feature_cols: list[str],
             scaler: StandardScaler | None = None):
    """Fit one Cox model the built-in build's way: features
    standardised, penalizer 0.05. Returns (fitter, scaled frame
    with duration + event, scaler) or None when the model
    cannot be fit honestly (no usable feature, or the fit
    fails at every penalizer)."""
    cols = [c for c in feature_cols
            if c in df.columns and df[c].nunique() > 1]
    if not cols:
        return None
    raw = df[cols].astype(float)
    scaler = scaler or StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(raw), columns=cols, index=df.index)
    scaled["SurvivalTime"] = df["SurvivalTime"].astype(float)
    scaled["EventObserved"] = df["EventObserved"].astype(int)
    for penalizer in (0.05, 0.1, 0.5):
        try:
            cph = CoxPHFitter(penalizer=penalizer)
            cph.fit(scaled, duration_col="SurvivalTime",
                    event_col="EventObserved")
            return cph, scaled, scaler
        except Exception:
            continue
    return None


def _cox_prob_1yr(cph, cox_frame: pd.DataFrame) -> np.ndarray:
    """Each person's chance of leaving within 1 year from a
    fitted Cox model: 1 − S(1 year), the built-in build's own
    definition."""
    X = cox_frame.drop(columns=["SurvivalTime", "EventObserved"])
    sf = cph.predict_survival_function(X, times=[1.0])
    return 1.0 - sf.iloc[0].to_numpy(dtype=float)


def _c_index(cph, cox_frame: pd.DataFrame,
             durations: np.ndarray, events: np.ndarray) -> float:
    X = cox_frame.drop(columns=["SurvivalTime", "EventObserved"])
    hazard = np.exp(
        cph.predict_log_partial_hazard(X).to_numpy(dtype=float)
        .ravel())
    return float(concordance_index(durations, -hazard, events))


def _logrank_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Log-rank rows for the splits this file supports — the
    same factors, labels and significance stars the built-in
    build writes, computed live from the file's rows. A split
    whose column is missing, or whose groups cannot be tested,
    simply has no row."""
    durations = df["SurvivalTime"].to_numpy(dtype=float)
    events = df["EventObserved"].to_numpy(dtype=float)

    def _sig(p: float) -> str:
        return ("***" if p < 0.001 else "**" if p < 0.01
                else "*" if p < 0.05 else "ns")

    def _two(col: str, a, b):
        ga = df[col] == a
        gb = df[col] == b
        res = logrank_test(
            durations[ga.to_numpy()], durations[gb.to_numpy()],
            event_observed_A=events[ga.to_numpy()],
            event_observed_B=events[gb.to_numpy()])
        return float(res.test_statistic), float(res.p_value)

    def _multi(col: str):
        res = multivariate_logrank_test(
            durations, df[col].to_numpy(), events)
        return float(res.test_statistic), float(res.p_value)

    rows = []

    def _add(factor, fn, protected):
        try:
            chi2, p = fn()
            rows.append({"Factor": factor, "chi2": chi2, "p": p,
                         "Protected": protected, "Sig": _sig(p)})
        except Exception:
            pass

    if "OverTime" in df and df["OverTime"].nunique() >= 2:
        _add("Overtime", lambda: _two("OverTime", 0, 1), False)
    if "ManagerLeaveRate" in df and "ManagerTeamSize" in df:
        big = df["ManagerTeamSize"] - 1 >= 5
        if big.sum() >= 20:
            med = float(df.loc[big, "ManagerLeaveRate"].median())
            band = np.where(big & (df["ManagerLeaveRate"] > med),
                            "many", "few")
            df2 = df.assign(_band=band)
            def _mgr():
                ga = df2["_band"] == "many"
                gb = df2["_band"] == "few"
                res = logrank_test(
                    durations[ga.to_numpy()],
                    durations[gb.to_numpy()],
                    event_observed_A=events[ga.to_numpy()],
                    event_observed_B=events[gb.to_numpy()])
                return float(res.test_statistic), float(res.p_value)
            _add("Manager leaving rate", _mgr, False)
    if "CompaRatio" in df:
        band = np.where(df["CompaRatio"] < 1.0, "below", "above")
        df2 = df.assign(_band=band)
        def _pay():
            ga = df2["_band"] == "below"
            gb = df2["_band"] == "above"
            res = logrank_test(
                durations[ga.to_numpy()], durations[gb.to_numpy()],
                event_observed_A=events[ga.to_numpy()],
                event_observed_B=events[gb.to_numpy()])
            return float(res.test_statistic), float(res.p_value)
        _add("Salary compared with typical pay for their "
             "job level", _pay, False)
    if "GenderLabel" in df and df["GenderLabel"].nunique() >= 2:
        _add("Gender",
             lambda: _two("GenderLabel", "Female", "Male"), True)
    if "JobLevelGroup" in df and df["JobLevelGroup"].nunique() >= 2:
        _add("Job level", lambda: _multi("JobLevelGroup"), False)
    if "AgeBracket" in df and df["AgeBracket"].nunique() >= 2:
        _add("Age group", lambda: _multi("AgeBracket"), True)
    if "RaceLabel" in df and df["RaceLabel"].nunique() >= 2:
        _add("Race", lambda: _multi("RaceLabel"), True)
    return pd.DataFrame(
        rows, columns=["Factor", "chi2", "p", "Protected", "Sig"])


# Reasons a company can actually change, by their current
# plain-English names — the findings' "other reasons" list is
# drawn from these, as the built-in findings draw theirs.
_CHANGEABLE_REASON_NAMES = (
    "Salary", "Salary compared with typical pay for their "
    "job level",
    "Benefits cost", "Works overtime", "Years in this job",
)


def _findings_text(df: pd.DataFrame, shap_test: np.ndarray,
                   X_test: pd.DataFrame, c_fair: float,
                   c_full: float, has_protected: bool,
                   voluntary: bool = False) -> str:
    """The headline findings for an uploaded file, composed
    from the file's own numbers in the built-in findings'
    shape (``build_v13.format_findings``): a finding is only
    written when the file carries what it needs — no manager
    finding without manager ratings, no fair-model finding
    when the file carries no protected column to leave out.
    (There is no "looked after" finding: Addition 5 removed
    that card in both modes.) When the file says how
    people left, the findings' rates are worked out on the
    voluntary leavers — the same basis the model trains on —
    and say "left voluntarily" where that is what they count."""
    ev = (df["VoluntaryExit"] if voluntary
          else df["Attrition"]).astype(float)
    verb = "left voluntarily" if voluntary else "left"
    points: list[str] = []

    # --- Finding 1: the headline pattern --------------------
    grouped = grouped_mean_abs(
        pd.DataFrame(shap_test, columns=list(X_test.columns)))
    grouped_names = [str(k) for k in grouped.index]
    from .overview import _global_reason_name
    display = {str(k): _global_reason_name(str(k))
               for k in grouped.index}
    sentences: list[str] = []
    top_key = grouped_names[0] if grouped_names else ""
    top_name = display.get(top_key, top_key)
    if "ManagerLeaveRate" in df and top_key == "Their manager":
        big = df["ManagerTeamSize"] - 1 >= 5
        hi = ev[big & (df["ManagerLeaveRate"] >=
                       df.loc[big, "ManagerLeaveRate"].quantile(0.75))]
        lo = ev[big & (df["ManagerLeaveRate"] <=
                       df.loc[big, "ManagerLeaveRate"].quantile(0.25))]
        headline = (
            "**Managers whose people left the most — and the other big "
            "things the people who left had in common are "
            "ones a company can change.**")
        sentences.append(
            "The statistics point to why people leave. "
            "This is a pattern across the file: "
            "people whose manager had "
            f"already lost the most people {verb} at "
            f"{float(hi.mean()) * 100:.0f}%, against "
            f"{float(lo.mean()) * 100:.0f}% for people whose "
            "manager had lost the fewest. Those percentages "
            "are the people in each group who left, divided "
            "by everyone in the group, and the manager "
            "comes from the Manager column in the file. The "
            "manager number is not a rating — it is worked out: "
            "how many of that manager's other people "
            "actually left voluntarily, out of how many "
            "other people they had.")
    elif top_key == "Their manager":
        headline = "**Managers whose people left the most.**"
        sentences.append(
            "The statistics point to why people leave: "
            "a pattern across the file, comparing "
            "everyone who left with everyone who stayed. "
            "Applying that pattern to one person is an "
            "assumption about that person, not a known "
            "reason.")
    else:
        headline = (
            f"**What the people who left had in common most "
            f"was {top_name.lower()}.**")
        sentences.append(
            "The statistics point to why people leave. "
            "Looking across the file, "
            f"{top_name.lower()} separated the people who "
            f"{verb} from the people who stayed most "
            "strongly.")
    changeable = [
        display[k] for k in grouped_names
        if display.get(k) in _CHANGEABLE_REASON_NAMES
        and display.get(k) != "Their manager"
    ][:3]
    if changeable:
        # In the grouped drivers' own ranking order.
        ranked = ", ".join(
            f"{name.lower()} (#{i + 1} overall)"
            for i, key in enumerate(grouped_names)
            for name in [display.get(key, key)]
            if name in changeable)
        sentences.append(
            "Of the other reasons a company can actually "
            f"change, the heaviest are {ranked}.")
    if "BenefitsCost" in df:
        ben = df["BenefitsCost"]
        low = float(ev[ben <= 7800].mean()) * 100 if (ben <= 7800).any() else float("nan")
        high = float(ev[ben >= 15600].mean()) * 100 if (ben >= 15600).any() else float("nan")
        if low == low and high == high:
            sentences.append(
                f"Benefits matter too: people with the "
                f"lowest-value benefits package in the file "
                f"($7,800 a year or less) {verb} at "
                f"{low:.0f}%, against {high:.0f}% for people "
                f"with a richer package worth $15,600 a year "
                f"or more. The file carries what each "
                f"package is worth in dollars a year, not "
                f"what the cover includes, so better "
                f"benefits here means a package worth more.")
    from .board import _department_labels
    labels = _department_labels(df)
    turn = (pd.DataFrame({"Department": labels,
                          "Attrition": ev})
            .groupby("Department")["Attrition"]
            .agg(["mean", "size"]).sort_values("mean"))
    if len(turn) >= 2:
        hi1, hi2 = turn.index[-1], turn.index[-2]
        lo1, lo2 = turn.index[0], turn.index[1]
        sentences.append(
            "It also varies a lot by department (each "
            "percentage is the people in that department "
            "who left, divided by everyone in the "
            "department, from the rows in the file): highest "
            f"in {hi1} ({turn.loc[hi1, 'mean'] * 100:.0f}% of "
            f"{int(turn.loc[hi1, 'size'])} people) and {hi2} "
            f"({turn.loc[hi2, 'mean'] * 100:.0f}%); lowest in "
            f"{lo1} ({turn.loc[lo1, 'mean'] * 100:.0f}%) and "
            f"{lo2} ({turn.loc[lo2, 'mean'] * 100:.0f}%).")
    points.append(headline + " " + " ".join(sentences))

    # Salary headline finding (Melissa, Dec 13, 2026).
    from .overview import _salary_finding_point
    _sal = _salary_finding_point(df, verb)
    if _sal is not None:
        points.append(_sal[0] + " " + _sal[1])

    # --- Finding 2: leaving early ---------------------------
    early = ev[df["YearsAtCompany"] <= 2]
    later = ev[df["YearsAtCompany"] > 2]
    if len(early) and len(later):
        points.append(
            "**The first two years are the danger zone.** "
            f"About {float(early.mean()) * 100:.0f}% of people "
            f"in their first two years {verb}, against "
            f"{float(later.mean()) * 100:.0f}% of everyone "
            "else — worked out from the years-at-the-company "
            "and Left columns in the file — so money spent "
            "on onboarding and early support does the most "
            "good.")

    # --- Finding 3: the fair model --------------------------
    if has_protected:
        points.append(
            "**Leaving gender, age and race out loses "
            "nothing.** Those three come from the Gender, "
            "Age and Race columns in the file, and they are "
            "never reasons for a person's percentage — only "
            "checked on the Fairness Audit page. The "
            "accuracy score — how well "
            "people are ranked by risk, where 0.5 is "
            f"guessing and 1.0 is perfect — is {c_fair:.2f} "
            f"without them, against {c_full:.2f} with them, "
            "so the app never uses them in a person's "
            "percentage.")

    body = "\n\n".join(
        f"{i}. {point}" for i, point in enumerate(points, 1))
    return f"**Headline findings**\n\n{body}"


def _tenant_meta(df: pd.DataFrame, digest: str) -> dict:
    departments = sorted(
        c.replace("Department_", "")
        for c in df.columns if c.startswith("Department_"))
    return {
        "id": f"upload-{digest}",
        "name": "Uploaded file",
        "short_name": "the file",
        "employees": int(len(df)),
        "n_departments": len(departments),
        "departments": departments,
    }


def _l1_logistic_candidates():
    """The class-weighted LASSO logistic model, in every
    constructor spelling scikit-learn has accepted: the
    penalty spellings up to 1.9, and the bare ``l1_ratio``
    spelling from 1.10 on — 1.10 removed the ``penalty``
    argument outright, which is the drift that broke the
    live upload build on Streamlit Cloud (every fit raised
    TypeError before it started). All three spellings are
    the same pure-L1 model; each candidate the installed
    version refuses is skipped, and the first that fits is
    used, so the pinned numbers never move on a version
    that still accepts the first spelling."""
    kwargs = dict(solver="saga", class_weight="balanced",
                  C=1.0, max_iter=5000, random_state=42)
    for extra in ({"penalty": "l1"},
                  {"penalty": "elasticnet", "l1_ratio": 1.0},
                  {"l1_ratio": 1.0}):
        try:
            yield LogisticRegression(**extra, **kwargs)
        except TypeError:
            continue


def _fit_classifier(X_train_scaled, y_train):
    """Fit the upload LASSO, walking the constructor
    spellings (see :func:`_l1_logistic_candidates`) until
    one fits — the old l1 -> elasticnet retry, generalised
    across scikit-learn versions. Raises
    :class:`UploadModelError` when no spelling fits: a
    failed fit is a build failure, never a counts file."""
    last_exc: Exception | None = None
    for model in _l1_logistic_candidates():
        try:
            model.fit(X_train_scaled, y_train)
            return model
        except Exception as exc:
            last_exc = exc
    raise UploadModelError(
        "the upload classifier could not be fitted"
    ) from last_exc


def _build_model_dataset(frame: pd.DataFrame, digest: str):
    """Train the upload dataset. Returns (frames, models).

    Raises :class:`UploadModelError` when no honest model
    can be built from a file that passed the size gate —
    the caller must not dress that up as a too-small
    file."""
    df = processed_frame(frame)
    # The model's event (Addition 4B): when the file says
    # how people left, the model is trained on the VOLUNTARY
    # leavers only — predictions are about people leaving
    # voluntarily, and people who were involuntary are censored at the
    # time they went. Without the column, the event is simply
    # having left, exactly as before.
    voluntary_basis = "VoluntaryExit" in df.columns
    event = (df["VoluntaryExit"] if voluntary_basis
             else df["Attrition"]).astype(int)
    y = event
    df_event = df.copy()
    if voluntary_basis:
        df_event["EventObserved"] = df["VoluntaryExit"]

    X = _classifier_matrix(df)
    if X.shape[1] == 0:
        raise UploadModelError(
            "the file carries no usable model features")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42)
    except ValueError as exc:
        raise UploadModelError(
            "the file's leavers cannot be split into a "
            "training and a test slice") from exc
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    lasso = _fit_classifier(X_train_scaled, y_train)
    explainer = shap.LinearExplainer(lasso, X_train_scaled)
    shap_test = np.asarray(
        explainer.shap_values(X_test_scaled), dtype=float)
    if shap_test.ndim == 3:  # (classes, n, features) on some versions
        shap_test = shap_test[-1]

    # Cox models: full carries the protected features the file
    # has; fair leaves them out. When the file carries none,
    # the two are the same model.
    cox_cols = [c for c in _COX_FEATURES if c in df.columns]
    race_cols = sorted(c for c in df.columns
                       if c.startswith("Race_"))
    full_cols = cox_cols + race_cols
    fair_cols = [c for c in full_cols
                 if c not in _PROTECTED_COX
                 and not c.startswith("Race_")]
    has_protected = len(full_cols) != len(fair_cols)
    fit_full = _fit_cox(df_event, full_cols)
    if fit_full is None:
        raise UploadModelError(
            "the full Cox model could not be fitted")
    cph_full, cox_full, _ = fit_full
    if has_protected:
        fit_fair = _fit_cox(df_event, fair_cols)
        if fit_fair is None:
            raise UploadModelError(
                "the fair Cox model could not be fitted")
        cph_fair, cox_fair, _ = fit_fair
    else:
        cph_fair, cox_fair = cph_full, cox_full

    durations = df["SurvivalTime"].to_numpy(dtype=float)
    events = event.to_numpy(dtype=float)
    prob = _cox_prob_1yr(cph_fair, cox_fair)
    X_fair = cox_fair.drop(
        columns=["SurvivalTime", "EventObserved"])
    hazard = np.exp(cph_fair.predict_log_partial_hazard(
        X_fair).to_numpy(dtype=float).ravel())
    c_fair = _c_index(cph_fair, cox_fair, durations, events)
    c_full = (_c_index(cph_full, cox_full, durations, events)
              if has_protected else c_fair)

    risk = pd.DataFrame({
        "Attrition": df["Attrition"].astype(int),
        "SurvivalTime": df["SurvivalTime"],
        "EventObserved": event.astype(int),
        "AttritionProb1Yr": prob,
        "CoxHazardScore": hazard,
        "RiskTier": np.where(
            prob > HIGH_RISK_THRESHOLD, "High Risk",
            np.where(prob > MODERATE_RISK_THRESHOLD,
                     "Moderate Risk", "Low Risk")),
    }, index=df.index)
    for col in ("GenderLabel", "AgeBracket", "RaceLabel",
                "OverTime", "JobLevel", "VoluntaryExit",
                "LeftKind"):
        if col in df.columns:
            risk[col] = df[col]

    frames = {
        "df": df,
        "X_full": X,
        "y_full": y.rename("Attrition"),
        "X_test": X_test,
        "y_test": y_test.rename("Attrition"),
        "cox_fair": cox_fair,
        "cox_full": cox_full,
        "risk": risk,
        "logrank": _logrank_rows(df_event),
        "tenant": _tenant_meta(df, digest),
        "findings": _findings_text(
            df, shap_test, X_test, c_fair, c_full, has_protected,
            voluntary=voluntary_basis),
        "upload_mode": True,
        "voluntary_basis": voluntary_basis,
    }
    models = {
        "lasso": lasso,
        "scaler": scaler,
        "cph_fair": cph_fair,
        "cph_full": cph_full,
        "cox_features": {"fair": list(X_fair.columns),
                         "full": full_cols},
        "durations": durations,
        "events": events,
        "shap_test": shap_test,
    }
    return frames, models


def _counts_frames(frame: pd.DataFrame, digest: str) -> dict:
    """The counts-only dataset: the file's processed frame and
    the minimal companions the counts pages and the Export
    page read. No risk scores exist here — nothing in this
    dict may be read as a model output."""
    df = processed_frame(frame)
    risk = pd.DataFrame({
        "Attrition": df["Attrition"].astype(int),
        "SurvivalTime": df["SurvivalTime"],
        "EventObserved": df["EventObserved"].astype(int),
    }, index=df.index)
    for col in ("GenderLabel", "AgeBracket", "RaceLabel"):
        if col in df.columns:
            risk[col] = df[col]
    return {
        "df": df,
        "X_full": pd.DataFrame(index=df.index),
        "y_full": df["Attrition"].rename("Attrition"),
        "X_test": pd.DataFrame(index=df.index),
        "y_test": df["Attrition"].rename("Attrition"),
        "cox_fair": pd.DataFrame(index=df.index),
        "cox_full": pd.DataFrame(index=df.index),
        "risk": risk,
        "logrank": pd.DataFrame(
            columns=["Factor", "chi2", "p", "Protected", "Sig"]),
        "tenant": _tenant_meta(df, digest),
        "findings": "",
        "upload_mode": True,
        "counts_only": True,
        "saving_answer": (
            "**Your file is saved in the cloud, privately "
            "— sign in and your numbers are where you left "
            "them. Nothing is stored on your computer.** "
            "Only people invited by name can sign in, and "
            "everyone invited sees everything. Saved "
            "quarters group by year — pick the year, then "
            "the quarter or the whole year — and saved "
            "files can be deleted a year at a time in "
            "Saved files on the Overview — pick the "
            "year, press Delete a saved year, then "
            "confirm."),
    }


@st.cache_resource(show_spinner=False)
def upload_dataset(frame: pd.DataFrame) -> dict:
    """Build (once per file content, process-wide) the ACTIVE
    DATASET for an uploaded people file.

    Returns ``{"counts_only": bool, "frames": ..., "models":
    ...}`` — ``models`` is None exactly when ``counts_only``
    is true. ``counts_only`` comes back ONLY from the size
    gate below (fewer than 50 people, or fewer than 10
    leavers on the model's basis): when a file passes the
    gate but its model cannot be built,
    :func:`_build_model_dataset` raises
    :class:`UploadModelError` and this function deliberately
    does not catch it — a build failure surfaces as a
    failure, never as the too-small counts path. The bundle
    is keyed by the file's content hash: the same file
    dropped in again is served from the cache, and the
    frames' tenant id carries the hash so per-file caches
    downstream (the SHAP explainer, the chat pack) can
    never serve one file's numbers for another.
    """
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True)
        .to_numpy().tobytes()).hexdigest()[:16]
    n_people = int(len(frame))
    if "Left" not in frame:
        n_leavers = 0
    elif "How they left" in frame:
        # The model trains on voluntary leavers in that case,
        # so the size gate counts them: too few voluntary
        # leavers means no honest model, however many people
        # left altogether.
        kinds = frame["How they left"].map(left_kind)
        n_leavers = int((_left_mask(frame["Left"])
                         & (kinds == "Voluntary")).sum())
    else:
        n_leavers = int(_left_mask(frame["Left"]).sum())
    if n_people >= MIN_PEOPLE_FOR_MODEL \
            and n_leavers >= MIN_LEAVERS_FOR_MODEL:
        # Past the gate the file gets a model, or the build
        # raises UploadModelError — there is no third path
        # into counts from here.
        frames, models = _build_model_dataset(frame, digest)
        return {"counts_only": False, "frames": frames,
                "models": models}
    return {"counts_only": True,
            "frames": _counts_frames(frame, digest),
            "models": None}


# ---------------------------------------------------------------------------
# Board numbers for an upload dataset (the chat + Export paths)
# ---------------------------------------------------------------------------

def upload_board_numbers(frames: dict) -> dict:
    """The board_numbers keys the chat fact pack, the cost
    answer and the Export summary read — computed from an
    upload dataset's own frames. (The full
    :func:`dashboard_lib.board.board_numbers` also reads
    columns a people file never carries, like performance
    ratings, so the upload dataset carries its own version of
    just the shared keys.)"""
    from .board import REPLACEMENT_MULTIPLIER, _department_labels

    df, risk = frames["df"], frames["risk"]
    annual = df["MonthlyIncome"].to_numpy(dtype=float) * 12
    is_leaver = (df["Attrition"] == 1).to_numpy()
    total_cost = float(
        (annual[is_leaver] * REPLACEMENT_MULTIPLIER).sum())

    latest_year = None
    n_latest = 0
    latest_cost = 0.0
    exit_year = df["ExitYear"].to_numpy(dtype=float)
    dated = is_leaver & ~np.isnan(exit_year)
    if dated.any():
        latest_year = int(exit_year[dated].max())
        mask = dated & (exit_year == latest_year)
        n_latest = int(mask.sum())
        latest_cost = float(
            (annual[mask] * REPLACEMENT_MULTIPLIER).sum())

    if "AttritionProb1Yr" in risk:
        prob = risk["AttritionProb1Yr"].to_numpy(dtype=float)
        current = ~is_leaver
        forecast = float(prob[current].sum())
        at_risk = float((prob[current] * annual[current]
                         * REPLACEMENT_MULTIPLIER).sum())
        by_dept = (
            pd.DataFrame({
                "Department": _department_labels(df),
                "at_risk": np.where(current, prob, 0.0)
                * annual * REPLACEMENT_MULTIPLIER,
            }).groupby("Department")["at_risk"].sum()
            .sort_values(ascending=False))
        top = by_dept.head(3)
    else:
        forecast, at_risk, top = 0.0, 0.0, pd.Series(dtype=float)
    return {
        "total_cost": total_cost,
        "n_leavers": int(is_leaver.sum()),
        "n_voluntary": int((df.get("LeftKind", "") == "Voluntary").sum())
        if "LeftKind" in df else 0,
        "n_involuntary": int((df.get("LeftKind", "") == "Involuntary").sum())
        if "LeftKind" in df else 0,
        "latest_year": latest_year,
        "n_latest_year": n_latest,
        "latest_year_cost": latest_cost,
        "forecast_leavers": forecast,
        "dollars_at_risk": at_risk,
        "top_risk_departments": top,
    }


# ---------------------------------------------------------------------------
# What-if levers, scored natively on the upload model
#
# The Best-Fix machinery re-scores a person by rebuilding their
# raw row in the file through the built-in pipeline's feature
# engineering — a people file has no such column. Here the same
# five changes are applied directly to the upload model's own
# feature rows: the model's "before" score IS the stored row's
# score, so no rebuild gate is needed. The promotion lever can
# never apply — a people file carries no promotion-wait column,
# so there is nothing honest to re-score.
# ---------------------------------------------------------------------------

_LEVER_LABELS = {
    "pay": ("Increase pay to typical pay — raise their "
            "salary a year to typical pay, the middle "
            "salary a year for their job level (or "
            "their department)"),
    "benefits": ("Better benefits — a richer package worth "
                 "more dollars a year"),
    "overtime": "Better work-life balance — no regular overtime",
    "manager": ("Move to a manager who does not micromanage, "
                "shows appreciation, and takes an interest "
                "in their team and how everyone is doing"),
}


def _lever_applies(lever, emp_row, X_columns):
    from .best_fix import next_benefits_tier, stronger_manager_rate
    if lever == "pay":
        return float(emp_row["CompaRatio"]) < 1.0
    if lever == "benefits":
        return "BenefitsCost" in X_columns and \
            next_benefits_tier(float(emp_row["BenefitsCost"])) is not None
    if lever == "overtime":
        return "OverTime" in X_columns and int(emp_row["OverTime"]) == 1
    if lever == "manager":
        return ("ManagerLeaveRate" in X_columns
                and int(emp_row.get("ManagerTeamSize", 0) or 0) - 1 >= 5
                and float(emp_row["ManagerLeaveRate"]) > 0.04)
    return False


def _apply_lever_X(X_row, lever, emp_row, manager_target=0.04):
    from .best_fix import next_benefits_tier
    changed = X_row.copy()
    if lever == "pay":
        # Salary alone rises so salary plus bonus (where
        # the file has a Bonus column) reaches typical pay.
        bonus_monthly = float(emp_row.get("Bonus", 0) or 0) / 12.0
        target = max(float(emp_row["MonthlyIncome"]),
                     float(emp_row["BandMidpoint"]) - bonus_monthly)
        changed.loc[:, "MonthlyIncome"] = float(round(target))
        if "MonthlyIncome_log" in changed:
            changed.loc[:, "MonthlyIncome_log"] = float(
                np.log1p(round(target)))
        if "CompaRatio" in changed:
            changed.loc[:, "CompaRatio"] = 1.0
    elif lever == "benefits":
        changed.loc[:, "BenefitsCost"] = float(
            next_benefits_tier(float(emp_row["BenefitsCost"])))
    elif lever == "overtime":
        changed.loc[:, "OverTime"] = 0.0
    elif lever == "manager":
        changed.loc[:, "ManagerLeaveRate"] = float(manager_target)
    return changed


def _score_row(models: dict, X_row: pd.DataFrame) -> float:
    scaled = models["scaler"].transform(X_row)
    return float(models["lasso"].predict_proba(scaled)[0, 1])


def person_fix(frames: dict, models: dict, emp_id: int) -> dict:
    """One person's single changes on the one-year chance —
    the same re-scoring the built-in file uses."""
    from .best_fix import cox_person_fix
    return cox_person_fix(frames, models, emp_id)


def person_fix_line(frames: dict, models: dict,
                    emp_id: int) -> str:
    """The chat's one-line best fix for one person, from the
    upload model — the same wording the built-in path uses."""
    result = person_fix(frames, models, emp_id)
    if not result["rows"]:
        return ("None of the standard single fixes applies to "
                "this person.")
    best = result["rows"][0]
    return (
        f"Best first fix: **{best['fix']}** — their chance "
        f"of leaving voluntarily within a year is "
        f"{best['before'] * 100:.1f}% now and "
        f"{best['after'] * 100:.1f}% after that one change. "
        f"That after figure is the same person with just "
        f"that one column in their row in the file changed and the "
        f"percentage worked out again.")


def person_what_if(frames: dict, models: dict, emp_id: int,
                   lever: str | None) -> str:
    """The chat's person what-if answer for an upload dataset,
    mirroring the built-in answer's shapes."""
    df = frames["df"]
    emp_row = df.loc[emp_id]
    name = str(emp_row["Name"])
    if lever == "promotion":
        return (
            f"That change can't be tested from this file: it "
            f"doesn't include how long {name} has waited for a "
            "promotion, so there is nothing to re-score.")
    result = person_fix(frames, models, emp_id)
    if not result["rows"]:
        return (f"None of the standard single fixes applies "
                f"to {name}.")
    best = result["rows"][0]
    if lever is None:
        return (
            f"For {name}, the single change that would help "
            f"most is: **{best['fix']}** — their chance of "
            f"leaving voluntarily within a year would move from "
            f"{best['before'] * 100:.1f}% to "
            f"{best['after'] * 100:.1f}%. The after figure is "
            f"the same person with just that one fact changed "
            f"and the percentage worked out again.")
    labels = {r["lever"]: r["fix"] for r in result["rows"]}
    if lever not in labels:
        not_applicable = {
            "pay": "their salary is already at or above "
                   "typical pay for their job level",
            "benefits": "their benefits package is already "
                        "the richest in the file",
            "overtime": "they do not work regular overtime",
            "manager": "their manager's people already stay, or the team is too small to count",
        }
        return (f"That change doesn't apply to {name}: "
                f"{not_applicable[lever]}.")
    row = next(r for r in result["rows"] if r["lever"] == lever)
    return (
        f"For {name}, \"{labels[lever].lower()}\" would move "
        f"their chance of leaving voluntarily within a year "
        f"from {row['before'] * 100:.1f}% "
        f"to {row['after'] * 100:.1f}%. The after figure is "
        f"the same person with just that one fact changed "
        f"and the percentage worked out again. The single "
        f"change that would help them most is "
        f"\"{best['fix']}\".")


def company_lever_effect(frames: dict, models: dict,
                         lever: str) -> dict | None:
    """The What we can do to save it lever figures for this
    file — chat and page quote the same numbers."""
    from .roi import lever_figures
    for row in lever_figures(frames, models)["levers"]:
        if row["key"] == lever:
            return {"people": row["people"],
                    "avoided": row["fewer_leavers"],
                    "dollars": row["dollars"]}
    return None


# ---------------------------------------------------------------------------
# Counts-only mode: the fact pack + the analysis pages
# ---------------------------------------------------------------------------

def counts_fact_pack(frames: dict, role: str) -> dict:
    """The chat fact pack for a counts-only file: no model
    answers exist, so the pack carries only the file's counts,
    and the widget's answerer replies with them (see
    chat_widget's countsAnswer)."""
    from .board import _department_labels

    df = frames["df"]
    n = upload_board_numbers(frames)
    labels = _department_labels(df)
    leavers = pd.DataFrame({
        "Department": labels,
        "left": (df["Attrition"] == 1).astype(int),
    }).groupby("Department")["left"].sum().sort_values(
        ascending=False)
    top_dept = str(leavers.index[0]) if len(leavers) else ""
    _has_kind = ("LeftKind" in df.columns and bool(
        ((df["Attrition"] == 1)
         & (df["LeftKind"].astype(str) != "")).any()))
    _top_mask = (labels == top_dept) & (df["Attrition"] == 1)
    top_vol = int((
        _top_mask & (df["LeftKind"] == "Voluntary")).sum()) \
        if _has_kind else None
    top_invol = int((
        _top_mask & (df["LeftKind"] == "Involuntary")).sum()) \
        if _has_kind else None
    return {
        "role": role,
        "counts_only": True,
        "counts_line": COUNTS_ONLY_LINE,
        "employees": int(len(df)),
        "restriction_line": (
            "Everyone invited to this app sees everything, "
            "including person-by-person details."),
        "fallback_opening": (
            "I can only answer from the numbers in this app. "
            "Try one of these:"),
        "suggestions": [],
        "counts": {
            "people": int(len(df)),
            "leavers": int(n["n_leavers"]),
            "pct": (float(n["n_leavers"]) / len(df) * 100
                    if len(df) else 0.0),
            "cost": float(n["total_cost"]),
            "top_dept": top_dept,
            "top_dept_left": (int(leavers.iloc[0])
                              if len(leavers) else 0),
            "top_dept_voluntary": top_vol,
            "top_dept_involuntary": top_invol,
            "top_dept_people": int((labels == top_dept).sum()),
            "top_dept_blank_how": (
                int(leavers.iloc[0]) - top_vol - top_invol
                if _has_kind and len(leavers) else None),
        },
    }


def render_counts_page(frames: dict) -> None:
    """The analysis pages for a counts-only file: the plain
    line where the model's outputs would go, then the file's
    counts — who left, by department and by group."""
    from .board import REPLACEMENT_MULTIPLIER
    from .overview import group_leaving_table

    df = frames["df"]
    st.info(COUNTS_ONLY_LINE)
    st.markdown(
        "Everything below is worked out straight from the "
        "file you dropped in, one row per person: "
        "department from the Department column, salary "
        "from the Monthly pay column, years at the company "
        "from the Years at company column, and leaving "
        "from the Left column. Where the file has them, "
        "gender, age and race come from the Gender, Age "
        "and Race columns and are only used to group the "
        "counts; the manager comes from the Manager "
        "column. Where the file says how each person left, "
        "voluntary means they decided to go and "
        "involuntary means the company ended it, and the "
        "tables split the counts that way.")

    total = len(df)
    left = int(df["Attrition"].sum())
    annual = df["MonthlyIncome"].to_numpy(dtype=float) * 12
    cost = float(
        (annual[(df["Attrition"] == 1).to_numpy()]
         * REPLACEMENT_MULTIPLIER).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("People in the file", f"{total:,}")
    c2.metric("People who left", f"{left:,}")
    c3.metric("Percentage who left",
              f"{left / total * 100:.1f}%" if total else "—")
    c4.metric("Replacement cost of the people who left",
              f"${cost:,.0f}")
    st.markdown(
        "The percentage is the people who left divided by "
        "everyone in the file. The replacement cost is "
        "priced at one year's salary for each person who "
        "left, from the Monthly pay column in the file.")

    st.subheader("Who left, by department")
    from .board import _department_labels
    labels = _department_labels(df)
    has_kind = ("LeftKind" in df.columns and bool(
        ((df["Attrition"] == 1)
         & (df["LeftKind"].astype(str) != "")).any()))
    agg = (
        pd.DataFrame({
            "Department": labels,
            "Attrition": df["Attrition"],
            "vol": ((df["Attrition"] == 1)
                    & (df["LeftKind"] == "Voluntary")
                    ).astype(int) if has_kind else 0,
            "invol": ((df["Attrition"] == 1)
                      & (df["LeftKind"] == "Involuntary")
                      ).astype(int) if has_kind else 0,
        })
        .groupby("Department")
        .agg(people=("Attrition", "size"),
             left=("Attrition", "sum"),
             vol_left=("vol", "sum"),
             invol_left=("invol", "sum"))
        .reset_index())
    agg["pct"] = agg["left"] / agg["people"] * 100
    agg = agg.sort_values("pct", ascending=False)
    st.markdown(
        "Each row counts the people in that department in "
        "the file, how many of them left"
        + (", how many left voluntarily and how many "
           "left involuntarily (from the How they left "
           "column), and each of those counts as a "
           "percentage of the department."
           if has_kind else
           ", and the percentage of the department who "
           "left. This file has no How they left column "
           "with values in it, so leavers cannot be "
           "split into voluntary and involuntary here."))
    from .ui import sortable_table
    sortable_table(pd.DataFrame({
        "Department": agg["Department"],
        "People in department": agg["people"].astype(int),
        "People who left": agg["left"].astype(int),
        **({
            "Left voluntarily": agg["vol_left"].astype(int),
            "Left involuntarily":
                agg["invol_left"].astype(int),
            "Percentage of the department who left "
            "voluntarily":
                agg["vol_left"] / agg["people"] * 100,
            "Percentage of the department who left "
            "involuntarily":
                agg["invol_left"] / agg["people"] * 100,
        } if has_kind else {}),
        "Percentage of the department who left": agg["pct"],
    }))

    table = group_leaving_table(df)
    if not table.empty:
        st.subheader("Who left by group — age, race and gender")
        st.markdown(
            "Group here means age, race and gender. "
            "Each row counts the people in "
            "that group in the file, how many left, and "
            "the percentage who left — the people who "
            "left in the group divided by everyone in the "
            "group. Age, race and gender come from those "
            "columns in the file.")
        display = table.copy()
        display = display.rename(columns={
            "Group": "Grouped by",
            "Who": "Group",
            "People": "People in group",
            "Voluntary": "Left voluntarily",
            "Involuntary": "Left involuntarily",
        })
        sortable_table(display)
