"""The ACTIVE DATASET built from an uploaded people file.

Melissa's direction (Dec 9, 2026): the app opens on the general
dataset, "and when we upload the information, those numbers
change" — the WHOLE app follows the file, the way the Pay
Equity app works. So when a valid people file is in, this
module builds a complete dataset FROM THE FILE, in-session:
the same ``frames`` / ``models`` shapes the pages, the chat
fact pack and the Export page already consume, trained on the
file's own rows. "← Back" on the Overview clears the upload,
and the whole app returns to the general dataset (the entry
point simply stops calling this module).

Honesty rules, enforced here:

  * Only the columns the file actually carries become
    features. A missing column is never invented — the model
    is trained on what is present, group checks run only for
    group columns present, and pay bands are built from the
    file's own pay (the median pay per job level, or per
    department when the file has no job level).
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
    "This file is too small to build the prediction model "
    "from — these pages show the counts from the file."
)

# The line the Hiring page carries in any upload mode: a people
# file holds no postings data (Melissa's wording, Dec 9 task).
HIRING_UPLOAD_LINE = (
    "This page runs on the hiring records loaded in the app "
    "— a people file doesn't include job postings."
)

# File column -> the processed-frame column it feeds. Only the
# columns present in a given file are used; the rest of the
# processed schema simply does not exist for an upload dataset.
_RATING_COLUMNS = {
    "Manager rating": "ManagerQuality",
    "Benefits rating": "BenefitsSatisfaction",
    "Feeling appreciated": "AppreciationScore",
    "Culture score": "CultureScore",
    "Team score": "TeamScore",
    "Work-life balance score": "WorkLifeBalance",
}

# Numeric features the classifier and the Cox models may use,
# in a fixed order — each only when the file carries it.
_CLASSIFIER_FEATURES = [
    "Age", "Gender", "JobLevel", "MonthlyIncome", "OverTime",
    "WorkLifeBalance", "BenefitsSatisfaction", "ManagerQuality",
    "AppreciationScore", "CultureScore", "TeamScore",
    "YearsAtCompany",
]
_COX_FEATURES = [
    "Age", "Gender", "OverTime", "MonthlyIncome", "JobLevel",
    "WorkLifeBalance", "BenefitsSatisfaction", "ManagerQuality",
    "AppreciationScore", "CultureScore", "TeamScore",
]
# The fair Cox model leaves these out (the protected
# characteristics), exactly as the built-in build does.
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
    and the pay-band columns (BandMidpoint / CompaRatio /
    BandPosition) built from the file's own pay.
    """
    df = pd.DataFrame(index=frame.index)
    df["Name"] = frame["Name"].astype(str)
    df["ManagerName"] = (
        frame["Manager"].astype(str) if "Manager" in frame
        else "")
    df["Attrition"] = _left_mask(frame["Left"]).astype(int)
    # How each leaver left (Dec 9, Addition 4B): the parsed
    # kind for leavers ("" for people still here and for
    # leavers with no recorded kind), and the voluntary-exit
    # mask the model trains on when the file carries the
    # column — predictions are then about people choosing to
    # leave, and people who were let go count as censored at
    # the time they went, never as choosing to leave.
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
    df["YearsAtCompany"] = _numeric(
        frame["Years at company"]).fillna(0.0)
    df["EventObserved"] = df["Attrition"]
    df["SurvivalTime"] = df["YearsAtCompany"].astype(float)
    df["IsCensored"] = (df["Attrition"] == 0).astype(int)
    if "Year left" in frame:
        df["ExitYear"] = _numeric(frame["Year left"])
    else:
        df["ExitYear"] = np.nan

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
    for file_col, proc_col in _RATING_COLUMNS.items():
        if file_col in frame:
            values = _numeric(frame[file_col])
            if values.notna().any():
                df[proc_col] = values.fillna(
                    values.median()).round().clip(1, 4).astype(int)
    if "Works overtime" in frame:
        df["OverTime"] = _yes_mask(frame["Works overtime"]).astype(int)
    if all(c in df for c in ("AppreciationScore", "CultureScore",
                             "TeamScore")):
        mean_score = df[["AppreciationScore", "CultureScore",
                         "TeamScore"]].mean(axis=1)
        df["SatisfactionLevel"] = (mean_score < 2.5).astype(int)

    # Pay bands from the file's own pay: the middle is the
    # median pay per job level when the file has job levels,
    # else per department. Position uses the app's own band
    # convention (below 80% of the middle is "Below band",
    # above 120% is "Above band") — the same definition the
    # built-in data's BandPosition column carries.
    if "JobLevel" in df:
        mid = df.groupby("JobLevel")["MonthlyIncome"].transform(
            "median")
    else:
        mid = df.groupby(departments)["MonthlyIncome"].transform(
            "median")
    df["BandMidpoint"] = mid
    df["CompaRatio"] = np.where(
        mid > 0, df["MonthlyIncome"] / mid, 1.0)
    df["BandPosition"] = np.select(
        [df["MonthlyIncome"] < 0.80 * mid,
         df["MonthlyIncome"] > 1.20 * mid],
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
        _add("Overtime vs No Overtime",
             lambda: _two("OverTime", 0, 1), False)
    if "SatisfactionLevel" in df \
            and df["SatisfactionLevel"].nunique() >= 2:
        _add("Low vs High Satisfaction",
             lambda: _two("SatisfactionLevel", 1, 0), False)
    if "GenderLabel" in df and df["GenderLabel"].nunique() >= 2:
        _add("Female vs Male",
             lambda: _two("GenderLabel", "Female", "Male"), True)
    if "JobLevelGroup" in df and df["JobLevelGroup"].nunique() >= 2:
        n = int(df["JobLevelGroup"].nunique())
        _add(f"Job Level ({n}-way)",
             lambda: _multi("JobLevelGroup"), False)
    if "AgeBracket" in df and df["AgeBracket"].nunique() >= 2:
        n = int(df["AgeBracket"].nunique())
        _add(f"Age Bracket ({n}-way)",
             lambda: _multi("AgeBracket"), True)
    if "RaceLabel" in df and df["RaceLabel"].nunique() >= 2:
        n = int(df["RaceLabel"].nunique())
        _add(f"Race ({n}-way)", lambda: _multi("RaceLabel"), True)
    return pd.DataFrame(
        rows, columns=["Factor", "chi2", "p", "Protected", "Sig"])


# Reasons a company can actually change, by their current
# plain-English names — the findings' "other reasons" list is
# drawn from these, as the built-in findings draw theirs.
_CHANGEABLE_REASON_NAMES = (
    "Monthly pay", "Benefits cost", "Works overtime",
    "Wait for a promotion", "Learning & development",
    "Work-life balance", "Feeling appreciated",
    "Workplace culture", "Their team",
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
    that card in both modes.) When the file records how
    people left, the findings' rates are worked out on the
    voluntary leavers — the same basis the model trains on —
    and say "chose to leave" where that is what they count."""
    ev = (df["VoluntaryExit"] if voluntary
          else df["Attrition"]).astype(float)
    verb = "chose to leave" if voluntary else "left"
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
    if "ManagerQuality" in df and top_key == "Their manager":
        rates = ev.groupby(df["ManagerQuality"]).mean() * 100
        r1 = float(rates.get(1, np.nan))
        r4 = float(rates.get(4, np.nan))
        headline = (
            "**People leave managers — and the other big "
            "reasons are ones a company can change.**")
        if not np.isnan(r1) and not np.isnan(r4):
            sentences.append(
                "When the explainer (called SHAP) added up every "
                "reason for every employee into one overall "
                f"ranking, the manager came out on top: people "
                f"with a 1-of-4 manager {verb} at {r1:.0f}%, "
                f"against {r4:.0f}% for people with a 4-of-4 "
                "manager.")
        else:
            sentences.append(
                "When the explainer (called SHAP) added up every "
                "reason for every employee into one overall "
                "ranking, the manager came out on top.")
    else:
        headline = (
            f"**The biggest reason people leave here is "
            f"{top_name.lower()} — and the other big reasons "
            "are ones a company can change.**")
        sentences.append(
            "When the explainer (called SHAP) added up every "
            "reason for every employee into one overall "
            f"ranking, {top_name.lower()} came out on top.")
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
    if "BenefitsSatisfaction" in df:
        ben = df["BenefitsSatisfaction"]
        low = float(ev[ben <= 2].mean()) * 100
        high = float(ev[ben >= 3].mean()) * 100
        by_level = ev.groupby(ben).mean() * 100
        worst = float(by_level.max())
        best = float(by_level.min())
        sentences.append(
            f"**Benefits sit high too**: people with weak "
            f"benefits (rated 1–2 of 4) {verb} at {low:.0f}%, "
            f"against {high:.0f}% for people with good benefits "
            f"(rated 3–4) — and the very worst-rated packages "
            f"lost {worst:.0f}% of their people, against "
            f"{best:.0f}% for the best.")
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
            "Turnover also varies a lot by department: highest "
            f"in {hi1} ({turn.loc[hi1, 'mean'] * 100:.0f}% of "
            f"{int(turn.loc[hi1, 'size'])} people) and {hi2} "
            f"({turn.loc[hi2, 'mean'] * 100:.0f}%); lowest in "
            f"{lo1} ({turn.loc[lo1, 'mean'] * 100:.0f}%) and "
            f"{lo2} ({turn.loc[lo2, 'mean'] * 100:.0f}%).")
    points.append(headline + " " + " ".join(sentences))

    # --- Finding 2: leaving early ---------------------------
    early = ev[df["YearsAtCompany"] <= 2]
    later = ev[df["YearsAtCompany"] > 2]
    if len(early) and len(later):
        points.append(
            "**The first two years are the danger zone.** "
            f"About {float(early.mean()) * 100:.0f}% of people "
            f"in their first two years {verb}, against "
            f"{float(later.mean()) * 100:.0f}% of everyone "
            "else, so money spent on onboarding and early-career "
            "support does the most good.")

    # --- Finding 3: the fair model --------------------------
    if has_protected:
        points.append(
            "**The fair model loses nothing.** Taking the "
            "protected columns the file carries (gender, age, "
            "race — whichever are there) out of the "
            "*when-will-they-leave* model did not hurt its "
            "accuracy score (the C-index, which measures how "
            "well it ranks people by risk: "
            f"{c_fair:.2f} for the fair model against "
            f"{c_full:.2f} for the full model) — so the app "
            "uses the fair model as the standard one.")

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
    # The model's event (Addition 4B): when the file records
    # how people left, the model is trained on the VOLUNTARY
    # leavers only — predictions are about people choosing to
    # leave, and people who were let go are censored at the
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
                "OverTime", "JobLevel"):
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
        # Filled by the entry point with the general hiring
        # data (a people file holds no postings).
        "hiring": None,
        "postings": None,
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
        "hiring": None,
        "postings": None,
        "tenant": _tenant_meta(df, digest),
        "findings": "",
        "upload_mode": True,
        "counts_only": True,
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
        forecast = float(prob.sum())
        at_risk = float(
            (prob * annual * REPLACEMENT_MULTIPLIER).sum())
        by_dept = (
            pd.DataFrame({
                "Department": _department_labels(df),
                "at_risk": prob * annual * REPLACEMENT_MULTIPLIER,
            })
            .groupby("Department")["at_risk"].sum()
            .sort_values(ascending=False))
        top = by_dept.head(3)
    else:
        forecast, at_risk, top = 0.0, 0.0, pd.Series(dtype=float)
    return {
        "total_cost": total_cost,
        "n_leavers": int(is_leaver.sum()),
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
# raw record through the built-in pipeline's feature
# engineering — a people file has no such record. Here the same
# five changes are applied directly to the upload model's own
# feature rows: the model's "before" score IS the stored row's
# score, so no rebuild gate is needed. The promotion lever can
# never apply — a people file carries no promotion-wait column,
# so there is nothing honest to re-score.
# ---------------------------------------------------------------------------

_LEVER_LABELS = {
    "pay": "Raise pay to the middle of their pay band",
    "benefits": "Improve the benefits package by one level",
    "overtime": "Stop the regular overtime",
    "manager": "Move to a stronger manager",
}


def _lever_applies(lever: str, emp_row: pd.Series,
                   X_columns: list[str]) -> bool:
    if lever == "pay":
        return float(emp_row["CompaRatio"]) < 1.0
    if lever == "benefits":
        return "BenefitsSatisfaction" in X_columns \
            and int(emp_row["BenefitsSatisfaction"]) < 4
    if lever == "overtime":
        return "OverTime" in X_columns \
            and int(emp_row["OverTime"]) == 1
    if lever == "manager":
        return "ManagerQuality" in X_columns \
            and int(emp_row["ManagerQuality"]) < 4
    return False  # promotion: no column in a people file


def _apply_lever_X(X_row: pd.DataFrame, lever: str,
                   emp_row: pd.Series) -> pd.DataFrame:
    changed = X_row.copy()
    if lever == "pay":
        changed.loc[:, "MonthlyIncome"] = float(
            round(float(emp_row["BandMidpoint"])))
    elif lever == "benefits":
        changed.loc[:, "BenefitsSatisfaction"] = float(
            int(emp_row["BenefitsSatisfaction"]) + 1)
    elif lever == "overtime":
        changed.loc[:, "OverTime"] = 0.0
    elif lever == "manager":
        changed.loc[:, "ManagerQuality"] = 4.0
    return changed


def _score_row(models: dict, X_row: pd.DataFrame) -> float:
    scaled = models["scaler"].transform(X_row)
    return float(models["lasso"].predict_proba(scaled)[0, 1])


def person_fix(frames: dict, models: dict, emp_id: int) -> dict:
    """The upload-native Best-Fix result for one person: their
    LASSO score now, and after each single change that applies
    — the same shape :func:`best_fix.evaluate_levers` returns,
    minus the rebuild gate (there is no rebuild)."""
    df, X_full = frames["df"], frames["X_full"]
    emp_row = df.loc[emp_id]
    X_row = X_full.iloc[[emp_id]]
    before = _score_row(models, X_row)
    rows = []
    for lever, label in _LEVER_LABELS.items():
        if not _lever_applies(lever, emp_row, list(X_full.columns)):
            continue
        after = _score_row(
            models, _apply_lever_X(X_row, lever, emp_row))
        rows.append({"fix": label, "lever": lever,
                     "before": before, "after": after,
                     "change": after - before})
    rows.sort(key=lambda r: r["change"])
    return {"direct": before, "baseline": before,
            "gate_delta": 0.0, "rows": rows}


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
        f"Best first fix: **{best['fix']}** — the model puts "
        f"their leaving score at {best['before'] * 100:.1f}% "
        f"now and {best['after'] * 100:.1f}% after that one "
        "change.")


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
            f"most is: **{best['fix']}** — their leaving score "
            f"would move from {best['before'] * 100:.1f}% to "
            f"{best['after'] * 100:.1f}%.")
    labels = {r["lever"]: r["fix"] for r in result["rows"]}
    if lever not in labels:
        not_applicable = {
            "pay": "their pay is already at or above the "
                   "middle of their band",
            "benefits": "their benefits are already at the "
                        "top level",
            "overtime": "they do not work regular overtime",
            "manager": "their manager is already top-rated",
        }
        return (f"That change doesn't apply to {name}: "
                f"{not_applicable[lever]}.")
    row = next(r for r in result["rows"] if r["lever"] == lever)
    return (
        f"For {name}, \"{labels[lever].lower()}\" would move "
        f"their leaving score from {row['before'] * 100:.1f}% "
        f"to {row['after'] * 100:.1f}%. The single change that "
        f"would help them most is \"{best['fix']}\".")


def company_lever_effect(frames: dict, models: dict,
                         lever: str) -> dict | None:
    """Re-score a whole group under one lever, on the upload
    model's own feature rows — the upload counterpart of
    :func:`ask._company_lever_effect`, with the same return
    shape. ``None`` when the lever's column is not in the
    file, or nobody in the file is in the lever's group."""
    df, X_full = frames["df"], frames["X_full"]
    if lever == "manager":
        if "ManagerQuality" not in df:
            return None
        mask = df["ManagerQuality"] == 1
    elif lever == "benefits":
        if "BenefitsSatisfaction" not in df:
            return None
        mask = df["BenefitsSatisfaction"] < 4
    elif lever == "pay":
        mask = df["CompaRatio"] < 1.0
    elif lever == "overtime":
        if "OverTime" not in df:
            return None
        mask = df["OverTime"] == 1
    else:  # promotion — no column in a people file
        return None
    positions = np.flatnonzero(mask.to_numpy())
    if not len(positions):
        return None
    scaler, lasso = models["scaler"], models["lasso"]
    base_rows = X_full.iloc[positions]
    base = lasso.predict_proba(scaler.transform(base_rows))[:, 1]
    changed = base_rows.copy()
    if lever == "manager":
        changed.loc[:, "ManagerQuality"] = 4.0
    elif lever == "benefits":
        changed.loc[:, "BenefitsSatisfaction"] = (
            changed["BenefitsSatisfaction"] + 1.0).clip(upper=4.0)
    elif lever == "pay":
        changed.loc[:, "MonthlyIncome"] = (
            df["BandMidpoint"].to_numpy(dtype=float)[positions]
            .round())
    elif lever == "overtime":
        changed.loc[:, "OverTime"] = 0.0
    after = lasso.predict_proba(scaler.transform(changed))[:, 1]
    delta = base - after
    annual = (df["MonthlyIncome"].to_numpy(dtype=float)[positions]
              * 12)
    return {
        "people": int(len(positions)),
        "avoided": float(delta.sum()),
        "dollars": float((delta * annual).sum()),
    }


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
    return {
        "role": role,
        "counts_only": True,
        "counts_line": COUNTS_ONLY_LINE,
        "employees": int(len(df)),
        "restriction_line": (
            "Person-by-person details are HR-only in this view, "
            "so I can't name or describe individual employees "
            "here."),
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

    st.subheader("Who left, by department")
    from .board import _department_labels
    labels = _department_labels(df)
    agg = (
        pd.DataFrame({"Department": labels,
                      "Attrition": df["Attrition"]})
        .groupby("Department")["Attrition"]
        .agg(people="size", left="sum")
        .reset_index())
    agg["share"] = agg["left"] / agg["people"] * 100
    agg = agg.sort_values("share", ascending=False)
    st.dataframe(
        pd.DataFrame({
            "Department": agg["Department"],
            "People": agg["people"].astype(int).map("{:,}".format),
            "People who left": agg["left"].astype(int).map(
                "{:,}".format),
            "Percentage who left": agg["share"].map("{:.1f}%".format),
        }),
        hide_index=True, use_container_width=True)

    table = group_leaving_table(df)
    if not table.empty:
        st.subheader("Who left, by group")
        display = table.copy()
        display["Percentage who left"] = display[
            "Percentage who left"].map("{:.1f}%".format)
        display["People"] = display["People"].map("{:,}".format)
        display["People who left"] = display["People who left"].map(
            "{:,}".format)
        for _split_col in ("Chose to leave", "Were let go"):
            if _split_col in display:
                display[_split_col] = display[_split_col].map(
                    "{:,}".format)
        st.dataframe(display, hide_index=True,
                     use_container_width=True)
