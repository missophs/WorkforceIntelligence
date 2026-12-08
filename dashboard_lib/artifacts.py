"""Cached loaders for the pickled data and model artifacts.

Multi-tenant: every company ("tenant") has a sealed artifact folder,
``artifacts/<tenant_id>/`` — its own processed frame, its own trained
models, its own hiring data, plus a ``tenant.json`` (display metadata)
and a ``findings.txt`` (that tenant's headline-findings text). All
loaders take the tenant id and are wrapped in Streamlit cache
decorators keyed by it, so heavy work (parquet reads, joblib
unpickling, SHAP explainer construction) happens at most once *per
tenant* per session, and one tenant's objects can never be served for
another.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import polars as pl
import shap
import streamlit as st

from .config import tenant_artifacts
from .tenancy import DEFAULT_TENANT_ID, tenant_by_id


@st.cache_data
def load_tenant_meta(tenant_id: str = DEFAULT_TENANT_ID) -> dict:
    """Display metadata for a tenant (name, size, departments).

    Written by the build into ``artifacts/<tenant_id>/tenant.json``.
    Falls back to the static registry entry if the file is missing, so
    the app shell (title, sidebar) can render before frames load.
    """
    meta = dict(tenant_by_id(tenant_id))
    path = tenant_artifacts(tenant_id) / "tenant.json"
    if path.exists():
        meta.update(json.loads(path.read_text()))
    return meta


@st.cache_data
def load_frames(tenant_id: str = DEFAULT_TENANT_ID) -> dict[str, object]:
    """Return every DataFrame the dashboard needs, for one tenant.

    Fails fast with a user-friendly message if the tenant's artifact
    directory is missing — that's almost always because the build was
    never run for that tenant.
    """
    art = tenant_artifacts(tenant_id)
    if not art.exists():
        st.error(
            f"Missing `{art.name}/` artifact directory for this "
            "company. Run `build_bigco.py` first."
        )
        st.stop()

    findings_path = art / "findings.txt"
    return {
        # Full processed frame (polars on disk → pandas in memory so the rest
        # of the app uses a single dataframe API).
        "df": pl.read_parquet(art / "df_processed.parquet").to_pandas(),
        # Classifier-ready feature matrix and target. The columns line up with
        # the LASSO classifier's training schema — feed unscaled rows through
        # ``models["scaler"]`` before calling ``predict``/``predict_proba``.
        "X_full": pd.read_parquet(art / "X_full.parquet"),
        "y_full": pd.read_parquet(art / "y_full.parquet")["Attrition"],
        # Held-out 20% test split used for classifier metrics.
        "X_test": pd.read_parquet(art / "X_test.parquet"),
        "y_test": pd.read_parquet(art / "y_test.parquet")["Attrition"],
        # Scaled Cox input frames (already standardised — do NOT re-scale).
        "cox_fair": pd.read_parquet(art / "cox_pd_fair.parquet"),
        "cox_full": pd.read_parquet(art / "cox_pd_full.parquet"),
        # Per-employee Cox predictions, hazard scores, and risk tiers.
        "risk": pl.read_parquet(art / "risk_scores.parquet").to_pandas(),
        # Log-rank test summary across every stratification studied.
        "logrank": pl.read_parquet(art / "logrank_results.parquet").to_pandas(),
        # Hiring funnel: one row per candidate, and one row per job
        # posting. Generated alongside the workforce data by build_bigco.py.
        "hiring": pd.read_parquet(art / "hiring_funnel.parquet"),
        "postings": pd.read_parquet(art / "hiring_postings.parquet"),
        # Tenant display metadata + this tenant's headline-findings
        # text (Overview tab). Both are written by the build, per
        # tenant, so no number or company name is shared across tenants.
        "tenant": load_tenant_meta(tenant_id),
        "findings": (
            findings_path.read_text() if findings_path.exists() else ""
        ),
    }


@st.cache_resource
def load_models(tenant_id: str = DEFAULT_TENANT_ID) -> dict:
    """Return the fitted models, scalers, and pre-computed SHAP array
    for one tenant.

    Uses ``cache_resource`` instead of ``cache_data`` because these objects
    are not serialisable but are safe to share across reruns. The cache
    is keyed by ``tenant_id`` — one tenant's models are never returned
    for another.
    """
    art = tenant_artifacts(tenant_id)
    features = json.loads((art / "cox_features.json").read_text())
    return {
        # Class-weighted LASSO Logistic Regression — selected as the dashboard's
        # primary classifier because the notebook (§3.6.2 / §3.7) flags it as
        # the most stable model and the highest-recall option (0.73 CV recall,
        # σ=0.022). For attrition, recall is the operational metric — missing a
        # leaver is far costlier than a false alarm — so this is the right
        # default for HR. The linear form also makes SHAP cheap and exact.
        "lasso": joblib.load(art / "lasso_weighted.joblib"),
        # StandardScaler fitted on the training split. LASSO operates on
        # standardised features, so callers must apply this scaler to any
        # X-frame before ``predict``/``predict_proba`` or before feeding rows
        # into the SHAP LinearExplainer.
        "scaler": joblib.load(art / "scaler_classifier.joblib"),
        # Fairness-constrained Cox model (no gender/age/race inputs).
        "cph_fair": joblib.load(art / "cph_fair.joblib"),
        # Full Cox model (includes gender + age) — kept for comparison.
        "cph_full": joblib.load(art / "cph_full.joblib"),
        "cox_features": features,
        # Raw survival arrays — useful for refitting the overall KM curve
        # without reloading the full dataframe.
        "durations": np.load(art / "durations.npy"),
        "events": np.load(art / "events.npy"),
        # Pre-computed SHAP values from the LinearExplainer over the scaled
        # test split. Same shape (n_test, n_features) as the previous XGBoost
        # array, so any consumer that just needs mean-|SHAP| works unchanged.
        "shap_test": np.load(art / "shap_values_lasso_w.npy"),
    }


@st.cache_resource
def build_shap_explainer(tenant_id: str, _model, _background) -> shap.LinearExplainer:
    """Build a LinearExplainer once per tenant per session.

    ``tenant_id`` is a normal (hashed) argument on purpose: the model
    and background are underscore-prefixed so Streamlit does *not*
    hash them (sklearn estimators and large numpy arrays are expensive
    or impossible to hash) — without the tenant key, the first
    tenant's explainer would be served for every tenant, because the
    cache key would be identical. The explainer only depends on the
    fitted coefficients + background distribution, both stable for the
    session *within a tenant*.

    Parameters
    ----------
    tenant_id : str
        The tenant the model belongs to (cache key).
    _model : sklearn LogisticRegression
        The fitted LASSO classifier.
    _background : np.ndarray
        The standardised feature matrix used as the SHAP background
        distribution. Pass ``scaler.transform(X)`` once per session.
    """
    return shap.LinearExplainer(_model, _background)
