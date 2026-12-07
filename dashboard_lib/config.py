"""Constants shared across the dashboard — palette, artifact location, tier
thresholds. Kept in one place so styling stays consistent if we rebrand later.
"""
from __future__ import annotations

from pathlib import Path

# Location of the model artifacts produced by the build. Since the
# multi-tenant build, each company ("tenant") has its own sealed
# artifact folder: ``artifacts/<tenant_id>/`` (see
# ``dashboard_lib.tenancy`` for the tenant registry). Loaders resolve
# the active tenant's folder through :func:`tenant_artifacts`.
ARTIFACTS_ROOT = Path(__file__).resolve().parent.parent / "artifacts"

# Back-compatible default: the first tenant's folder. New code should
# call ``tenant_artifacts(tenant_id)`` instead.
ARTIFACTS = ARTIFACTS_ROOT / "meridian"


def tenant_artifacts(tenant_id: str) -> Path:
    """The sealed artifact directory for one tenant."""
    return ARTIFACTS_ROOT / tenant_id

# Sequential palette matching the notebook's figures so charts look consistent
# between the written report and the live app.
PALETTE = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]

# Animated-chart styling (v7 polish): a deeper blue than PALETTE[0] so the
# moving charts stand out on the page, plus one contrasting highlight for
# the single most important bar in a frame (the biggest department).
CHART_ACCENT = "#1F6FD6"
CHART_HIGHLIGHT = "#E8833A"
CHART_GRID = "#E3E8EF"

# Survival curves are drawn out to 20 years at most, however long the
# longest-serving person in the data has been at the company (38 years
# at Meridian, 29 at Harborview). Past 20 years the groups still being
# tracked are tiny, and a 38-year axis squashed the readable part of
# the chart into its left half.
SURVIVAL_XMAX_YEARS = 20

# Risk-tier colour mapping. Red = High (act now), amber = Moderate (monitor),
# green = Low (standard engagement).
TIER_COLORS = {
    "High Risk": "#F44336",
    "Moderate Risk": "#FF9800",
    "Low Risk": "#4CAF50",
}

# Probability cut-offs used by the notebook when assigning risk tiers.
# Duplicated here so the ROI calculator can describe them in plain English.
HIGH_RISK_THRESHOLD = 0.35
MODERATE_RISK_THRESHOLD = 0.15

# Fairness thresholds taken from the notebook's audit section.
DISPARITY_FLAG = 1.25
CALIBRATION_GAP_FLAG_PP = 10.0
C_INDEX_GAP_FLAG = 0.05
