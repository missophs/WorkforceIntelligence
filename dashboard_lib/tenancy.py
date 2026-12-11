"""Multi-tenancy and role-based access — pure logic, no Streamlit.

This module is the single source of truth for:

  * which companies ("tenants") the app can serve, and where each
    tenant's sealed artifact folder lives (``artifacts/<tenant_id>/``);
  * which tabs each role may see (CEO / Finance / HR);
  * how a signed-in user's email maps to a tenant + role, once OAuth
    login is switched on (see ``dashboard.py`` for the Streamlit glue).

Everything here is a pure function of plain Python values (strings,
bools, dicts) so the mapping rules can be unit-tested without running
Streamlit. The dashboard entry point reads the live auth state
(``st.secrets`` / ``st.user``) and passes plain values in.

Access model
------------
* **Demo mode** (no ``[auth]`` secrets configured — the state of the
  public demo today): no login. The sidebar offers clearly-labelled
  Company and Role pickers so a presenter can show every view.
* **Login mode** (``[auth]`` secrets configured): visitors must sign in
  with the configured OIDC provider (Google, in the documented setup).
  Their email is looked up in :data:`USER_MAP` (exact addresses
  only — named invites; the app never opens to a whole
  company domain). An email with no
  mapping sees a "no company is assigned yet" screen — never any data.
* Melissa's own address is the **demo admin**: she may switch between
  every tenant at the HR role, because she is the presenter of this
  demonstration. That is a deliberate demo choice, written down here, not
  a pattern a production deployment should copy — a real deployment
  would give each user exactly one company and one role.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Tenants
# ---------------------------------------------------------------------------
# ``id`` is the folder name under ``artifacts/`` and the cache key for
# that tenant's frames/models. ``name`` / ``short_name`` are what the
# app text uses ("Harborview Logistics" / "Harborview").
TENANTS: list[dict] = [
    {"id": "meridian", "name": "Meridian Group", "short_name": "Meridian"},
    {"id": "harborview", "name": "Harborview Logistics",
     "short_name": "Harborview"},
]

DEFAULT_TENANT_ID = "meridian"


def tenant_by_id(tenant_id: str) -> dict:
    """Return the tenant registry entry for ``tenant_id``."""
    for tenant in TENANTS:
        if tenant["id"] == tenant_id:
            return tenant
    raise KeyError(f"Unknown tenant id: {tenant_id!r}")


def tenant_ids() -> list[str]:
    """All tenant ids, in registry order."""
    return [t["id"] for t in TENANTS]


# ---------------------------------------------------------------------------
# Tabs and roles
# ---------------------------------------------------------------------------
# Tab keys in display order. ``dashboard.py`` builds the visible tab bar
# from these keys, filtered by role.
TAB_KEYS: list[str] = [
    "board", "overview", "risk", "survival",
    "fairness", "pay_equity", "roi", "export",
]

TAB_LABELS: dict[str, str] = {
    "board": "Overview",
    "overview": "People who left and why people might leave",
    "risk": "Risk Explorer",
    "survival": "Survival Curves",
    "fairness": "Fairness Audit",
    "pay_equity": "Pay & Equity",
    "roi": "What we can do to save it",
    "export": "Export",
}

# The role map (Melissa, Dec 11, 2026): named invites only,
# and every invited person — CEO, Finance and HR — sees
# EVERYTHING, all eight pages including person detail, the
# same as Melissa. Roles remain as labels for who was
# invited; they no longer limit pages, chat answers, or
# exports.
ROLE_TABS: dict[str, list[str]] = {
    "ceo": list(TAB_KEYS),
    "finance": list(TAB_KEYS),
    "hr": list(TAB_KEYS),
}

ROLES: list[str] = ["ceo", "finance", "hr"]

ROLE_LABELS: dict[str, str] = {
    "ceo": "CEO (all pages)",
    "finance": "Finance (all pages)",
    "hr": "HR (all pages)",
}


def tabs_for_role(role: str) -> list[str]:
    """Tab keys visible to ``role``, in display order."""
    if role not in ROLE_TABS:
        raise KeyError(f"Unknown role: {role!r}")
    return list(ROLE_TABS[role])


# ---------------------------------------------------------------------------
# User mapping (login mode)
# ---------------------------------------------------------------------------
DEMO_ADMIN_EMAIL = "melissaw212@gmail.com"

# Exact-email entries: email -> {"tenants": [...], "role": "..."}.
# A user with more than one tenant may switch between them; a user
# with exactly one is fixed to it.
USER_MAP: dict[str, dict] = {
    DEMO_ADMIN_EMAIL: {
        "tenants": ["meridian", "harborview"],
        "role": "hr",
    },
}

# Whole-domain rules: deliberately empty and unused
# (Melissa, Dec 11, 2026: "It will not be open to a whole
# company"). Access is by named email in USER_MAP only;
# resolve_user ignores domain rules so nothing can open the
# app to a whole company by accident.
DOMAIN_RULES: list[tuple[str, str, str]] = []


@dataclass(frozen=True)
class UserAccess:
    """What one signed-in email is allowed to see."""

    email: str
    tenants: list[str] = field(default_factory=list)
    role: str = "hr"

    @property
    def can_switch(self) -> bool:
        """True when the user may move between more than one tenant."""
        return len(self.tenants) > 1

    @property
    def default_tenant(self) -> str:
        return self.tenants[0]


def resolve_user(
    email: str | None,
    user_map: dict[str, dict] | None = None,
    domain_rules: list[tuple[str, str, str]] | None = None,
) -> UserAccess | None:
    """Map a signed-in email to its tenant(s) + role, or ``None``.

    ``None`` means "this account has no company assigned" — the app
    shows a friendly holding screen and no data. Lookup order: exact
    email first, then domain rules in order. Matching is
    case-insensitive and ignores surrounding whitespace.
    """
    if not email:
        return None
    user_map = USER_MAP if user_map is None else user_map
    domain_rules = DOMAIN_RULES if domain_rules is None else domain_rules

    normalised = email.strip().lower()
    entry = user_map.get(normalised)
    if entry is not None:
        return UserAccess(
            email=normalised,
            tenants=list(entry["tenants"]),
            role=str(entry["role"]),
        )

    # Named invites only: domain rules are ignored on
    # purpose, even if a caller passes some — the app does
    # not open to a whole company (Dec 11, 2026).
    _ = domain_rules
    return None


# ---------------------------------------------------------------------------
# Access resolution (the decision the entry point renders from)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccessDecision:
    """The outcome of combining auth configuration + sign-in state.

    ``mode`` is one of:
      * ``"demo"``           — no login configured; sidebar pickers rule.
      * ``"login_required"`` — login configured, visitor not signed in.
      * ``"unmapped"``       — signed in, but no company assigned.
      * ``"granted"``        — signed in and mapped; ``access`` is set.
    """

    mode: str
    access: UserAccess | None = None


def resolve_access(
    *,
    auth_configured: bool,
    logged_in: bool,
    email: str | None,
    user_map: dict[str, dict] | None = None,
    domain_rules: list[tuple[str, str, str]] | None = None,
) -> AccessDecision:
    """Decide what the app should show, from plain auth-state values."""
    if not auth_configured:
        return AccessDecision(mode="demo")
    if not logged_in:
        return AccessDecision(mode="login_required")
    access = resolve_user(email, user_map=user_map,
                          domain_rules=domain_rules)
    if access is None:
        return AccessDecision(mode="unmapped")
    return AccessDecision(mode="granted", access=access)
