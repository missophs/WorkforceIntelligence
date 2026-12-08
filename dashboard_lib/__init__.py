"""Dashboard helper package.

Each submodule owns one well-defined slice of the Streamlit app so the
``dashboard.py`` entry point stays short and the tab implementations stay
readable in isolation:

    config            — colour palette, artifact paths
    tenancy           — tenant registry, role → tab map, user mapping
                        (pure logic for multi-tenancy + OAuth access)
    artifacts         — cached per-tenant loaders for pickled models
                        and frames
    features          — the build pipeline's feature engineering,
                        shared with the Best-Fix Finder
    ui                — shared helpers (badges, one-hot decoding, KM plotting,
                        sidebar with glossary)
    recommendations   — rule-based retention action engine
    board             — "Overview" tab (the board summary)
    overview          — "Overview" tab
    risk_explorer     — "Risk Explorer" tab
    exit_story        — per-employee Exit Story (in Risk Explorer)
    best_fix          — Best-Fix Finder (in Risk Explorer)
    survival          — "Survival Curves" tab
    fairness          — "Fairness Audit" tab
    pay_equity        — "Pay & Equity" tab
    hiring            — "Hiring Funnel" tab
    roi               — "ROI Calculator" tab
"""
