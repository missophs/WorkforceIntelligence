# Workforce Intelligence — A Demonstration of AI in HR

**Presented by Melissa Weiss, Principal HR Consultant**

A live, interactive demonstration of AI in HR: an HR analytics platform
that predicts employee attrition with lead time for intervention and
identifies flight-risk factors.

What the dashboard demonstrates:

- **Overview** — the one-page summary for the top of the company:
  what people leaving cost (replacement cost at 1.0 × annual salary),
  the expected leavers and money at risk over the next 12 months,
  whether the company is losing its top performers, an approximate
  five-year turnover trend, three automatically picked watch-outs,
  and a summary paragraph the app writes itself from those numbers
- **Attrition prediction** — flight-risk tiers for the workforce (Why People Leave)
- **Explainable risk** — per-employee Cox survival forecast with SHAP
  explanations of *why* someone is at risk (Risk Explorer), plus a
  **Best-Fix Finder** that re-scores the selected employee under four
  single changes (pay to band middle, benefits up a level, overtime
  off, promotion now) using the build pipeline's own feature
  engineering, behind a verification gate
- **Survival analysis** — Kaplan-Meier curves showing *when* attrition is
  likely, with log-rank significance testing (Survival Curves)
- **Fairness audit** — parity, calibration, and C-index gaps across
  protected groups (Fairness Audit)
- **Pay & equity** — where pay sits against the pay bands: compa-ratio
  and the share of people paid below / within / above their band, by
  department and by gender (Pay & Equity) — and what it would cost to
  lift everyone below the middle of their band up to the middle. The
  Why People Leave also reports how many leavers left early, in their first
  year or two
- **Hiring funnel** — candidates by source through the hiring stages,
  with yield, time-to-fill, and time-to-hire (Hiring Funnel)
- **ROI modelling** — the estimated return on targeted retention
  interventions (ROI Calculator)

Every employee also carries a **performance rating (1–4)**. The data
was generated so that top performers who are under-rewarded (pay below
the middle of their band, or a weak benefits package) are distinctly
more likely to leave — "stars get poached" — while rewarded top
performers and low performers are a little more likely to stay. The
Overview's regretted-loss figures come from this.

> Demonstration / replication note: This app — hosted on Streamlit
> Community Cloud from this GitHub repository — replicates the
> open-source, MIT-licensed Workforce Intelligence project
> (https://github.com/BigDataProject8/WorkforceIntelligence). The companies
> in this version — Meridian Group (2,500 employees across 20
> departments) and Harborview Logistics (700 employees across 10
> departments) — are fictional: every employee is made up for this
> demonstration, generated to behave like a real workforce, and each
> company's models were trained only on that company's own made-up
> data (the original version ran on
> the public IBM HR Analytics dataset). No real individuals are
> involved. It is presented as a demonstration of applied AI in HR —
> not as original research, and no metrics beyond those displayed in
> the app itself are claimed. The original MIT LICENSE is retained in
> this repository.

> The Risk Explorer's **Exit Story** view — a per-employee narrative of
> pressures vs. retention anchors, with peer context ("people like
> them") — is inspired by the open-source Exit Narrative Generator by
> Amirhossein Honardoust
> (https://github.com/AmirhosseinHonardoust/Exit-Narrative-Generator,
> MIT licence). The implementation here is original to this codebase
> and runs on the active company's own data and models.

> The **Pay & Equity** page, the **Hiring Funnel** page, and the
> Why People Leave's **leaving-early** figures use standard HR measures —
> compa-ratio and band position, early turnover, funnel yield,
> time-to-fill, and time-to-hire — whose use here was inspired by the
> open-source hr-people-analytics-pipeline by gastonjrodriguez
> (https://github.com/gastonjrodriguez/hr-people-analytics-pipeline).
> That project carries no licence file, so only the measures and
> ideas were borrowed — no code. The implementation here is original
> to this codebase and runs on the active company's own fictional data.

## One app, several companies — and who sees what

**Sealed data per company.** This version of the app is multi-tenant:
one app serves several companies ("tenants"), and each company has
its own folder, `artifacts/<tenant_id>/`, holding that company's
processed data, trained models, and hiring data — plus a small
`tenant.json` (name and size) and `findings.txt` (that company's
headline findings). The app loads only the active company's folder,
and its caches are keyed by company, so one company's people,
numbers, or models can never appear in another company's pages.
Adding a company means running the build (`build_bigco.py`) for a
new tenant config — no code changes. In this demo the tenants are
the two fictional companies above: `artifacts/meridian/` and
`artifacts/harborview/`.

**Roles decide the pages.** The tab bar is built from the viewer's
role:

| Role | Pages shown |
| --- | --- |
| CEO | Overview, Pay & Equity, ROI Calculator |
| Finance | Overview, Pay & Equity, ROI Calculator |
| HR | All eight pages |

**Demo mode (how the public link runs today).** No login is
configured, so the sidebar shows clearly-labelled *Company* and
*Role* pickers — "Demo mode — login is not switched on yet" — so a
presenter can show any company in any role. Nothing is hidden or
locked in this mode; it exists for demonstration.

**Switching on Google sign-in (OAuth).** Login uses Streamlit's
built-in OIDC support (`st.login` / `st.user`); it activates only
when an `[auth]` section exists in the app's secrets — with no
secrets, the app runs in demo mode exactly as above. To switch it on:

1. In [Google Cloud Console](https://console.cloud.google.com/),
   create (or pick) a project and configure the OAuth consent screen.
2. Create an **OAuth client ID** of type **Web application** and add
   this **authorized redirect URI**:
   `https://workforce-intelligence-app.streamlit.app/oauth2callback`
3. In Streamlit Cloud, open the app's **Settings → Secrets** and
   paste (filling in the client ID and secret from step 2, and any
   long random string as the cookie secret):

   ```toml
   [auth]
   redirect_uri = "https://workforce-intelligence-app.streamlit.app/oauth2callback"
   cookie_secret = "a-long-random-string"
   client_id = "your-google-client-id"
   client_secret = "your-google-client-secret"
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```

4. Say who belongs to which company in `dashboard_lib/tenancy.py`:
   exact email addresses in `USER_MAP`, or whole company email
   domains in `DOMAIN_RULES`, each with a role. A signed-in account
   with no mapping sees a friendly "no company is assigned to this
   account yet" screen — never any data. (In this demo, Melissa's own
   address is set up as a demo admin who can switch between both
   fictional companies at the HR role, because she presents the demo.)
   A logout button appears in the sidebar whenever someone is
   signed in.

Secrets live only in Streamlit Cloud settings — never in this
repository.

**Production caveat.** This deployment is a public demonstration on
free hosting, running on invented data. A real company's workforce
data must never be placed on the free public cloud: a production
version belongs on the company's own hosting, private, with login
on, and access limited to that company's own people.

---

# workforce-intelligence-platform

An HR analytics platform that predicts employee attrition with lead time for intervention and identifies flight risk factors.

## Running the dashboard

> **This version:** the artifacts are generated by `build_bigco.py`
> (in the parent folder of this repository snapshot), which builds
> both fictional companies into `artifacts/meridian/` and
> `artifacts/harborview/`. Run `python build_bigco.py`, then
> `streamlit run dashboard.py`. The notebook route described below is
> the original project's.

The Streamlit app (`dashboard.py`) reads pickled models and preprocessed data from an `artifacts/` directory. That directory is generated by the final cell of `project-08.ipynb` and is git-ignored.

1. **Install dependencies** (Python 3.11+ recommended):

   ```bash
   pip install -r requirements.txt
   ```

   On macOS, XGBoost needs `libomp`:

   ```bash
   brew install libomp
   ```

2. **Generate the artifacts** — open `project-08.ipynb` and run all cells to the end. The last cell (*Part 6: Export Artifacts for Dashboard*) writes about a dozen files into `./artifacts/`.

3. **Launch the dashboard** from the repo root:

   ```bash
   streamlit run dashboard.py
   ```

   The app opens at <http://localhost:8501> with eight tabs:

   - **Overview** — the one-page summary for the top of the company: replacement cost of leavers, next-12-months forecast and money at risk, regretted (top-performer) loss, approximate 2021–2025 turnover trend, automatic watch-outs, and an app-written summary paragraph.
   - **Why People Leave** — headline attrition stats, department/role breakdowns, leaving-early figures, and LASSO Logistic Regression test metrics.
   - **Risk Explorer** — per-employee Cox survival forecast + SHAP explanation, Exit Story, and the Best-Fix Finder.
   - **Survival Curves** — Kaplan-Meier comparisons with log-rank significance.
   - **Fairness Audit** — parity, calibration, and C-index gaps across protected groups.
   - **Pay & Equity** — compa-ratio and band position by department and gender.
   - **Hiring Funnel** — candidates by source and stage, with yield, time-to-fill, and time-to-hire.
   - **ROI Calculator** — estimated return on targeted retention interventions.

Re-run the notebook's export cell any time the models change — the dashboard will pick up the new artifacts on the next reload (`R` in the Streamlit UI).
