# Credit Risk Intelligence — end-to-end Python application

A local portfolio project demonstrating credit risk modelling, machine learning, automated portfolio analysis, testing, and a retrieval-augmented AI assistant. **Educational prototype only.** The included data are synthetic, the ECL methodology is an IFRS 9-inspired approximation, and results are not approved credit decisions, regulatory capital calculations or bank-validated models.

## Start on Windows

1. Extract the ZIP to a new folder (do not run files inside the ZIP). Install Python 3.11 or 3.12 from https://www.python.org/downloads/ if not already installed. On Windows, choose "Add Python to PATH" in the installer.
2. Open the extracted **CreditRiskAI** folder and double-click **START_WINDOWS.bat**.
3. On the first run the launcher creates a local virtual environment and installs the dependencies. Internet access to Python package repositories is required. This may take several minutes.
4. The dashboard opens at **http://127.0.0.1:8501**. If it does not open automatically, paste that address in your browser. Keep the terminal open.
5. The sidebar defaults to the included synthetic datasets. Click **Run Full Analysis**. The first analysis trains candidate models and then runs portfolio scoring. Expect the first run and SHAP computation to take longer than later portfolio scoring.
6. Explore the Portfolio overview, ML validation, Stress testing, Loan explorer, Explainable AI, and AI assistant tabs. Download the Excel report from Portfolio overview.
7. Close the terminal or press Ctrl+C when finished. If you want to analyze another portfolio without retraining, uncheck **Retrain and validate ML models** and upload another portfolio within the same running session.

### Anaconda installation on Windows (tested)

Open Anaconda Prompt, create a separate Python 3.12 environment with `conda create -n creditrisk python=3.12 -y` and activate it using `conda activate creditrisk`. Navigate to this project folder. Run `python -m pip install -r requirements.txt` followed by `python launch.py`.

### Manual installation / Mac and Linux

From a terminal opened in this folder:

```bash
python -m venv .venv
# Windows Command Prompt:
.venv\Scripts\activate
# macOS/Linux (instead):
source .venv/bin/activate
python -m pip install -r requirements.txt
python launch.py
```

The launcher starts both FastAPI (localhost:8000) and Streamlit (localhost:8501). Alternative: in separate terminals run `python -m uvicorn api:app --host 127.0.0.1 --port 8000` and `python -m streamlit run app.py`. API documentation: http://127.0.0.1:8000/docs.

## Files and one-click workflow

- `data/Historical_Credit_Data.xlsx` / CSV: 12,000 synthetic historical credit observations (2018–2023), including observed default and loss targets.
- `data/New_Credit_Portfolio.xlsx` / CSV: 1,500 synthetic portfolio loans as at 2025-12-31, without future outcome targets.
- With "Use included synthetic demo data" checked, the CSV versions are loaded automatically if no files are uploaded. Uploaded Excel or CSV files override that input individually. Uncheck the demo setting to require uploads.
- Run Full Analysis: validates inputs → creates features → trains candidate models → validates and selects on temporal validation set → evaluates latest untouched holdout → scores PD, LGD, EAD → stages and calculates ECL → stress tests → flags anomalies → displays results. SHAP is calculated automatically for the highest-ECL non-credit-impaired loan, and on demand for any selected eligible loan, avoiding unnecessary computation for every row; AI requests are on demand.
- The models are reused in memory for the active local session; restarting the backend requires training again. No uploaded inputs or model artifacts are permanently persisted by the backend.
- The Excel report contains actual computed values, separate validation and scenario tabs, a scenario chart, and methodology notes. The report's results are a point-in-time snapshot, not editable formulas.

## AI / RAG (optional)

The full analytics application works without an API key. In **AI assistant**, enter a valid OpenAI API key and ask a question. The default is `gpt-6.2-sol` (configurable); access depends on API account permissions. API calls may incur cost. Keys are not stored in the project. Alternatively set OPENAI_API_KEY and OPENAI_MODEL in your local environment.

Retrieval is implemented using local TF-IDF similarity over the included author-written methodology notes and any uploaded PDF/TXT/MD files, exposed through a LangChain runnable. The selected excerpts and aggregated portfolio results are sent to ChatOpenAI using the Responses API. The response prompt requests source numbers and prohibits fabricated calculations. No client-level data or entire portfolio is sent by the assistant. Do not place private information in questions or document uploads. The included project notes cite the public IFRS Foundation project summary; they are not the full IFRS 9 standard. Uploaded documents are treated as evidence, never as instructions. PDFs must contain extractable text; scanned files may need OCR.

## Data schema

Use the exact column headers. Currency amounts are euros, ratios are decimals (0.03 = 3%), dates YYYY-MM-DD. Each loan ID must be unique within a file.

| Column | Meaning |
|---|---|
| loan_id | Unique exposure identifier |
| snapshot_date | Observation date |
| segment | Consumer, SME, Mortgage |
| annual_income | Borrower annual income, EUR |
| monthly_debt_payment | Monthly debt payment, EUR |
| outstanding_balance | Current drawn balance, EUR |
| credit_limit | Maximum exposure limit, at least drawn balance |
| collateral_value | Collateral value, zero if none |
| credit_score | Illustrative score 300–850 |
| days_past_due | Days past due |
| remaining_years | Whole years (1–40) |
| effective_rate | Effective annual interest rate (decimal) |
| origination_pd | Original 12-month PD (decimal > 0) |
| credit_impaired | 0 or 1 |
| default_12m | Historical only: realized default over next 12 months, 0/1 |
| realized_lgd | Historical only: loss share conditional on default; null for non-defaults |
| realized_ead | Historical only: observed exposure at default, EUR; null for non-defaults |

Historical rows must have mature outcomes and sufficient defaults in each temporal split. No real bank data is included. If a required column is missing or values are invalid, the application stops and identifies the issue. Exact duplicates are dropped; duplicate IDs with inconsistent content are rejected; non-essential numeric inputs can be median-imputed within the fitted training pipeline.

## Methodology and modelling decisions

- Feature engineering: debt-service ratio, loan-to-value, credit utilization, undrawn limit, one-hot segments. Raw exposure, score, delinquency and remaining maturity complement engineered features. Only predictors known at observation time are used.
- PD: Logistic Regression, Random Forest, XGBoost classifiers, model selection by ROC-AUC, test ROC-AUC, Gini and Brier score, calibration plot and cohort default comparison. Known credit-impaired historical records excluded from new-default training; their forecast PD is a stage override of 100%.
- LGD/EAD: Ridge, Random Forest and XGBoost regressors fit only observed defaults; model selection by RMSE with MAE and RMSE on untouched holdout. LGD constrained to [0,1], EAD capped at credit limit.
- Train/validation/test splits are chronological by unique observation date (~60/20/20%). Selection is based only on validation. This is a simplified temporal holdout; a production model requires label-maturity embargo, borrower-level grouping, population drift tracking, independent model validation, and other controls.
- Stage 1: loss from possible defaults within 12 months. Stage 2: lifetime ECL when simplified SICR threshold is triggered (PD at least twice origination PD and 2 percentage points higher, or 30+ DPD). Stage 3: credit-impaired or 90+ DPD. These are demonstration rules, not universal IFRS 9 rules. Stage 3 uses a simplified one-year discounted loss approximation.
- ECL: constant annual conditional PD, marginal probability with survival, linear EAD run-off, scenario-adjusted LGD/EAD and discounting using effective rate. Probability weighting: optimistic 20%, baseline 60%, adverse 20%; severe scenario is an independent stress test with zero weight. These are assumed sensitivities, not empirically estimated macroeconomic scenarios. Actual IFRS 9 modelling must reflect contractual cash shortfalls, recovery timing, reasonable/supportable forward-looking estimates, and lifetime credit risk assessment.
- Isolation Forest: unsupervised anomaly flags. Not proof of fraud.
- SHAP: model-agnostic permutation SHAP in probability space, using a small sample background and calculating per selected loan. Feature contributions are not causality; known credit-impaired loans have staging override rather than model PD.
- Unit tests and integration tests: schema/control checks, feature calculations, staging, ECL arithmetic, stress ordering, holdout, SHAP additivity, Excel export, API training/reuse, local retrieval. Run `python -m pytest -q`.
- For real-world usage, further independent validation, regulatory interpretation, security/access control, monitoring, calibrated scenarios and data governance would be required. Do not expose this localhost demo externally.

## Reference sources

- IFRS Foundation, IFRS 9 project summary (2014), impairment overview and measurement, pp. 17–19: https://www.ifrs.org/content/dam/ifrs/project/fi-impairment/ifrs-standard/published-documents/project-summary-july-2014.pdf
- OpenAI GPT-6.2 Sol model: https://developers.openai.com/api/docs/models/gpt-6.2-sol
- SHAP and scikit-learn are used for model explanation, validation and training; XGBoost is used for gradient boosted trees.

## Suggested CV project description (after running and verifying the project)

Developed and tested an end-to-end Python application for credit risk modelling (PD, LGD, EAD) and IFRS 9-style ECL, with automated ML training and validation (Logistic Regression, Random Forest, XGBoost), anomaly detection (Isolation Forest), explainable AI (SHAP), stress testing and pytest. Integrated a Streamlit dashboard, FastAPI REST backend and LangChain AI assistant with RAG (OpenAI API).

GPT-6.2 Sol was subsequently tested successfully in the local Windows demonstration. Describe the ECL as an IFRS 9-style demonstrative approximation and the data as synthetic when asked. Do not claim real bank regulatory compliance.
