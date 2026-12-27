# Credit Risk Intelligence | Credit Risk AI Application

An end-to-end Python application for credit risk modelling, automated portfolio analysis and risk monitoring. The application combines machine learning, an IFRS 9-based expected credit loss (ECL) approximation, stress testing, explainable AI and a retrieval-augmented generative AI assistant.

## Portfolio overview

![Credit Risk Intelligence — portfolio overview](screenshots/01-portfolio-overview.webp)

## Key features

- **Automated ML workflow:** Excel/CSV ingestion, data validation, feature engineering, model training, chronological validation, model selection and portfolio scoring.
- **Credit risk modelling:** probability of default (PD), loss given default (LGD) and exposure at default (EAD).
- **IFRS 9-based ECL:** illustrative Stage 1–3 classification, 12-month and lifetime ECL calculation, scenario probability weighting and discounting.
- **Stress testing:** optimistic, baseline, adverse and stand-alone severe scenarios.
- **Anomaly detection:** Isolation Forest identifies unusual credit exposure patterns for further review.
- **Explainable AI:** SHAP explanations of individual loan-level PD predictions.
- **Interactive reporting:** Streamlit dashboard, FastAPI REST backend, loan explorer and formatted Excel export using openpyxl.
- **Generative AI:** LangChain-based AI assistant with retrieval-augmented generation (RAG), powered by GPT-6.2 Sol via the OpenAI API.
- **Software testing:** pytest unit and integration tests.

## Application workflow

```mermaid
flowchart TD
    A[Historical credit data] --> C[Historical data validation and feature engineering]
    C --> D[Automated model training and validation]
    D --> E[PD / LGD / EAD predictions]
    B[New credit portfolio] --> M[Portfolio validation and feature engineering]
    M --> E
    E --> F[Staging and ECL]
    E --> G[Isolation Forest and SHAP]
    F --> H[Scenario stress testing]
    F --> I[Portfolio monitoring dashboard]
    G --> I
    H --> I
    I --> J[Excel report]
    I --> K[RAG AI assistant]
    L[Methodology notes / optional documents] --> K
```

Model retraining is optional after the first run; previously trained models can be reused during the same session. All core risk calculations and ML models run locally without an OpenAI API key. The API is only used when invoking the optional generative AI assistant.

## Model training and validation

| Risk parameter | Candidate models | Selection metric | Holdout evaluation |
|---|---|---|---|
| PD | Logistic Regression, Random Forest, XGBoost | ROC-AUC | ROC-AUC, Gini, Brier score, calibration |
| LGD | Ridge Regression, Random Forest, XGBoost | RMSE | MAE, RMSE |
| EAD | Ridge Regression, Random Forest, XGBoost | RMSE | MAE, RMSE |

Models are selected using a chronological validation set and assessed on a separate test period. LGD and EAD regressors are estimated using historical default observations. The model validation dashboard also compares quarterly predicted and observed default rates.

![Model training and holdout validation](screenshots/02-model-validation.webp)

In the example Windows demonstration, XGBoost was selected for PD, Random Forest for LGD and Ridge Regression for EAD. The selected PD model achieved approximately **0.752 holdout ROC-AUC** on synthetic data. These results are illustrative, not evidence of performance on actual bank portfolios.

## IFRS 9-based ECL and stress testing

The ECL engine uses modelled PD, LGD and EAD with an illustrative staging policy, time-discounted expected losses and probability-weighted scenarios. Stage 3 uses a simplified discounted loss approximation. Severe stress is evaluated separately and excluded from the weighted ECL.

![Stress testing and scenario analysis](screenshots/03-stress-testing.webp)

## Anomaly detection and loan-level analysis

The loan explorer enables filtering by portfolio segment, risk stage, loan ID and Isolation Forest anomaly flags. Anomaly flags identify observations requiring further investigation, not confirmed fraud.

![Loan-level risk explorer and anomaly flags](screenshots/04-loan-explorer.webp)

## SHAP model explainability

The application calculates feature contributions to individual PD predictions relative to a background sample; this helps make model outcomes interpretable. Explanations reflect model associations rather than causal effects.

![Individual-loan SHAP explanation](screenshots/05-shap-explainability.webp)

## Generative AI assistant with RAG

The assistant answers questions about aggregated portfolio results and model methodology. It retrieves relevant passages from the included methodological notes or optional uploaded PDF/TXT/MD documents using local TF-IDF retrieval and a LangChain workflow, then passes the results to GPT-6.2 Sol through the OpenAI API. Numerical risk calculations are performed by Python rather than the LLM.

![AI assistant explaining portfolio metrics and stress scenarios](screenshots/06-ai-assistant.webp)

<details>
<summary>Example retrieved methodological sources</summary>

![Retrieved RAG source excerpts](screenshots/07-rag-sources.webp)

</details>

## Data and example results

The sample files contain **synthetic data** generated for the application:

- 12,000 historical credit observations for model development (2018–2023).
- 1,500 portfolio loans for scoring (snapshot: 31 December 2025).

The example below is from the actual Windows application run shown in the screenshots.

| Metric | Example result |
|---|---:|
| Portfolio loans | 1,500 |
| Outstanding balance | €137.35m |
| Predicted EAD | €154.83m |
| Probability-weighted ECL | €9.78m |
| Mean PD (includes Stage 3 overrides) | 13.39% |
| Stage 2 / 3 loans | 26.4% |
| Baseline ECL | €8.79m |
| Adverse ECL | €16.56m |
| Severe ECL | €26.75m |

Results may vary slightly with software versions and model execution. The ECL implementation and scenario shocks are illustrative and are not a regulator-approved IFRS 9 system.

## Technology stack

**Python · Pandas · NumPy · scikit-learn · XGBoost · SHAP · Plotly · Streamlit · FastAPI · openpyxl · pytest · LangChain · OpenAI API (GPT-6.2 Sol)**

## Repository structure

```text
Credit Risk AI Project/
├── app.py                      # Streamlit frontend
├── api.py                      # FastAPI REST backend
├── launch.py                   # Local application launcher
├── generate_data.py            # Synthetic data generator
├── requirements.txt
├── START_WINDOWS.bat
├── risk/
│   ├── data.py                  # Data validation and feature engineering
│   ├── engine.py                # Model training, scoring, stress testing, SHAP
│   ├── report.py                # Automated Excel export
│   └── assistant.py             # LangChain / RAG / GPT integration
├── data/                       # Sample Excel and CSV input files
├── knowledge/                  # Methodological knowledge base
├── tests/                      # pytest tests
├── docs/                       # Detailed methodology and verification
└── screenshots/                # Actual local application screenshots
```

## Running the application

**Python 3.12 recommended.** From the project folder, install dependencies and run the launcher in an activated Python environment:

```bash
python -m pip install -r requirements.txt
python launch.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Select the included synthetic data or upload the historical credit data and new portfolio files. Click **Run Full Analysis**.

For Anaconda users, create and activate an isolated environment first:

```bash
conda create -n creditrisk python=3.12 -y
conda activate creditrisk
```

For the optional AI assistant, enter an OpenAI API key directly into the password-masked field in the application. The key is not included in the repository. OpenAI requests may incur charges. Do not publish secrets or upload confidential loan records.

### Testing

```bash
python -m pytest -q
```

Nine tests passed in the development environment. The analysis and generative AI workflow were also demonstrated successfully in a local Windows environment. See [test results](docs/Test_Results.md) and the [detailed technical guide](docs/Technical_Guide.md) for additional context.

## Methodology and limitations

This is an independent educational portfolio project using synthetic data and simplified assumptions. It demonstrates relevant risk modelling, analytics, automation and generative AI workflows, not an audited IFRS 9 implementation, approved banking model or production credit decision system. Scenario effects are illustrative rather than empirically calibrated macroeconomic forecasts. See [technical documentation](docs/Technical_Guide.md) and [methodology notes](knowledge/methodology.md).
