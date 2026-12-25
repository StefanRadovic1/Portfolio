# Market Risk Lab

**AI-Driven Market Risk Modelling & Validation Project**

A Python application integrating quantitative market risk modelling,
volatility forecasting, out-of-sample backtesting and AI-assisted
interpretation through a LangChain-based GPT-6.2 Sol assistant.

The project uses synthetic portfolio data and is designed as a
quantitative development proof of concept, rather than a production
trading system or regulatory capital model.

## Application Screenshots

### Market Risk Dashboard

![Market risk dashboard](screenshots/01-market-risk.webp)

### Volatility Forecasting

![GARCH, Random Forest and LSTM forecast comparison](screenshots/02-forecasting.webp)

### Model Validation

![Out-of-sample VaR backtesting and statistical tests](screenshots/03-model-validation.webp)

### AI Risk Assistant

![AI assistant explaining model results](screenshots/04-ai-assistant.webp)

## Application Features

- **Market Risk Modelling:** One-day Historical, Gaussian
  Parametric and Student-t Monte Carlo VaR and Expected
  Shortfall, complemented by conditional volatility-based
  risk estimates and interactive portfolio settings.

- **Volatility Forecasting:** GARCH, Random Forest and
  PyTorch LSTM models, using chronological training,
  validation and out-of-sample evaluation.

- **Model Validation:** VaR backtesting, Kupiec unconditional
  coverage, Christoffersen independence and conditional
  coverage tests, exact binomial coverage testing and an
  illustrative Basel traffic-light framework.

- **Forecast Evaluation:** Comparative model assessment
  using RMSE, MAE and QLIKE.

- **AI Assistant:** LangChain integration with GPT-6.2 Sol
  via the OpenAI Responses API for interpreting calculated
  risk metrics, forecasting performance and validation
  results. Quantitative calculations are performed by
  the Python backend rather than the LLM.

- **Software Engineering:** Modular Python architecture,
  documented REST endpoints, Pydantic validation,
  automated testing, reproducibility, error handling
  and CSV export functionality.

## Technologies

- **Programming:** Python, NumPy, pandas, SciPy
- **Machine Learning:** scikit-learn
- **Deep Learning:** PyTorch
- **Frontend:** Streamlit, Plotly
- **Backend:** FastAPI, REST API, Pydantic
- **Generative AI:** LangChain, GPT-6.2 Sol, OpenAI API
- **Software Testing:** pytest

## Architecture

```text
Streamlit + Plotly
        |
        | HTTP REST API / JSON
        v
FastAPI Backend
        |
        |---------------------------|
        v                           v
Risk Service and Validation    LangChain AI Assistant
        |                           |
        v                           v
Prediction Artifacts           OpenAI Responses API
        |                           |
        v                           v
Training Pipeline              GPT-6.2 Sol
        |
        v
GARCH / Random Forest / PyTorch LSTM
```

The frontend communicates with the backend through REST
API endpoints. The backend provides calculated risk
metrics and model evaluation results as structured context
for the AI assistant.

## Source Code Structure

- `riskapp/simulation.py` — Synthetic return generation.
- `riskapp/forecasting.py` — Feature engineering and volatility forecasting models.
- `riskapp/risk_models.py` — Historical, Parametric, Monte Carlo and Student-t risk calculations.
- `riskapp/validation.py` — Statistical validation, backtesting and forecast evaluation.
- `riskapp/pipeline.py` — Model training, evaluation and prediction serialization.
- `riskapp/service.py` — Risk analytics and structured AI context.
- `riskapp/ai_assistant.py` — LangChain and OpenAI API integration.
- `api.py` — FastAPI REST endpoints.
- `dashboard.py` — Interactive Streamlit dashboard.
- `data/` — Synthetic market return data.
- `artifacts/` — Model predictions and metadata.
- `tests/` — Automated unit and integration tests.
- `screenshots/` — Application screenshots.

## Software Testing

Automated unit and integration testing implemented using pytest.

**Test results: 15 passed.**

The Streamlit dashboard, FastAPI backend and OpenAI API
integration were also successfully exercised locally.

## Getting Started

Requirements: Python 3.11 or 3.12.

1. Run `install.bat` to install dependencies and train the models.
2. Run `start.bat` to launch the application.
3. Run `run_tests.bat` to execute the automated test suite.

Dashboard: http://127.0.0.1:8501

REST API documentation: http://127.0.0.1:8000/docs

To enable the optional AI assistant, configure an OpenAI
API key in the local `.env` file. Never commit API keys
to the repository.

## Technical Documentation

- [Methodology and Model Limitations](METHODOLOGY.md)
- [Software Testing Report](TEST_REPORT.md)
