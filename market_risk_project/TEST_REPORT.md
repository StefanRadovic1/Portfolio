# Verification report

Version 1.1 — GPT-6.2 Sol migration. All numbers in this report are from actually computed synthetic-data test results. They are not real-market results.

## Automated checks

- Pipeline completed: 3,000 simulated days; chronological 1,800 / 600 / 600 train/validation/test split; all six risk methods and all three forecasting models generated.
- pytest: **15 passed**. Includes simulation, analytical risk formulas, temporal feature isolation, GARCH recursion, VaR statistical tests, full artifacts, REST API response scaling, mocked grounded AI endpoint, missing-key handling, actual LangChain prompt with fake model, GPT-6.2 Sol Responses API request serialization and response parsing with offline mocked HTTP, and Streamlit AppTest render/interaction against real API route handlers.
- Local HTTP FastAPI and Streamlit processes started successfully; FastAPI /health and /dashboard returned HTTP 200, and Streamlit health endpoint was reachable.
- Browser screenshot could not be captured because the environment lacks a working Chromium binary. Streamlit AppTest passed for all four tabs and interactive portfolio/model changes; visual appearance in a physical Windows browser remains unverified.
- No paid OpenAI request was made. The real LangChain/OpenAI SDK was exercised with an offline HTTP mock, verifying the Sol model ID, endpoint, developer instructions, reasoning effort, output budget, absence of unsupported parameters, and parsing a representative response. Live provider authentication and answer quality must be checked using your own key.
- Windows launch scripts were authored but not executed on Windows; tests ran on the supplied Linux Python 3.12 runtime.

## Volatility forecast scores (lower is better)

| Model | RMSE | MAE | QLIKE | Oracle RMSE |
|---|---:|---:|---:|---:|
| GARCH | 0.8395 | 0.5325 | 0.3413 | 0.0487 |
| Random Forest | 0.8513 | 0.5535 | 0.3662 | 0.1061 |
| LSTM | 0.8382 | 0.5406 | 0.3361 | 0.0986 |

GARCH has the lowest MAE and oracle RMSE; LSTM has the lowest RMSE and QLIKE. These are observed results of this seeded synthetic experiment, not evidence of empirical financial performance.

## VaR backtesting at 99% (600 test observations; 6 expected breaches)

| Model | Breaches | Kupiec p | Christoffersen conditional coverage p | Last 250 | Illustrative zone |
|---|---:|---:|---:|---:|---|
| Historical | 9 | 0.2518 | 0.4520 | 7 | Amber |
| Parametric | 8 | 0.4349 | 0.6616 | 4 | Green |
| Monte Carlo | 3 | 0.1731 | 0.3894 | 2 | Green |
| GARCH | 5 | 0.6727 | 0.8769 | 2 | Green |
| Random Forest | 5 | 0.6727 | 0.8769 | 2 | Green |
| LSTM | 6 | 1.0000 | 0.9411 | 2 | Green |

All six methods were not rejected by the two tests at 5%; this is not evidence of regulatory adequacy. Two different backtest windows are shown deliberately. The historical method is amber on the shorter illustration.

## Tested runtime

Python 3.12.16
- numpy: 2.5.5
- pandas: 3.1.2
- scipy: 1.17.0
- scikit-learn: 1.8.0
- torch: 2.6.0+cpu
- fastapi: 0.141.1
- streamlit: 1.69.0
- langchain: 1.7.1
- langchain-openai: 1.8.11
- plotly: 6.9.0
