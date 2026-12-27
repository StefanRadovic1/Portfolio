# Verification results

Executed in the project development environment with Python 3.12 on 2026-12-27.

- pytest: **9 passed** (validation, feature engineering, stage rules, ECL, model bounds/scenarios, SHAP additivity, Excel report, FastAPI round trip including persisted-in-session model reuse, and RAG retrieval).
- Streamlit AppTest: initial load and one-click full analysis **passed**; all six tabs produced, no recorded app errors/exceptions, default SHAP explanation returned.
- Both bundled XLSX inputs reopened and validated: 12,000 historical observations and 1,500 portfolio loans.
- Actual synthetic demo run: €137.35m drawn balance, €154.83m predicted exposure, €9.60m weighted ECL, 13.26% average PD (includes stage 3 override), 25.7% stage 2/3.
- Configured LangChain ChatOpenAI class for GPT-6.2 Sol Responses API successfully. Live API generation is untested: requires user's valid OpenAI API key and access.
- Windows launcher is provided but not executed on this Linux-based development environment. Browser-level visual verification was unavailable; Streamlit AppTest verified the UI workflow/program state, not pixel-level screenshots.
- No real-world validation or IFRS 9 regulatory compliance is claimed.

All amounts and performance estimates above are for synthetic portfolio data; the purpose is to demonstrate application functionality.

## Subsequent Windows application demonstration

The project was subsequently launched in a Python 3.12 Anaconda environment on Windows. The user confirmed successful full portfolio analysis, model training and validation, stress testing, loan-level anomaly display, SHAP explanation, and a real GPT-6.2 Sol response with retrieved RAG excerpts. See the screenshots in `../screenshots/`. The Windows run produced €9.78m weighted ECL, 13.39% mean PD and 26.4% Stage 2/3 loans. The tests were previously executed in the development environment, and were not repeated on Windows as part of this portfolio packaging. Excel export passed the existing automated test; no separate Windows Excel export retest is claimed.
