# Market Risk Lab
**AI-Driven Market Risk Modelling & Validation Project** — a personal quantitative development proof of concept.

An original, locally hosted Python application combining portfolio market risk, volatility forecasting, out-of-sample backtesting and an optional LangChain LLM assistant powered by GPT-6.2 Sol. It uses **synthetic** data, not bank, employer or real market data. It is not investment advice, a production trading system, or an approved regulatory capital model.

## Application screenshots

Captured from the working local Streamlit application using the synthetic portfolio.

### Market risk dashboard
![Market risk dashboard: VaR, ES, volatility and Monte Carlo distribution](screenshots/01-market-risk.webp)

### Volatility forecasts
![GARCH, Random Forest and LSTM forecast comparison](screenshots/02-forecasting.webp)

### Model validation
![Out-of-sample VaR backtesting and statistical coverage tests](screenshots/03-model-validation.webp)

### AI risk assistant
![Live AI assistant explaining forecast metrics and limitations](screenshots/04-ai-assistant.webp)

## Local verification

The Windows installation completed with **15 pytest tests passing** (15.07 seconds in the user's observed run). The Streamlit dashboard, FastAPI backend and a live GPT-6.2 Sol request were subsequently exercised in the local Windows application. The screenshots above document the running prototype. See [TEST_REPORT.md](TEST_REPORT.md) for the original development-environment test report and [METHODOLOGY.md](METHODOLOGY.md) for model assumptions and limitations.

## Windows — start here (Serbian)

1. Raspakuj ceo ZIP u jedan folder. Nemoj pokretati fajlove direktno iz arhive.
2. Poželjno je koristiti 64-bitni Python 3.11 ili 3.12. Ako je Python dostupan u Anaconda Prompt-u, u njemu otvori folder projekta (komanda `cd /d "C:\putanja\market_risk_project"`).
3. Pokreni **install.bat** (dupli klik, ili upiši `install.bat` u Anaconda Prompt-u). Skripta kreira zasebno Python okruženje `.venv`, instalira CPU PyTorch i biblioteke, generiše podatke, trenira sve modele i pokreće testove. Ne menja tvoje postojeće Anaconda okruženje. Potreban je internet za instalaciju.
4. Opcionalno: za AI asistenta otvori običnim tekst editorom fajl **.env** (skripta ga automatski kopira iz `.env.example`) i unesi svoj OpenAI API ključ: `OPENAI_API_KEY=...`. Podrazumevani model je `OPENAI_MODEL=gpt-6.2-sol`. Ako nadograđuješ stariju verziju projekta, promeni tu vrednost u postojećem `.env` fajlu. Nikada ne šalji niti objavljuj ključ. ChatGPT pretplata i API naplata su odvojene; API može biti naplaćen prema potrošnji.
5. Pokreni **start.bat**. Ostavi oba prozora otvorena. Dashboard je na **http://127.0.0.1:8501**, a REST API dokumentacija na **http://127.0.0.1:8000/docs**.
6. Probaj promenu iznosa portfolija, confidence level i modela. Otvori sve četiri kartice. Ako si uneo validan ključ, u AI Assistant postavi npr. "Which model had the lowest QLIKE, and why is that not enough to conclude regulatory compliance?"
7. Za zaustavljanje zatvori Streamlit i API prozore ili pritisni Ctrl+C u oba. Za ponovljeni start ne moraš ponovo instalirati niti trenirati modele. Za testove pokreni `run_tests.bat`.

Ako port već koristi drugi program, zaustavi prethodnu lokalnu instancu. Ako `python` nije prepoznat, koristi Anaconda Prompt. Ako ti instalacija ne prođe, sačuvaj tekst greške i pošalji ga. Ne koristi poslovne ni lične finansijske podatke za cloud asistenta. Dashboard i modeli funkcionišu bez API ključa; kartica AI Assistant tada prikazuje jasnu poruku, bez lažnog AI odgovora.

### Manual commands (also Linux/macOS)
Create a virtual environment and activate it; then install CPU PyTorch (choose the relevant official wheel), followed by:
```bash
python -m pip install -r requirements.txt
python -m riskapp.pipeline
python -m pytest -q
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
In a second terminal, in the same environment and project directory:
```bash
python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```
Copy `.env.example` to `.env` and configure the key before starting the backend if using the LLM.

## What the application does
- **Market risk:** one-day Historical, Gaussian Parametric and Student-t Monte Carlo VaR/ES; plus VaR/ES from three conditional volatility forecasts. Portfolio value and confidence are interactive. A second ES figure is fixed at 97.5% to illustrate a Basel concept.
- **Forecasting:** GARCH, Random Forest and PyTorch LSTM, trained in chronological order. Compare conditional volatility against simulation truth and predictive variance against squared realised returns.
- **Model validation:** out-of-sample VaR breaches, Kupiec unconditional coverage, Christoffersen independence and conditional coverage tests, exact binomial coverage test and a simplified 250-day, 99% Basel traffic-light illustration.
- **AI assistant:** LangChain chains a controlled developer prompt, ChatOpenAI (GPT-6.2 Sol via the OpenAI Responses API) and text output parser. Low reasoning effort and a 2,400-output-token budget include reasoning and final text; response storage is disabled (this does not itself establish zero data retention). The backend supplies calculated metrics and definitions; the LLM is not responsible for calculations. The provider is optional; no unauthenticated fallback fabricates an answer.
- **Software engineering:** modular Python, documented REST endpoints, Pydantic validation, reproducibility, test suite, configuration, error handling and downloadable CSV results.

## Architecture
```text
Streamlit + Plotly (browser at 127.0.0.1:8501)
       |
       | HTTP GET /dashboard /health; POST /ask (JSON)
       v
FastAPI (127.0.0.1:8000)
       |                         |
       v                         v
Risk service + validation       LangChain → OpenAI Responses API → GPT-6.2 Sol
       |                         ^ receives calculated structured results
       v
CSV prediction artifacts ← training pipeline → synthetic return data
                           GARCH + Random Forest + PyTorch LSTM
```
The dashboard communicates with the backend using the Python requests library. No SQL database, cloud host, JavaScript, React or GPU is necessary. Both local servers bind to loopback only.

## Source layout
- `riskapp/simulation.py`: synthetic return generation.
- `riskapp/forecasting.py`: features, GARCH, Random Forest, LSTM.
- `riskapp/risk_models.py`: historical, Gaussian, Monte Carlo, Student-t VaR/ES.
- `riskapp/validation.py`: coverage, independence, forecast metrics.
- `riskapp/pipeline.py`: train, evaluate and serialize predictions.
- `riskapp/service.py`: JSON dashboard and grounded explanation context.
- `riskapp/ai_assistant.py`: LangChain integration.
- `api.py`: FastAPI endpoints.
- `dashboard.py`: Streamlit UI.
- `data/`, `artifacts/`: generated local data, predictions and model metadata; regenerated by the pipeline.
- `tests/`: unit and integration tests.

## Interpretation and limitations
See **METHODOLOGY.md** for formulas, time alignment, references and limitations. Do not claim financial-market predictive accuracy from simulated data, full FRTB compliance, or successful live AI testing without verifying it. The app displays actual computed results, not preset winners. Heterogeneous risk methods are not intended to be identical. The interactive app evaluates the last test date, rather than forecasting a live market. The data and results are for a personal portfolio project only, not professional experience at an employer.

## After successful personal testing — CV example
**AI-Driven Market Risk Modelling & Validation Project**
- Developed a Python proof of concept integrating a LangChain-based GPT-6.2 Sol risk assistant with an interactive Streamlit/Plotly dashboard via FastAPI REST APIs; implemented Historical, Parametric and Monte Carlo VaR/ES, GARCH, Random Forest and PyTorch LSTM volatility forecasts, out-of-sample backtesting, statistical model validation and selected Basel market-risk concepts on synthetic data.

Use the CV description only after successfully running the relevant components and understanding the methodology. A local AI-enabled prototype is not a production system.
