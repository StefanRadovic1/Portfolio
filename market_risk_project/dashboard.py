"""Interactive Streamlit front end: exclusively consumes the local REST API."""
import os
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

API=os.getenv("RISK_API_URL","http://127.0.0.1:8000").rstrip("/")
COLORS={"GARCH":"#176F73","Random Forest":"#537AA1","LSTM":"#B87C3F",
        "Historical":"#64748B","Parametric":"#8C9EB0","Monte Carlo":"#355A75"}
st.set_page_config(page_title="Market Risk Lab",layout="wide",page_icon="📈")
st.title("Market Risk Lab")
st.caption("Quantitative risk modelling, validation & AI-assisted interpretation")
st.info("Synthetic portfolio • educational proof of concept • 1-day risk horizon • not a live or regulatory capital model")

def fetch(path,**params):
    response=requests.get(API+path,params=params,timeout=15)
    response.raise_for_status()
    return response.json()

try:
    health=fetch("/health")
except (requests.RequestException,ValueError):
    st.error("Risk API is not ready. Run install.bat and then start.bat, or see README.md.")
    st.stop()
with st.sidebar:
    st.header("Portfolio settings")
    value=st.number_input("Portfolio value (EUR)",min_value=10000,max_value=1000000000,
                          value=1000000,step=10000)
    confidence=st.selectbox("VaR / ES confidence",[.95,.975,.99],index=2,
                            format_func=lambda x:f"{100*x:g}%")
    model=st.selectbox("Risk model",health["models"],index=health["models"].index("GARCH"))
    st.markdown("---")
    st.caption("Fixed weights")
    for name,w in [("Equity",.55),("Government bond",.30),("FX",.15)]:
        st.write(f"{name} — {w:.0%}")
    st.caption("Settings are sent to the FastAPI backend. Portfolio value scales losses; weights are fixed.")
params=dict(confidence=confidence,portfolio_value=value,model=model)
try:
    report=fetch("/dashboard",**params)
except (requests.RequestException,ValueError):
    st.error("Unable to retrieve risk results from the API.")
    st.stop()
meta=report["meta"]
st.caption(f"Last evaluated date: {report['selection']['date']}  |  Test window: {meta['test_start']} to {meta['test_end']}  |  {meta['test_observations']} out-of-sample observations")
risk,forecast,validation,assistant=st.tabs(["Market risk","Forecasting","Model validation","AI assistant"])
def money(v): return f"€{v:,.0f}"
def plot(fig):
    fig.update_layout(template="plotly_white",margin=dict(l=15,r=15,t=22,b=15),
                      height=340,legend=dict(orientation="h",y=1.02,x=0),
                      paper_bgcolor="white",plot_bgcolor="white",
                      font=dict(color="#192F43"))
    st.plotly_chart(fig,use_container_width=True)
def table(frame):
    st.dataframe(frame,use_container_width=True,hide_index=True)

with risk:
    st.subheader("Portfolio risk snapshot")
    latest=report["latest"]
    a,b,c,d=st.columns(4)
    a.metric(f"Daily VaR ({confidence:.1%})",money(latest["var"]))
    b.metric(f"Daily ES ({confidence:.1%})",money(latest["es"]))
    c.metric("Daily ES (97.5%)",money(latest["es_975"]))
    d.metric("Annualised volatility estimate",f"{report['selection']['annualized_vol_pct']:.2f}%")
    st.caption(f"{model} • risk forecast made for the last evaluated test day using only earlier observations. Positive values represent losses. Annualised volatility is not a one-day risk measure.")
    h=pd.DataFrame(report["mc_histogram"])
    mc=next(x for x in report["risk_table"] if x["model"]=="Monte Carlo")
    st.markdown("#### Monte Carlo one-day P&L distribution")
    fig=go.Figure(go.Bar(x=h.pnl,y=h["count"],marker_color=np.where(h.pnl < -mc["var"],"#C45D53","#476F90"),
                         hovertemplate="P&L: €%{x:,.0f}<br>Frequency: %{y}<extra></extra>"))
    fig.add_vline(x=-mc["var"],line_dash="dash",line_color="#B64943",annotation_text="Monte Carlo VaR")
    fig.update_xaxes(title="Simulated P&L (EUR)",tickprefix="€",tickformat=",.0f")
    fig.update_yaxes(title="Simulation count")
    plot(fig)
    st.markdown("#### Risk estimate comparison")
    risk_df=pd.DataFrame(report["risk_table"])
    display=risk_df.rename(columns={"model":"Model","var":"VaR (EUR)","es":"ES (EUR)","es_975":"ES 97.5% (EUR)"})
    for col in display.columns[1:]: display[col]=display[col].map(money)
    table(display)
    st.download_button("Export risk estimates (CSV)",risk_df.to_csv(index=False),"risk_estimates.csv","text/csv")
with forecast:
    st.subheader("Conditional volatility forecasts")
    f=pd.DataFrame(report["forecast_series"])
    f["date"]=pd.to_datetime(f.date)
    dates=st.slider("Display most recent test observations",min_value=60,max_value=len(f),value=min(250,len(f)),step=10)
    recent=f.tail(dates)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=recent.date,y=recent.oracle_vol_pct,name="True volatility (simulation only)",
                             line=dict(color="#444B55",dash="dash",width=1.7)))
    for name in meta["forecast_scores"]:
        fig.add_trace(go.Scatter(x=recent.date,y=recent[f"{name}_vol_pct"],name=name,line=dict(color=COLORS[name])))
    fig.update_yaxes(title="Annualised conditional volatility (%)")
    plot(fig)
    st.caption("Dashed line: latent conditional volatility available only because the data are simulated. It is never supplied to trained models.")
    st.markdown("#### Out-of-sample forecast performance")
    score_df=pd.DataFrame(report["forecast_scores"])
    disp=score_df.rename(columns={"model":"Model","rmse":"RMSE","mae":"MAE","qlike":"QLIKE","oracle_rmse":"Oracle RMSE"})
    table(disp.round(4))
    st.caption("RMSE / MAE: variance in squared percentage points, evaluated against next-day squared returns (a noisy observable proxy). QLIKE: lower is better. Oracle RMSE is a simulation-only diagnostic. No test-set model selection.")
with validation:
    st.subheader("VaR backtesting")
    tests=pd.DataFrame(report["validation"])
    selected=next(x for x in report["validation"] if x["model"]==model)
    a,b,c,d=st.columns(4)
    a.metric("Observations",selected["observations"])
    b.metric("Exceptions",selected["exceptions"])
    c.metric("Expected exceptions",f"{selected['expected']:.1f}")
    d.metric("Exception rate",f"{selected['exception_rate']:.2%}")
    bt=pd.DataFrame(report["backtest_series"])
    bt["date"]=pd.to_datetime(bt.date)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=bt.date,y=bt.pnl,name="Realised P&L",line=dict(color="#537AA1",width=1.2)))
    fig.add_trace(go.Scatter(x=bt.date,y=bt.var_limit,name="VaR threshold",line=dict(color="#B64943",dash="dash")))
    hit=bt[bt.exception]
    fig.add_trace(go.Scatter(x=hit.date,y=hit.pnl,name="VaR exception",mode="markers",marker=dict(color="#B64943",size=7)))
    fig.update_yaxes(title="Daily P&L (EUR)",tickprefix="€",tickformat=",.0f")
    plot(fig)
    st.markdown("#### Statistical tests — all risk models")
    cols=["model","observations","exceptions","expected","kupiec_p","independence_p","christoffersen_p","exact_binomial_p"]
    t=tests[cols].rename(columns={"model":"Model","observations":"N","exceptions":"Breaches","expected":"Expected",
                                "kupiec_p":"Kupiec p","independence_p":"Independence p",
                                "christoffersen_p":"Conditional coverage p","exact_binomial_p":"Exact binomial p"})
    table(t.round(4))
    st.caption("p < 0.05 indicates rejection at the chosen significance level. Non-rejection is not proof of validity. Independence / conditional coverage can be undefined when a transition state is absent. Small breach counts limit power.")
    st.markdown("#### Selected Basel market-risk concepts")
    if confidence==.99:
        zone=selected["basel_zone"]
        n=selected["last_250_exceptions"]
        st.write(f"Last 250 observations · {n} exceptions · **{zone} zone (illustrative only)**")
    else:
        st.caption("Choose 99% confidence to display the 250-observation traffic-light illustration.")
    st.write("FRTB uses 97.5% ES for internal-model capital calculations with additional requirements. Here, daily ES at 97.5% and a simplified 99% VaR traffic-light illustration demonstrate selected concepts; stress calibration, liquidity horizons, P&L attribution and capital calculations are not implemented.")
    st.markdown("[Basel MAR32 — backtesting](https://www.bis.org/basel_framework/chapter/MAR/32.htm) · [Basel MAR33 — expected shortfall](https://www.bis.org/basel_framework/chapter/MAR/33.htm)")
    st.download_button("Export backtesting series (CSV)",bt.to_csv(index=False),"backtesting.csv","text/csv")
with assistant:
    st.subheader("AI Risk Assistant")
    st.caption(f"LLM: {health.get('ai_model', 'gpt-6.2-sol')} · LangChain · OpenAI Responses API")
    st.write("Ask about the calculated risk estimates, forecast accuracy or backtesting. The assistant receives the current dashboard results as structured context via the backend; it does not compute or trade.")
    st.caption("Optional external OpenAI API request. Synthetic summary metrics and your question are sent to the configured provider. Do not enter confidential information. AI explanations can be wrong.")
    selection_key=str(params)
    if st.session_state.get("selection_key")!=selection_key:
        st.session_state["selection_key"]=selection_key
        st.session_state["messages"]=[]
    for item in st.session_state.get("messages",[]):
        with st.chat_message(item["role"]): st.write(item["content"])
    with st.form("ask_form",clear_on_submit=True):
        question=st.text_input("Ask a risk question",placeholder="Which model had the lowest QLIKE, and what does this mean?",max_chars=1000)
        submitted=st.form_submit_button("Ask assistant",type="primary")
    if submitted and question.strip():
        st.session_state["messages"].append({"role":"user","content":question})
        with st.chat_message("user"): st.write(question)
        try:
            with st.spinner("Analysing calculated results…"):
                response=requests.post(API+"/ask",json={**params,"question":question},timeout=75)
                if not response.ok:
                    st.error(response.json().get("detail","Assistant request failed."))
                else:
                    answer=response.json()["answer"]
                    st.session_state["messages"].append({"role":"assistant","content":answer})
                    with st.chat_message("assistant"): st.write(answer)
                    st.caption(response.json()["warning"])
        except (requests.RequestException,ValueError):
            st.error("Unable to reach the AI assistant. Check your API configuration.")
with st.expander("Methodology and training split"):
    st.write(f"Training through {meta['train_end']}; validation {meta['validation_start']} to {meta['validation_end']}; final test {meta['test_start']} to {meta['test_end']}. Models use only earlier returns.")
    st.write("GARCH: Gaussian quasi-MLE. Random Forest: lagged return and rolling variance features. LSTM: 30-return sequences with early stopping. Forecast-based risk: standardized Student-t with 7 degrees of freedom; baselines: historical, Gaussian parametric, and Student-t Monte Carlo.")
    st.json(meta["model_details"])
