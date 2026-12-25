"""Read-only presentation layer; no model fitting or LLM math in the API."""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from .config import ARTIFACTS, TRADING_DAYS, CONFIDENCES
from .risk_models import mc_unit_losses
from .validation import backtest

@lru_cache(maxsize=1)
def load_artifacts():
    path=ARTIFACTS/"metadata.json"
    if not path.exists():
        raise FileNotFoundError("Run python -m riskapp.pipeline before starting the API.")
    meta=json.loads(path.read_text(encoding="utf-8"))
    if not meta.get("complete"):
        raise ValueError("Artifacts are diagnostic only. Run python -m riskapp.pipeline with PyTorch.")
    frame=pd.read_csv(ARTIFACTS/"test_predictions.csv")
    return frame,meta

def as_records(frame):
    return json.loads(frame.to_json(orient="records",double_precision=10))

def dashboard(confidence=.99,portfolio_value=1000000,model="GARCH"):
    if confidence not in CONFIDENCES:
        raise ValueError("Unsupported confidence")
    if not np.isfinite(portfolio_value) or not (0<portfolio_value<=1e10):
        raise ValueError("Portfolio value must be positive and at most EUR 10bn")
    frame,meta=load_artifacts()
    models=meta["models"]
    if model not in models:
        raise ValueError("Unknown model")
    tag=str(int(round(confidence*1000)))
    last=frame.iloc[-1]
    risks=[]; tests=[]
    for name in models:
        var=frame[f"{name}_var_{tag}"]
        es=frame[f"{name}_es_{tag}"]
        risks.append({"model":name,"var":float(var.iloc[-1]*portfolio_value),
                      "es":float(es.iloc[-1]*portfolio_value),
                      "es_975":float(last[f"{name}_es_975"]*portfolio_value)})
        tests.append({"model":name,**backtest(frame.realized_loss.to_numpy(),var.to_numpy(),confidence)})
    latest=next(row for row in risks if row["model"]==model)
    score_rows=[{"model":name,**scores} for name,scores in meta["forecast_scores"].items()]
    forecasts=pd.DataFrame({"date":frame.date,"realized_squared_return_pct2":frame.realized_loss**2*10000,
                            "oracle_vol_pct":np.sqrt(frame.oracle_variance_pct2*TRADING_DAYS)})
    for name in meta["forecast_scores"]:
        forecasts[f"{name}_vol_pct"]=np.sqrt(frame[f"{name}_variance_pct2"]*TRADING_DAYS)
    var_series=frame[f"{model}_var_{tag}"]
    val_frame=pd.DataFrame({"date":frame.date,"pnl":-frame.realized_loss*portfolio_value,
                            "var_limit":-var_series*portfolio_value,
                            "exception":frame.realized_loss>var_series})
    # One-day Monte Carlo baseline P&L distribution; independent of selected model.
    mc_pnl=-mc_unit_losses()*last.baseline_sigma*portfolio_value
    counts,edges=np.histogram(mc_pnl,bins=60)
    histogram=[{"pnl":float((edges[i]+edges[i+1])/2),"count":int(counts[i])}
               for i in range(len(counts))]
    sigma=(np.sqrt(last[f"{model}_variance_pct2"])/100 if model in meta["forecast_scores"]
           else last.baseline_sigma)
    return {"meta":meta,"selection":{"confidence":confidence,"portfolio_value":portfolio_value,
            "model":model,"date":str(last.date),"annualized_vol_pct":float(sigma*np.sqrt(TRADING_DAYS)*100)},
            "latest":latest,"risk_table":risks,"forecast_scores":score_rows,
            "validation":tests,"forecast_series":as_records(forecasts),
            "backtest_series":as_records(val_frame),"mc_histogram":histogram}

def assistant_context(report):
    """Only calculated outputs + assumptions (no raw data sent to external model)."""
    m=report["meta"]
    return {"dataset":m["source"],"synthetic":True,"dates":{"start":m["test_start"],"end":m["test_end"]},
            "selection":report["selection"],"latest":report["latest"],
            "risk_table":report["risk_table"],"forecast_scores":report["forecast_scores"],
            "validation":report["validation"],
            "definitions":{"VaR":"positive loss quantile; not a maximum possible loss",
                           "ES":"mean loss in the worst (1-confidence) fraction of outcomes",
                           "RMSE/MAE":"variance proxy errors, squared percentage points",
                           "QLIKE":"lower is better; empirical squared-return proxy",
                           "p_value":"below .05 rejects the null; not rejected is not proof of correctness",
                           "Basel illustration":"99% VaR, most recent 250 synthetic observations only",
                           "FRTB":"97.5% ES convention illustrated; no regulatory capital or compliance assessment"},
            "assumptions":"fixed portfolio weights; one-day horizon; zero conditional mean; synthetic returns; forecast VaR uses standardized Student-t with fixed 7 df; not investment advice."}
