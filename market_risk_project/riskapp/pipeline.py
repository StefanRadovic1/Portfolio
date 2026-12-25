"""Train models and precompute reproducible out-of-sample evaluations."""
import argparse
import json
import platform
import importlib.metadata as md
import numpy as np
import pandas as pd
from .config import ARTIFACTS, DATA, CONFIDENCES, WINDOW, SEED, ASSETS, WEIGHTS
from .simulation import save_data
from .forecasting import forecast
from .risk_models import historical_risk, normal_risk, student_risk, mc_risk, mc_unit_losses
from .validation import forecast_metrics

def build(include_lstm=True, output=ARTIFACTS):
    output.mkdir(parents=True,exist_ok=True)
    data=save_data()
    r=data.portfolio_return.to_numpy()
    train_end=int(len(r)*.6)
    val_end=int(len(r)*.8)
    indices,preds,info=forecast(r,train_end,val_end,include_lstm)
    losses=-r[indices]
    frame=pd.DataFrame({"date":data.date.iloc[indices].dt.strftime("%Y-%m-%d").to_numpy(),
                        "realized_loss":losses,
                        "oracle_variance_pct2":data.oracle_variance.to_numpy()[indices]*10000})
    windows=np.stack([r[i-WINDOW:i] for i in indices])
    rolling_sigma=np.sqrt(np.mean(windows**2,axis=1))
    frame["baseline_sigma"]=rolling_sigma
    for name,pred in preds.items():
        frame[f"{name}_variance_pct2"]=pred
    mc=mc_unit_losses(SEED)
    model_names=["Historical","Parametric","Monte Carlo",*preds]
    for c in CONFIDENCES:
        tag=str(int(round(c*1000)))
        hist=np.array([historical_risk(w,c) for w in windows])
        metrics={"Historical":(hist[:,0],hist[:,1]),"Parametric":normal_risk(rolling_sigma,c),
                 "Monte Carlo":mc_risk(rolling_sigma,c,mc)}
        metrics.update({name:student_risk(np.sqrt(pred)/100,c) for name,pred in preds.items()})
        for name,(var,es) in metrics.items():
            frame[f"{name}_var_{tag}"]=var
            frame[f"{name}_es_{tag}"]=es
    forecast_scores={name:forecast_metrics(r[indices]**2*10000,pred,frame.oracle_variance_pct2)
                     for name,pred in preds.items()}
    versions={}
    for pkg in ("numpy","pandas","scipy","scikit-learn","torch","fastapi","streamlit","langchain","langchain-openai","plotly"):
        try: versions[pkg]=md.version(pkg)
        except md.PackageNotFoundError: versions[pkg]=None
    meta={"schema_version":1,"source":"Synthetic correlated Student-t GARCH returns",
          "seed":SEED,"observations":len(r),"train_end":data.date.iloc[train_end-1].strftime("%Y-%m-%d"),
          "validation_start":data.date.iloc[train_end].strftime("%Y-%m-%d"),
          "validation_end":data.date.iloc[val_end-1].strftime("%Y-%m-%d"),
          "test_start":frame.date.iloc[0],"test_end":frame.date.iloc[-1],
          "test_observations":len(frame),"models":model_names,"complete":include_lstm,
          "forecast_scores":forecast_scores,"model_details":info,"weights":dict(zip(ASSETS,WEIGHTS)),
          "python":platform.python_version(),"package_versions":versions}
    frame.to_csv(output/"test_predictions.csv",index=False,float_format="%.12g")
    (output/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"Built {len(frame)} test observations for {', '.join(model_names)}")
    print(json.dumps(forecast_scores,indent=2))
    return frame,meta

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-lstm",action="store_true",help="Diagnostic only; not full project")
    args=parser.parse_args()
    build(not args.without_lstm)
