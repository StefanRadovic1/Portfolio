from collections import OrderedDict
from threading import RLock
from uuid import uuid4
import json
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from risk.engine import train,score,explain

app=FastAPI(title="Credit Risk AI API",version="1.0")
SESSIONS=OrderedDict()
LOCK=RLock()
class RunRequest(BaseModel):
    historical: list[dict] | None=None
    portfolio: list[dict]
    session_id: str | None=None
    retrain: bool=True
class ExplainRequest(BaseModel):
    session_id: str
    loan_id: str

@app.get("/health")
def health():return {"status":"ok"}
@app.post("/run")
def run(req:RunRequest):
    if len(req.portfolio)>100000 or (req.historical is not None and len(req.historical)>100000):
        raise HTTPException(400,"Maximum 100,000 rows per input.")
    try:
        df=pd.DataFrame(req.portfolio)
        if req.retrain:
            if not req.historical:raise ValueError("Historical data is required to train models.")
            bundle=train(pd.DataFrame(req.historical))
        else:
            with LOCK: previous=SESSIONS.get(req.session_id)
            if not previous:raise ValueError("No trained models in this session. Enable retraining.")
            bundle=previous["bundle"]
        result,quality=score(bundle,df)
        eligible=result[result.Stage!=3].sort_values("ECL",ascending=False)
        default_explanation=explain(bundle,df,str(eligible.iloc[0].loan_id)) if len(eligible) else None
        sid=str(uuid4())
        with LOCK:
            SESSIONS[sid]={"bundle":bundle,"portfolio":df}
            if req.session_id and req.session_id!=sid:SESSIONS.pop(req.session_id,None)
            while len(SESSIONS)>4:SESSIONS.popitem(last=False)
        meta={k:v for k,v in bundle.items() if k not in ("models","anomaly")}
        return {"session_id":sid,"portfolio":json.loads(result.to_json(orient="records",double_precision=10)),"portfolio_quality":quality,"default_explanation":default_explanation,**meta}
    except ValueError as e:raise HTTPException(400,str(e)) from e
@app.post("/explain")
def explain_loan(req:ExplainRequest):
    with LOCK:s=SESSIONS.get(req.session_id)
    if not s:raise HTTPException(404,"Run analysis again to restore the session.")
    try:return explain(s["bundle"],s["portfolio"],req.loan_id)
    except ValueError as e:raise HTTPException(400,str(e)) from e
