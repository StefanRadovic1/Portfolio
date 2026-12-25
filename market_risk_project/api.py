"""Local FastAPI backend. Launch via python -m uvicorn api:app."""
import logging
from typing import Literal
from fastapi import FastAPI,HTTPException,Query
from pydantic import BaseModel,Field
from riskapp.service import dashboard,assistant_context,load_artifacts
from riskapp.ai_assistant import ask,AssistantUnavailable,configured_model

app=FastAPI(title="Market Risk Lab API",version="1.1.0",
            description="Synthetic market risk analytics; educational prototype.")
Confidence=Literal[0.95,0.975,0.99]
# Query strings require explicit numeric conversion by FastAPI.
class AskRequest(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    confidence:Confidence=.99
    portfolio_value:float=Field(default=1e6,gt=0,le=1e10)
    model:str="GARCH"

@app.get("/health")
def health():
    try:
        _,meta=load_artifacts()
        return {"status":"ready","models":meta["models"],"ai_model":configured_model()}
    except (FileNotFoundError,ValueError) as exc:
        raise HTTPException(503,str(exc))

def get_report(confidence,portfolio_value,model):
    try:
        return dashboard(confidence,portfolio_value,model)
    except FileNotFoundError as exc:
        raise HTTPException(503,str(exc))
    except ValueError as exc:
        raise HTTPException(400,str(exc))

@app.get("/dashboard")
def get_dashboard(confidence:float=.99,portfolio_value:float=Query(1e6,gt=0,le=1e10),model:str="GARCH"):
    return get_report(confidence,portfolio_value,model)

@app.post("/ask")
def ask_risk(request:AskRequest):
    report=get_report(request.confidence,request.portfolio_value,request.model)
    context=assistant_context(report)
    try:
        answer=ask(request.question,context)
    except AssistantUnavailable as exc:
        raise HTTPException(503,str(exc))
    except Exception:
        logging.exception("LLM request failed")
        raise HTTPException(502,"AI provider request failed. Check API key, billing, model name and connectivity.")
    return {"answer":answer,"model":request.model,"ai_model":configured_model(),"date":report["selection"]["date"],
            "warning":"AI-generated interpretation; verify against calculated results."}
