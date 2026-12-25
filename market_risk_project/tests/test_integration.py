import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from riskapp.config import ARTIFACTS,CONFIDENCES
from riskapp.service import load_artifacts,assistant_context
from api import app
import api

@pytest.fixture(scope="module")
def client():
    if not (ARTIFACTS/"metadata.json").exists():
        pytest.skip("Build artifacts first: python -m riskapp.pipeline")
    if not json.loads((ARTIFACTS/"metadata.json").read_text())["complete"]:
        pytest.skip("Full LSTM artifacts required")
    return TestClient(app)

def test_full_artifacts(client):
    frame,meta=load_artifacts()
    assert meta["complete"]
    assert len(frame)==600
    assert meta["train_end"]<meta["validation_start"]<=meta["validation_end"]<meta["test_start"]
    assert frame.date.is_unique
    assert np.isfinite(frame.select_dtypes("number").to_numpy()).all()
    for m in meta["models"]:
        for c in CONFIDENCES:
            t=str(round(c*1000))
            assert (frame[f"{m}_es_{t}"]>=frame[f"{m}_var_{t}"]-1e-10).all()
    assert set(meta["forecast_scores"])=={"GARCH","Random Forest","LSTM"}

def test_api_dashboard_response(client):
    assert client.get("/health").status_code==200
    a=client.get("/dashboard",params={"confidence":0.99,"portfolio_value":1e6,"model":"GARCH"})
    b=client.get("/dashboard",params={"confidence":0.99,"portfolio_value":2e6,"model":"GARCH"})
    assert a.status_code==b.status_code==200
    ra,rb=a.json(),b.json()
    assert len(ra["risk_table"])==6
    assert np.isclose(rb["latest"]["var"],2*ra["latest"]["var"])
    assert len(ra["forecast_series"])==600
    assert len(ra["backtest_series"])==600
    assert sum(x["count"] for x in ra["mc_histogram"])==20000
    assert client.get("/dashboard",params={"confidence":.90}).status_code==400
    assert client.get("/dashboard",params={"model":"unknown"}).status_code==400
    assert client.get("/dashboard",params={"portfolio_value":-1}).status_code==422

def test_ai_api_grounding(client,monkeypatch):
    def fake_ask(question,context):
        assert question=="Explain VaR"
        assert context["synthetic"] is True
        assert context["selection"]["model"]=="LSTM"
        assert context["latest"]["var"]>0
        assert "risk_table" in context and "definitions" in context
        return "Mocked model response from calculated context"
    monkeypatch.setattr(api,"ask",fake_ask)
    response=client.post("/ask",json={"question":"Explain VaR","model":"LSTM"})
    assert response.status_code==200
    assert response.json()["answer"].startswith("Mocked")
    assert client.post("/ask",json={"question":""}).status_code==422

def test_no_api_key_message(client,monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    response=client.post("/ask",json={"question":"Explain VaR"})
    assert response.status_code==503
    assert "OPENAI_API_KEY" in response.json()["detail"]

def test_langchain_prompt():
    # Exercise actual LangChain chain with a deterministic fake chat model; no billable call.
    pytest.importorskip("langchain_core")
    from langchain_core.runnables import RunnableLambda
    from langchain_core.messages import AIMessage
    from riskapp.ai_assistant import ask
    def fake_model(prompt):
        messages=prompt.to_messages()
        assert "Never invent metrics" in messages[0].content
        assert '"var": 123' in messages[1].content
        assert "Explain VaR" in messages[1].content
        return AIMessage(content="VaR is 123 in the supplied context.")
    assert ask("Explain VaR",{"var":123},RunnableLambda(fake_model))=="VaR is 123 in the supplied context."

def test_sol_responses_http_request(monkeypatch):
    """Test true LangChain/SDK serialization and parsing with an offline HTTP transport."""
    import asyncio
    import langchain_openai
    from langchain_openai._compat import httpx as sdk_httpx
    from riskapp.ai_assistant import ask, DEFAULT_MODEL
    monkeypatch.delenv("OPENAI_MODEL",raising=False)
    monkeypatch.setenv("OPENAI_API_KEY","offline-test-placeholder")
    original_chat=langchain_openai.ChatOpenAI
    calls=[]
    def fake_response(request):
        calls.append(request)
        assert request.url.path.endswith("/responses")
        incoming=json.loads(request.content)
        assert incoming["model"]==DEFAULT_MODEL=="gpt-6.2-sol"
        assert incoming["reasoning"]=={"effort":"low"}
        assert incoming["max_output_tokens"]==2400
        assert incoming["store"] is False
        assert not ({"temperature","top_p","logprobs","top_logprobs"} & incoming.keys())
        assert incoming["input"][0]["role"]=="developer"
        assert "Never invent metrics" in incoming["input"][0]["content"]
        assert '"var": 123' in incoming["input"][1]["content"]
        return sdk_httpx.Response(200,json={
            "id":"resp_offline_test","object":"response","created_at":0,
            "model":"gpt-6.2-sol","status":"completed","error":None,
            "incomplete_details":None,"instructions":None,"metadata":{},
            "output":[{"type":"message","id":"msg_offline_test","role":"assistant",
                       "status":"completed","content":[{"type":"output_text","text":"VaR is 123 in the supplied context.","annotations":[]}]}],
            "parallel_tool_calls":False,"tool_choice":"auto","tools":[],
            "usage":{"input_tokens":100,"output_tokens":12,"total_tokens":112,
                     "input_tokens_details":{"cached_tokens":0},
                     "output_tokens_details":{"reasoning_tokens":0}}
        })
    transport=sdk_httpx.MockTransport(fake_response)
    with sdk_httpx.Client(transport=transport,trust_env=False) as sync:
        async_client=sdk_httpx.AsyncClient(transport=transport,trust_env=False)
        try:
            def offline_chat(**kwargs):
                return original_chat(**kwargs,http_client=sync,http_async_client=async_client)
            monkeypatch.setattr(langchain_openai,"ChatOpenAI",offline_chat)
            assert ask("Explain VaR",{"var":123})=="VaR is 123 in the supplied context."
            assert len(calls)==1
        finally:
            asyncio.run(async_client.aclose())
