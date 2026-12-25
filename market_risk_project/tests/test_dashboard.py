"""Render Streamlit against actual FastAPI routes, using a local in-process test transport."""
from pathlib import Path
import json
import pytest
from fastapi.testclient import TestClient
from riskapp.config import ARTIFACTS
from api import app

def test_streamlit_renders_and_changes_settings(monkeypatch):
    pytest.importorskip("streamlit")
    import requests
    from streamlit.testing.v1 import AppTest
    if not (ARTIFACTS/"metadata.json").exists() or not json.loads((ARTIFACTS/"metadata.json").read_text())["complete"]:
        pytest.skip("Build full artifacts first")
    client=TestClient(app)
    def via_test_api(url,params=None,**kw):
        result=client.get("/"+url.rsplit("/",1)[-1],params=params)
        response=requests.Response()
        response.status_code=result.status_code
        response._content=result.content
        response.url=url
        return response
    monkeypatch.setattr(requests,"get",via_test_api)
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"dashboard.py"),default_timeout=30).run()
    assert not at.exception
    assert len(at.tabs)==4
    assert any(x.label.startswith("Daily VaR") for x in at.metric)
    before=next(x.value for x in at.metric if x.label.startswith("Daily VaR"))
    at.sidebar.number_input[0].set_value(2000000).run()
    assert not at.exception
    after=next(x.value for x in at.metric if x.label.startswith("Daily VaR"))
    assert abs(int(after.replace("€","").replace(",",""))-2*int(before.replace("€","").replace(",","")))<=1
    at.sidebar.selectbox[1].set_value("LSTM").run()
    assert not at.exception
    assert at.sidebar.selectbox[1].value=="LSTM"
