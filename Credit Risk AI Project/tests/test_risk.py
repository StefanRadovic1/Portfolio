from io import BytesIO
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from risk.data import generate,validate,features,FEATURES
from risk.engine import train,score,stage_assign,ecl_scenario,explain,SCENARIOS
from risk.report import export_report
from api import app

@pytest.fixture(scope="module")
def demo():
    h=generate(6000,True,42);p=generate(120,False,314)
    b=train(h)
    s,q=score(b,p)
    return h,p,b,s,q

def test_schema_and_missing():
    data=generate(10,False)
    with pytest.raises(ValueError,match="Missing columns"):validate(data.drop(columns=["credit_score"]))
    data.loc[0,"outstanding_balance"]=np.nan
    with pytest.raises(ValueError,match="Missing required"):validate(data)

def test_features():
    d=generate(3,False)
    x=features(d)
    assert list(x)==FEATURES
    assert np.isclose(x.iloc[0].debt_service_ratio,d.iloc[0].monthly_debt_payment/(d.iloc[0].annual_income/12))

def test_staging():
    assert np.array_equal(stage_assign(np.array([.03,.15,.03,.03]),np.array([.03,.04,.03,.03]),np.array([0,0,35,95]),np.zeros(4)),[1,2,2,3])

def test_ecl_known_value():
    arr=lambda x:np.array([x])
    ecl=ecl_scenario(arr(.03),arr(.4),arr(100000),arr(1),arr(5),arr(.05))
    assert np.isclose(ecl[0],1200/1.05)
    assert ecl_scenario(arr(.03),arr(.4),arr(100000),arr(2),arr(5),arr(.05))[0]>ecl[0]

def test_model_bounds_and_stress(demo):
    _,_,b,s,q=demo
    assert len(b["selected"])==3
    assert s.PD.between(0,1).all() and s.LGD.between(0,1).all() and (s.EAD>=0).all()
    assert (s.ECL>=0).all()
    assert np.allclose(s.ECL,.2*s.ECL_Optimistic+.6*s.ECL_Baseline+.2*s.ECL_Adverse)
    assert (s.ECL_Severe+1e-8>=s.ECL_Adverse).all()
    assert len(b["backtest"])>0
    assert b["splits"][0]["to"]<b["splits"][1]["from"]<b["splits"][2]["from"]

def test_shap_additivity(demo):
    _,p,b,s,_=demo
    loan=s[s.Stage!=3].iloc[0].loan_id
    ex=explain(b,p,loan)
    assert len(ex["items"])==len(FEATURES)
    assert np.isclose(ex["base_value"]+sum(v["shap"] for v in ex["items"]),ex["prediction"],atol=1e-5)

def test_excel_export(demo):
    _,_,b,s,_=demo
    wb=load_workbook(BytesIO(export_report(s,b["metrics"])),data_only=True)
    assert wb["Portfolio"].max_row==len(s)+1
    assert abs(wb["Risk Summary"]["B6"].value-s.ECL.sum())<1e-6
    assert "Stress Testing" in wb.sheetnames

def test_api_end_to_end(demo):
    h,p,_,_,_=demo
    rec=lambda d:json.loads(d.to_json(orient="records",date_format="iso"))
    with TestClient(app) as client:
        assert client.get("/health").json()=={"status":"ok"}
        out=client.post("/run",json={"historical":rec(h),"portfolio":rec(p),"retrain":True})
        assert out.status_code==200,out.text[:500]
        r=out.json()
        assert len(r["portfolio"])==len(p)
        assert len(r["default_explanation"]["items"])==len(FEATURES)
        reuse=client.post("/run",json={"portfolio":rec(p),"retrain":False,"session_id":r["session_id"]})
        assert reuse.status_code==200
        pd.testing.assert_frame_equal(pd.DataFrame(reuse.json()["portfolio"]),pd.DataFrame(r["portfolio"]),check_exact=False,rtol=1e-8,atol=1e-7)

def test_rag_retrieval():
    from risk.assistant import load_documents,retrieve
    docs=retrieve("IFRS 9 significant increase credit risk lifetime ECL",load_documents())
    assert docs and any("Stage 2" in d.page_content for d in docs)
