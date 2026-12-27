import json,os
from pathlib import Path
from io import BytesIO
import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from risk.data import read_file
from risk.report import export_report

ROOT=Path(__file__).resolve().parent
API=os.getenv("CREDIT_RISK_API","http://127.0.0.1:8000")
st.set_page_config(page_title="Credit Risk AI",page_icon="▥",layout="wide")
st.markdown("""<style>
.stApp{background:#f3f6fa;color:#142b43}
[data-testid="stSidebar"]{background:#102c49;color:#eaf2ff}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] small,[data-testid="stSidebar"] span{color:#eaf2ff!important}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{background:#214564;border:1px dashed #6594b5}
[data-testid="stSidebar"] button{background:#214564;color:#fff}
[data-testid="stSidebar"] button[kind="primary"]{background:#168b99;color:white}
.block-container{max-width:1500px;padding-top:1.7rem;padding-bottom:2rem}
[data-testid="stMetric"]{background:white;border:1px solid #dce5ee;border-radius:14px;padding:16px 18px;box-shadow:0 2px 6px #122c4710}
[data-testid="stMetricLabel"]{font-size:.83rem;color:#53697f}
[data-testid="stMetricValue"]{font-size:1.8rem;font-weight:650;color:#142b43}
div[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-color:#dce5ee;border-radius:12px}
h1,h2,h3{letter-spacing:-.025em;color:#142b43}
.stTabs [data-baseweb="tab-list"]{gap:12px;background:#e9eff5;padding:5px 7px;border-radius:10px}
.stTabs [data-baseweb="tab"]{padding:10px 15px;font-weight:600}
.stTabs [aria-selected="true"]{background:#fff;border-radius:8px;color:#005d78}
.main-banner{background:linear-gradient(118deg,#112e4b,#215779);color:white;padding:26px 28px;border-radius:15px;margin:0 0 18px;}
.main-banner h1{color:white;margin:0;font-size:2.1rem;padding:0}
.main-banner p{color:#c6e1ed;margin:8px 0 0;font-size:.95rem}
</style>""",unsafe_allow_html=True)

def api_post(path,payload):
    try:
        res=httpx.post(API+path,json=payload,timeout=300,trust_env=False)
        if res.is_error:
            try:message=res.json().get("detail",res.text)
            except Exception:message=res.text
            raise RuntimeError(str(message))
        return res.json()
    except httpx.RequestError as exc:raise RuntimeError("Backend is not running. Start the app using START_WINDOWS.bat.") from exc

def records(df):
    return json.loads(df.to_json(orient="records",date_format="iso"))

def input_data(upload,demo_name,use_demo):
    if upload:return read_file(upload)
    if use_demo:return pd.read_csv(ROOT/"data"/(demo_name+".csv"))
    return None

def chart(fig,height=330):
    fig.update_layout(height=height,margin=dict(l=8,r=9,t=25,b=8),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#fff",font=dict(color="#425b72",size=12),legend_title_text="")
    fig.update_xaxes(showgrid=False);fig.update_yaxes(gridcolor="#e8eef4")
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

def euros(v):return f"€{v:,.0f}"
def compact(v):
    return f"€{v/1e6:,.2f}m" if abs(v)>=1e6 else f"€{v/1e3:,.1f}k" if abs(v)>=1000 else euros(v)

with st.sidebar:
    st.markdown("### ▥  CREDIT RISK AI")
    st.caption("Portfolio analytics workspace")
    st.divider()
    demo=st.checkbox("Use included synthetic demo data",value=True)
    historical=st.file_uploader("Historical credit data",type=["csv","xlsx"],key="history")
    portfolio=st.file_uploader("New credit portfolio",type=["csv","xlsx"],key="portfolio")
    retrain=st.checkbox("Retrain and validate ML models",value=True)
    run=st.button("▶  Run Full Analysis",type="primary",use_container_width=True)
    st.divider()
    for name,label in [("Historical_Credit_Data","Historical data sample"),("New_Credit_Portfolio","Portfolio sample")]:
        f=ROOT/"data"/(name+".xlsx")
        if f.exists():st.download_button(label,f.read_bytes(),file_name=f.name,mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
    st.caption("Local educational demo · EUR · Not for lending decisions")

st.markdown('<div class="main-banner"><h1>Credit Risk Intelligence</h1><p>Portfolio monitoring · IFRS 9 ECL approximation · Machine learning & explainability</p></div>',unsafe_allow_html=True)
if run:
    try:
        h=input_data(historical,"Historical_Credit_Data",demo) if retrain else None
        p=input_data(portfolio,"New_Credit_Portfolio",demo)
        if p is None or (retrain and h is None):raise ValueError("Upload the required data files or enable demo data.")
        with st.spinner("Validating files, engineering features, training candidate models and scoring portfolio…"):
            output=api_post("/run",{"historical":records(h) if h is not None else None,"portfolio":records(p),"retrain":retrain,"session_id":st.session_state.get("session_id")})
        st.session_state["result"]=output;st.session_state["session_id"]=output["session_id"]
        st.session_state["explanation"]=output.get("default_explanation");st.session_state.pop("assistant_answer",None)
        st.success("Analysis completed. Model results and portfolio metrics updated.")
    except Exception as exc:st.error(str(exc))
if "result" not in st.session_state:
    st.subheader("Start your analysis")
    st.write("Use the included historical and portfolio data, or upload your own files using the schema in the README. Click **Run Full Analysis** to train and validate models, score the portfolio and build the dashboard.")
    c=st.columns(3)
    for box,title,desc in zip(c,["01  Train & validate","02  Score & stress","03  Explain & report"],["PD, LGD and EAD models with chronological holdout evaluation.","Risk staging, probability-weighted ECL and scenario losses.","Isolation Forest, SHAP, Excel export and optional RAG assistant."]):
        with box.container(border=True):st.markdown("**"+title+"**");st.write(desc)
    st.stop()
r=st.session_state.result
df=pd.DataFrame(r["portfolio"])
st.caption(f"{len(df):,} loans analyzed  •  Latest portfolio snapshot: {df.snapshot_date.max()}  •  Historical cutoff: {r['latest_date']}")
tab_over,tab_models,tab_stress,tab_loans,tab_explain,tab_ai=st.tabs(["Portfolio overview","ML validation","Stress testing","Loan explorer","Explainable AI","AI assistant"])
with tab_over:
    k=st.columns(5)
    for col,label,val in zip(k,["Outstanding","Expected exposure","Weighted ECL","Average PD","Stage 2 / 3"],[compact(df.outstanding_balance.sum()),compact(df.EAD.sum()),compact(df.ECL.sum()),f"{df.PD.mean():.2%}",f"{(df.Stage>=2).mean():.1%}"]):col.metric(label,val)
    a,b=st.columns([1.15,1])
    with a.container(border=True):
        st.markdown("#### ECL by credit segment")
        g=df.groupby("segment",as_index=False).ECL.sum().sort_values("ECL")
        chart(px.bar(g,x="ECL",y="segment",orientation="h",color_discrete_sequence=["#1b8290"],labels={"ECL":"Expected credit loss (€)","segment":""}))
    with b.container(border=True):
        st.markdown("#### IFRS 9 stage distribution")
        g=df.groupby("Stage",as_index=False).size();g["Stage"]="Stage "+g.Stage.astype(str)
        fig=px.pie(g,names="Stage",values="size",hole=.64,color="Stage",color_discrete_map={"Stage 1":"#248a9b","Stage 2":"#edac51","Stage 3":"#c5525c"})
        fig.add_annotation(text=f"<b>{len(df):,}</b><br>loans",x=.5,y=.5,showarrow=False,font_size=17)
        chart(fig)
    a,b=st.columns(2)
    with a.container(border=True):
        st.markdown("#### PD distribution")
        chart(px.histogram(df,x="PD",nbins=25,color_discrete_sequence=["#355c81"],labels={"PD":"Predicted default probability"}))
    with b.container(border=True):
        st.markdown("#### Exposure and ECL by stage")
        g=df.groupby("Stage",as_index=False).agg(Exposure=("outstanding_balance","sum"),ECL=("ECL","sum"),Loans=("loan_id","size"))
        st.dataframe(g,hide_index=True,use_container_width=True,column_config={"Exposure":st.column_config.NumberColumn(format="€ %.0f"),"ECL":st.column_config.NumberColumn(format="€ %.0f")})
        st.metric("Anomaly flags",int(df.anomaly.sum()))
    st.download_button("Download formatted Excel risk report",export_report(df,r["metrics"]),"Credit_Risk_Report.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
with tab_models:
    st.subheader("Model training & validation")
    for c,(k,v) in zip(st.columns(3),r["selected"].items()):c.metric(k+" selected model",v)
    st.caption("Candidates selected on chronological validation only. Holdout metrics are reported for selected models.")
    st.dataframe(pd.DataFrame(r["splits"]),hide_index=True,use_container_width=True)
    m=pd.DataFrame(r["metrics"])
    choice=st.segmented_control("Model target",["PD","LGD","EAD"],default="PD")
    sub=m[m.target==choice].dropna(axis=1,how="all")
    st.dataframe(sub,hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    with a.container(border=True):
        st.markdown("#### PD ROC curve — holdout")
        fig=go.Figure([go.Scatter(x=r["roc"]["fpr"],y=r["roc"]["tpr"],name="Selected PD model",line=dict(color="#197e91",width=3)),go.Scatter(x=[0,1],y=[0,1],name="Random baseline",line=dict(dash="dash",color="#9eacb9"))])
        fig.update_xaxes(title="False positive rate");fig.update_yaxes(title="True positive rate");chart(fig)
    with b.container(border=True):
        st.markdown("#### Calibration — holdout")
        fig=go.Figure([go.Scatter(x=r["calibration"]["predicted"],y=r["calibration"]["observed"],mode="lines+markers",name="Observed",line=dict(color="#197e91")),go.Scatter(x=[0,1],y=[0,1],name="Perfect calibration",line=dict(dash="dash",color="#9eacb9"))])
        fig.update_xaxes(title="Mean predicted PD");fig.update_yaxes(title="Observed rate");chart(fig)
    st.markdown("#### Quarterly holdout default comparison")
    chart(px.line(pd.DataFrame(r["backtest"]),x="period",y=["actual","predicted"],markers=True,color_discrete_sequence=["#c5525c","#197e91"],labels={"value":"Default rate","period":"Cohort"}))
    st.caption("Historical validation on synthetic/demo cohorts is not a live bank backtest.")
with tab_stress:
    st.subheader("Scenario analysis")
    names=["Optimistic","Baseline","Adverse","Severe"]
    sums=[df["ECL_"+n].sum() for n in names]
    s=pd.DataFrame({"Scenario":names,"ECL":sums,"Weight":[.2,.6,.2,0.],"PD multiplier":[.72,1.,1.65,2.5],"LGD shift":[-.05,0,.10,.18],"EAD factor":[.96,1.,1.08,1.15]})
    k=st.columns(3);k[0].metric("Weighted ECL",compact(df.ECL.sum()));k[1].metric("Adverse vs baseline",f"{sums[2]/sums[1]-1:+.1%}" if sums[1] else "N/A");k[2].metric("Severe ECL",compact(sums[3]))
    a,b=st.columns([1.1,1])
    with a.container(border=True):
        chart(px.bar(s,x="Scenario",y="ECL",color="Scenario",color_discrete_map={"Optimistic":"#49a8a2","Baseline":"#355c81","Adverse":"#efab56","Severe":"#c5525c"},labels={"ECL":"Expected credit loss (€)"}))
    with b.container(border=True):
        st.markdown("#### Scenario assumptions")
        st.dataframe(s,hide_index=True,use_container_width=True)
        st.caption("Illustrative shocks, not calibrated macro forecasts. Severe is a separate stress test, excluded from weighted ECL.")
    stages=df.groupby("Stage")[["ECL_"+n for n in names]].sum().reset_index().melt("Stage",var_name="Scenario",value_name="ECL");stages["Scenario"]=stages.Scenario.str.removeprefix("ECL_")
    chart(px.bar(stages,x="Stage",y="ECL",color="Scenario",barmode="group",color_discrete_sequence=["#49a8a2","#355c81","#efab56","#c5525c"]))
with tab_loans:
    st.subheader("Loan-level risk explorer")
    f1,f2,f3=st.columns(3)
    seg=f1.multiselect("Segment",sorted(df.segment.unique()),default=sorted(df.segment.unique()))
    stages=f2.multiselect("Stage",[1,2,3],default=[1,2,3])
    anomalies=f3.checkbox("Anomaly flags only")
    view=df[df.segment.isin(seg)&df.Stage.isin(stages)]
    if anomalies:view=view[view.anomaly]
    query=st.text_input("Find loan ID")
    if query:view=view[view.loan_id.str.contains(query,case=False,regex=False)]
    st.dataframe(view.sort_values("ECL",ascending=False)[["loan_id","segment","Stage","PD","LGD","EAD","ECL","anomaly","data_gap"]],hide_index=True,use_container_width=True,column_config={"PD":st.column_config.NumberColumn(format="percent"),"LGD":st.column_config.NumberColumn(format="percent"),"EAD":st.column_config.NumberColumn(format="€ %.2f"),"ECL":st.column_config.NumberColumn(format="€ %.2f")})
    st.caption(f"{len(view):,} matching loans · anomaly flags are not proof of fraud.")
    st.json({"Historical input":r["quality"],"Portfolio input":r["portfolio_quality"]},expanded=False)
with tab_explain:
    st.subheader("SHAP — explain a loan's PD")
    loans=df.sort_values("ECL",ascending=False).loan_id.tolist()
    initial=(r.get("default_explanation") or {}).get("loan_id")
    loan=st.selectbox("Loan",loans,index=loans.index(initial) if initial in loans else 0,key="loan_"+r["session_id"])
    if st.button("Calculate SHAP explanation"):
        try:
            with st.spinner("Computing SHAP feature contributions…"):
                st.session_state.explanation=api_post("/explain",{"session_id":r["session_id"],"loan_id":loan})
        except Exception as exc:st.error(str(exc))
    exp=st.session_state.get("explanation")
    if exp and exp["loan_id"]==loan:
        if exp.get("note"):st.info(exp["note"])
        else:
            a,b=st.columns(2);a.metric("Background PD",f"{exp['base_value']:.2%}");b.metric("Model PD",f"{exp['prediction']:.2%}")
            x=pd.DataFrame(exp["items"]);x["impact_pp"]=x.shap*100;x=x.loc[x.impact_pp.abs().sort_values().index]
            fig=go.Figure(go.Bar(x=x.impact_pp,y=x.feature,orientation="h",marker_color=["#c5525c" if v>0 else "#248a9b" for v in x.impact_pp]))
            fig.update_xaxes(title="Contribution to PD (percentage points)");chart(fig,430)
    st.caption("SHAP explains model associations, not causality. Credit-impaired PD overrides are not model predictions.")
with tab_ai:
    st.subheader("Credit risk AI assistant")
    st.caption("Optional OpenAI API usage. Only aggregate portfolio metrics and retrieved document excerpts are sent to the model. Do not upload confidential documents without permission.")
    key=st.text_input("OpenAI API key",type="password",value=os.getenv("OPENAI_API_KEY",""))
    model=st.text_input("API model",value=os.getenv("OPENAI_MODEL","gpt-6.2-sol"))
    docs=st.file_uploader("Optional knowledge documents (PDF / TXT / MD)",type=["pdf","txt","md"],accept_multiple_files=True)
    q=st.text_area("Ask about the portfolio or methodology",placeholder="Why is weighted ECL higher in the adverse scenario?")
    if st.button("Ask AI assistant",type="primary"):
        if not q.strip():st.warning("Enter a question.")
        elif not key:st.warning("Enter your own OpenAI API key to enable the live AI assistant.")
        else:
            try:
                from risk.assistant import ask
                data={"loans":len(df),"outstanding_eur":float(df.outstanding_balance.sum()),"ead_eur":float(df.EAD.sum()),"average_pd":float(df.PD.mean()),"weighted_ecl_eur":float(df.ECL.sum()),"scenario_ecl_eur":{n:float(df["ECL_"+n].sum()) for n in ["Optimistic","Baseline","Adverse","Severe"]},"stage_counts":{str(k):int(v) for k,v in df.Stage.value_counts().items()}}
                with st.spinner("Retrieving relevant methodology and asking the model…"):
                    st.session_state.assistant_answer=ask(q,json.dumps(data),key,model,[(f.name,f.getvalue()) for f in docs])
            except Exception as e:st.error("AI request failed: "+str(e))
    if "assistant_answer" in st.session_state:
        answer,sources=st.session_state.assistant_answer
        st.markdown(answer)
        with st.expander("Retrieved sources"):
            for i,src in enumerate(sources,1):st.markdown(f"**[{i}] {src['source']}**");st.write(src["excerpt"])
    with st.expander("Included methodology notes"):
        st.markdown((ROOT/"knowledge"/"methodology.md").read_text(encoding="utf-8"))
