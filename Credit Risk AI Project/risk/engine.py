import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.metrics import roc_auc_score,brier_score_loss,mean_absolute_error,mean_squared_error
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve
from xgboost import XGBClassifier,XGBRegressor
from .data import features,validate,FEATURES

SEED=42
SCENARIOS={"Optimistic":(.20,.72,-.05,.96),"Baseline":(.60,1.,0.,1.),"Adverse":(.20,1.65,.10,1.08),"Severe":(0.,2.50,.18,1.15)}
def _pd_models():
    return {"Logistic Regression":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),LogisticRegression(max_iter=600,random_state=SEED)),
            "Random Forest":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),RandomForestClassifier(n_estimators=90,max_depth=8,min_samples_leaf=12,n_jobs=2,random_state=SEED)),
            "XGBoost":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),XGBClassifier(n_estimators=90,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.85,n_jobs=2,random_state=SEED,eval_metric="logloss"))}
def _reg_models():
    return {"Ridge Regression":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),Ridge(alpha=15)),
            "Random Forest":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),RandomForestRegressor(n_estimators=75,max_depth=8,min_samples_leaf=8,n_jobs=2,random_state=SEED)),
            "XGBoost":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),XGBRegressor(n_estimators=90,max_depth=4,learning_rate=.06,n_jobs=2,random_state=SEED))}
def _pd_predict(model,x):
    return np.clip(model.predict_proba(x)[:,1],.000001,.999999)
def _reg_predict(model,x,kind):
    y=model.predict(x)
    return np.clip(y,0,1) if kind=="LGD" else np.clip(y,0,None)
def _pd_stats(y,p):
    auc=float(roc_auc_score(y,p))
    return {"ROC-AUC":auc,"Gini":2*auc-1,"Brier":float(brier_score_loss(y,p))}
def _reg_stats(y,p):
    return {"MAE":float(mean_absolute_error(y,p)),"RMSE":float(np.sqrt(mean_squared_error(y,p)))}
def train(df):
    df,quality=validate(df,True)
    # Exclude already credit-impaired observations from a new-default model.
    df=df[(df.credit_impaired==0)&(df.days_past_due<90)].sort_values("snapshot_date").reset_index(drop=True)
    if len(df)<600: raise ValueError("At least 600 non-impaired historical loans are required.")
    dates=np.sort(df.snapshot_date.unique())
    if len(dates)<3: raise ValueError("At least three distinct historical dates are required.")
    # Hold out latest chronological periods, never split loans with same snapshot date across sets.
    c1=dates[int(len(dates)*.60)]; c2=dates[int(len(dates)*.80)]
    tr=df[df.snapshot_date<c1]; va=df[(df.snapshot_date>=c1)&(df.snapshot_date<c2)]; te=df[df.snapshot_date>=c2]
    if min(len(tr),len(va),len(te))<50 or any(t.default_12m.nunique()<2 for t in (tr,va,te)):
        raise ValueError("Each chronological split must contain defaults and non-defaults.")
    result={"models":{},"selected":{},"metrics":[],"quality":quality,
            "splits":[{"set":n,"loans":len(t),"defaults":int(t.default_12m.sum()),"from":str(t.snapshot_date.min().date()),"to":str(t.snapshot_date.max().date())} for n,t in zip(["Train","Validation","Test"],[tr,va,te])],
            "latest_date":str(df.snapshot_date.max().date())}
    for kind in ("PD","LGD","EAD"):
        a,b,c=(tr,va,te) if kind=="PD" else tuple(t[t.default_12m==1] for t in (tr,va,te))
        if min(len(a),len(b),len(c))<20: raise ValueError(f"Need at least 20 observed defaults in each split for {kind}.")
        target={"PD":"default_12m","LGD":"realized_lgd","EAD":"realized_ead"}[kind]
        candidates=_pd_models() if kind=="PD" else _reg_models()
        records=[]
        for name,model in candidates.items():
            model.fit(features(a),a[target])
            p=_pd_predict(model,features(b)) if kind=="PD" else _reg_predict(model,features(b),kind)
            val=_pd_stats(b[target],p) if kind=="PD" else _reg_stats(b[target],p)
            records.append((name,model,val))
        selected=max(records,key=lambda z:z[2]["ROC-AUC"]) if kind=="PD" else min(records,key=lambda z:z[2]["RMSE"])
        best,model,_=selected
        result["models"][kind]=model; result["selected"][kind]=best
        for name,_,v in records:
            result["metrics"].append({"target":kind,"model":name,"split":"Validation","selected":name==best,**v})
        p=_pd_predict(model,features(c)) if kind=="PD" else _reg_predict(model,features(c),kind)
        test=_pd_stats(c[target],p) if kind=="PD" else _reg_stats(c[target],p)
        result["metrics"].append({"target":kind,"model":best,"split":"Holdout test","selected":True,**test})
        if kind=="PD":
            fpr,tpr,_=roc_curve(c[target],p)
            result["roc"]={"fpr":fpr.tolist(),"tpr":tpr.tolist()}
            observed,estimated=calibration_curve(c[target],p,n_bins=8,strategy="quantile")
            result["calibration"]={"predicted":estimated.tolist(),"observed":observed.tolist()}
            back=pd.DataFrame({"period":c.snapshot_date.dt.to_period("Q").astype(str),"actual":c[target].to_numpy(),"predicted":p}).groupby("period").agg({"actual":"mean","predicted":"mean"})
            result["backtest"]=back.reset_index().to_dict("records")
    result["anomaly"]=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),IsolationForest(n_estimators=90,contamination=.035,random_state=SEED,n_jobs=2)).fit(features(tr))
    return result

def stage_assign(pd12,orig,days,impaired):
    # Demonstration SICR trigger, not a mandated IFRS threshold.
    return np.where((days>=90)|(impaired==1),3,np.where((days>=30)|((pd12>=2*orig)&((pd12-orig)>=.02)),2,1))
def ecl_scenario(pd12,lgd,ead,stage,years,rate,mult=1.,shift=0.,ead_factor=1.,limit=None):
    pd12,lgd,ead,stage,years,rate=map(np.asarray,(pd12,lgd,ead,stage,years,rate))
    hazard=np.clip(pd12*mult,.000001,.999999)
    loss=np.clip(lgd+shift,0,1)
    exposure=np.clip(ead*ead_factor,0,None)
    if limit is not None: exposure=np.minimum(exposure,limit)
    out=np.zeros(len(pd12)); horizon=np.where(stage==1,1,years)
    for t in range(1,int(np.max(horizon))+1):
        marginal=(1-hazard)**(t-1)*hazard
        balance=np.maximum(0,1-(t-1)/years)*exposure
        out+=np.where((horizon>=t)&(stage!=3),marginal*loss*balance/(1+rate)**t,0)
    # Credit-impaired exposures: simplified single-period recovery shortfall.
    out=np.where(stage==3,loss*exposure/(1+rate),out)
    return out

def score(bundle,df):
    df,quality=validate(df)
    x=features(df)
    pd12=_pd_predict(bundle["models"]["PD"],x)
    lgd=_reg_predict(bundle["models"]["LGD"],x,"LGD")
    ead=np.minimum(_reg_predict(bundle["models"]["EAD"],x,"EAD"),df.credit_limit.to_numpy())
    # Stage-3 currently credit-impaired: assume current drawn exposure is the EAD floor.
    stage=stage_assign(pd12,df.origination_pd.to_numpy(),df.days_past_due.to_numpy(),df.credit_impaired.to_numpy())
    ead=np.where(stage==3,np.maximum(ead,df.outstanding_balance.to_numpy()),ead)
    pd12=np.where(stage==3,1.,pd12)
    out=df[["loan_id","segment","outstanding_balance","snapshot_date"]].copy()
    out["PD"]=pd12;out["LGD"]=lgd;out["EAD"]=ead;out["Stage"]=stage
    out["anomaly_score"]=-bundle["anomaly"].decision_function(x)
    out["anomaly"]=bundle["anomaly"].predict(x)==-1
    out["data_gap"]=df[["annual_income","monthly_debt_payment","collateral_value","credit_score"]].isna().any(axis=1)
    for name,(w,m,s,f) in SCENARIOS.items():
        out["ECL_"+name]=ecl_scenario(pd12,lgd,ead,stage,df.remaining_years,df.effective_rate,m,s,f,df.credit_limit)
    out["ECL"]=sum(SCENARIOS[n][0]*out["ECL_"+n] for n in SCENARIOS)
    out["ecl_rate"]=np.divide(out.ECL,out.outstanding_balance,out=np.zeros(len(out)),where=out.outstanding_balance>0)
    out["snapshot_date"]=out.snapshot_date.dt.strftime("%Y-%m-%d")
    return out,quality

def explain(bundle,df,loan_id):
    import shap
    df,_=validate(df)
    ix=df.index[df.loan_id==loan_id]
    if len(ix)!=1: raise ValueError("Loan ID not found.")
    model=bundle["models"]["PD"]
    if int(df.loc[ix[0],"credit_impaired"])==1 or df.loc[ix[0],"days_past_due"]>=90:
        return {"loan_id":loan_id,"note":"Credit-impaired: displayed PD is a 100% staging override; no model explanation is appropriate.","items":[]}
    x=features(df)
    # Model-agnostic SHAP on probability output, small background for an interactive demo.
    bg=x.sample(min(36,len(x)),random_state=SEED)
    explainer=shap.Explainer(lambda a:_pd_predict(model,pd.DataFrame(a,columns=FEATURES)),bg,algorithm="permutation",feature_names=FEATURES)
    values=explainer(x.loc[ix],max_evals=2*len(FEATURES)+1)
    return {"loan_id":loan_id,"base_value":float(np.asarray(values.base_values).reshape(-1)[0]),
            "prediction":float(_pd_predict(model,x.loc[ix])[0]),
            "items":[{"feature":f,"shap":float(v)} for f,v in zip(FEATURES,values.values[0])]}
