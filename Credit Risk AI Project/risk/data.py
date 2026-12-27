from pathlib import Path
import numpy as np
import pandas as pd

RAW = ["loan_id","snapshot_date","segment","annual_income","monthly_debt_payment",
       "outstanding_balance","credit_limit","collateral_value","credit_score",
       "days_past_due","remaining_years","effective_rate","origination_pd","credit_impaired"]
TARGETS = ["default_12m","realized_lgd","realized_ead"]
FEATURES = ["annual_income","outstanding_balance","credit_score","days_past_due","remaining_years",
            "effective_rate","debt_service_ratio","loan_to_value","credit_utilization","undrawn_limit",
            "segment_consumer","segment_sme","segment_mortgage"]
NUM = [c for c in RAW if c not in ["loan_id","snapshot_date","segment"]]

def generate(n, historical=True, seed=42):
    rng=np.random.default_rng(seed)
    segment=rng.choice(["Consumer","SME","Mortgage"],n,p=[.46,.30,.24])
    income=np.clip(rng.lognormal(10.8,.55,n),16000,350000)
    balance=np.clip(income*rng.uniform(.12,2.7,n)*np.where(segment=="Mortgage",1.75,1),1500,450000)
    limit=balance+rng.uniform(0,1,n)*balance*.65
    collateral=np.maximum(0,balance*rng.uniform(.1,1.7,n)*np.where(segment=="Mortgage",1.4,.7))
    score=np.clip(rng.normal(660,75,n),300,850).round()
    debt=np.clip(income/12*rng.beta(2.3,4.8,n),20,20000)
    dpd=rng.choice([0,5,15,30,45,60,95,120],n,p=[.70,.07,.06,.07,.035,.025,.025,.015])
    years=rng.integers(1,11,n)
    rate=rng.uniform(.025,.12,n)
    impaired=(dpd>=90).astype(int)
    logit=-3.0+(650-score)/79+3.0*(debt/(income/12)-.30)+.025*dpd+np.where(segment=="SME",.35,0)
    pd_true=1/(1+np.exp(-logit))
    orig=np.clip(pd_true*rng.lognormal(-.12,.40,n)*np.where(dpd>=30,.50,1),.003,.75)
    if historical:
        dates=pd.Timestamp("2018-01-01")+pd.to_timedelta(rng.integers(0,2191,n),unit="D")
    else:
        dates=pd.to_datetime(np.repeat("2025-12-31",n))
    df=pd.DataFrame(dict(loan_id=[f"{'H' if historical else 'P'}-{i+1:06}" for i in range(n)],
        snapshot_date=dates,segment=segment,annual_income=income,monthly_debt_payment=debt,
        outstanding_balance=balance,credit_limit=limit,collateral_value=collateral,credit_score=score,
        days_past_due=dpd,remaining_years=years,effective_rate=rate,origination_pd=orig,credit_impaired=impaired))
    if historical:
        default=rng.binomial(1,np.clip(pd_true,.002,.97))
        lgd=np.clip(.58-.31*np.minimum(collateral/balance,2)+.0014*dpd+rng.normal(0,.1,n),.03,.98)
        ead=np.clip(balance+(limit-balance)*rng.beta(2,3,n)+rng.normal(0,.035,n)*balance,0,limit)
        df["default_12m"]=default
        df["realized_lgd"]=np.where(default==1,lgd,np.nan)
        df["realized_ead"]=np.where(default==1,ead,np.nan)
    for c in ["annual_income","monthly_debt_payment","outstanding_balance","credit_limit","collateral_value","realized_ead"]:
        if c in df: df[c]=df[c].round(2)
    for c in ["effective_rate","origination_pd","realized_lgd"]:
        if c in df: df[c]=df[c].round(6)
    return df.sort_values("snapshot_date").reset_index(drop=True)

def validate(df, historical=False):
    required=RAW+(TARGETS if historical else [])
    missing=[c for c in required if c not in df]
    if missing: raise ValueError("Missing columns: "+", ".join(missing))
    df=df[required].copy()
    initial=len(df); df=df.drop_duplicates()
    if not len(df): raise ValueError("The file is empty.")
    if df.loan_id.isna().any() or df.loan_id.astype(str).str.strip().eq("").any(): raise ValueError("loan_id must be populated.")
    df.loan_id=df.loan_id.astype(str)
    if df.loan_id.duplicated().any(): raise ValueError("Duplicate loan_id values: one observation per loan is required.")
    df.snapshot_date=pd.to_datetime(df.snapshot_date,errors="coerce",utc=True).dt.tz_localize(None)
    if df.snapshot_date.isna().any(): raise ValueError("Invalid snapshot_date.")
    if not df.segment.isin(["Consumer","SME","Mortgage"]).all(): raise ValueError("segment must be Consumer, SME or Mortgage.")
    for c in NUM+(TARGETS if historical else []):
        df[c]=pd.to_numeric(df[c],errors="coerce")
        if np.isinf(df[c]).any(): raise ValueError(f"Infinite values in {c}.")
    essential=["outstanding_balance","credit_limit","days_past_due","remaining_years","effective_rate","origination_pd","credit_impaired"]
    if df[essential].isna().any().any(): raise ValueError("Missing required exposure/staging fields: "+", ".join(df[essential].columns[df[essential].isna().any()]))
    ranges={"annual_income":(1,1e9),"monthly_debt_payment":(0,1e9),"outstanding_balance":(0,1e9),
        "credit_limit":(0,1e9),"collateral_value":(0,1e9),"credit_score":(300,850),
        "days_past_due":(0,3650),"remaining_years":(1,40),"effective_rate":(0,1),
        "origination_pd":(.000001,1),"credit_impaired":(0,1)}
    for c,(lo,hi) in ranges.items():
        if ((df[c].dropna()<lo)|(df[c].dropna()>hi)).any(): raise ValueError(f"{c} outside [{lo}, {hi}].")
    if (df.credit_limit<df.outstanding_balance).any(): raise ValueError("credit_limit cannot be below outstanding_balance.")
    if not df.credit_impaired.isin([0,1]).all(): raise ValueError("credit_impaired must be 0 or 1.")
    if not np.allclose(df.remaining_years,df.remaining_years.round()): raise ValueError("remaining_years must be a whole number.")
    if historical:
        if not df.default_12m.isin([0,1]).all(): raise ValueError("default_12m must be 0 or 1.")
        d=df.default_12m==1
        if df.loc[d,["realized_lgd","realized_ead"]].isna().any().any(): raise ValueError("Default observations require realized_lgd and realized_ead.")
        if not df.loc[d,"realized_lgd"].between(0,1).all() or (df.loc[d,"realized_ead"]<0).any(): raise ValueError("Invalid realized loss or exposure.")
    return df.reset_index(drop=True),{"rows":len(df),"duplicate_rows_removed":initial-len(df),"missing_feature_cells":int(df[NUM].isna().sum().sum())}

def features(df):
    x=pd.DataFrame(index=df.index)
    for c in FEATURES[:6]: x[c]=df[c]
    x["debt_service_ratio"]=df.monthly_debt_payment/(df.annual_income/12)
    x["loan_to_value"]=df.outstanding_balance/df.collateral_value.where(df.collateral_value>0)
    x["credit_utilization"]=df.outstanding_balance/df.credit_limit.where(df.credit_limit>0)
    x["undrawn_limit"]=df.credit_limit-df.outstanding_balance
    for s in ["Consumer","SME","Mortgage"]: x["segment_"+s.lower()]=(df.segment==s).astype(float)
    return x[FEATURES].replace([np.inf,-np.inf],np.nan)

def read_file(file):
    name=getattr(file,"name",str(file)).lower()
    return pd.read_excel(file) if name.endswith(".xlsx") else pd.read_csv(file)

def write_demo(folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    for name,n,h,s in [("Historical_Credit_Data",12000,True,42),("New_Credit_Portfolio",1500,False,314)]:
        df=generate(n,h,s)
        df.to_csv(folder/(name+".csv"),index=False)
        # openpyxl intentionally used in the application for Excel export.
        df.to_excel(folder/(name+".xlsx"),index=False,engine="openpyxl")
