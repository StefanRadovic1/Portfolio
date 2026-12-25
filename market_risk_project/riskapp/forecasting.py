"""One-step-ahead conditional variance forecasts with time-ordered splits."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from .config import SEED, SEQ

FLOOR = 1e-6  # variance in squared percentage points

def garch_filter(r, omega, alpha, beta, initial):
    h = np.empty(len(r)+1)
    h[0] = initial
    for i,val in enumerate(r):
        h[i+1] = omega + alpha*val**2 + beta*h[i]
    return h

def fit_garch(r, train_end):
    """Gaussian quasi-MLE; returns in percent. Parameters fit only on training data."""
    train = r[:train_end]
    initial = max(np.var(train), FLOOR)
    def objective(p):
        h = garch_filter(train,*p,initial)[:-1]
        return .5*np.mean(np.log(h)+train**2/h)
    res = minimize(objective, [initial*.05,.08,.87],
                   method="SLSQP", bounds=[(FLOOR,initial*10),(.00001,.98),(.00001,.998)],
                   constraints=[{"type":"ineq","fun":lambda p:.999-p[1]-p[2]}],
                   options={"maxiter":500,"ftol":1e-10})
    if not res.success:
        raise RuntimeError("GARCH fit failed: "+res.message)
    return garch_filter(r,*res.x,initial)[:-1], dict(zip(("omega","alpha","beta"),map(float,res.x)))

def make_features(r):
    """Row t predicts r[t]^2 using returns through t-1 only."""
    s = pd.Series(r)
    past = s.shift(1)
    features = {f"ret_lag_{lag}":s.shift(lag) for lag in (1,2,3,5,10)}
    features.update({f"variance_{w}":past.pow(2).rolling(w).mean() for w in (5,10,20,30,60)})
    features["mean_20"]=past.rolling(20).mean()
    features["abs_5"]=past.abs().rolling(5).mean()
    return pd.DataFrame(features)

def make_sequences(r, indices, length=SEQ):
    return np.stack([r[i-length:i] for i in indices])[:,:,None]

def fit_lstm(r, train_idx, val_idx, test_idx, epochs=30):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    import copy
    torch.manual_seed(SEED)
    torch.set_num_threads(min(2,torch.get_num_threads()))
    scaler=StandardScaler()
    xtrain=make_sequences(r,train_idx)
    scaler.fit(xtrain.reshape(-1,1))
    def tensors(idx):
        arr=make_sequences(r,idx)
        arr=scaler.transform(arr.reshape(-1,1)).reshape(arr.shape)
        return torch.tensor(arr,dtype=torch.float32),torch.tensor(r[idx]**2,dtype=torch.float32).unsqueeze(1)
    xtr,ytr=tensors(train_idx)
    xv,yv=tensors(val_idx)
    xt,_=tensors(test_idx)
    class VolatilityLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm=nn.LSTM(1,16,batch_first=True)
            self.head=nn.Sequential(nn.Linear(16,1),nn.Softplus())
        def forward(self,x):
            out,_=self.lstm(x)
            return self.head(out[:,-1,:])+FLOOR
    model=VolatilityLSTM()
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    # Gaussian quasi-likelihood (QLIKE up to a target-only constant).
    def loss_fn(pred,y):
        return (torch.log(pred)+y/pred).mean()
    loader=DataLoader(TensorDataset(xtr,ytr),batch_size=64,shuffle=True,
                      generator=torch.Generator().manual_seed(SEED))
    best=float("inf"); best_state=None; stale=0; history=[]
    for epoch in range(epochs):
        model.train()
        for xb,yb in loader:
            opt.zero_grad()
            loss=loss_fn(model(xb),yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl=float(loss_fn(model(xv),yv))
        history.append(vl)
        if vl<best-1e-5:
            best=vl; best_state=copy.deepcopy(model.state_dict()); stale=0
        else:
            stale+=1
            if stale>=6:
                break
    if best_state is None:
        raise RuntimeError("LSTM failed to produce finite validation loss")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds=model(xt).numpy().ravel()
    return np.maximum(preds,FLOOR),dict(epochs_run=len(history),best_validation_qlike=best,
                                         architecture="LSTM(1,16) + linear + softplus",
                                         sequence_length=SEQ)

def forecast(r, train_end, val_end, include_lstm=True):
    """Return aligned test indices/predictions. Hyperparameters selected without test data."""
    r=np.asarray(r,dtype=float)*100 # percentage points
    f=make_features(r)
    idx=np.arange(60,len(r))
    train_idx=idx[idx<train_end]; val_idx=idx[(idx>=train_end)&(idx<val_end)]
    test_idx=idx[idx>=val_end]
    target=r**2
    garch,params=fit_garch(r,train_end)
    preds={"GARCH":garch[test_idx]}
    # Select leaf size using validation QLIKE; refit only on original train partition.
    best=None
    for leaf in (10,25,50):
        rf=RandomForestRegressor(n_estimators=100,min_samples_leaf=leaf,
                                 max_features=.8,n_jobs=2,random_state=SEED)
        rf.fit(f.iloc[train_idx],target[train_idx])
        pv=np.maximum(rf.predict(f.iloc[val_idx]),FLOOR)
        score=float(np.mean(np.log(pv)+target[val_idx]/pv))
        if best is None or score<best[0]:
            best=(score,leaf,rf)
    preds["Random Forest"]=np.maximum(best[2].predict(f.iloc[test_idx]),FLOOR)
    info={"garch":params,"rf_min_samples_leaf":best[1],"rf_val_qlike":best[0]}
    if include_lstm:
        preds["LSTM"],info["lstm"]=fit_lstm(r,train_idx,val_idx,test_idx)
    return test_idx,preds,info
