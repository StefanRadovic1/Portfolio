import numpy as np
from scipy.stats import norm
from riskapp.simulation import simulate
from riskapp.risk_models import historical_risk,normal_risk,student_risk,mc_risk,mc_unit_losses
from riskapp.forecasting import make_features,make_sequences,fit_garch
from riskapp.validation import backtest,forecast_metrics

def test_simulation_reproducible():
    a,b=simulate(500),simulate(500)
    assert a.equals(b)
    assert (a.oracle_variance>0).all()
    assert a.date.is_monotonic_increasing
    assert np.allclose(a.portfolio_return,a[["Equity","Government bond","FX"]].to_numpy()@[.55,.30,.15])
    assert a.notna().all().all()

def test_historical_fractional_tail():
    v,e=historical_risk(-np.array([1,2,3,4]),.625)
    assert v==3
    assert np.isclose(e,(4+.5*3)/1.5)
    assert e>=v

def test_risk_normal_and_student():
    for c in (.95,.975,.99):
        v,e=normal_risk(.01,c)
        assert np.isclose(v,.01*norm.ppf(c))
        assert e>=v
        v,e=student_risk(.01,c)
        assert e>=v>0
    v,e=mc_risk(.01,.99,mc_unit_losses(n=100000))
    av,ae=student_risk(.01,.99)
    assert abs(v-av)<.003 and abs(e-ae)<.003

def test_no_feature_leakage():
    r=np.arange(100,dtype=float)
    b=r.copy(); b[80:]=10000
    a,bf=make_features(r),make_features(b)
    assert np.allclose(a.iloc[80],bf.iloc[80])
    assert np.array_equal(make_sequences(r,[80]),make_sequences(b,[80]))
    assert make_sequences(r,[80])[0,-1,0]==79

def test_garch_no_future_information():
    r=simulate(500).portfolio_return.to_numpy()*100
    a,p=fit_garch(r,300)
    b=r.copy(); b[420:]+=20
    c,q=fit_garch(b,300)
    assert p==q and np.allclose(a[:421],c[:421])
    assert np.all(a>0) and p["alpha"]+p["beta"]<1

def test_backtest_zero_exceptions():
    result=backtest(np.zeros(250),np.ones(250),.99)
    assert result["exceptions"]==0
    assert result["independence_p"] is None
    assert result["basel_zone"]=="Green"
    assert 0<=result["kupiec_p"]<=1

def test_backtest_zones():
    for n,zone in [(4,"Green"),(5,"Amber"),(10,"Red")]:
        losses=np.zeros(250);losses[::10][:n]=2
        ans=backtest(losses,np.ones(250),.99)
        assert ans["last_250_exceptions"]==n and ans["basel_zone"]==zone
        assert 0<=ans["christoffersen_p"]<=1
    assert backtest(np.zeros(250),np.ones(250),.95)["basel_zone"] is None

def test_forecast_metrics():
    result=forecast_metrics([1.,4.],[1.,4.],[1.,4.])
    assert result["rmse"]==result["mae"]==result["oracle_rmse"]==0
