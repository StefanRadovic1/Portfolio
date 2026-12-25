"""VaR coverage and independence tests, robust at zero or all breaches."""
import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2, binomtest

def _log_likelihood(success, failure, p):
    return float(xlogy(success,p) + xlogy(failure,1-p))

def backtest(loss, var, confidence):
    loss, var = np.asarray(loss), np.asarray(var)
    if loss.shape != var.shape or loss.ndim != 1 or len(loss) < 2:
        raise ValueError("Aligned one-dimensional loss and VaR needed")
    if not np.isfinite(loss).all() or not np.isfinite(var).all():
        raise ValueError("Non-finite values")
    hits = (loss > var).astype(int)
    n, x = len(hits), int(hits.sum())
    p = 1-confidence
    ll0 = _log_likelihood(x,n-x,p)
    ll1 = _log_likelihood(x,n-x,x/n)
    lr_uc = max(0., 2*(ll1-ll0))
    n00 = int(((hits[:-1]==0)&(hits[1:]==0)).sum())
    n01 = int(((hits[:-1]==0)&(hits[1:]==1)).sum())
    n10 = int(((hits[:-1]==1)&(hits[1:]==0)).sum())
    n11 = int(((hits[:-1]==1)&(hits[1:]==1)).sum())
    # Independence is not identifiable if either transition row has no observations.
    lr_ind = p_ind = p_cc = None
    if n00+n01 and n10+n11:
        pi = (n01+n11)/(n-1)
        pi0,pi1 = n01/(n00+n01),n11/(n10+n11)
        null = _log_likelihood(n01+n11,n00+n10,pi)
        alt = _log_likelihood(n01,n00,pi0)+_log_likelihood(n11,n10,pi1)
        lr_ind = max(0., 2*(alt-null))
        p_ind = float(chi2.sf(lr_ind,1))
        p_cc = float(chi2.sf(lr_uc+lr_ind,2))
    # Basel illustration uses only the most recent 250 hypothetical losses at 99%.
    last = int(hits[-250:].sum()) if n>=250 and abs(confidence-.99)<1e-9 else None
    zone = None if last is None else ("Green" if last<=4 else "Amber" if last<=9 else "Red")
    return dict(observations=n, exceptions=x, expected=n*p, exception_rate=x/n,
                kupiec_p=float(chi2.sf(lr_uc,1)), independence_p=p_ind,
                christoffersen_p=p_cc, exact_binomial_p=float(binomtest(x,n,p).pvalue),
                last_250_exceptions=last, basel_zone=zone,
                transitions=[n00,n01,n10,n11])

def forecast_metrics(actual, predicted, oracle):
    # Squared daily returns are noisy observable variance proxies.
    actual,predicted,oracle = map(np.asarray,(actual,predicted,oracle))
    error=predicted-actual
    return dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))),
                qlike=float(np.mean(np.log(predicted)+actual/predicted)),
                oracle_rmse=float(np.sqrt(np.mean((predicted-oracle)**2))))
