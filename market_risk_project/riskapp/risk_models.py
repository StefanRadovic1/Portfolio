"""Positive losses; all risk metrics expressed as fractions of portfolio value."""
import numpy as np
from scipy.stats import norm, t

def historical_risk(history, confidence):
    losses = np.sort(-np.asarray(history, dtype=float))
    if len(losses) < 2:
        raise ValueError("At least two observations required")
    # Empirical quantile (inverse empirical CDF) and fractional-mass tail mean.
    n = len(losses)
    var = losses[min(n-1, max(0, int(np.ceil(n*confidence-1e-12))-1))]
    tail_mass = (1-confidence)*n
    whole = int(np.floor(tail_mass + 1e-12))
    fractional = max(0., tail_mass-whole)
    tail_sum = losses[-whole:].sum() if whole else 0.
    if fractional > 0:
        tail_sum += fractional*losses[-whole-1]
    return float(var), float(tail_sum/tail_mass)

def normal_risk(sigma, confidence):
    z = norm.ppf(confidence)
    return z*np.asarray(sigma), norm.pdf(z)/(1-confidence)*np.asarray(sigma)

def student_risk(sigma, confidence, df=7):
    """Analytic unit-variance Student-t scale, used for forecast-based VaR/ES."""
    q = t.ppf(confidence, df)
    scale = np.sqrt((df-2)/df)
    tail = ((df + q*q)/(df-1))*t.pdf(q, df)/(1-confidence)
    return q*scale*np.asarray(sigma), tail*scale*np.asarray(sigma)

def mc_unit_losses(seed=42, n=20000, df=7):
    rng = np.random.default_rng(seed)
    return -rng.standard_t(df, size=n) * np.sqrt((df-2)/df)

def mc_risk(sigma, confidence, unit_losses):
    # Common random numbers improve comparability across forecast days.
    v,e = historical_risk(-unit_losses, confidence)
    return v*np.asarray(sigma), e*np.asarray(sigma)
