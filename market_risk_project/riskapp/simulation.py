"""Reproducible synthetic daily returns, with heavy tails and volatility clustering."""
import numpy as np
import pandas as pd
from .config import DATA, N_DAYS, SEED, ASSETS, WEIGHTS

def simulate(n=N_DAYS, seed=SEED):
    rng = np.random.default_rng(seed)
    corr = np.array([[1., -.15, .25], [-.15, 1., -.05], [.25, -.05, 1.]])
    long_run = np.array([.013, .0045, .007]) ** 2
    alpha, beta, df = .08, .89, 7
    omega = (1-alpha-beta) * long_run
    w = np.array(WEIGHTS)
    burn = 500
    n_total = n + burn
    z = rng.multivariate_normal(np.zeros(3), corr, n_total)
    z *= np.sqrt((df-2) / rng.chisquare(df, n_total))[:, None]
    h = long_run.copy()
    ret = np.empty((n_total, 3))
    oracle = np.empty(n_total)
    for t in range(n_total):
        sd = np.sqrt(h)
        oracle[t] = (w*sd) @ corr @ (w*sd)
        ret[t] = sd * z[t]
        h = omega + alpha * ret[t]**2 + beta * h
    ret, oracle = ret[burn:], oracle[burn:]
    dates = pd.bdate_range(end="2026-12-18", periods=n)
    frame = pd.DataFrame(ret, columns=ASSETS, index=dates)
    frame["portfolio_return"] = ret @ w
    # This field is ONLY a simulation diagnostic, never an input/target to train models.
    frame["oracle_variance"] = oracle
    frame.index.name = "date"
    return frame.reset_index()

def save_data():
    DATA.mkdir(exist_ok=True)
    frame = simulate()
    frame.to_csv(DATA / "synthetic_market_returns.csv", index=False, float_format="%.12g")
    return frame
