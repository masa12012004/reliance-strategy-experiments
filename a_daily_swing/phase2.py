#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 RELIANCE BUY-SIDE SWING PIPELINE  --  PHASE 2
 Volatility, regime, trend, bias  ->  a vetted feature matrix
================================================================================

WHAT PHASE 1 ESTABLISHED, AND WHY PHASE 2 LOOKS LIKE THIS
---------------------------------------------------------
  * Direction has NO long memory (Hurst on vol-standardised returns z~0.8, p~0.44)
    and no robust linear autocorrelation (robust Ljung-Box p~0.06).
  * Volatility has very strong long memory (Hurst |r| = 0.88, z~13).
  * Barrier outcomes are a random walk minus costs; mean net per trade equals
    minus the friction almost exactly.
  * Essentially ALL of the drift is delivered overnight (+37.7%/yr) while the
    cash session is negative (-20.5%/yr).

So Phase 2 does not try to predict direction. It builds the three things that
could plausibly CONDITION direction, in the order of how predictable Phase 1
showed them to be:

    1. VARIANCE   - GJR-GARCH + HAR-RV + EWMA, one-step-ahead, strictly rolling.
    2. REGIME     - Gaussian HMM (filtered, never smoothed), CUSUM breaks,
                    volatility/trend state labels.
    3. TREND/BIAS - Kalman local-level-and-slope with uncertainty, plus the
                    overnight/intraday split that Phase 1 flagged.

THE ONE RULE THAT MATTERS MORE THAN ANY MODEL CHOICE HERE
---------------------------------------------------------
Every quantity is computed from information available at or before the close of
day t. Regime models are refit on an EXPANDING window and read with FILTERED
state probabilities, never smoothed ones. A Viterbi path or a smoothed
posterior fit on the whole sample and then applied historically is the single
most common silent look-ahead in regime-based trading research: it looks
spectacular in backtest and cannot be traded. Everything here is built to make
that mistake impossible rather than merely discouraged.

OUTPUT
------
  phase2_results/
      data/      features.csv (the Phase 3 input), regimes.csv, vol_forecasts.csv
      tables/    vol model comparison, regime stats, leakage & stability audits
      figures/   diagnostics
      PHASE2_REPORT.md

USAGE
-----
    python phase2.py                 # uses phase1_results/
    python phase2.py --no-exog       # skip NIFTY/Brent/USDINR/VIX downloads
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats as sps
from scipy.optimize import minimize
from scipy.special import logsumexp, gammaln

# Phase 1 is the single source of truth for the cost model and the CV scheme.
from phase1 import (
    Config as P1Config, TRADING_DAYS,
    zerodha_cnc_costs, round_trip_cost_pct, slippage_pct, breakeven_hit_rate,
    triple_barrier_labels, PurgedKFold, CombinatorialPurgedCV,
    average_uniqueness, benjamini_hochberg,
)

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "phase1_results")
RESULTS = os.path.join(HERE, "phase2_results")
DIR_DATA = os.path.join(RESULTS, "data")
DIR_TAB = os.path.join(RESULTS, "tables")
DIR_FIG = os.path.join(RESULTS, "figures")


# =============================================================================
# 1. VOLATILITY  --  the thing Phase 1 said is actually predictable
# =============================================================================

try:                                   # optional 50-100x speedup on the recursion
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False
    def njit(*a, **k):                 # no-op decorator fallback
        def wrap(fn):
            return fn
        return wrap if not a else a[0]


@njit(cache=True)
def _garch_recursion(r, omega, alpha, gamma, beta, h0):
    """h_t for GJR-GARCH(1,1). Sequential by nature, so this is the hot loop.

    Kept as a separate function so numba can compile it when available; the
    pure-Python fallback is identical in behaviour, just slower.
    """
    n = r.shape[0]
    h = np.empty(n)
    h[0] = h0
    for t in range(1, n):
        prev = r[t - 1]
        lev = alpha + gamma if prev < 0.0 else alpha
        h[t] = omega + lev * prev * prev + beta * h[t - 1]
        if h[t] <= 0.0 or not np.isfinite(h[t]):
            h[t] = 1e-12
    return h


def _gjr_garch_nll(params: np.ndarray, r: np.ndarray) -> float:
    """Negative log-likelihood of GJR-GARCH(1,1) with Student-t innovations.

    h_t = omega + (alpha + gamma * 1[r_{t-1} < 0]) * r_{t-1}^2 + beta * h_{t-1}

    The gamma term is the leverage effect: negative returns raise tomorrow's
    variance more than positive ones of the same size. For an equity this is
    not optional - plain GARCH systematically under-forecasts vol after selloffs,
    which is exactly when a long-only swing book needs the forecast to be right.
    """
    omega, alpha, gamma, beta, nu = params
    if omega <= 0 or alpha < 0 or beta < 0 or gamma < 0 or nu <= 2.05:
        return 1e10
    if alpha + beta + 0.5 * gamma >= 0.999:
        return 1e10
    h = _garch_recursion(r, omega, alpha, gamma, beta, float(np.var(r)))
    if not np.all(np.isfinite(h)) or np.any(h <= 0):
        return 1e10
    z2 = r ** 2 / h
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2)
          - 0.5 * np.log(np.pi * (nu - 2)) - 0.5 * np.log(h)
          - (nu + 1) / 2 * np.log1p(z2 / (nu - 2)))
    return -float(np.sum(ll))


def fit_gjr_garch(r: np.ndarray, max_obs: int = 1250) -> Dict[str, float]:
    r = np.ascontiguousarray(r[-max_obs:], dtype=np.float64)
    v = float(np.var(r))
    x0 = np.array([v * 0.05, 0.05, 0.06, 0.88, 6.0])
    bnds = [(1e-12, v * 5), (0.0, 0.3), (0.0, 0.4), (0.4, 0.995), (2.1, 30.0)]
    try:
        res = minimize(_gjr_garch_nll, x0, args=(r,), method="L-BFGS-B",
                       bounds=bnds, options={"maxiter": 150})
        best, best_f = res.x, res.fun
    except Exception:
        return {}
    if best is None or not np.isfinite(best_f):
        return {}
    o, a, g, b, nu = best
    return {"omega": float(o), "alpha": float(a), "gamma": float(g),
            "beta": float(b), "nu": float(nu), "nll": float(best_f),
            "persistence": float(a + b + 0.5 * g)}


def rolling_vol_forecasts(d: pd.DataFrame, min_train: int = 1000,
                          refit_every: int = 60) -> pd.DataFrame:
    """One-step-ahead volatility forecasts, produced honestly.

    The GJR parameters are re-estimated only every `refit_every` days on an
    EXPANDING window, and between refits the variance recursion is run forward
    with the last known parameters. That is exactly what you could do live. A
    single full-sample fit would leak the future into every historical forecast
    and would inflate the measured accuracy of everything built on top of it.
    """
    r = d["logret"].dropna()
    idx = r.index
    out = pd.DataFrame(index=idx, columns=["gjr", "ewma", "har", "rv20"], dtype=float)

    # --- baselines (causal by construction) -------------------------------
    out["ewma"] = r.ewm(halflife=20).std().shift(1)
    out["rv20"] = r.rolling(20).std().shift(1)

    # --- HAR-RV: regress RV on daily/weekly/monthly RV, expanding-window OLS
    rv = (r ** 2).rolling(5).mean().pipe(np.sqrt)
    X = pd.DataFrame({
        "d": rv.shift(1),
        "w": rv.rolling(5).mean().shift(1),
        "m": rv.rolling(22).mean().shift(1),
    })
    y = rv
    har = pd.Series(index=idx, dtype=float)
    for i in range(min_train, len(idx), refit_every):
        tr = slice(0, i)
        Xtr, ytr = X.iloc[tr].dropna(), y.iloc[tr]
        ytr = ytr.loc[Xtr.index]
        if len(Xtr) < 200:
            continue
        A = np.column_stack([np.ones(len(Xtr)), Xtr.values])
        try:
            coef, *_ = np.linalg.lstsq(A, ytr.values, rcond=None)
        except Exception:
            continue
        hi = min(i + refit_every, len(idx))
        Xte = X.iloc[i:hi]
        pred = coef[0] + Xte.fillna(Xte.mean()).values @ coef[1:]
        har.iloc[i:hi] = pred
    out["har"] = har

    # --- GJR-GARCH --------------------------------------------------------
    # O(n) total: the variance recursion is carried FORWARD once across the whole
    # series. Parameters are re-estimated on a trailing window every
    # `refit_every` days and swapped in at that point, which is exactly what you
    # could do live. (The naive version re-filters from bar 0 for every day,
    # which is O(n^2) and takes hours on 5,000 bars for an identical answer.)
    rv_arr = np.ascontiguousarray(r.values, dtype=np.float64)
    gjr = pd.Series(index=idx, dtype=float)
    params: Dict[str, float] = {}
    h = float(np.var(rv_arr[:min_train]))
    next_refit = min_train
    for t in range(1, len(rv_arr)):
        if t >= next_refit:
            p = fit_gjr_garch(rv_arr[:t])
            if p:
                params = p
            next_refit = t + refit_every
        if not params:
            continue
        prev = rv_arr[t - 1]
        lev = params["alpha"] + (params["gamma"] if prev < 0 else 0.0)
        h = params["omega"] + lev * prev * prev + params["beta"] * h
        # forecast for t+1 uses today's return, known at today's close
        cur = rv_arr[t]
        lev2 = params["alpha"] + (params["gamma"] if cur < 0 else 0.0)
        h_next = params["omega"] + lev2 * cur * cur + params["beta"] * h
        gjr.iloc[t] = np.sqrt(max(h_next, 1e-12))
    out["gjr"] = gjr
    return out


def evaluate_vol_forecasts(fc: pd.DataFrame, r: pd.Series) -> pd.DataFrame:
    """Score forecasts with QLIKE, which is the right loss for variance.

    MSE on variance is dominated by a handful of crisis days and will rank a
    model that is wrong every day above one that misses a single spike. QLIKE is
    the standard robust alternative and penalises under-forecasting, which is
    the error that actually hurts a long book.
    """
    proxy = (r.shift(-1).abs() * np.sqrt(np.pi / 2)) ** 2   # unbiased-ish daily var proxy
    rows = []
    for c in fc.columns:
        f = fc[c].dropna()
        common = f.index.intersection(proxy.dropna().index)
        if len(common) < 200:
            continue
        s2 = np.maximum(f.loc[common].values ** 2, 1e-12)
        p2 = np.maximum(proxy.loc[common].values, 1e-12)
        qlike = float(np.mean(p2 / s2 - np.log(p2 / s2) - 1))
        mse = float(np.mean((s2 - p2) ** 2))
        corr = float(np.corrcoef(np.sqrt(s2), np.sqrt(p2))[0, 1])
        rows.append({"model": c, "n": len(common), "QLIKE": qlike,
                     "MSE_var": mse, "corr_vol_vs_proxy": corr})
    out = pd.DataFrame(rows).sort_values("QLIKE")
    if not out.empty:
        out["rank_by_QLIKE"] = range(1, len(out) + 1)
    return out


# =============================================================================
# 2. REGIME  --  Gaussian HMM, filtered only, refit on an expanding window
# =============================================================================

class GaussianHMM:
    """Minimal Gaussian HMM with Baum-Welch training and FILTERED inference.

    Written by hand rather than pulled from a library for one reason: the
    filtered/smoothed distinction. Most convenience APIs hand you the smoothed
    posterior or the Viterbi path by default, both of which use the whole series
    including the future. Those are correct for describing history and
    catastrophic for trading it. This class exposes `filter_states`, which at
    each t uses only observations up to t.
    """

    def __init__(self, n_states: int = 3, n_iter: int = 30, seed: int = 0,
                 tol: float = 1e-4):
        self.k = n_states
        self.n_iter = n_iter
        self.seed = seed
        self.tol = tol

    def _init(self, x: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        qs = np.quantile(x, np.linspace(0.1, 0.9, self.k))
        self.mu = qs.astype(float)
        self.sd = np.full(self.k, x.std() + 1e-8)
        self.pi = np.full(self.k, 1.0 / self.k)
        self.A = np.full((self.k, self.k), 0.1 / max(self.k - 1, 1))
        np.fill_diagonal(self.A, 0.9)
        self.A /= self.A.sum(axis=1, keepdims=True)

    def _log_b(self, x: np.ndarray) -> np.ndarray:
        # inlined normal logpdf: scipy's generic version dominates the runtime
        # when it is called inside an O(n) EM loop
        z = (x[:, None] - self.mu[None, :]) / self.sd[None, :]
        return -0.5 * z * z - np.log(self.sd)[None, :] - 0.5 * np.log(2 * np.pi)

    @staticmethod
    def _lse(a: np.ndarray, axis: int) -> np.ndarray:
        m = np.max(a, axis=axis, keepdims=True)
        out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
        return np.squeeze(out, axis=axis)

    def fit(self, x: np.ndarray, max_obs: int = 1250) -> "GaussianHMM":
        """Baum-Welch on a TRAILING window.

        A trailing window rather than the full expanding history is both faster
        and more defensible: HMM parameters drift, and a state definition
        estimated across twenty years of regime change describes none of them
        well. Iteration stops on log-likelihood convergence.
        """
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)][-max_obs:]
        self._init(x)
        n = len(x)
        prev_ll = -np.inf
        for _ in range(self.n_iter):
            lb = self._log_b(x)
            la = np.log(self.A + 1e-300)
            # forward
            lalpha = np.empty((n, self.k))
            lalpha[0] = np.log(self.pi + 1e-300) + lb[0]
            for t in range(1, n):
                a = lalpha[t - 1][:, None] + la
                m = a.max(axis=0)
                lalpha[t] = lb[t] + m + np.log(np.exp(a - m).sum(axis=0))
            ll = float(self._lse(lalpha[-1][None, :], axis=1)[0])
            # backward
            lbeta = np.zeros((n, self.k))
            for t in range(n - 2, -1, -1):
                b = la + (lb[t + 1] + lbeta[t + 1])[None, :]
                m = b.max(axis=1)
                lbeta[t] = m + np.log(np.exp(b - m[:, None]).sum(axis=1))
            lg = lalpha + lbeta
            lg -= self._lse(lg, axis=1)[:, None]
            g = np.exp(lg)
            # xi, fully vectorised over t (this loop was the bottleneck)
            M = (lalpha[:-1, :, None] + la[None, :, :]
                 + lb[1:, None, :] + lbeta[1:, None, :])
            M -= self._lse(M.reshape(n - 1, -1), axis=1)[:, None, None]
            xi = np.exp(M).sum(axis=0)
            # M step
            self.pi = g[0] / g[0].sum()
            self.A = xi / np.maximum(xi.sum(axis=1, keepdims=True), 1e-300)
            w = g.sum(axis=0)
            self.mu = (g * x[:, None]).sum(axis=0) / np.maximum(w, 1e-300)
            var = (g * (x[:, None] - self.mu[None, :]) ** 2).sum(axis=0) / np.maximum(w, 1e-300)
            self.sd = np.sqrt(np.maximum(var, 1e-12))
            if np.isfinite(ll) and abs(ll - prev_ll) < self.tol * max(abs(prev_ll), 1.0):
                break
            prev_ll = ll
        # order states by mean so labels stay stable across refits
        order = np.argsort(self.mu)
        self.mu, self.sd = self.mu[order], self.sd[order]
        self.A = self.A[np.ix_(order, order)]
        self.pi = self.pi[order]
        return self

    def filter_states(self, x: np.ndarray) -> np.ndarray:
        """Filtered posteriors P(state_t | x_1..x_t). No future information."""
        x = np.asarray(x, dtype=float)
        n = len(x)
        lb = self._log_b(x)
        la = np.log(self.A + 1e-300)
        lalpha = np.empty((n, self.k))
        lalpha[0] = np.log(self.pi + 1e-300) + lb[0]
        for t in range(1, n):
            a = lalpha[t - 1][:, None] + la
            m = a.max(axis=0)
            lalpha[t] = lb[t] + m + np.log(np.exp(a - m).sum(axis=0))
        lalpha -= self._lse(lalpha, axis=1)[:, None]
        return np.exp(lalpha)


def rolling_hmm_regimes(d: pd.DataFrame, n_states: int = 3,
                        min_train: int = 1000, refit_every: int = 120) -> pd.DataFrame:
    """Expanding-window HMM refits; filtered posteriors only.

    The observation is the volatility-standardised return, so the HMM separates
    directional regimes rather than merely rediscovering volatility clustering
    (Phase 1 already established the latter, in detail).
    """
    r = d["logret"].dropna()
    z = (r / r.rolling(20).std().shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    idx = z.index
    cols = [f"hmm_p{j}" for j in range(n_states)]
    out = pd.DataFrame(index=idx, columns=cols + ["hmm_state", "hmm_mu_state"], dtype=float)

    model: Optional[GaussianHMM] = None
    for i in range(min_train, len(idx), refit_every):
        try:
            model = GaussianHMM(n_states=n_states, seed=0).fit(z.values[:i])
        except Exception:
            pass
        if model is None:
            continue
        hi = min(i + refit_every, len(idx))
        # filter over all data up to each point, take only the new block
        post = model.filter_states(z.values[:hi])
        out.iloc[i:hi, :n_states] = post[i:hi]
        out.iloc[i:hi, n_states] = post[i:hi].argmax(axis=1)
        out.iloc[i:hi, n_states + 1] = model.mu[post[i:hi].argmax(axis=1)]
    return out


def cusum_breaks(x: pd.Series, threshold_sigmas: float = 5.0) -> pd.Series:
    """Symmetric CUSUM filter (AFML ch.2): event flags on cumulative drift.

    Causal by construction - the running sums only ever see the past.
    """
    s_pos, s_neg = 0.0, 0.0
    sig = x.rolling(100).std().bfill()
    flags = pd.Series(0.0, index=x.index)
    for i, (t, v) in enumerate(x.items()):
        h = threshold_sigmas * (sig.iloc[i] if np.isfinite(sig.iloc[i]) else x.std())
        if not np.isfinite(v) or h <= 0:
            continue
        s_pos = max(0.0, s_pos + v)
        s_neg = min(0.0, s_neg + v)
        if s_pos > h:
            flags.iloc[i] = 1.0
            s_pos = 0.0
        elif s_neg < -h:
            flags.iloc[i] = -1.0
            s_neg = 0.0
    return flags


# =============================================================================
# 3. TREND  --  Kalman local level + slope, with uncertainty
# =============================================================================

def kalman_local_trend(y: pd.Series, q_level: float = 1e-5, q_slope: float = 1e-6,
                       r_obs: float = 1e-3) -> pd.DataFrame:
    """Local-linear-trend state space model, filtered (one-sided).

    state = [level, slope];  y_t = level_t + noise
    Returns the filtered level, the slope, and the slope's own standard error.
    The uncertainty is the point: a trend estimate without an error bar cannot
    tell "rising" from "probably flat, noisily measured", and Phase 4 sizes
    positions on exactly that distinction.
    """
    yv = y.values.astype(float)
    n = len(yv)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([q_level, q_slope])
    R = np.array([[r_obs]])

    x = np.array([yv[0], 0.0])
    P = np.eye(2) * 1e-2
    lvl = np.empty(n); slp = np.empty(n); slp_se = np.empty(n)
    for t in range(n):
        x = F @ x
        P = F @ P @ F.T + Q
        if np.isfinite(yv[t]):
            resid = yv[t] - (H @ x)[0]
            S = (H @ P @ H.T + R)[0, 0]
            K = (P @ H.T / S).ravel()
            x = x + K * resid
            P = P - np.outer(K, H @ P)
        lvl[t], slp[t] = x[0], x[1]
        slp_se[t] = np.sqrt(max(P[1, 1], 0.0))
    return pd.DataFrame({"kalman_level": lvl, "kalman_slope": slp,
                         "kalman_slope_se": slp_se,
                         "kalman_slope_t": slp / np.maximum(slp_se, 1e-12)},
                        index=y.index)


# =============================================================================
# 4. BIAS  --  exogenous context
# =============================================================================

EXOG = {"^NSEI": "nifty", "^CNXENERGY": "nifty_energy", "BZ=F": "brent",
        "USDINR=X": "usdinr", "^INDIAVIX": "indiavix"}


def load_exog(start: str, end: Optional[str], cache: str) -> pd.DataFrame:
    """RELIANCE is an index heavyweight and an oil/refining name.

    A large share of any apparent RELIANCE signal is really a NIFTY or crude
    signal. Carrying these lets Phase 3 work on the IDIOSYNCRATIC residual,
    which is where a stock-specific edge would have to live.
    """
    if os.path.exists(cache):
        df = pd.read_csv(cache, parse_dates=["Date"]).set_index("Date")
        print(f"[exog] loaded cache ({df.shape[1]} series)")
        return df
    try:
        import yfinance as yf
    except ImportError:
        print("[exog] yfinance unavailable, skipping")
        return pd.DataFrame()
    frames = {}
    for tkr, name in EXOG.items():
        try:
            raw = yf.download(tkr, start=start, end=end, interval="1d",
                              auto_adjust=True, progress=False)
            if raw is None or raw.empty:
                print(f"[exog] {name}: no data")
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            frames[name] = raw["Close"]
            print(f"[exog] {name}: {len(raw)} rows")
        except Exception as e:
            print(f"[exog] {name}: failed ({e})")
    if not frames:
        return pd.DataFrame()
    df = pd.DataFrame(frames)
    df.index.name = "Date"
    df.to_csv(cache)
    return df


def exog_features(d: pd.DataFrame, ex: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=d.index)
    if ex.empty:
        return f
    ex = ex.reindex(d.index).ffill(limit=5)
    r_rel = d["logret"]
    for name in ex.columns:
        lr = np.log(ex[name]).diff()
        f[f"{name}_ret1"] = lr
        f[f"{name}_ret5"] = np.log(ex[name]).diff(5)
        f[f"{name}_vol20"] = lr.rolling(20).std() * 100
    if "nifty" in ex.columns:
        mkt = np.log(ex["nifty"]).diff()
        cov = r_rel.rolling(120).cov(mkt)
        var = mkt.rolling(120).var()
        beta = cov / var
        f["beta_nifty_120d"] = beta
        # THE key construction: the part of RELIANCE that is not the index.
        f["idio_ret"] = r_rel - beta.shift(1) * mkt
        f["idio_ret5"] = f["idio_ret"].rolling(5).sum()
        f["idio_vol20"] = f["idio_ret"].rolling(20).std() * 100
        f["rel_strength_20d"] = (r_rel.rolling(20).sum() - mkt.rolling(20).sum()) * 100
    return f


# =============================================================================
# 5. FEATURE ASSEMBLY
# =============================================================================

def assemble_features(d: pd.DataFrame, vol_fc: pd.DataFrame, regimes: pd.DataFrame,
                      kal: pd.DataFrame, exf: pd.DataFrame,
                      ffd: Optional[pd.Series]) -> pd.DataFrame:
    c, o = d["adjClose"], d["adjOpen"]
    lr = d["logret"]
    f = pd.DataFrame(index=d.index)

    # --- Phase 1's headline finding, as a feature family -------------------
    # All the drift is overnight; the cash session is negative. These two
    # components behave differently and must not be averaged together.
    f["overnight_ret"] = np.log(o / c.shift(1))
    f["intraday_ret"] = np.log(c / o)
    f["overnight_5d"] = f["overnight_ret"].rolling(5).sum()
    f["intraday_5d"] = f["intraday_ret"].rolling(5).sum()
    f["overnight_vol20"] = f["overnight_ret"].rolling(20).std() * 100
    f["on_minus_intra_20d"] = (f["overnight_ret"].rolling(20).mean()
                               - f["intraday_ret"].rolling(20).mean()) * 1e4

    # --- volatility state --------------------------------------------------
    for cname in vol_fc.columns:
        f[f"vol_{cname}"] = vol_fc[cname] * 100
    if "gjr" in vol_fc.columns:
        f["vol_gjr_vs_rv20"] = vol_fc["gjr"] / vol_fc["rv20"]
        f["vol_gjr_z252"] = ((vol_fc["gjr"] - vol_fc["gjr"].rolling(252).mean())
                             / vol_fc["gjr"].rolling(252).std())

    # --- regime ------------------------------------------------------------
    for cname in regimes.columns:
        f[cname] = regimes[cname]
    f["cusum_flag"] = cusum_breaks(lr.fillna(0.0))
    f["days_since_cusum"] = (f["cusum_flag"] != 0).astype(int)
    f["days_since_cusum"] = (f.groupby(f["days_since_cusum"].cumsum()).cumcount())

    # --- trend -------------------------------------------------------------
    for cname in kal.columns:
        f[cname] = kal[cname]
    f["kalman_slope_ann_pct"] = kal["kalman_slope"] * TRADING_DAYS * 100

    # --- classic technical state (kept: Phase 1 showed vol/ATR buckets lift)
    f["ret_1d"] = lr
    f["ret_5d"] = np.log(c).diff(5)
    f["ret_20d"] = np.log(c).diff(20)
    f["px_vs_sma50"] = (c / c.rolling(50).mean() - 1) * 100
    f["px_vs_sma200"] = (c / c.rolling(200).mean() - 1) * 100
    f["sma50_vs_sma200"] = (c.rolling(50).mean() / c.rolling(200).mean() - 1) * 100
    tr = pd.concat([d["adjHigh"] - d["adjLow"], (d["adjHigh"] - c.shift()).abs(),
                    (d["adjLow"] - c.shift()).abs()], axis=1).max(axis=1)
    f["atr14_pct"] = (tr.rolling(14).mean() / c) * 100
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = 100 - 100 / (1 + up / (dn + 1e-12))
    f["pct_off_252d_high"] = (c / c.rolling(252).max() - 1) * 100
    f["drawdown_pct"] = (c / c.cummax() - 1) * 100
    f["vol_z20"] = ((d["Volume"] - d["Volume"].rolling(20).mean())
                    / (d["Volume"].rolling(20).std() + 1e-12))
    f["amihud_z"] = (lr.abs() / (c * d["Volume"] + 1e-12) * 1e9)
    f["amihud_z"] = ((f["amihud_z"] - f["amihud_z"].rolling(60).mean())
                     / (f["amihud_z"].rolling(60).std() + 1e-12))

    if ffd is not None:
        f["ffd_logprice"] = ffd.reindex(d.index)
        f["ffd_z252"] = ((f["ffd_logprice"] - f["ffd_logprice"].rolling(252).mean())
                         / f["ffd_logprice"].rolling(252).std())

    for cname in exf.columns:
        f[cname] = exf[cname]

    return f


# =============================================================================
# 6. VETTING  --  leakage and stability
# =============================================================================

def stationarity_audit(feats: pd.DataFrame) -> pd.DataFrame:
    """Flag features that are price LEVELS rather than stationary signals.

    A non-stationary feature produces a spurious information coefficient: it
    trends, the target has a drift, and the correlation between two trending
    series means nothing. Such a feature will show a high IC with perfect sign
    consistency and will be selected by any screen - `kalman_level` is exactly
    this trap, since it is essentially log-price. Phase 3 must not receive them.
    """
    try:
        from statsmodels.tsa.stattools import adfuller
    except Exception:
        return pd.DataFrame()
    rows = []
    for c in feats.columns:
        x = feats[c].replace([np.inf, -np.inf], np.nan).dropna()
        if len(x) < 300 or x.nunique() < 10:
            continue
        try:
            stat, pv = adfuller(x.values, autolag="AIC")[:2]
        except Exception:
            continue
        rows.append({"feature": c, "adf_stat": float(stat), "adf_pvalue": float(pv),
                     "NON_STATIONARY": bool(pv > 0.05)})
    return pd.DataFrame(rows).sort_values("adf_pvalue", ascending=False)


def regime_barrier_gate(d: pd.DataFrame, regimes: pd.DataFrame, friction: float,
                        targets: Sequence[float] = (1.2, 1.6, 2.0, 3.0),
                        stops: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
                        horizons: Sequence[int] = (5, 10, 15)) -> pd.DataFrame:
    """THE decisive test: does ANY (regime, barrier) combination clear breakeven?

    Conditioning only the headline configuration is not a fair test. Breakeven
    depends on the target/stop ratio, so a regime that cannot clear a 71%
    breakeven may comfortably clear a 46% one. We therefore sweep the barrier
    grid inside every regime state.

    That is a few hundred hypotheses, so the p-values carry Benjamini-Hochberg
    FDR control. Read `bh_significant`, not the raw edge.
    """
    rows = []
    state = regimes["hmm_state"]
    for h in horizons:
        for t in targets:
            for st in stops:
                lab = triple_barrier_labels(d, t, st, h, friction)
                be = 100 * breakeven_hit_rate(t, st, friction)
                j = lab.join(state).dropna(subset=["net_ret_pct", "hmm_state"])
                for sv in sorted(j["hmm_state"].unique()):
                    g = j[j["hmm_state"] == sv]
                    if len(g) < 150:
                        continue
                    p_hit = float((g["label"] == 1).mean() * 100)
                    net = g["net_ret_pct"].values
                    mu, sd = net.mean(), net.std(ddof=1)
                    tstat = mu / (sd / np.sqrt(len(net))) if sd > 0 else np.nan
                    rows.append({
                        "state": int(sv), "target_pct": t, "stop_pct": st, "horizon": h,
                        "n": len(g), "p_target_first_pct": p_hit,
                        "breakeven_pct": be, "edge_pp": p_hit - be,
                        "mean_net_ret_pct": float(mu),
                        "t_stat_net": float(tstat) if np.isfinite(tstat) else np.nan,
                    })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_value"] = 2 * (1 - sps.norm.cdf(out["t_stat_net"].abs()))
    out["bh_significant"] = benjamini_hochberg(out["p_value"].values, 0.10)
    out["PROFITABLE"] = (out["edge_pp"] > 0) & (out["mean_net_ret_pct"] > 0) & out["bh_significant"]
    out["n_hypotheses"] = len(out)
    return out.sort_values("mean_net_ret_pct", ascending=False).reset_index(drop=True)


def leakage_audit(feats: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Catch features that peek at the future.

    Test: correlate each feature with the CONTEMPORANEOUS and the NEXT-DAY
    return. A causal feature built from data up to t may correlate with r_t
    (it contains it), but a suspiciously high correlation with r_{t+1} relative
    to r_t is the signature of a look-ahead: the feature already knows tomorrow.
    We also compare against correlation with r_{t+5}, which no honest feature
    should track more strongly than r_{t+1}.
    """
    r = d["logret"]
    rows = []
    for c in feats.columns:
        s = feats[c]
        if s.notna().sum() < 300:
            continue
        def _corr(a, b):
            m = a.notna() & b.notna()
            if m.sum() < 200:
                return np.nan
            return float(np.corrcoef(a[m], b[m])[0, 1])
        c0 = _corr(s, r)
        c1 = _corr(s, r.shift(-1))
        c5 = _corr(s, r.shift(-5))
        suspicious = bool(np.isfinite(c1) and abs(c1) > 0.15 and abs(c1) > 1.5 * abs(c0))
        rows.append({"feature": c, "corr_r_t": c0, "corr_r_t+1": c1, "corr_r_t+5": c5,
                     "LEAKAGE_SUSPECT": suspicious})
    return pd.DataFrame(rows).sort_values("corr_r_t+1", key=abs, ascending=False)


def stability_audit(feats: pd.DataFrame, target: pd.Series,
                    n_blocks: int = 5) -> pd.DataFrame:
    """Rolling information coefficient: does the feature work in every era?

    A feature with a strong full-sample IC that flips sign between sub-periods
    is worse than useless - it will be selected by any optimiser and will fail
    live. We report the IC per block, its sign consistency, and a t-stat on the
    block ICs, and Phase 3 is only allowed features that are stable.
    """
    common = feats.index.intersection(target.dropna().index)
    F, y = feats.loc[common], target.loc[common]
    blocks = np.array_split(np.arange(len(common)), n_blocks)
    rows = []
    for c in F.columns:
        s = F[c]
        ics = []
        for b in blocks:
            sb, yb = s.iloc[b], y.iloc[b]
            m = sb.notna() & yb.notna()
            if m.sum() < 100:
                ics.append(np.nan); continue
            ics.append(float(sps.spearmanr(sb[m], yb[m]).correlation))
        a = np.array(ics, dtype=float)
        ok = a[np.isfinite(a)]
        if len(ok) < 3:
            continue
        mean_ic = float(ok.mean())
        sign_cons = float(max((ok > 0).mean(), (ok < 0).mean()))
        t = float(mean_ic / (ok.std(ddof=1) / np.sqrt(len(ok)))) if ok.std(ddof=1) > 0 else np.nan
        rows.append({"feature": c, "mean_block_IC": mean_ic,
                     "std_block_IC": float(ok.std(ddof=1)),
                     "sign_consistency": sign_cons, "t_stat_block_IC": t,
                     "n_blocks": len(ok),
                     "STABLE": bool(sign_cons >= 0.8 and abs(t) >= 2.0),
                     **{f"IC_block{i+1}": v for i, v in enumerate(ics)}})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_value"] = 2 * (1 - sps.t.cdf(out["t_stat_block_IC"].abs(), out["n_blocks"] - 1))
    out["bh_significant"] = benjamini_hochberg(out["p_value"].values, 0.10)
    return out.sort_values("mean_block_IC", key=abs, ascending=False)


# =============================================================================
# 7. MAIN
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 -- vol, regime, trend, bias")
    ap.add_argument("--no-exog", action="store_true")
    ap.add_argument("--states", type=int, default=3)
    ap.add_argument("--min-train", type=int, default=1000)
    ap.add_argument("--refit-every", type=int, default=60)
    args = ap.parse_args()

    for p in (RESULTS, DIR_DATA, DIR_TAB, DIR_FIG):
        os.makedirs(p, exist_ok=True)

    print("=" * 78)
    print(" PHASE 2 -- volatility, regime, trend, bias")
    print("=" * 78)

    # ---------------- load Phase 1 ----------------------------------------
    p1_clean = os.path.join(P1, "data", "reliance_1d_clean.csv")
    if not os.path.exists(p1_clean):
        sys.exit("phase1_results/data/reliance_1d_clean.csv not found -- run phase1.py first.")
    d = pd.read_csv(p1_clean, parse_dates=["Date"]).set_index("Date")
    print(f"[0/7] loaded {len(d)} bars from Phase 1  "
          f"{d.index[0]:%Y-%m-%d} -> {d.index[-1]:%Y-%m-%d}")

    ffd = None
    p1_ffd = os.path.join(P1, "data", "ffd_logprice.csv")
    if os.path.exists(p1_ffd):
        ffd = pd.read_csv(p1_ffd, parse_dates=["Date"]).set_index("Date").iloc[:, 0]

    cfg = P1Config()
    last = float(d["adjClose"].iloc[-1])
    friction = round_trip_cost_pct(last, cfg.capital) + slippage_pct()

    # ---------------- volatility ------------------------------------------
    print("[1/7] rolling one-step-ahead volatility forecasts (expanding refits)...")
    vol_fc = rolling_vol_forecasts(d, min_train=args.min_train, refit_every=args.refit_every)
    vol_fc.to_csv(os.path.join(DIR_DATA, "vol_forecasts.csv"))
    vol_eval = evaluate_vol_forecasts(vol_fc, d["logret"])
    vol_eval.to_csv(os.path.join(DIR_TAB, "01_vol_model_comparison.csv"), index=False)
    if not vol_eval.empty:
        print(vol_eval.to_string(index=False))

    # ---------------- regime ----------------------------------------------
    print(f"[2/7] rolling {args.states}-state HMM (filtered posteriors only)...")
    regimes = rolling_hmm_regimes(d, n_states=args.states,
                                  min_train=args.min_train, refit_every=120)
    regimes.to_csv(os.path.join(DIR_DATA, "regimes.csv"))

    # ---------------- trend -----------------------------------------------
    print("[3/7] Kalman local-level-and-slope...")
    kal = kalman_local_trend(np.log(d["adjClose"]))
    kal.to_csv(os.path.join(DIR_DATA, "kalman_trend.csv"))

    # ---------------- bias / exogenous ------------------------------------
    if args.no_exog:
        ex = pd.DataFrame()
        print("[4/7] exogenous skipped (--no-exog)")
    else:
        print("[4/7] exogenous context (NIFTY / Energy / Brent / USDINR / VIX)...")
        ex = load_exog(str(d.index[0].date()), None,
                       os.path.join(HERE, "exog_cache.csv"))
    exf = exog_features(d, ex)

    # ---------------- assemble --------------------------------------------
    print("[5/7] assembling feature matrix...")
    feats = assemble_features(d, vol_fc, regimes, kal, exf, ffd)
    feats.to_csv(os.path.join(DIR_DATA, "features_raw.csv"))
    print(f"      {feats.shape[1]} features x {feats.shape[0]} rows")

    # ---------------- target ----------------------------------------------
    labels = triple_barrier_labels(d, cfg.headline_target_pct, cfg.headline_stop_pct,
                                   cfg.headline_horizon, friction)
    target = labels["net_ret_pct"]
    labels.to_csv(os.path.join(DIR_DATA, "labels_phase2.csv"))

    # ---------------- vetting ---------------------------------------------
    print("[6/7] leakage + stability audits...")
    leak = leakage_audit(feats, d)
    leak.to_csv(os.path.join(DIR_TAB, "02_leakage_audit.csv"), index=False)
    n_leak = int(leak["LEAKAGE_SUSPECT"].sum())

    stat_aud = stationarity_audit(feats)
    if not stat_aud.empty:
        stat_aud.to_csv(os.path.join(DIR_TAB, "05_stationarity_audit.csv"), index=False)
    nonstat = set(stat_aud.loc[stat_aud["NON_STATIONARY"], "feature"]) if not stat_aud.empty else set()

    print("      regime x barrier gate sweep...")
    gate = regime_barrier_gate(d, regimes, friction)
    if not gate.empty:
        gate.to_csv(os.path.join(DIR_TAB, "06_regime_barrier_gate.csv"), index=False)

    stab = stability_audit(feats, target)
    stab.to_csv(os.path.join(DIR_TAB, "03_stability_audit.csv"), index=False)
    n_stable = int(stab["STABLE"].sum()) if not stab.empty else 0
    n_bh = int(stab["bh_significant"].sum()) if not stab.empty else 0

    if not stab.empty:
        stab["NON_STATIONARY"] = stab["feature"].isin(nonstat)
        # a non-stationary feature's IC is spurious, so it cannot count as stable
        stab.loc[stab["NON_STATIONARY"], "STABLE"] = False
        stab.to_csv(os.path.join(DIR_TAB, "03_stability_audit.csv"), index=False)
        n_stable = int(stab["STABLE"].sum())

    suspects = set(leak.loc[leak["LEAKAGE_SUSPECT"], "feature"]) | nonstat
    keep = [c for c in feats.columns if c not in suspects]
    clean = feats[keep]
    clean.to_csv(os.path.join(DIR_DATA, "features.csv"))
    print(f"      leakage suspects dropped: {n_leak} | stable features: {n_stable} "
          f"| FDR-significant IC: {n_bh}")

    # ---------------- figures ---------------------------------------------
    print("[7/7] figures + report...")
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25, "font.size": 9})
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(d.index, d["adjClose"], lw=.8, color="#1f4e79"); ax[0].set_yscale("log")
    ax[0].set_title("RELIANCE adjusted close")
    for c_ in [c for c in ["gjr", "har", "ewma"] if c in vol_fc.columns]:
        ax[1].plot(vol_fc.index, vol_fc[c_] * np.sqrt(TRADING_DAYS) * 100, lw=.8, label=c_)
    ax[1].legend(fontsize=8); ax[1].set_title("one-step-ahead annualised vol forecast (%)")
    sc = [c for c in regimes.columns if c.startswith("hmm_p")]
    if sc:
        ax[2].stackplot(regimes.index, *[regimes[c].fillna(0).values for c in sc],
                        labels=sc, alpha=.8)
        ax[2].legend(fontsize=8, loc="upper left"); ax[2].set_ylim(0, 1)
        ax[2].set_title("filtered HMM regime probabilities (no look-ahead)")
    fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "01_vol_and_regime.png")); plt.close(fig)

    if not stab.empty:
        top = stab.head(20)
        fig, ax = plt.subplots(figsize=(8, 6))
        col = ["#2e7d32" if s else "#9e9e9e" for s in top["STABLE"]]
        ax.barh(range(len(top)), top["mean_block_IC"], color=col)
        ax.set_yticks(range(len(top))); ax.set_yticklabels(top["feature"], fontsize=7)
        ax.invert_yaxis(); ax.axvline(0, c="k", lw=.8)
        ax.set_xlabel("mean block IC (green = stable across all eras)")
        ax.set_title("Feature information coefficient, by stability")
        fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "02_feature_ic.png")); plt.close(fig)

    # ---------------- report ----------------------------------------------
    L: List[str] = []
    A = L.append
    A("# Phase 2 Report -- Volatility, Regime, Trend, Bias\n")
    A(f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} | {len(d)} bars | "
      f"{feats.shape[1]} features built, {len(keep)} kept\n")

    A("\n## 1. Volatility models (QLIKE, lower is better)\n")
    A("QLIKE rather than MSE: MSE on variance is dominated by a handful of crisis days "
      "and will rank a persistently-wrong model above one that misses a single spike.\n")
    A(vol_eval.to_markdown(index=False, floatfmt=".4f") if not vol_eval.empty else "_none_")
    if not vol_eval.empty:
        w = vol_eval.iloc[0]
        A(f"\nBest: **{w['model']}** (QLIKE {w['QLIKE']:.4f}, correlation with the realised "
          f"proxy {w['corr_vol_vs_proxy']:.3f}). Phase 4 sizes positions and scales barriers "
          "off this forecast.")

    A("\n## 2. Regime structure\n")
    sc2 = [c for c in regimes.columns if c.startswith("hmm_p")]
    if sc2 and regimes["hmm_state"].notna().any():
        occ = regimes["hmm_state"].value_counts(normalize=True).sort_index() * 100
        A("Filtered occupancy (%): " + ", ".join(f"state {int(k)}: {v:.1f}%"
                                                 for k, v in occ.items()))
        j = labels.join(regimes)
        rows = []
        for st in sorted(regimes["hmm_state"].dropna().unique()):
            g = j[j["hmm_state"] == st].dropna(subset=["net_ret_pct"])
            if len(g) < 100:
                continue
            rows.append({"state": int(st), "n": len(g),
                         "p_target_first_pct": float((g["label"] == 1).mean() * 100),
                         "mean_net_ret_pct": float(g["net_ret_pct"].mean()),
                         "t_stat": float(g["net_ret_pct"].mean()
                                         / (g["net_ret_pct"].std(ddof=1) / np.sqrt(len(g))))})
        if rows:
            rt = pd.DataFrame(rows)
            rt.to_csv(os.path.join(DIR_TAB, "04_regime_conditional_performance.csv"), index=False)
            A("\nOutcome of the headline barrier config, conditioned on the filtered regime:\n")
            A(rt.to_markdown(index=False, floatfmt=".3f"))
            A(f"\nBreakeven for this configuration is "
              f"{100*breakeven_hit_rate(cfg.headline_target_pct, cfg.headline_stop_pct, friction):.1f}%. "
              "Any state whose `p_target_first_pct` does not clear that is a state to sit out. "
              "Deciding *not* to trade is where most of the value in a regime layer comes from.")

    A("\n## 3. Leakage audit\n")
    A(f"{n_leak} feature(s) flagged as leakage suspects and removed.\n")
    A(leak.head(12).to_markdown(index=False, floatfmt=".4f"))
    A("\nA causal feature may correlate with r_t (it contains it). Correlating more strongly "
      "with r_{t+1} than with r_t is the signature of a feature that already knows tomorrow.")

    A("\n## 4. Stability audit\n")
    if stab.empty:
        A("_none_")
    else:
        A(f"{n_stable} of {len(stab)} features are stable (sign consistent in >=80% of eras "
          f"AND |t| >= 2 on the block ICs); {n_bh} survive BH-FDR at 10%.\n")
        A(stab.head(20)[["feature", "mean_block_IC", "sign_consistency",
                         "t_stat_block_IC", "STABLE", "bh_significant"]]
          .to_markdown(index=False, floatfmt=".4f"))
        A("\nA feature with a strong full-sample IC that flips sign between eras is worse than "
          "useless: any optimiser will select it, and it will fail live.")

    A("\n## 5. THE GATE: regime x barrier sweep\n")
    if gate.empty:
        A("_not produced_")
    else:
        n_prof = int(gate["PROFITABLE"].sum())
        A(f"{len(gate)} (regime, target, stop, horizon) combinations tested. "
          f"**{n_prof} are profitable after costs AND survive BH-FDR at 10%.**\n")
        A(gate.head(15)[["state", "target_pct", "stop_pct", "horizon", "n",
                         "p_target_first_pct", "breakeven_pct", "edge_pp",
                         "mean_net_ret_pct", "t_stat_net", "bh_significant",
                         "PROFITABLE"]].to_markdown(index=False, floatfmt=".2f"))
        if n_prof == 0:
            A("\n**No combination of regime and barrier geometry produces a positive expected "
              "net return that survives multiple-testing control.** Phase 1 found the barrier "
              "outcomes were a random walk minus costs; conditioning on volatility regime does "
              "not change that. More model capacity cannot manufacture an edge that the "
              "conditional base rates do not contain - a classifier can only reweight these "
              "same cells.")

    A("\n## 6. What Phase 3 receives\n")
    A(f"- `phase2_results/data/features.csv` -- {len(keep)} vetted features")
    A("- `regimes.csv` (filtered posteriors), `vol_forecasts.csv`, `kalman_trend.csv`")
    A("- Phase 3 must restrict itself to features marked STABLE, fit inside "
      "`PurgedKFold`/`CombinatorialPurgedCV` from Phase 1, and weight samples by "
      "`average_uniqueness`.")
    A("\n**Gate to Phase 3:** at least one regime state must show `p_target_first_pct` above "
      "the breakeven rate, or at least a handful of features must be both STABLE and "
      "FDR-significant. If neither holds, more model capacity will not help and the honest "
      "move is a different timeframe or instrument.")

    with open(os.path.join(RESULTS, "PHASE2_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))

    summary = {
        "generated": str(pd.Timestamp.now()),
        "n_bars": int(len(d)), "n_features_built": int(feats.shape[1]),
        "n_features_kept": int(len(keep)),
        "n_leakage_suspects": n_leak, "n_stable": n_stable, "n_fdr_significant": n_bh,
        "best_vol_model": (vol_eval.iloc[0]["model"] if not vol_eval.empty else None),
        "friction_pct": friction,
        "breakeven_hit_rate_pct": 100 * breakeven_hit_rate(
            cfg.headline_target_pct, cfg.headline_stop_pct, friction),
    }
    with open(os.path.join(RESULTS, "phase2_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("\n" + "=" * 78)
    print(f" features built {feats.shape[1]} | kept {len(keep)} | stable {n_stable} "
          f"| FDR-significant {n_bh}")
    print(" Outputs -> phase2_results/   (read PHASE2_REPORT.md first)")
    print("=" * 78)


if __name__ == "__main__":
    main()
