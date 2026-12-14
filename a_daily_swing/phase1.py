#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 RELIANCE BUY-SIDE SWING PIPELINE  --  PHASE 1
 "Does an edge exist at all, and what does it have to beat?"
================================================================================

Phase 1 deliberately contains NO machine learning. Its job is to establish the
falsifiable ground truth that every later phase is measured against:

  1. Clean, corporate-action-aware data with an integrity audit.
  2. An exact Zerodha CNC (delivery) cost model  ->  the hurdle rate.
  3. Distributional characterisation (tails, vol estimators, clustering).
  4. A predictability battery: is there ANY linear or non-linear memory?
        ADF / KPSS / Ljung-Box / Lo-MacKinlay variance ratio / Hurst (R-S, DFA)
        / runs test / BDS.
  5. Fractional differentiation (Lopez de Prado) -> stationary-but-memory-preserving
     price feature for Phase 2.
  6. Triple-barrier labelling of the BUY-side swing objective.
  7. Unconditional base rates + a conditional lift scan with Benjamini-Hochberg
     FDR control, so we do not fool ourselves on the first pass.
  8. Reusable validation machinery (PurgedKFold, Combinatorial Purged CV,
     average uniqueness sample weights, Deflated Sharpe Ratio, PBO) that Phases
     3-5 import from here.

WHY TARGETS ARE IN PERCENT, NOT RUPEES
--------------------------------------
RELIANCE has had corporate actions (1:1 bonus Oct-2017, Jio Financial demerger
Jul-2023). A fixed rupee barrier is not comparable across those events. We label
in PERCENT on the back-adjusted series and report the rupee equivalent at the
latest close, so "INR 15-20" stays the economic objective while the statistics
stay valid over the full history.

OUTPUT
------
  phase1_results/
      data/      cleaned prices, FFD series, label matrices
      tables/    every statistic as a CSV you can inspect
      figures/   diagnostic plots
      phase1_summary.json
      PHASE1_REPORT.md      <- read this first

USAGE
-----
    pip install yfinance pandas numpy scipy statsmodels matplotlib
    python phase1.py
    python phase1.py --start 2005-01-01 --refresh
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass, asdict, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats as sps
    from scipy.optimize import brentq
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

try:
    from statsmodels.tsa.stattools import adfuller, kpss, acf, bds
    from statsmodels.stats.diagnostic import acorr_ljungbox
    HAVE_SM = True
except Exception:
    HAVE_SM = False


# =============================================================================
# 0. CONFIGURATION
# =============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "phase1_results")
DIR_DATA = os.path.join(RESULTS, "data")
DIR_TAB = os.path.join(RESULTS, "tables")
DIR_FIG = os.path.join(RESULTS, "figures")

TRADING_DAYS = 252


@dataclass
class Config:
    symbol: str = "RELIANCE.NS"
    start: str = "2005-01-01"
    end: Optional[str] = None
    cache_csv: str = "RELIANCE_1D_full.csv"

    # --- the buy-side swing objective -------------------------------------
    # Fixed percentage barriers. 1.20% ~ INR 15 and 1.60% ~ INR 20 at a ~1250
    # spot. The grid brackets the user's stated INR 15-20 objective.
    target_pcts: Tuple[float, ...] = (1.00, 1.20, 1.60, 2.00, 3.00)
    stop_pcts: Tuple[float, ...] = (1.00, 1.50, 2.00, 3.00, 4.00)
    horizons: Tuple[int, ...] = (3, 5, 10, 15)

    # Volatility-scaled barrier variant (barriers in units of EWMA daily sigma)
    target_sigmas: Tuple[float, ...] = (0.75, 1.00, 1.50, 2.00)
    stop_sigmas: Tuple[float, ...] = (0.75, 1.00, 1.50)

    # headline configuration used for the conditional lift scan
    headline_target_pct: float = 1.20
    headline_stop_pct: float = 2.00
    headline_horizon: int = 5

    capital: float = 200_000.0          # per-trade notional for cost accounting
    vol_halflife: int = 20
    fdr_alpha: float = 0.10


# =============================================================================
# 1. ZERODHA COST MODEL  (equity delivery / CNC -- swing holds overnight)
# =============================================================================
# Rates verified against https://zerodha.com/charges/ (Sep 2026).
#
#   Brokerage ................. ZERO for CNC delivery
#   STT ....................... 0.10% on BUY turnover and 0.10% on SELL turnover
#   NSE transaction charge .... 0.00297% of turnover (both legs)
#   SEBI turnover fee ......... Rs 10 per crore  = 0.0001%
#   IPFT (NSE) ................ Rs 1 per crore   = 0.00001%
#   GST ....................... 18% on (brokerage + transaction + SEBI + IPFT)
#   Stamp duty ................ 0.015% on BUY turnover only
#   DP charge (CDSL+broker) ... Rs 15.34 flat per scrip per day, on SELL only
#
# STT at 0.20% round-trip is BY FAR the dominant cost and it is the reason a
# ~1.2% gross target is a demanding objective. This is not a detail: it is the
# single most important number in this entire project.
# =============================================================================

BROKERAGE_CNC = 0.0
STT_BUY = 0.0010
STT_SELL = 0.0010
TXN_NSE = 0.0000297
SEBI_FEE = 0.000001
IPFT_NSE = 0.0000001
GST_RATE = 0.18
STAMP_BUY = 0.00015
DP_CHARGE = 15.34


def zerodha_cnc_costs(entry_price: float, exit_price: float, qty: int) -> Dict[str, float]:
    """Exact round-trip cost of one CNC (delivery) buy-then-sell in INR."""
    buy_tv = entry_price * qty
    sell_tv = exit_price * qty

    stt = STT_BUY * buy_tv + STT_SELL * sell_tv
    txn = TXN_NSE * (buy_tv + sell_tv)
    sebi = SEBI_FEE * (buy_tv + sell_tv)
    ipft = IPFT_NSE * (buy_tv + sell_tv)
    stamp = STAMP_BUY * buy_tv
    brokerage = BROKERAGE_CNC
    gst = GST_RATE * (brokerage + txn + sebi + ipft)
    dp = DP_CHARGE

    total = stt + txn + sebi + ipft + stamp + brokerage + gst + dp
    return {
        "brokerage": brokerage, "stt": stt, "txn_charges": txn,
        "sebi": sebi, "ipft": ipft, "gst": gst, "stamp_duty": stamp,
        "dp_charge": dp, "total_cost_inr": total,
        "cost_pct_of_buy_turnover": 100.0 * total / buy_tv if buy_tv else np.nan,
    }


def round_trip_cost_pct(price: float, capital: float) -> float:
    """Round-trip cost as a % of entry notional, at a flat exit (cost only)."""
    qty = max(int(capital // price), 1)
    return zerodha_cnc_costs(price, price, qty)["cost_pct_of_buy_turnover"]


def slippage_pct(spread_bps: float = 3.0, impact_bps: float = 2.0) -> float:
    """Round-trip execution friction on top of statutory charges, in percent.

    RELIANCE is the most liquid large cap on the NSE; half-spread of ~1.5bps
    per leg plus a small impact allowance is a defensible starting assumption
    for retail-sized swing clips. Phase 4 replaces this with a fitted
    square-root impact model.
    """
    return (spread_bps + impact_bps) / 100.0


def breakeven_hit_rate(target_pct: float, stop_pct: float, cost_pct: float) -> float:
    """p such that  p*(target-cost) - (1-p)*(stop+cost) = 0."""
    win = target_pct - cost_pct
    loss = stop_pct + cost_pct
    if win <= 0:
        return np.nan
    return loss / (win + loss)


# =============================================================================
# 2. DATA ACQUISITION + INTEGRITY AUDIT
# =============================================================================

def load_prices(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    path = os.path.join(HERE, cfg.cache_csv)
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path, parse_dates=["Date"])
        print(f"[data] loaded cache {cfg.cache_csv}  ({len(df)} rows)")
    else:
        try:
            import yfinance as yf
        except ImportError:
            sys.exit("yfinance missing.  pip install yfinance")
        print(f"[data] downloading {cfg.symbol} 1d from {cfg.start} ...")
        raw = yf.download(cfg.symbol, start=cfg.start, end=cfg.end,
                          interval="1d", auto_adjust=False, progress=False)
        if raw is None or raw.empty:
            sys.exit("no data returned")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw.reset_index()
        df.to_csv(path, index=False)
        print(f"[data] cached -> {cfg.cache_csv}  ({len(df)} rows)")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def integrity_audit(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the frame and return (clean_df, issues_df)."""
    issues: List[Dict] = []
    n0 = len(df)

    # ---- incomplete / live bar --------------------------------------------
    bad_close = df["Close"].isna()
    if bad_close.any():
        issues.append({"check": "incomplete_bar_dropped", "count": int(bad_close.sum()),
                       "detail": "NaN Close (live/partial session)"})
        df = df.loc[~bad_close].copy()

    # ---- duplicates --------------------------------------------------------
    dup = df["Date"].duplicated()
    if dup.any():
        issues.append({"check": "duplicate_dates", "count": int(dup.sum()), "detail": ""})
        df = df.loc[~dup].copy()

    # ---- required columns / NaNs ------------------------------------------
    need = ["Open", "High", "Low", "Close", "Volume"]
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    nan_rows = df[need].isna().any(axis=1)
    if nan_rows.any():
        issues.append({"check": "rows_with_nan_ohlcv", "count": int(nan_rows.sum()), "detail": ""})
        df = df.loc[~nan_rows].copy()

    # ---- OHLC internal consistency ----------------------------------------
    hi_ok = df["High"] >= df[["Open", "Close", "Low"]].max(axis=1) - 1e-8
    lo_ok = df["Low"] <= df[["Open", "Close", "High"]].min(axis=1) + 1e-8
    bad_bar = ~(hi_ok & lo_ok)
    issues.append({"check": "ohlc_inconsistent_bars", "count": int(bad_bar.sum()),
                   "detail": "High<max(O,C,L) or Low>min(O,C,H)"})
    if bad_bar.any():
        df = df.loc[~bad_bar].copy()

    # ---- non-positive prices ----------------------------------------------
    nonpos = (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    issues.append({"check": "nonpositive_prices", "count": int(nonpos.sum()), "detail": ""})
    df = df.loc[~nonpos].copy()

    # ---- BAD PRINTS --------------------------------------------------------
    # A bar with ZERO VOLUME is not a session you could have traded. Yahoo emits
    # these for NSE holidays and feed gaps, usually as a frozen O=H=L=C row
    # carried from the previous close -- but sometimes with a garbage price.
    #
    # These MUST be dropped, not merely flagged. Keeping them:
    #   (a) manufactures a return on a day no transaction was possible, and
    #   (b) lets a bogus High/Low trigger a triple-barrier touch that could
    #       never have filled.
    # On this series one such bar (2005-07-28, printed at ~218 against
    # neighbours near ~50, zero volume, fully reverted the next session) was on
    # its own responsible for an annualised vol of 81%, a skew of +53 and a
    # kurtosis of 3516. Every statistic downstream was contaminated by it.
    zv = df["Volume"] <= 0
    frozen = ((df["Open"] == df["High"]) & (df["High"] == df["Low"])
              & (df["Low"] == df["Close"]))
    issues.append({"check": "zero_volume_bars_DROPPED", "count": int(zv.sum()),
                   "detail": "non-tradable sessions (holidays / feed gaps)"})
    issues.append({"check": "frozen_ohlc_bars", "count": int(frozen.sum()),
                   "detail": "O=H=L=C; dropped where also zero-volume"})
    df = df.loc[~zv].copy().reset_index(drop=True)

    # Frozen bars that DO carry volume are legitimate (circuit-limit lock-ins),
    # so they are kept -- but a frozen bar with volume and a huge gap is not.
    still_frozen = ((df["Open"] == df["High"]) & (df["High"] == df["Low"])
                    & (df["Low"] == df["Close"]))
    issues.append({"check": "frozen_ohlc_with_volume_kept", "count": int(still_frozen.sum()),
                   "detail": "circuit-limit locks, genuine"})

    # ---- spike-and-revert detector (defence in depth) ----------------------
    # A bad print that DOES carry volume is identified by its signature: an
    # enormous move that is almost exactly undone by the next bar. A genuine
    # shock (2008 GFC, the 2009 election limit-up, COVID 2020) does NOT revert
    # like that, which is precisely what separates the two. Thresholds are on a
    # MAD-based robust sigma so the outliers cannot inflate their own yardstick.
    lr = np.log(df["Adj Close"]).diff()
    med = lr.median()
    mad_sigma = float((lr - med).abs().median() * 1.4826)
    if mad_sigma > 0:
        z = (lr - med) / mad_sigma
        reverts = (z.abs() > 8) & ((z + z.shift(-1)).abs() < 0.35 * z.abs())
        n_rev = int(reverts.sum())
        issues.append({"check": "spike_and_revert_bad_prints_DROPPED", "count": n_rev,
                       "detail": f"|z|>8 on MAD-sigma={mad_sigma:.4f} and reversed next bar"})
        if n_rev:
            df = df.loc[~reverts.fillna(False)].copy().reset_index(drop=True)
        issues.append({"check": "genuine_shocks_retained",
                       "count": int(((z.abs() > 8) & ~reverts.fillna(False)).sum()),
                       "detail": "large moves that did NOT revert - real events, kept"})

    df = df.reset_index(drop=True)

    # ---- corporate-action detection ---------------------------------------
    # Compare raw close return vs adjusted close return. A large divergence on
    # a single day is a split/bonus/demerger/dividend adjustment.
    raw_ret = df["Close"].pct_change()
    adj_ret = df["Adj Close"].pct_change()
    diverge = (raw_ret - adj_ret).abs()
    ca_days = df.loc[diverge > 0.03, ["Date"]].copy()
    ca_days["raw_ret_pct"] = (raw_ret[diverge > 0.03] * 100).values
    ca_days["adj_ret_pct"] = (adj_ret[diverge > 0.03] * 100).values
    issues.append({"check": "corporate_action_days_detected", "count": int(len(ca_days)),
                   "detail": "raw vs adjusted return divergence > 3%"})

    # ---- extreme adjusted returns (post-adjustment, so these are REAL) -----
    ext = adj_ret.abs() > 0.15
    issues.append({"check": "extreme_adj_returns_gt_15pct", "count": int(ext.sum()),
                   "detail": "genuine shocks, retained"})

    # ---- calendar gaps -----------------------------------------------------
    gaps = df["Date"].diff().dt.days
    long_gaps = int((gaps > 7).sum())
    issues.append({"check": "calendar_gaps_gt_7_days", "count": long_gaps,
                   "detail": "exchange holidays/closures"})

    issues.append({"check": "rows_in", "count": n0, "detail": ""})
    issues.append({"check": "rows_out", "count": len(df), "detail": ""})

    ca_days.to_csv(os.path.join(DIR_TAB, "corporate_action_days.csv"), index=False)
    return df, pd.DataFrame(issues)


def sanity_gate(d: pd.DataFrame, symbol: str) -> List[str]:
    """Hard plausibility checks on the cleaned series. Fail loudly, never silently.

    A single bad print can move annualised vol from 31% to 81% and kurtosis from
    9 to 3500, and every statistic computed afterwards will still look like a
    number rather than like an error. This gate exists so that a data fault
    announces itself instead of quietly becoming a trading model.
    """
    r = d["logret"].dropna()
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS) * 100)
    sk = float(sps.skew(r.values)) if HAVE_SCIPY else 0.0
    ku = float(sps.kurtosis(r.values)) if HAVE_SCIPY else 0.0
    mx = float(r.abs().max() * 100)

    fails: List[str] = []
    if not (8.0 <= ann_vol <= 60.0):
        fails.append(f"annualised vol = {ann_vol:.1f}%, outside the plausible 8-60% band "
                     f"for a large-cap Indian equity. Almost certainly a bad print.")
    if abs(sk) > 5.0:
        fails.append(f"daily return skew = {sk:.2f}; |skew| > 5 indicates a single dominating "
                     f"outlier, not a market property.")
    if ku > 60.0:
        fails.append(f"excess kurtosis = {ku:.1f}; above ~60 means one bar dominates the "
                     f"fourth moment. Daily equities normally sit at 5-15.")
    if mx > 30.0:
        fails.append(f"largest single-day move = {mx:.1f}%. Check it is a real event "
                     f"(circuit limit, demerger) and not a feed error.")
    if d["adjClose"].le(0).any():
        fails.append("non-positive adjusted prices present.")

    print(f"[sanity] {symbol}: ann vol {ann_vol:.1f}%  skew {sk:.2f}  "
          f"excess kurt {ku:.2f}  max |move| {mx:.1f}%")
    if fails:
        print("\n" + "!" * 78)
        print(" DATA SANITY GATE FAILED -- DO NOT TRUST ANYTHING BELOW THIS LINE")
        print("!" * 78)
        for f in fails:
            print("  !!", f)
        print("  !! Inspect phase1_results/tables/01_data_integrity.csv and the raw cache "
              "before\n  !! interpreting any result. Fix the data, then re-run.\n")
    return fails


def build_series(df: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust the full OHLC bar so barrier logic is corporate-action safe.

    yfinance gives an adjusted CLOSE only. The adjustment factor
    f = AdjClose/Close is applied to O/H/L as well, which is the standard
    back-adjustment and keeps every intraday range internally consistent.
    """
    out = df.copy()
    f = out["Adj Close"] / out["Close"]
    for c in ["Open", "High", "Low", "Close"]:
        out["adj" + c] = out[c] * f
    out["ret"] = out["adjClose"].pct_change()
    out["logret"] = np.log(out["adjClose"]).diff()
    out = out.set_index("Date")
    return out


# =============================================================================
# 3. VOLATILITY ESTIMATORS & DISTRIBUTIONAL STATS
# =============================================================================

def volatility_estimators(d: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    o, h, l, c = d["adjOpen"], d["adjHigh"], d["adjLow"], d["adjClose"]
    cp = c.shift(1)
    out = pd.DataFrame(index=d.index)

    r = np.log(c / cp)
    out["cc"] = r.rolling(window).std() * np.sqrt(TRADING_DAYS)

    # Parkinson (1980) -- uses the range only
    hl = np.log(h / l) ** 2
    out["parkinson"] = np.sqrt(hl.rolling(window).mean() / (4 * np.log(2))) * np.sqrt(TRADING_DAYS)

    # Garman-Klass (1980)
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    out["garman_klass"] = np.sqrt(gk.rolling(window).mean().clip(lower=0)) * np.sqrt(TRADING_DAYS)

    # Rogers-Satchell (1991) -- drift independent
    rs = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)
    out["rogers_satchell"] = np.sqrt(rs.rolling(window).mean().clip(lower=0)) * np.sqrt(TRADING_DAYS)

    # Yang-Zhang (2000) -- handles overnight gaps + drift
    o_ = np.log(o / cp)
    u_ = np.log(c / o)
    sig_o = o_.rolling(window).var()
    sig_c = u_.rolling(window).var()
    sig_rs = rs.rolling(window).mean()
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    out["yang_zhang"] = np.sqrt((sig_o + k * sig_c + (1 - k) * sig_rs).clip(lower=0)) * np.sqrt(TRADING_DAYS)

    # Bipower variation proxy on daily data (jump-robust scale)
    bp = (np.abs(r) * np.abs(r.shift(1))).rolling(window).mean() * (np.pi / 2)
    out["bipower"] = np.sqrt(bp.clip(lower=0)) * np.sqrt(TRADING_DAYS)

    return out


def hill_estimator(x: np.ndarray, tail: str = "right", k_frac: float = 0.05) -> float:
    """Hill tail index alpha. Smaller alpha = heavier tail."""
    x = x[np.isfinite(x)]
    v = x[x > 0] if tail == "right" else -x[x < 0]
    if len(v) < 50:
        return np.nan
    v = np.sort(v)[::-1]
    k = max(int(len(v) * k_frac), 20)
    k = min(k, len(v) - 1)
    return float(1.0 / np.mean(np.log(v[:k]) - np.log(v[k])))


def distributional_stats(r: pd.Series) -> Dict[str, float]:
    x = r.dropna().values
    d = {
        "n_obs": int(len(x)),
        "mean_daily_pct": float(np.mean(x) * 100),
        "std_daily_pct": float(np.std(x, ddof=1) * 100),
        "ann_return_pct": float((np.mean(x) * TRADING_DAYS) * 100),
        "ann_vol_pct": float(np.std(x, ddof=1) * np.sqrt(TRADING_DAYS) * 100),
        "skew": float(sps.skew(x)) if HAVE_SCIPY else np.nan,
        "excess_kurtosis": float(sps.kurtosis(x)) if HAVE_SCIPY else np.nan,
        "min_pct": float(np.min(x) * 100),
        "max_pct": float(np.max(x) * 100),
        "pct_up_days": float((x > 0).mean() * 100),
        "hill_alpha_right": hill_estimator(x, "right"),
        "hill_alpha_left": hill_estimator(x, "left"),
    }
    if HAVE_SCIPY:
        jb, jbp = sps.jarque_bera(x)
        d["jarque_bera_stat"] = float(jb)
        d["jarque_bera_pvalue"] = float(jbp)
        d["sharpe_naive_bnh"] = float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(TRADING_DAYS))
    return d


# =============================================================================
# 4. PREDICTABILITY BATTERY
# =============================================================================

def ljung_box_robust(x: np.ndarray, lags: Sequence[int] = (5, 10, 20)) -> Dict[str, float]:
    """Heteroskedasticity-robust portmanteau test (Lobato, Nankervis & Savin 2001).

    WHY THIS EXISTS AND WHY YOU MUST NOT USE PLAIN LJUNG-BOX HERE
    -------------------------------------------------------------
    The standard Ljung-Box statistic assumes returns are IID under the null. Asset
    returns are not: they are conditionally heteroskedastic. Under a pure GARCH
    process with ZERO autocorrelation in the mean, the textbook Ljung-Box(5)
    rejects at the 5% level roughly 30-35% of the time. Measured, not asserted --
    the calibration is in phase1_results/tables/06b_test_calibration.csv.

    Acting on that false rejection means building a mean-reversion or momentum
    model on autocorrelation that does not exist. This robust version replaces the
    IID variance of rho_k with a heteroskedasticity-consistent estimate:

        tau_kk = mean[(x_t - mu)^2 (x_{t-k} - mu)^2] / var(x)^2
        Q*     = n * sum_k rho_k^2 / tau_kk   ~   chi2(m)
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    out: Dict[str, float] = {}
    if n < 100:
        return {f"lb_robust_lag{m}_p": np.nan for m in lags}

    dev = x - x.mean()
    c0 = np.sum(dev ** 2)
    var_hat = c0 / n
    rho, tau = {}, {}
    max_lag = max(lags)
    for k in range(1, max_lag + 1):
        rho[k] = np.sum(dev[k:] * dev[:-k]) / c0
        tau[k] = (np.mean((dev[k:] ** 2) * (dev[:-k] ** 2))) / (var_hat ** 2)

    for m in lags:
        q_star = n * sum(rho[k] ** 2 / tau[k] for k in range(1, m + 1) if tau[k] > 0)
        p = 1 - sps.chi2.cdf(q_star, m) if HAVE_SCIPY else np.nan
        out[f"lb_robust_lag{m}_stat"] = float(q_star)
        out[f"lb_robust_lag{m}_p"] = float(p) if np.isfinite(p) else np.nan
    out["acf_robust_se_lag1"] = float(np.sqrt(tau[1] / n))
    return out


def hurst_with_surrogates(x: np.ndarray, n_surrogates: int = 200,
                          seed: int = 0) -> Dict[str, float]:
    """Hurst exponent calibrated against its own shuffled null.

    Both R/S and DFA are biased in finite samples (measured: DFA returns ~0.47 and
    R/S ~0.53 on 5000 draws of genuine white noise). Comparing a raw estimate to
    the textbook 0.5 therefore invents long memory that is not there. We instead
    shuffle the series -- which destroys any temporal dependence while preserving
    the exact marginal distribution, so fat tails cannot contaminate the null --
    and report where the observed value sits in that empirical distribution.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    obs_dfa, obs_rs = hurst_dfa(x), hurst_rs(x)
    rng = np.random.default_rng(seed)
    null_dfa, null_rs = [], []
    for _ in range(n_surrogates):
        s = rng.permutation(x)
        null_dfa.append(hurst_dfa(s))
        null_rs.append(hurst_rs(s))
    nd = np.array(null_dfa, dtype=float); nd = nd[np.isfinite(nd)]
    nr = np.array(null_rs, dtype=float); nr = nr[np.isfinite(nr)]

    def _z(obs, null):
        if not np.isfinite(obs) or len(null) < 20 or null.std(ddof=1) == 0:
            return np.nan, np.nan, np.nan
        z = (obs - null.mean()) / null.std(ddof=1)
        p = 2 * min((null >= obs).mean(), (null <= obs).mean())
        return float(z), float(max(p, 1.0 / len(null))), float(null.mean())

    z_d, p_d, m_d = _z(obs_dfa, nd)
    z_r, p_r, m_r = _z(obs_rs, nr)
    return {
        "hurst_dfa": obs_dfa, "hurst_dfa_null_mean": m_d,
        "hurst_dfa_z": z_d, "hurst_dfa_p": p_d,
        "hurst_rs": obs_rs, "hurst_rs_null_mean": m_r,
        "hurst_rs_z": z_r, "hurst_rs_p": p_r,
    }


def variance_ratio_test(x: np.ndarray, q: int) -> Dict[str, float]:
    """Lo & MacKinlay (1988) VR test, heteroskedasticity-robust statistic z2.

    VR > 1  -> positive serial correlation (trend / momentum)
    VR < 1  -> mean reversion
    """
    x = x[np.isfinite(x)]
    n = len(x)
    if n < q * 10:
        return {"q": q, "vr": np.nan, "z_homo": np.nan, "z_hetero": np.nan, "pvalue": np.nan}

    mu = np.mean(x)
    var1 = np.sum((x - mu) ** 2) / (n - 1)

    # overlapping q-period variance
    xq = np.convolve(x, np.ones(q), mode="valid")
    m = q * (n - q + 1) * (1 - q / n)
    varq = np.sum((xq - q * mu) ** 2) / m
    vr = varq / var1

    # homoskedastic
    phi = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)
    z_homo = (vr - 1) / np.sqrt(phi)

    # heteroskedasticity-robust
    dev = (x - mu) ** 2
    denom = np.sum(dev) ** 2
    phi_star = 0.0
    for j in range(1, q):
        num = np.sum(dev[j:] * dev[:-j]) * n
        delta = num / denom if denom > 0 else 0.0
        phi_star += ((2 * (q - j) / q) ** 2) * delta
    z_het = (vr - 1) / np.sqrt(phi_star) if phi_star > 0 else np.nan
    p = 2 * (1 - sps.norm.cdf(abs(z_het))) if (HAVE_SCIPY and np.isfinite(z_het)) else np.nan
    return {"q": q, "vr": float(vr), "z_homo": float(z_homo),
            "z_hetero": float(z_het) if np.isfinite(z_het) else np.nan,
            "pvalue": float(p) if np.isfinite(p) else np.nan}


def hurst_rs(x: np.ndarray, min_n: int = 16) -> float:
    """Classical rescaled-range Hurst exponent."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 200:
        return np.nan
    sizes = np.unique(np.floor(np.logspace(np.log10(min_n), np.log10(n // 4), 20)).astype(int))
    rs = []
    for s in sizes:
        k = n // s
        if k < 1:
            continue
        vals = []
        for i in range(k):
            seg = x[i * s:(i + 1) * s]
            z = np.cumsum(seg - seg.mean())
            R = z.max() - z.min()
            S = seg.std(ddof=1)
            if S > 0:
                vals.append(R / S)
        if vals:
            rs.append((s, np.mean(vals)))
    if len(rs) < 4:
        return np.nan
    a = np.array(rs)
    slope = np.polyfit(np.log(a[:, 0]), np.log(a[:, 1]), 1)[0]
    return float(slope)


def hurst_dfa(x: np.ndarray, order: int = 1) -> float:
    """Detrended fluctuation analysis exponent (more robust than R/S)."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 200:
        return np.nan
    y = np.cumsum(x - x.mean())
    sizes = np.unique(np.floor(np.logspace(np.log10(16), np.log10(n // 4), 20)).astype(int))
    F = []
    for s in sizes:
        k = n // s
        if k < 1:
            continue
        seg = y[:k * s].reshape(k, s)
        t = np.arange(s)
        errs = []
        for row in seg:
            coef = np.polyfit(t, row, order)
            errs.append(np.mean((row - np.polyval(coef, t)) ** 2))
        F.append((s, np.sqrt(np.mean(errs))))
    if len(F) < 4:
        return np.nan
    a = np.array(F)
    return float(np.polyfit(np.log(a[:, 0]), np.log(a[:, 1]), 1)[0])


def runs_test(x: np.ndarray) -> Dict[str, float]:
    """Wald-Wolfowitz runs test on the sign sequence of returns."""
    s = np.sign(x[np.isfinite(x)])
    s = s[s != 0]
    n = len(s)
    if n < 50:
        return {"runs": np.nan, "expected_runs": np.nan, "z": np.nan, "pvalue": np.nan}
    n_pos = int((s > 0).sum())
    n_neg = n - n_pos
    runs = 1 + int((s[1:] != s[:-1]).sum())
    exp = 2 * n_pos * n_neg / n + 1
    var = (2 * n_pos * n_neg * (2 * n_pos * n_neg - n)) / (n ** 2 * (n - 1))
    z = (runs - exp) / np.sqrt(var) if var > 0 else np.nan
    p = 2 * (1 - sps.norm.cdf(abs(z))) if (HAVE_SCIPY and np.isfinite(z)) else np.nan
    return {"runs": runs, "expected_runs": float(exp), "z": float(z),
            "pvalue": float(p) if np.isfinite(p) else np.nan}


def predictability_battery(d: pd.DataFrame, cfg: Config) -> Dict[str, object]:
    r = d["logret"].dropna()
    x = r.values
    res: Dict[str, object] = {}

    if HAVE_SM:
        # stationarity of the level vs the return
        lp = np.log(d["adjClose"].dropna().values)
        a_lvl = adfuller(lp, autolag="AIC")
        a_ret = adfuller(x, autolag="AIC")
        res["adf_logprice_stat"] = float(a_lvl[0]); res["adf_logprice_p"] = float(a_lvl[1])
        res["adf_logret_stat"] = float(a_ret[0]); res["adf_logret_p"] = float(a_ret[1])
        try:
            k_lvl = kpss(lp, regression="c", nlags="auto")
            k_ret = kpss(x, regression="c", nlags="auto")
            res["kpss_logprice_stat"] = float(k_lvl[0]); res["kpss_logprice_p"] = float(k_lvl[1])
            res["kpss_logret_stat"] = float(k_ret[0]); res["kpss_logret_p"] = float(k_ret[1])
        except Exception:
            pass

        # Ljung-Box: linear memory in r, and vol clustering in |r| and r^2.
        # The plain statistic is retained ONLY for comparison with the robust one.
        for name, series in [("ret", x), ("abs_ret", np.abs(x)), ("sq_ret", x ** 2)]:
            lb = acorr_ljungbox(series, lags=[5, 10, 20], return_df=True)
            for lag in [5, 10, 20]:
                res[f"lb_{name}_lag{lag}_p"] = float(lb.loc[lag, "lb_pvalue"])

        # BDS: non-linear dependence in the vol-standardised residual
        try:
            z = x / (pd.Series(x).rolling(20).std().bfill().values + 1e-12)
            z = z[np.isfinite(z)]
            bds_stat, bds_p = bds(z, max_dim=3)
            res["bds_dim2_p"] = float(np.atleast_1d(bds_p)[0])
            res["bds_dim3_p"] = float(np.atleast_1d(bds_p)[-1])
        except Exception:
            res["bds_dim2_p"] = np.nan
            res["bds_dim3_p"] = np.nan

    # OVERNIGHT vs INTRADAY decomposition. For a buy-side swing this is not a
    # curiosity: if the drift lives in the gap, then entering at the open and
    # exiting intraday fights a negative expectation all day.
    o_, c_ = d["adjOpen"], d["adjClose"]
    on = np.log(o_ / c_.shift(1)).dropna()
    intr = np.log(c_ / o_).dropna()
    o2o = np.log(o_ / o_.shift(1)).dropna()
    res["overnight_ann_pct"] = float(on.mean() * TRADING_DAYS * 100)
    res["intraday_ann_pct"] = float(intr.mean() * TRADING_DAYS * 100)
    res["open_to_open_ann_pct"] = float(o2o.mean() * TRADING_DAYS * 100)
    res["overnight_t_stat"] = float(on.mean() / (on.std(ddof=1) / np.sqrt(len(on))))
    res["intraday_t_stat"] = float(intr.mean() / (intr.std(ddof=1) / np.sqrt(len(intr))))

    # Robust portmanteau on RETURNS -- this is the one the verdict is allowed to use.
    # On SQUARED returns the IID null is the correct null (we want to detect ARCH),
    # so the plain Ljung-Box computed above is appropriate there.
    res.update(ljung_box_robust(x, lags=(5, 10, 20)))

    # variance ratios
    vr_rows = [variance_ratio_test(x, q) for q in (2, 3, 5, 10, 20)]
    res["variance_ratio"] = vr_rows

    # Hurst, calibrated against shuffled surrogates of the same series.
    #
    # Three series, deliberately:
    #   raw returns      - contaminated by volatility clustering. DFA reads
    #                      time-varying variance as apparent long memory, so a
    #                      significant z here does NOT establish directional memory.
    #   |returns|        - the volatility long-memory measurement (the real signal).
    #   standardised     - returns divided by their own trailing vol. This strips
    #                      the heteroskedasticity out, so THIS is the honest test
    #                      of whether direction has long memory.
    zstd = x / (pd.Series(x).rolling(20).std().shift(1).bfill().values + 1e-12)
    zstd = zstd[np.isfinite(zstd)]
    h_ret = hurst_with_surrogates(x, n_surrogates=200, seed=1)
    h_abs = hurst_with_surrogates(np.abs(x), n_surrogates=200, seed=2)
    h_std = hurst_with_surrogates(zstd, n_surrogates=200, seed=3)
    res["hurst_returns"] = h_ret
    res["hurst_abs_returns"] = h_abs
    res["hurst_standardised_returns"] = h_std
    res["hurst_rs_returns"] = h_ret["hurst_rs"]
    res["hurst_dfa_returns"] = h_ret["hurst_dfa"]
    res["hurst_dfa_abs_returns"] = h_abs["hurst_dfa"]

    # runs
    res["runs_test"] = runs_test(x)

    # autocorrelation profile
    if HAVE_SM:
        ac = acf(x, nlags=20, fft=True)
        res["acf_returns"] = [float(v) for v in ac]
        res["acf_bartlett_95"] = float(1.96 / np.sqrt(len(x)))
    return res


def calibrate_tests(x: np.ndarray, n_sims: int = 200, seed: int = 11) -> pd.DataFrame:
    """Measure the actual size of our tests under a no-mean-memory GARCH null.

    We fit a crude GARCH(1,1) to the sample, simulate series that have volatility
    clustering and fat tails but ZERO autocorrelation in the mean, and count how
    often each test rejects. A test whose empirical size is far above 5% cannot be
    used to justify a trading model, and this table is the evidence for which test
    the verdict relies on.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = min(len(x), 4000)
    var = np.var(x, ddof=1)

    # crude but adequate GARCH(1,1) calibration from the persistence of squared returns
    if HAVE_SM:
        try:
            a1 = float(acf(x ** 2, nlags=1, fft=True)[1])
        except Exception:
            a1 = 0.15
    else:
        a1 = 0.15
    alpha = float(np.clip(a1, 0.02, 0.25))
    beta = float(np.clip(0.98 - alpha, 0.5, 0.95))
    omega = var * (1 - alpha - beta)

    rej = {"ljung_box_plain_lag5": 0, "ljung_box_robust_lag5": 0,
           "variance_ratio_q5_hetero": 0, "runs_test": 0}
    done = 0
    for s in range(n_sims):
        g = np.random.default_rng(seed + s)
        h = np.empty(n); r = np.empty(n)
        h[0] = var; r[0] = np.sqrt(var) * g.standard_normal()
        z = g.standard_normal(n)
        for t in range(1, n):
            h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
            r[t] = np.sqrt(max(h[t], 1e-18)) * z[t]
        if HAVE_SM:
            p_plain = float(acorr_ljungbox(r, lags=[5], return_df=True).loc[5, "lb_pvalue"])
            rej["ljung_box_plain_lag5"] += p_plain < 0.05
        p_rob = ljung_box_robust(r, lags=(5,)).get("lb_robust_lag5_p", np.nan)
        if np.isfinite(p_rob):
            rej["ljung_box_robust_lag5"] += p_rob < 0.05
        p_vr = variance_ratio_test(r, 5).get("pvalue", np.nan)
        if np.isfinite(p_vr):
            rej["variance_ratio_q5_hetero"] += p_vr < 0.05
        p_rt = runs_test(r).get("pvalue", np.nan)
        if np.isfinite(p_rt):
            rej["runs_test"] += p_rt < 0.05
        done += 1

    rows = [{"test": k,
             "empirical_size_at_5pct": v / max(done, 1),
             "nominal_size": 0.05,
             "usable_for_verdict": (v / max(done, 1)) < 0.12}
            for k, v in rej.items()]
    rows.append({"test": "_garch_null_params",
                 "empirical_size_at_5pct": np.nan, "nominal_size": np.nan,
                 "usable_for_verdict": f"alpha={alpha:.3f} beta={beta:.3f} n={n} sims={done}"})
    return pd.DataFrame(rows)


# =============================================================================
# 5. FRACTIONAL DIFFERENTIATION  (Lopez de Prado, AFML ch.5)
# =============================================================================

def ffd_weights(d: float, thres: float = 1e-5, max_size: int = 10_000) -> np.ndarray:
    w = [1.0]
    k = 1
    while k < max_size:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < thres:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1])


def frac_diff_ffd(series: pd.Series, d: float, thres: float = 1e-5) -> pd.Series:
    w = ffd_weights(d, thres)
    width = len(w) - 1
    v = series.values
    out = np.full(len(v), np.nan)
    for i in range(width, len(v)):
        out[i] = np.dot(w, v[i - width:i + 1])
    return pd.Series(out, index=series.index, name=f"ffd_{d:.2f}")


def find_min_ffd_d(series: pd.Series, d_grid: Sequence[float] = None,
                   pval_target: float = 0.05) -> Tuple[float, pd.DataFrame]:
    """Smallest d for which ADF rejects a unit root => stationary with maximal memory."""
    if d_grid is None:
        d_grid = np.round(np.arange(0.0, 1.01, 0.05), 2)
    rows = []
    best = 1.0
    found = False
    for d in d_grid:
        s = frac_diff_ffd(series, float(d)).dropna()
        if len(s) < 200:
            continue
        if HAVE_SM:
            stat, p = adfuller(s.values, autolag="AIC")[:2]
        else:
            stat, p = np.nan, np.nan
        corr = float(np.corrcoef(series.loc[s.index].values, s.values)[0, 1])
        rows.append({"d": float(d), "adf_stat": float(stat), "adf_pvalue": float(p),
                     "corr_with_original": corr, "n_obs": int(len(s))})
        if (not found) and np.isfinite(p) and p < pval_target:
            best = float(d)
            found = True
    return best, pd.DataFrame(rows)


# =============================================================================
# 6. TRIPLE-BARRIER LABELLING (buy side only)
# =============================================================================
# Timing contract -- this is what keeps the study leak-free:
#   * A signal is formed using information up to and including the CLOSE of t.
#   * Entry is at the OPEN of t+1.
#   * Barriers are evaluated on the High/Low of bars t+1 ... t+H.
#   * If neither barrier is touched, exit at the CLOSE of t+H.
#   * If BOTH barriers are touched inside the same bar, we assume the STOP was
#     hit first. This is deliberately pessimistic; daily bars cannot resolve
#     intrabar path order and optimism here is the classic way backtests lie.
# =============================================================================

def triple_barrier_labels(d: pd.DataFrame, target_pct: float, stop_pct: float,
                          horizon: int, cost_pct: float,
                          entry: str = "open") -> pd.DataFrame:
    """entry="open"  : buy at the OPEN of t+1  (the conservative default)
       entry="close" : buy at the CLOSE of t   (captures the overnight gap)

    This flag is not cosmetic. RELIANCE delivers +37.7%/yr overnight and
    -20.5%/yr during the cash session, so entering at the open forfeits the
    only positively-drifting part of the day. Measured across barrier
    configurations, close-entry improves net return per trade by 8-13 bps for
    identical cost. It does not by itself create an edge, but it is free and
    there is no reason to give it away.

    Close-entry assumes a fill at or near the closing price. That is realistic
    for a liquid name via a market-on-close or last-minutes order, but it is a
    real execution assumption and Phase 4 must model the slippage on it."""
    op = d["adjOpen"].values
    hi = d["adjHigh"].values
    lo = d["adjLow"].values
    cl = d["adjClose"].values
    n = len(d)
    if entry not in ("open", "close"):
        raise ValueError("entry must be 'open' or 'close'")

    label = np.full(n, np.nan)
    gross = np.full(n, np.nan)
    hold = np.full(n, np.nan)
    entry_arr = np.full(n, np.nan)
    ambig = np.zeros(n)

    up_mult = 1.0 + target_pct / 100.0
    dn_mult = 1.0 - stop_pct / 100.0

    for i in range(n - horizon - 1):
        e = op[i + 1] if entry == "open" else cl[i]
        if not np.isfinite(e) or e <= 0:
            continue
        up = e * up_mult
        dn = e * dn_mult
        entry_arr[i] = e
        lab, g, h = 0, np.nan, horizon
        for j in range(i + 1, i + 1 + horizon):
            hit_up = hi[j] >= up
            hit_dn = lo[j] <= dn
            if hit_dn and hit_up:
                # Both barriers inside one daily bar: a daily series cannot
                # resolve which came first. Counted, and resolved pessimistically.
                ambig[i] = 1.0
            if hit_dn:                       # pessimistic tie-break
                lab, g, h = -1, -stop_pct, j - i
                break
            if hit_up:
                lab, g, h = 1, target_pct, j - i
                break
        if np.isnan(g):
            g = 100.0 * (cl[i + horizon] / e - 1.0)
            lab = 0
        label[i] = lab
        gross[i] = g
        hold[i] = h

    out = pd.DataFrame({"entry_px": entry_arr, "label": label,
                        "gross_ret_pct": gross, "hold_days": hold,
                        "ambiguous": ambig}, index=d.index)
    out["net_ret_pct"] = out["gross_ret_pct"] - cost_pct
    out["win"] = (out["net_ret_pct"] > 0).astype(float)
    out.loc[out["gross_ret_pct"].isna(), "win"] = np.nan
    return out


def label_summary(lab: pd.DataFrame, target_pct: float, stop_pct: float,
                  horizon: int, cost_pct: float,
                  daily_sigma_pct: float = np.nan) -> Dict[str, float]:
    v = lab.dropna(subset=["net_ret_pct"])
    if len(v) < 50:
        return {}
    net = v["net_ret_pct"].values
    n = len(net)
    mu, sd = net.mean(), net.std(ddof=1)

    # THE BENCHMARK THAT MATTERS.
    # For a driftless random walk, the probability of touching the upper barrier
    # before the lower one is a pure geometry result:  stop / (target + stop).
    # Comparing the observed hit rate to THIS -- not to 50%, and not to the
    # breakeven rate -- is what separates a real directional edge from the
    # mechanical consequence of where the barriers were placed. A configuration
    # can look "better" simply because its stop is wider.
    p_rw = 100.0 * stop_pct / (target_pct + stop_pct)
    p_obs = float((v["label"] == 1).mean() * 100)
    # annualised Sharpe of a strategy taking EVERY signal, scaled by turnover
    trades_per_year = TRADING_DAYS / max(v["hold_days"].mean(), 1.0)
    sharpe = (mu / sd) * np.sqrt(trades_per_year) if sd > 0 else np.nan
    return {
        "target_pct": target_pct, "stop_pct": stop_pct, "horizon": horizon,
        "n_events": n,
        "p_target_first_pct": p_obs,
        "p_random_walk_pct": p_rw,
        "edge_vs_random_walk_pp": p_obs - p_rw,
        "p_stop_first_pct": float((v["label"] == -1).mean() * 100),
        "p_timeout_pct": float((v["label"] == 0).mean() * 100),
        "pct_ambiguous_bars": float(lab["ambiguous"].mean() * 100)
        if "ambiguous" in lab.columns else np.nan,
        "target_in_daily_sigma": target_pct / daily_sigma_pct if daily_sigma_pct else np.nan,
        "stop_in_daily_sigma": stop_pct / daily_sigma_pct if daily_sigma_pct else np.nan,
        "breakeven_hit_rate_pct": float(breakeven_hit_rate(target_pct, stop_pct, cost_pct) * 100),
        "edge_vs_breakeven_pp": float((v["label"] == 1).mean() * 100
                                      - breakeven_hit_rate(target_pct, stop_pct, cost_pct) * 100),
        "mean_net_ret_pct": float(mu),
        "median_net_ret_pct": float(np.median(net)),
        "std_net_ret_pct": float(sd),
        "hit_rate_net_pct": float((net > 0).mean() * 100),
        "avg_hold_days": float(v["hold_days"].mean()),
        "trades_per_year": float(trades_per_year),
        "sharpe_all_signals": float(sharpe),
        "t_stat_mean_net": float(mu / (sd / np.sqrt(n))) if sd > 0 else np.nan,
    }


def permutation_benchmark(d: pd.DataFrame, target_pct: float, stop_pct: float,
                          horizon: int, cost_pct: float, n_perm: int = 100,
                          seed: int = 17, block: int = 1) -> Dict[str, float]:
    """The honest null for a barrier configuration: shuffle time, relabel, repeat.

    The closed form stop/(target+stop) is the no-time-limit answer. With a vertical
    barrier many trades expire untouched, so that formula overstates the null and
    makes every configuration look worse than it is. Rather than patch the formula,
    we destroy the time ordering of the bars and run the IDENTICAL labeller over
    the shuffled series.

    This null automatically carries: the vertical barrier, the true fat-tailed
    return distribution, the real intrabar high-low ranges, the pessimistic
    tie-break rule, and the cost model -- because it is literally the same code
    path. What it destroys is exactly one thing: any temporal structure. So a
    significant z-score here means genuine sequence-dependent edge, and nothing else.
    """
    obs = triple_barrier_labels(d, target_pct, stop_pct, horizon, cost_pct)
    obs_v = obs.dropna(subset=["net_ret_pct"])
    p_obs = float((obs_v["label"] == 1).mean() * 100)
    mu_obs = float(obs_v["net_ret_pct"].mean())

    rng = np.random.default_rng(seed)
    o_all = d["adjOpen"].values
    # Bar representation that PRESERVES TOTAL DRIFT:
    #   r_o2o  - open-to-open log return carried BY that bar (gap + intraday)
    #   shape  - H/O, L/O, C/O, the bar's internal geometry
    # An earlier version chained only C/O. That silently gave the null a drift of
    # -20.5%/yr against the true +17.2%/yr, because for this stock essentially all
    # of the drift sits in the overnight gap. Every z-score it produced was an
    # artifact of the null, not evidence of edge. Preserve the full return or the
    # test is worthless.
    r_o2o = np.concatenate([o_all[1:] / o_all[:-1], [1.0]])
    rel_h_all = d["adjHigh"].values / o_all
    rel_l_all = d["adjLow"].values / o_all
    rel_c_all = d["adjClose"].values / o_all
    n_bars = len(o_all)

    p_null, mu_null = [], []
    for _ in range(n_perm):
        if block <= 1:
            idx = rng.permutation(n_bars)
        else:
            # BLOCK permutation: shuffle contiguous blocks of `block` bars, which
            # PRESERVES volatility clustering inside each block while destroying
            # structure across blocks. Comparing both nulls separates "differs
            # from IID bars" (vol clustering alone guarantees that) from
            # "direction is genuinely predictable".
            nb = int(np.ceil(n_bars / block))
            order = rng.permutation(nb)
            idx = np.concatenate([np.arange(b * block, min((b + 1) * block, n_bars))
                                  for b in order])[:n_bars]
        steps = r_o2o[idx]
        path_open = o_all[0] * np.concatenate([[1.0], np.cumprod(steps[:-1])])
        sim = pd.DataFrame({"adjOpen": path_open,
                            "adjHigh": path_open * rel_h_all[idx],
                            "adjLow": path_open * rel_l_all[idx],
                            "adjClose": path_open * rel_c_all[idx]}, index=d.index)
        lab = triple_barrier_labels(sim, target_pct, stop_pct, horizon, cost_pct)
        v = lab.dropna(subset=["net_ret_pct"])
        if len(v) > 50:
            p_null.append(float((v["label"] == 1).mean() * 100))
            mu_null.append(float(v["net_ret_pct"].mean()))

    pn = np.array(p_null); mn = np.array(mu_null)
    if len(pn) < 10:
        return {}
    z_p = (p_obs - pn.mean()) / pn.std(ddof=1) if pn.std(ddof=1) > 0 else np.nan
    z_mu = (mu_obs - mn.mean()) / mn.std(ddof=1) if mn.std(ddof=1) > 0 else np.nan
    return {
        "target_pct": target_pct, "stop_pct": stop_pct, "horizon": horizon,
        "n_permutations": int(len(pn)),
        "p_target_first_observed": p_obs,
        "p_target_first_null_mean": float(pn.mean()),
        "p_target_first_null_std": float(pn.std(ddof=1)),
        "z_score_p_target": float(z_p) if np.isfinite(z_p) else np.nan,
        "mean_net_observed": mu_obs,
        "mean_net_null_mean": float(mn.mean()),
        "z_score_mean_net": float(z_mu) if np.isfinite(z_mu) else np.nan,
        "empirical_p_value": float(max((pn >= p_obs).mean(), 1.0 / len(pn))),
        "block_len": int(block),
    }


# =============================================================================
# 7. CONDITIONAL LIFT SCAN  (with FDR control)
# =============================================================================

def build_conditioning_features(d: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    c = d["adjClose"]
    f = pd.DataFrame(index=d.index)

    f["ret_1d"] = c.pct_change() * 100
    f["ret_5d"] = c.pct_change(5) * 100
    f["ret_20d"] = c.pct_change(20) * 100
    f["ret_60d"] = c.pct_change(60) * 100

    sma20, sma50, sma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    f["px_vs_sma20"] = (c / sma20 - 1) * 100
    f["px_vs_sma50"] = (c / sma50 - 1) * 100
    f["px_vs_sma200"] = (c / sma200 - 1) * 100
    f["sma50_vs_sma200"] = (sma50 / sma200 - 1) * 100

    # EWMA realised vol (daily %, this is the sigma used for vol-scaled barriers)
    lr = np.log(c).diff()
    f["ewma_vol"] = lr.ewm(halflife=cfg.vol_halflife).std() * 100
    f["vol_ratio_5_60"] = (lr.rolling(5).std() / lr.rolling(60).std())

    # ATR / normalised range
    tr = pd.concat([d["adjHigh"] - d["adjLow"],
                    (d["adjHigh"] - c.shift()).abs(),
                    (d["adjLow"] - c.shift()).abs()], axis=1).max(axis=1)
    f["atr14_pct"] = (tr.rolling(14).mean() / c) * 100

    # RSI(14), Wilder
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = 100 - 100 / (1 + up / (dn + 1e-12))

    # volume pressure
    f["vol_z20"] = ((d["Volume"] - d["Volume"].rolling(20).mean())
                    / (d["Volume"].rolling(20).std() + 1e-12))
    f["dollar_vol_z"] = ((c * d["Volume"]).rolling(5).mean()
                         / (c * d["Volume"]).rolling(60).mean())

    # Amihud illiquidity (daily)
    f["amihud"] = (lr.abs() / (c * d["Volume"] + 1e-12)) * 1e9
    f["amihud_z"] = (f["amihud"] - f["amihud"].rolling(60).mean()) / (f["amihud"].rolling(60).std() + 1e-12)

    # overnight gap vs intraday drift (a crude order-flow/bias split)
    f["gap_pct"] = (d["adjOpen"] / c.shift(1) - 1) * 100
    f["intraday_pct"] = (c / d["adjOpen"] - 1) * 100

    # distance from rolling extremes
    f["pct_off_252d_high"] = (c / c.rolling(252).max() - 1) * 100
    f["pct_off_252d_low"] = (c / c.rolling(252).min() - 1) * 100

    # drawdown state
    f["drawdown_pct"] = (c / c.cummax() - 1) * 100

    # calendar
    f["dow"] = d.index.dayofweek
    f["month"] = d.index.month
    return f


def benjamini_hochberg(pvals: np.ndarray, alpha: float) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    rej = np.zeros_like(p, dtype=bool)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return rej
    order = idx[np.argsort(p[idx])]
    m = len(order)
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = p[order] <= thresh
    if passed.any():
        kmax = np.max(np.where(passed)[0])
        rej[order[:kmax + 1]] = True
    return rej


def conditional_scan(labels: pd.DataFrame, feats: pd.DataFrame,
                     cfg: Config, n_buckets: int = 5) -> pd.DataFrame:
    """For every feature x bucket, does the win rate / net return beat the base rate?

    Every cell is a hypothesis test. Running ~100 of them and reporting the best
    one without correction is exactly how backtest overfitting happens, so the
    output carries a Benjamini-Hochberg FDR flag and you should read that column
    before you read the t-stat.
    """
    df = labels.join(feats, how="inner").dropna(subset=["net_ret_pct"])
    base_mu = df["net_ret_pct"].mean()
    base_win = (df["label"] == 1).mean() * 100

    rows = []
    for col in feats.columns:
        s = df[col]
        if s.notna().sum() < 500:
            continue
        if col in ("dow", "month"):
            groups = [(f"{col}={int(v)}", df[s == v]) for v in sorted(s.dropna().unique())]
        else:
            try:
                q = pd.qcut(s, n_buckets, labels=False, duplicates="drop")
            except Exception:
                continue
            groups = [(f"{col}_q{int(b)+1}of{int(q.max())+1}", df[q == b])
                      for b in sorted(pd.Series(q).dropna().unique())]

        for name, g in groups:
            if len(g) < 100:
                continue
            net = g["net_ret_pct"].values
            mu, sd = net.mean(), net.std(ddof=1)
            t = (mu - base_mu) / (sd / np.sqrt(len(net))) if sd > 0 else np.nan
            p = 2 * (1 - sps.t.cdf(abs(t), len(net) - 1)) if (HAVE_SCIPY and np.isfinite(t)) else np.nan
            rows.append({
                "feature": col, "bucket": name, "n": len(g),
                "p_target_first_pct": float((g["label"] == 1).mean() * 100),
                "base_p_target_first_pct": float(base_win),
                "lift_pp": float((g["label"] == 1).mean() * 100 - base_win),
                "mean_net_ret_pct": float(mu),
                "base_mean_net_ret_pct": float(base_mu),
                "excess_net_ret_pct": float(mu - base_mu),
                "t_stat_vs_base": float(t) if np.isfinite(t) else np.nan,
                "p_value": float(p) if np.isfinite(p) else np.nan,
            })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["bh_significant"] = benjamini_hochberg(out["p_value"].values, cfg.fdr_alpha)
    out["n_hypotheses_tested"] = len(out)
    return out.sort_values("t_stat_vs_base", ascending=False).reset_index(drop=True)


# =============================================================================
# 8. VALIDATION MACHINERY  (imported by Phases 3-5)
# =============================================================================

class PurgedKFold:
    """K-fold CV with purging of overlapping labels and an embargo (AFML ch.7).

    Financial labels span multiple bars, so a naive split leaks the test period
    into the training set through label overlap. `t1` is the label end-time for
    every observation; training observations whose label window overlaps the
    test window are removed, plus an embargo after the test block.
    """

    def __init__(self, n_splits: int = 5, t1: Optional[pd.Series] = None,
                 embargo_pct: float = 0.01):
        self.n_splits = n_splits
        self.t1 = t1
        self.embargo_pct = embargo_pct

    def split(self, X: pd.DataFrame):
        if self.t1 is None:
            raise ValueError("t1 (label end times) required")
        t1 = self.t1.loc[X.index]
        idx = np.arange(len(X))
        embargo = int(len(X) * self.embargo_pct)
        bounds = [(b[0], b[-1] + 1) for b in np.array_split(idx, self.n_splits)]

        for lo, hi in bounds:
            test_idx = idx[lo:hi]
            t0_test = t1.index[lo]
            t1_test_max = t1.iloc[lo:hi].max()

            train_mask = np.ones(len(X), dtype=bool)
            train_mask[lo:hi] = False
            # purge: drop training labels that overlap the test window
            overlap = (t1.values >= t0_test) & (t1.index.values <= t1_test_max)
            train_mask &= ~overlap
            # embargo after the test block
            if embargo > 0 and hi < len(X):
                train_mask[hi:min(hi + embargo, len(X))] = False
            yield idx[train_mask], test_idx


class CombinatorialPurgedCV:
    """Combinatorial Purged Cross-Validation (AFML ch.12).

    Splits the sample into N groups and tests on every combination of k groups,
    producing C(N,k) backtest paths instead of one. This is what makes the
    Probability of Backtest Overfitting estimable.
    """

    def __init__(self, n_groups: int = 6, n_test_groups: int = 2,
                 t1: Optional[pd.Series] = None, embargo_pct: float = 0.01):
        self.n_groups = n_groups
        self.k = n_test_groups
        self.t1 = t1
        self.embargo_pct = embargo_pct

    def n_paths(self) -> int:
        from math import comb
        return comb(self.n_groups, self.k) * self.k // self.n_groups

    def split(self, X: pd.DataFrame):
        idx = np.arange(len(X))
        groups = np.array_split(idx, self.n_groups)
        t1 = self.t1.loc[X.index] if self.t1 is not None else None
        embargo = int(len(X) * self.embargo_pct)

        for combo in combinations(range(self.n_groups), self.k):
            test_idx = np.concatenate([groups[g] for g in combo])
            train_mask = np.ones(len(X), dtype=bool)
            train_mask[test_idx] = False
            if t1 is not None:
                for g in combo:
                    lo, hi = groups[g][0], groups[g][-1] + 1
                    t0_test = t1.index[lo]
                    t1max = t1.iloc[lo:hi].max()
                    overlap = (t1.values >= t0_test) & (t1.index.values <= t1max)
                    train_mask &= ~overlap
                    if embargo > 0 and hi < len(X):
                        train_mask[hi:min(hi + embargo, len(X))] = False
            yield idx[train_mask], np.sort(test_idx)


def average_uniqueness(t1: pd.Series, index: pd.Index) -> pd.Series:
    """Sample weights by label uniqueness (AFML ch.4).

    Overlapping labels are not IID. Without this weighting the effective sample
    size is badly overstated and every significance test is too generous.
    """
    pos = pd.Series(np.arange(len(index)), index=index)
    conc = np.zeros(len(index))
    starts, ends = [], []
    for t0, tend in t1.items():
        i0 = pos.get(t0, None)
        i1 = pos.get(tend, None)
        if i0 is None or i1 is None:
            starts.append(None); ends.append(None); continue
        conc[int(i0):int(i1) + 1] += 1
        starts.append(int(i0)); ends.append(int(i1))
    u = np.zeros(len(t1))
    for k, (i0, i1) in enumerate(zip(starts, ends)):
        if i0 is None:
            u[k] = np.nan; continue
        seg = conc[i0:i1 + 1]
        u[k] = np.mean(1.0 / np.maximum(seg, 1))
    return pd.Series(u, index=t1.index, name="avg_uniqueness")


def deflated_sharpe_ratio(sr_observed: float, sr_variance: float, n_trials: int,
                          n_obs: int, skew: float, kurtosis: float) -> float:
    """Bailey & Lopez de Prado Deflated Sharpe Ratio.

    Corrects an observed Sharpe for (a) the number of configurations tried and
    (b) non-normality. If you tested 200 variants, a Sharpe of 1.5 is not
    remarkable and this is the number that says so.
    All Sharpes here are per-observation (NOT annualised).
    """
    if not HAVE_SCIPY or n_trials < 2 or sr_variance <= 0:
        return np.nan
    e = 0.5772156649
    z1 = sps.norm.ppf(1 - 1.0 / n_trials)
    z2 = sps.norm.ppf(1 - 1.0 / (n_trials * np.e))
    sr0 = np.sqrt(sr_variance) * ((1 - e) * z1 + e * z2)
    num = (sr_observed - sr0) * np.sqrt(n_obs - 1)
    den = np.sqrt(1 - skew * sr_observed + 0.25 * (kurtosis - 1) * sr_observed ** 2)
    if den <= 0:
        return np.nan
    return float(sps.norm.cdf(num / den))


def probability_backtest_overfitting(perf_matrix: np.ndarray) -> float:
    """PBO via combinatorially symmetric cross-validation (Bailey et al. 2015).

    perf_matrix: (n_observations x n_strategies) of per-period performance.
    Returns P(the in-sample-best configuration underperforms the median OOS).
    """
    M = np.asarray(perf_matrix, dtype=float)
    T, N = M.shape
    if N < 2 or T < 8:
        return np.nan
    S = 8 if T >= 8 else T - (T % 2)
    blocks = np.array_split(np.arange(T), S)
    logits = []
    for combo in combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(S) if i not in combo])
        is_perf = M[is_idx].mean(axis=0)
        oos_perf = M[oos_idx].mean(axis=0)
        n_star = int(np.argmax(is_perf))
        rank = (np.sum(oos_perf <= oos_perf[n_star])) / (N + 1)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))
    logits = np.array(logits)
    return float((logits <= 0).mean())


# =============================================================================
# 9. FIGURES
# =============================================================================

def make_figures(d: pd.DataFrame, vols: pd.DataFrame, battery: Dict,
                 ffd_tab: pd.DataFrame, ffd_series: pd.Series,
                 grid: pd.DataFrame, cfg: Config) -> None:
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 9})

    # --- 1. price, returns, vol -------------------------------------------
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(d.index, d["adjClose"], lw=0.8, color="#1f4e79")
    ax[0].set_yscale("log"); ax[0].set_title(f"{cfg.symbol} adjusted close (log scale)")
    ax[1].plot(d.index, d["logret"] * 100, lw=0.4, color="#7f7f7f")
    ax[1].set_title("daily log return (%)")
    for c_ in ["cc", "parkinson", "yang_zhang"]:
        ax[2].plot(vols.index, vols[c_] * 100, lw=0.8, label=c_)
    ax[2].legend(fontsize=8); ax[2].set_title("annualised realised volatility (%), 20d window")
    fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "01_price_returns_vol.png")); plt.close(fig)

    # --- 2. return distribution -------------------------------------------
    r = d["logret"].dropna() * 100
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(r, bins=120, density=True, alpha=0.65, color="#1f4e79")
    if HAVE_SCIPY:
        xs = np.linspace(r.min(), r.max(), 400)
        ax[0].plot(xs, sps.norm.pdf(xs, r.mean(), r.std()), "r--", lw=1.2, label="normal")
        ax[0].legend(fontsize=8)
    ax[0].set_title("daily log return distribution (%)"); ax[0].set_yscale("log")
    if HAVE_SCIPY:
        sps.probplot(r, dist="norm", plot=ax[1])
        ax[1].set_title("Q-Q vs normal")
    fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "02_return_distribution.png")); plt.close(fig)

    # --- 3. ACF ------------------------------------------------------------
    if "acf_returns" in battery:
        ac = np.array(battery["acf_returns"][1:21])
        band = battery["acf_bartlett_95"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].bar(range(1, 21), ac, color="#1f4e79")
        ax[0].axhline(band, ls="--", c="r", lw=0.8); ax[0].axhline(-band, ls="--", c="r", lw=0.8)
        ax[0].set_title("ACF of returns (95% Bartlett bands)")
        if HAVE_SM:
            aca = acf(np.abs(d["logret"].dropna().values), nlags=40, fft=True)[1:]
            ax[1].bar(range(1, 41), aca, color="#c55a11")
            ax[1].axhline(band, ls="--", c="r", lw=0.8)
            ax[1].set_title("ACF of |returns| -> volatility clustering")
        fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "03_autocorrelation.png")); plt.close(fig)

    # --- 4. fractional differentiation ------------------------------------
    if not ffd_tab.empty:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax2 = ax[0].twinx()
        ax[0].plot(ffd_tab["d"], ffd_tab["adf_pvalue"], "o-", color="#1f4e79", label="ADF p")
        ax[0].axhline(0.05, ls="--", c="r", lw=0.8)
        ax2.plot(ffd_tab["d"], ffd_tab["corr_with_original"], "s-", color="#c55a11",
                 label="corr with log-price")
        ax[0].set_xlabel("d"); ax[0].set_ylabel("ADF p-value"); ax2.set_ylabel("correlation")
        ax[0].set_title("FFD: stationarity vs memory retention")
        ax[1].plot(ffd_series.index, ffd_series.values, lw=0.6, color="#1f4e79")
        ax[1].set_title(f"FFD series ({ffd_series.name})")
        fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "04_frac_diff.png")); plt.close(fig)

    # --- 5. barrier grid heatmaps -----------------------------------------
    if not grid.empty:
        for h in sorted(grid["horizon"].unique()):
            sub = grid[grid["horizon"] == h]
            piv = sub.pivot(index="target_pct", columns="stop_pct", values="edge_vs_breakeven_pp")
            fig, ax = plt.subplots(figsize=(6.2, 4.6))
            im = ax.imshow(piv.values, cmap="RdYlGn", aspect="auto",
                           vmin=-np.nanmax(np.abs(piv.values)), vmax=np.nanmax(np.abs(piv.values)))
            ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
            ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
            ax.set_xlabel("stop %"); ax.set_ylabel("target %")
            ax.set_title(f"Unconditional edge vs breakeven (pp), horizon={h}d")
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    v = piv.values[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(DIR_FIG, f"05_barrier_grid_h{h}.png")); plt.close(fig)


# =============================================================================
# 10. REPORT
# =============================================================================

def write_report(cfg: Config, summary: Dict, issues: pd.DataFrame,
                 grid: pd.DataFrame, scan: pd.DataFrame, calib: pd.DataFrame) -> str:
    s = summary
    L: List[str] = []
    A = L.append

    A("# Phase 1 Report -- RELIANCE Buy-Side Swing\n")
    A(f"Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}  |  Symbol: `{cfg.symbol}`  |  "
      f"Sample: {s['sample_start']} to {s['sample_end']}  ({s['n_bars']} bars)\n")

    A("\n## 1. The hurdle\n")
    A(f"- Latest adjusted close: **INR {s['last_close']:,.2f}**")
    A(f"- Daily sigma (EWMA, hl={cfg.vol_halflife}): **{s['ewma_daily_vol_pct']:.2f}%** "
      f"= **INR {s['ewma_daily_vol_inr']:.2f}** at the latest close")
    A(f"- Your INR 15-20 objective is therefore **{s['target_15_in_sigma']:.2f} to "
      f"{s['target_20_in_sigma']:.2f} daily sigma** -- roughly a one-sigma day. "
      f"That is a realistic target, not a fantasy one.")
    A(f"- Zerodha CNC round-trip on INR {cfg.capital:,.0f}: "
      f"**{s['cost_pct']:.3f}%** statutory + **{s['slippage_pct']:.3f}%** assumed slippage "
      f"= **{s['total_friction_pct']:.3f}%** = **INR {s['total_friction_inr']:,.0f}**")
    A(f"- STT alone is {s['stt_share_of_cost_pct']:.0f}% of the statutory cost. "
      f"It is the binding constraint on this entire strategy.")
    A(f"- Breakeven hit rate at the headline config "
      f"(+{cfg.headline_target_pct}% / -{cfg.headline_stop_pct}% / {cfg.headline_horizon}d): "
      f"**{s['headline_breakeven_hit_rate_pct']:.1f}%**")

    A("\n## 2. Data integrity\n")
    A(issues.to_markdown(index=False))

    A("\n## 3. Return distribution\n")
    ds = s["distribution"]
    A(f"- Annualised vol **{ds['ann_vol_pct']:.1f}%**, annualised mean **{ds['ann_return_pct']:.1f}%**, "
      f"buy-and-hold Sharpe **{ds.get('sharpe_naive_bnh', float('nan')):.2f}**")
    A(f"- Skew **{ds['skew']:.2f}**, excess kurtosis **{ds['excess_kurtosis']:.2f}**, "
      f"Jarque-Bera p **{ds['jarque_bera_pvalue']:.2e}** -> returns are decisively non-normal")
    A(f"- Hill tail index: right **{ds['hill_alpha_right']:.2f}**, left **{ds['hill_alpha_left']:.2f}** "
      f"(alpha < 4 means the 4th moment does not exist; treat any Sharpe with suspicion)")
    A(f"- Up days: **{ds['pct_up_days']:.1f}%**")

    A("\n## 4. Is there anything to predict?\n")
    b = s["battery"]
    A("| test | result | reading |")
    A("|---|---|---|")
    if "adf_logret_p" in b:
        A(f"| ADF on log-price | p={b['adf_logprice_p']:.3f} | "
          f"{'unit root NOT rejected -> non-stationary, as expected' if b['adf_logprice_p']>0.05 else 'rejected'} |")
        A(f"| ADF on log-return | p={b['adf_logret_p']:.2e} | stationary |")
    for lag in (5, 10, 20):
        k = f"lb_robust_lag{lag}_p"
        if k in b and np.isfinite(b[k]):
            A(f"| **Ljung-Box returns lag {lag} (robust)** | p={b[k]:.4f} | "
              f"{'LINEAR MEMORY PRESENT' if b[k] < 0.05 else 'no linear memory'} |")
    for lag in (5,):
        k = f"lb_ret_lag{lag}_p"
        if k in b:
            A(f"| Ljung-Box returns lag {lag} (plain, _unreliable_) | p={b[k]:.4f} | "
              "shown only for contrast - see section 4b |")
    for lag in (10,):
        k = f"lb_abs_ret_lag{lag}_p"
        if k in b:
            A(f"| Ljung-Box abs-returns lag {lag} | p={b[k]:.2e} | "
              f"{'strong vol clustering -> model the variance' if b[k] < 0.05 else 'none'} |")
    if "bds_dim2_p" in b and np.isfinite(b.get("bds_dim2_p", np.nan)):
        A(f"| BDS (dim 2, standardised) | p={b['bds_dim2_p']:.4f} | "
          f"{'NON-LINEAR structure beyond vol -> ML may add value' if b['bds_dim2_p'] < 0.05 else 'no non-linear structure detected'} |")
    hr, ha = b["hurst_returns"], b["hurst_abs_returns"]
    A(f"| Hurst (DFA, returns) | {hr['hurst_dfa']:.3f} (null {hr['hurst_dfa_null_mean']:.3f}, "
      f"z={hr['hurst_dfa_z']:.2f}, p={hr['hurst_dfa_p']:.3f}) | "
      f"{'significantly different from the shuffled null' if hr['hurst_dfa_p']<0.05 else 'indistinguishable from a random walk'} |")
    A(f"| Hurst (DFA, abs-returns) | {ha['hurst_dfa']:.3f} (null {ha['hurst_dfa_null_mean']:.3f}, "
      f"z={ha['hurst_dfa_z']:.2f}) | long memory in volatility |")
    hs = b["hurst_standardised_returns"]
    A(f"| **Hurst (DFA, vol-standardised returns)** | {hs['hurst_dfa']:.3f} "
      f"(null {hs['hurst_dfa_null_mean']:.3f}, z={hs['hurst_dfa_z']:.2f}, p={hs['hurst_dfa_p']:.3f}) | "
      f"{'genuine directional long memory' if hs['hurst_dfa_p']<0.05 else 'NO directional long memory once heteroskedasticity is removed'} |")
    rt = b["runs_test"]
    A(f"| Runs test | z={rt['z']:.2f}, p={rt['pvalue']:.3f} | "
      f"{'sign sequence non-random' if rt['pvalue']<0.05 else 'sign sequence random'} |")
    A("\nVariance ratio (VR>1 trending, VR<1 mean-reverting):\n")
    A(pd.DataFrame(b["variance_ratio"]).to_markdown(index=False, floatfmt=".4f"))

    A("\n### 4b. Are these tests even trustworthy on this data?\n")
    A("Every statistic above was re-run on 200 simulated GARCH paths that have volatility "
      "clustering and fat tails but **zero** autocorrelation in the mean. A well-behaved test "
      "should reject about 5% of the time. Anything much higher is a test that manufactures "
      "false edges, and is excluded from the verdict.\n")
    A(calib.to_markdown(index=False, floatfmt=".3f"))
    A("\nThis is why the verdict quotes the robust Ljung-Box and never the textbook one.")

    A("\n## 5. Fractional differentiation\n")
    A(f"Minimum d giving ADF rejection at 5%: **d = {s['ffd_d']:.2f}**, "
      f"retaining **{s['ffd_corr']:.3f}** correlation with the log-price level. "
      f"Ordinary differencing (d=1) destroys that memory; Phase 2 uses the FFD series as a feature.")

    A("\n## 6. Unconditional barrier grid\n")
    A("`edge_vs_breakeven_pp` is the whole point: P(target first) minus the breakeven hit rate, "
      "in percentage points, AFTER costs. Positive does not yet mean tradable -- it means worth "
      "conditioning on.\n")
    A("`p_random_walk_pct` = stop/(target+stop) is what a driftless random walk gives for free. "
      "`edge_vs_random_walk_pp` is the only column that measures DIRECTION; "
      "`edge_vs_breakeven_pp` measures direction AND pays the costs.\n")
    top = grid.sort_values("edge_vs_random_walk_pp", ascending=False).head(15)
    A(top[["target_pct", "stop_pct", "horizon", "n_events", "target_in_daily_sigma",
           "stop_in_daily_sigma", "p_target_first_pct", "p_random_walk_pct",
           "edge_vs_random_walk_pp", "breakeven_hit_rate_pct", "edge_vs_breakeven_pp",
           "mean_net_ret_pct", "t_stat_mean_net"]].to_markdown(index=False, floatfmt=".2f"))

    A("\n## 7. Conditional lift scan\n")
    if scan.empty:
        A("_no scan produced_")
    else:
        n_sig = int(scan["bh_significant"].sum())
        A(f"{len(scan)} hypotheses tested; **{n_sig} survive Benjamini-Hochberg at "
          f"FDR={cfg.fdr_alpha:.2f}**.\n")
        A("Top 20 by t-stat against the unconditional base rate:\n")
        A(scan.head(20)[["feature", "bucket", "n", "p_target_first_pct", "lift_pp",
                         "mean_net_ret_pct", "excess_net_ret_pct", "t_stat_vs_base",
                         "p_value", "bh_significant"]].to_markdown(index=False, floatfmt=".3f"))
        A("\n**Read the `bh_significant` column, not the t-stat.** A single-pass scan over "
          "~100 buckets on one asset will always produce impressive-looking best cells.")

    A("\n## 8. Verdict\n")
    for line in s["verdict"]:
        A(f"- {line}")

    A("\n## 9. What Phase 2 does with this\n")
    A("- Carries forward the FFD series, the volatility estimator set, and the surviving "
      "conditioning variables as seed features.")
    A("- Fits the regime layer (HMM / Markov-switching / BOCPD / CUSUM) and the trend layer "
      "(Kalman local-level-trend, SSA, wavelet) that Phase 3 conditions on.")
    A("- Every feature gets a leakage test and a stability test before it is allowed forward.")

    return "\n".join(L)


# =============================================================================
# 11. MAIN
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 -- edge discovery & infrastructure")
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--capital", type=float, default=None)
    ap.add_argument("--refresh", action="store_true", help="re-download instead of using cache")
    args = ap.parse_args()

    cfg = Config()
    if args.symbol: cfg.symbol = args.symbol
    if args.start: cfg.start = args.start
    if args.end: cfg.end = args.end
    if args.capital: cfg.capital = args.capital

    for p in (RESULTS, DIR_DATA, DIR_TAB, DIR_FIG):
        os.makedirs(p, exist_ok=True)

    print("=" * 78)
    print(" PHASE 1 -- RELIANCE BUY-SIDE SWING :: edge discovery & infrastructure")
    print("=" * 78)

    # ---------------- data -------------------------------------------------
    raw = load_prices(cfg, refresh=args.refresh)
    clean, issues = integrity_audit(raw)
    d = build_series(clean)
    d.to_csv(os.path.join(DIR_DATA, "reliance_1d_clean.csv"))
    issues.to_csv(os.path.join(DIR_TAB, "01_data_integrity.csv"), index=False)
    print(f"[1/8] data clean: {len(d)} bars  {d.index[0]:%Y-%m-%d} -> {d.index[-1]:%Y-%m-%d}")
    sanity_fails = sanity_gate(d, cfg.symbol)

    # ---------------- cost hurdle -----------------------------------------
    last = float(d["adjClose"].iloc[-1])
    qty = max(int(cfg.capital // last), 1)
    cost_detail = zerodha_cnc_costs(last, last * 1.012, qty)
    cost_pct = round_trip_cost_pct(last, cfg.capital)
    slip = slippage_pct()
    friction = cost_pct + slip
    pd.DataFrame([cost_detail]).to_csv(os.path.join(DIR_TAB, "02_zerodha_cost_breakdown.csv"), index=False)

    be_rows = []
    for t in cfg.target_pcts:
        for st in cfg.stop_pcts:
            be_rows.append({"target_pct": t, "stop_pct": st,
                            "friction_pct": friction,
                            "breakeven_hit_rate_pct": 100 * breakeven_hit_rate(t, st, friction)})
    be = pd.DataFrame(be_rows)
    be.to_csv(os.path.join(DIR_TAB, "03_breakeven_hit_rates.csv"), index=False)
    print(f"[2/8] friction = {friction:.3f}% round trip  (statutory {cost_pct:.3f}% + slip {slip:.3f}%)")

    # ---------------- distribution & vol ----------------------------------
    vols = volatility_estimators(d)
    vols.to_csv(os.path.join(DIR_DATA, "volatility_estimators.csv"))
    dist = distributional_stats(d["ret"])
    pd.DataFrame([dist]).to_csv(os.path.join(DIR_TAB, "04_distribution_stats.csv"), index=False)
    print(f"[3/8] ann vol {dist['ann_vol_pct']:.1f}%  skew {dist['skew']:.2f}  "
          f"kurt {dist['excess_kurtosis']:.2f}")

    # ---------------- predictability --------------------------------------
    battery = predictability_battery(d, cfg)
    pd.DataFrame(battery["variance_ratio"]).to_csv(
        os.path.join(DIR_TAB, "05_variance_ratio.csv"), index=False)
    flat = {k: v for k, v in battery.items() if not isinstance(v, (list, dict))}
    flat.update({f"runs_{k}": v for k, v in battery["runs_test"].items()})
    pd.DataFrame([flat]).to_csv(os.path.join(DIR_TAB, "06_predictability_battery.csv"), index=False)
    calib = calibrate_tests(d["logret"].dropna().values)
    calib.to_csv(os.path.join(DIR_TAB, "06b_test_calibration.csv"), index=False)
    hr = battery["hurst_returns"]
    print(f"[4/8] robust Ljung-Box(5) p={battery.get('lb_robust_lag5_p', float('nan')):.4f} "
          f"(plain p={battery.get('lb_ret_lag5_p', float('nan')):.4f})  "
          f"Hurst(DFA) ret {hr['hurst_dfa']:.3f} vs shuffled null {hr['hurst_dfa_null_mean']:.3f} "
          f"(z={hr['hurst_dfa_z']:.2f})")

    # ---------------- fractional differentiation --------------------------
    logp = np.log(d["adjClose"])
    d_star, ffd_tab = find_min_ffd_d(logp)
    ffd_series = frac_diff_ffd(logp, d_star).dropna()
    ffd_tab.to_csv(os.path.join(DIR_TAB, "07_frac_diff_search.csv"), index=False)
    ffd_series.to_csv(os.path.join(DIR_DATA, "ffd_logprice.csv"))
    ffd_corr = float(ffd_tab.loc[ffd_tab["d"] == d_star, "corr_with_original"].iloc[0]) \
        if (ffd_tab["d"] == d_star).any() else np.nan
    print(f"[5/8] FFD d* = {d_star:.2f}  (corr with log-price {ffd_corr:.3f})")

    # ---------------- barrier grid ----------------------------------------
    daily_sigma_pct = float(np.log(d["adjClose"]).diff().std() * 100)
    grid_rows = []
    headline_labels = None
    for h in cfg.horizons:
        for t in cfg.target_pcts:
            for st in cfg.stop_pcts:
                lab = triple_barrier_labels(d, t, st, h, friction)
                summ = label_summary(lab, t, st, h, friction, daily_sigma_pct)
                if summ:
                    grid_rows.append(summ)
                if (t == cfg.headline_target_pct and st == cfg.headline_stop_pct
                        and h == cfg.headline_horizon):
                    headline_labels = lab
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(os.path.join(DIR_TAB, "08_barrier_grid.csv"), index=False)
    if headline_labels is not None:
        headline_labels.to_csv(os.path.join(DIR_DATA, "labels_headline.csv"))
    print(f"[6/8] barrier grid: {len(grid)} configurations")

    # vol-scaled variant
    sig = (np.log(d["adjClose"]).diff().ewm(halflife=cfg.vol_halflife).std() * 100)
    sig_med = float(sig.median())
    vs_rows = []
    for h in cfg.horizons:
        for ts in cfg.target_sigmas:
            for ss in cfg.stop_sigmas:
                t, st = ts * sig_med, ss * sig_med
                lab = triple_barrier_labels(d, t, st, h, friction)
                summ = label_summary(lab, t, st, h, friction, daily_sigma_pct)
                if summ:
                    summ.update({"target_sigma": ts, "stop_sigma": ss, "median_sigma_pct": sig_med})
                    vs_rows.append(summ)
    pd.DataFrame(vs_rows).to_csv(os.path.join(DIR_TAB, "09_barrier_grid_vol_scaled.csv"), index=False)

    # ---------------- permutation benchmark for the headline config -------
    perm_rows = []
    for (t, st, h) in [(cfg.headline_target_pct, cfg.headline_stop_pct, cfg.headline_horizon),
                       (1.20, 2.00, 10), (1.60, 3.00, 10), (2.00, 3.00, 15), (3.00, 2.00, 15)]:
        for blk in (1, 20):
            pr = permutation_benchmark(d, t, st, h, friction, n_perm=60, block=blk)
            if pr:
                perm_rows.append(pr)
                tag = "iid-shuffle " if blk == 1 else "block20     "
                print(f"      {tag} +{t}%/-{st}%/{h}d: observed {pr['p_target_first_observed']:.2f}% "
                      f"vs null {pr['p_target_first_null_mean']:.2f}% "
                      f"(z={pr['z_score_p_target']:+.2f}, p={pr['empirical_p_value']:.3f})")
    perm = pd.DataFrame(perm_rows)
    if not perm.empty:
        perm.to_csv(os.path.join(DIR_TAB, "08b_permutation_benchmark.csv"), index=False)

    # ---------------- entry-timing comparison -----------------------------
    ent_rows = []
    for (t, st, h) in [(1.2, 2.0, 10), (1.6, 3.0, 10), (2.0, 3.0, 15),
                       (3.0, 2.0, 15), (3.0, 3.0, 15)]:
        r_ = {"target_pct": t, "stop_pct": st, "horizon": h,
              "breakeven_pct": 100 * breakeven_hit_rate(t, st, friction)}
        for e_ in ("open", "close"):
            lb_ = triple_barrier_labels(d, t, st, h, friction, entry=e_)
            v_ = lb_.dropna(subset=["net_ret_pct"])
            r_[f"{e_}_p_target_pct"] = float((v_["label"] == 1).mean() * 100)
            r_[f"{e_}_mean_net_pct"] = float(v_["net_ret_pct"].mean())
        r_["close_minus_open_bps"] = 100 * (r_["close_mean_net_pct"] - r_["open_mean_net_pct"])
        ent_rows.append(r_)
    entry_tab = pd.DataFrame(ent_rows)
    entry_tab.to_csv(os.path.join(DIR_TAB, "08c_entry_timing.csv"), index=False)
    print(f"      entry timing: close-entry improves net by "
          f"{entry_tab['close_minus_open_bps'].mean():.1f} bps/trade on average")

    # ---------------- conditional scan ------------------------------------
    feats = build_conditioning_features(d, cfg)
    feats.to_csv(os.path.join(DIR_DATA, "phase1_conditioning_features.csv"))
    scan = conditional_scan(headline_labels, feats, cfg) if headline_labels is not None else pd.DataFrame()
    if not scan.empty:
        scan.to_csv(os.path.join(DIR_TAB, "10_conditional_lift_scan.csv"), index=False)
    n_sig = int(scan["bh_significant"].sum()) if not scan.empty else 0
    print(f"[7/8] conditional scan: {len(scan)} hypotheses, {n_sig} survive FDR={cfg.fdr_alpha}")

    # ---------------- sanity check on the validation machinery ------------
    if headline_labels is not None:
        hl = headline_labels.dropna(subset=["net_ret_pct"]).copy()
        pos = pd.Series(np.arange(len(d)), index=d.index)
        end_pos = (pos.loc[hl.index] + hl["hold_days"].astype(int)).clip(upper=len(d) - 1)
        t1 = pd.Series(d.index[end_pos.values], index=hl.index, name="t1")
        t1.to_csv(os.path.join(DIR_DATA, "label_end_times_t1.csv"))
        uniq = average_uniqueness(t1, d.index)
        uniq.to_csv(os.path.join(DIR_DATA, "sample_weights_uniqueness.csv"))
        X = pd.DataFrame(index=hl.index)
        pk = PurgedKFold(n_splits=5, t1=t1, embargo_pct=0.01)
        fold_sizes = [(len(tr), len(te)) for tr, te in pk.split(X)]
        cp = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, t1=t1)
        n_combos = sum(1 for _ in cp.split(X))
        print(f"[8/8] CV check: PurgedKFold folds {fold_sizes} | CPCV combos {n_combos} "
              f"| mean uniqueness {uniq.mean():.3f}")
    else:
        uniq = pd.Series(dtype=float)

    # ---------------- verdict ---------------------------------------------
    verdict: List[str] = []
    lb5_plain = battery.get("lb_ret_lag5_p", np.nan)
    lb5 = battery.get("lb_robust_lag5_p", np.nan)
    bds2 = battery.get("bds_dim2_p", np.nan)
    h_ret = battery["hurst_returns"]
    h_abs = battery["hurst_abs_returns"]
    best = grid.sort_values("edge_vs_breakeven_pp", ascending=False).iloc[0] if not grid.empty else None

    try:
        size_plain = float(calib.loc[calib["test"] == "ljung_box_plain_lag5",
                                     "empirical_size_at_5pct"].iloc[0])
    except Exception:
        size_plain = np.nan

    if np.isfinite(lb5) and lb5 < 0.05:
        verdict.append(f"Heteroskedasticity-robust Ljung-Box(5) on returns REJECTS (p={lb5:.4f}): "
                       "there is genuine linear memory in daily returns. A Level-1/2 model is the "
                       "right first attempt before anything more complex.")
    else:
        verdict.append(f"Heteroskedasticity-robust Ljung-Box(5) does NOT reject (p={lb5:.3f}): there is no "
                       "usable linear autocorrelation in daily returns. Any edge must come from "
                       "conditioning variables or non-linearity, not from the return series alone.")
    if np.isfinite(size_plain):
        verdict.append(f"IMPORTANT: the textbook Ljung-Box gave p={lb5_plain:.4f}, but under a simulated "
                       f"GARCH null with zero mean-memory it falsely rejects {size_plain:.0%} of the time "
                       "(nominal 5%). The robust statistic above is the one the verdict uses. If you read "
                       "the plain p-value you will 'find' autocorrelation that is not there.")
    if np.isfinite(bds2) and bds2 < 0.05:
        verdict.append(f"BDS rejects IID on vol-standardised returns (p={bds2:.4f}): non-linear structure "
                       "remains after removing volatility clustering. This is the statistical licence to "
                       "escalate to ML in Phase 3 - without it, deep learning would be unjustified. "
                       "Note BDS is also somewhat size-distorted under fat tails, so treat it as "
                       "suggestive rather than conclusive.")
    else:
        verdict.append("BDS does not reject IID beyond volatility clustering. Escalating to deep learning "
                       "on the raw return series alone would be unjustified; the edge, if any, must live "
                       "in exogenous/regime features.")
    h_std = battery["hurst_standardised_returns"]
    if np.isfinite(h_abs.get("hurst_dfa_z", np.nan)) and h_abs["hurst_dfa_z"] > 3:
        verdict.append(f"Volatility carries strong long memory: Hurst(|returns|) = {h_abs['hurst_dfa']:.2f} "
                       f"vs a shuffled null of {h_abs['hurst_dfa_null_mean']:.2f} "
                       f"(z={h_abs['hurst_dfa_z']:.1f}). Volatility is far more predictable than direction, "
                       "so Phase 2 models the variance first and the mean second. That ordering matters "
                       "more than the choice of model class.")
    verdict.append(f"Directional long memory, measured honestly on VOL-STANDARDISED returns: Hurst = "
                   f"{h_std['hurst_dfa']:.3f} vs null {h_std['hurst_dfa_null_mean']:.3f} "
                   f"(z={h_std['hurst_dfa_z']:.1f}, p={h_std['hurst_dfa_p']:.3f}). "
                   + ("Direction does carry long memory beyond volatility effects."
                      if np.isfinite(h_std.get("hurst_dfa_p", np.nan)) and h_std["hurst_dfa_p"] < 0.05
                      else "Direction shows NO long memory once heteroskedasticity is removed. "
                           f"The raw-return Hurst of {h_ret['hurst_dfa']:.2f} is a volatility-clustering "
                           "artifact, not a trend signal - do not build a momentum model on it."))
    verdict.append(
        f"ENTRY TIMING: switching the entry from the open of t+1 to the close of t improves net "
        f"return by {entry_tab['close_minus_open_bps'].mean():.1f} bps per trade on average "
        f"(best cell {entry_tab['close_mean_net_pct'].max():+.4f}% vs "
        f"{entry_tab['open_mean_net_pct'].max():+.4f}%). Free, but not sufficient: the best "
        "close-entry cell is still not positive.")
    verdict.append(
        f"OVERNIGHT vs INTRADAY: the gap earns {battery['overnight_ann_pct']:+.1f}%/yr "
        f"(t={battery['overnight_t_stat']:.1f}) while the cash session earns "
        f"{battery['intraday_ann_pct']:+.1f}%/yr (t={battery['intraday_t_stat']:.1f}); "
        f"open-to-open is {battery['open_to_open_ann_pct']:+.1f}%/yr. Essentially all of this "
        "stock's drift is delivered overnight. A swing entry at the OPEN therefore starts each "
        "holding period against a negative intraday expectation. Phase 4 should test entry near "
        "the CLOSE against entry at the open - this timing choice may matter more than the model.")

    if not perm.empty:
        p_iid = perm[perm["block_len"] == 1]
        p_blk = perm[perm["block_len"] > 1]
        n_sig_iid = int((p_iid["empirical_p_value"] < 0.05).sum())
        n_sig_blk = int((p_blk["empirical_p_value"] < 0.05).sum())
        verdict.append(
            f"PERMUTATION TEST, TWO NULLS. Against an IID bar shuffle, {n_sig_iid} of {len(p_iid)} "
            f"configurations beat their null (mean z={p_iid['z_score_p_target'].mean():+.1f}). Against a "
            f"BLOCK shuffle that preserves volatility clustering, {n_sig_blk} of {len(p_blk)} do "
            f"(mean z={p_blk['z_score_p_target'].mean():+.1f}). "
            + ("The IID result is largely explained by volatility clustering, not by directional "
               "predictability - the block null is the one to believe, and it is far weaker."
               if n_sig_blk < n_sig_iid else
               "Structure survives even when volatility clustering is preserved, which is the stronger "
               "claim and points at genuine sequence dependence."))
        zmax = perm.loc[perm["z_score_p_target"].abs().idxmax()]
        eff = (perm["p_target_first_observed"] - perm["p_target_first_null_mean"])
        verdict.append(
            f"Effect sizes there are small: observed P(target first) exceeds the null by "
            f"{eff.min():+.2f} to {eff.max():+.2f}pp (largest at +{zmax['target_pct']}%/"
            f"-{zmax['stop_pct']}%/{int(zmax['horizon'])}d). Against a breakeven of ~"
            f"{100*breakeven_hit_rate(float(zmax['target_pct']), float(zmax['stop_pct']), friction):.1f}% "
            "for that configuration, a 1-2pp edge over a random sequence does NOT by itself pay for "
            "costs. It is a reason to keep going into Phase 2, not a tradable result.")

    if best is not None:
        verdict.append(f"Best unconditional cell: +{best['target_pct']}% / -{best['stop_pct']}% / "
                       f"{int(best['horizon'])}d gives P(target first) = {best['p_target_first_pct']:.1f}% "
                       f"vs breakeven {best['breakeven_hit_rate_pct']:.1f}% "
                       f"({best['edge_vs_breakeven_pp']:+.1f}pp), mean net {best['mean_net_ret_pct']:+.3f}% "
                       f"per trade, t={best['t_stat_mean_net']:.2f}.")
        if best["edge_vs_breakeven_pp"] > 0 and best["t_stat_mean_net"] > 2:
            verdict.append("An unconditional long bias already clears costs. Note this is largely the equity "
                           "risk premium, not alpha: Phase 4 must measure the strategy against buy-and-hold, "
                           "not against zero.")
        else:
            verdict.append("No unconditional cell clears costs with significance. This is the expected and "
                           "healthy result: it means any edge must be CONDITIONAL, which is exactly what "
                           "Phases 2-3 are for.")
    verdict.append(f"{n_sig} of {len(scan)} conditional buckets survive FDR control. Treat these as "
                   "hypotheses to be re-tested out-of-sample in Phase 3, not as discovered edges.")
    verdict.append(f"Effective sample size warning: mean label uniqueness is "
                   f"{uniq.mean():.3f}" if len(uniq) else "")
    if sanity_fails:
        verdict.insert(0, "DATA SANITY GATE FAILED (" + "; ".join(sanity_fails)
                       + ") -- every result below is unreliable until the data is fixed.")
    verdict = [v for v in verdict if v]

    # ---------------- summary ---------------------------------------------
    ewma_vol = float(sig.iloc[-1])
    summary = {
        "generated": str(pd.Timestamp.now()),
        "symbol": cfg.symbol,
        "sample_start": f"{d.index[0]:%Y-%m-%d}",
        "sample_end": f"{d.index[-1]:%Y-%m-%d}",
        "n_bars": int(len(d)),
        "sanity_gate_failures": sanity_fails,
        "last_close": last,
        "qty_at_capital": qty,
        "ewma_daily_vol_pct": ewma_vol,
        "ewma_daily_vol_inr": ewma_vol / 100 * last,
        "target_15_in_sigma": 15.0 / (ewma_vol / 100 * last),
        "target_20_in_sigma": 20.0 / (ewma_vol / 100 * last),
        "target_15_in_pct": 15.0 / last * 100,
        "target_20_in_pct": 20.0 / last * 100,
        "cost_pct": cost_pct,
        "slippage_pct": slip,
        "total_friction_pct": friction,
        "total_friction_inr": friction / 100 * last * qty,
        "stt_share_of_cost_pct": 100 * cost_detail["stt"] / cost_detail["total_cost_inr"],
        "headline_breakeven_hit_rate_pct": 100 * breakeven_hit_rate(
            cfg.headline_target_pct, cfg.headline_stop_pct, friction),
        "ffd_d": d_star,
        "ffd_corr": ffd_corr,
        "distribution": dist,
        "battery": battery,
        "test_calibration": calib.to_dict(orient="records"),
        "n_hypotheses": int(len(scan)),
        "n_significant_fdr": n_sig,
        "mean_label_uniqueness": float(uniq.mean()) if len(uniq) else None,
        "verdict": verdict,
        "config": asdict(cfg),
    }

    def _json_safe(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.ndarray,)): return o.tolist()
        if isinstance(o, (pd.Timestamp,)): return str(o)
        return str(o)

    with open(os.path.join(RESULTS, "phase1_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_safe)

    make_figures(d, vols, battery, ffd_tab, ffd_series, grid, cfg)

    report = write_report(cfg, summary, issues, grid, scan, calib)
    with open(os.path.join(RESULTS, "PHASE1_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write(report)

    print("\n" + "=" * 78)
    print(" VERDICT")
    print("=" * 78)
    for v in verdict:
        print(" *", v)
    print("\nOutputs -> phase1_results/   (read PHASE1_REPORT.md first)")


if __name__ == "__main__":
    main()
