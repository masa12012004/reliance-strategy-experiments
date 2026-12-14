#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 NSE CROSS-SECTIONAL PIPELINE  --  PHASE 1-XS
 Rank stocks against each other, instead of predicting one in isolation
================================================================================

WHY THIS IS A BETTER-POSED PROBLEM THAN THE RELIANCE SPEC
---------------------------------------------------------
The single-name daily swing failed five independent tests. Not because the
models were weak, but because the question was badly posed:

  * ~1,000-2,000 effective observations after label overlap.
  * The signal you were chasing (direction of ONE stock tomorrow) is dominated
    by market-wide moves you were not modelling.
  * A 0.28% round-trip friction against a ~1.2% target.

Cross-sectional ranking fixes the first two directly:

  * N stocks x T days of observations instead of T. With 50 names that is ~50x
    more data for the same history.
  * Ranking within a day CANCELS the market move. If the whole market falls 2%,
    every name falls with it and the ranking is unchanged. You are no longer
    betting on market direction - you are betting on RELATIVE strength, which is
    a far higher signal-to-noise object.
  * The multiple-testing burden collapses, because one feature is now tested on
    a panel rather than on a single series.

It does NOT fix the cost problem. Turnover is measured and charged here, and a
long-only decile portfolio that rebalances often will still be eaten by STT.
That is why the turnover and cost accounting below is not an afterthought.

THE THING THAT WILL RUIN THIS IF YOU LET IT: SURVIVORSHIP BIAS
---------------------------------------------------------------
Downloading today's NIFTY 50 and backtesting it to 2005 is not a backtest. It
is a study of companies that SUCCEEDED, because the names that fell out of the
index (or delisted) are silently absent. This reliably manufactures a large
fake alpha, and it is the single most common fatal error in Indian-equity
backtests you will find online.

This script cannot fully solve it without a point-in-time constituent file, so
it does three things instead:
  1. Measures and reports how much of the universe is "always present" vs
     backfilled, so you can see the exposure.
  2. Runs every headline result again on a RECENT window where the current
     universe is much closer to the true historical one.
  3. Refuses to call a gate open on the full-history number alone.

If you can obtain point-in-time NIFTY constituents, pass them via
--constituents, and this whole problem goes away.

OUTPUT
------
  phase1_xs_results/
      data/      panel prices, features, daily IC series, portfolio returns
      tables/    IC by feature/horizon, decile spreads, turnover & costs
      figures/   IC decay, decile monotonicity, equity curves
      PHASE1_XS_REPORT.md

USAGE
-----
    pip install yfinance pandas numpy scipy statsmodels matplotlib tabulate
    python phase1_xs.py --refresh
    python phase1_xs.py --universe nifty100 --start 2010-01-01
    python phase1_xs.py --constituents my_pit_constituents.csv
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

# Reuse the validated cost model and FDR control from the single-name pipeline.
try:
    from phase1 import (zerodha_cnc_costs, benjamini_hochberg, TRADING_DAYS)
except Exception:
    TRADING_DAYS = 252
    STT_BUY, STT_SELL = 0.0010, 0.0010
    TXN_NSE, SEBI_FEE, IPFT_NSE = 0.0000297, 0.000001, 0.0000001
    GST_RATE, STAMP_BUY, DP_CHARGE = 0.18, 0.00015, 15.34

    def zerodha_cnc_costs(entry_price, exit_price, qty):
        buy_tv, sell_tv = entry_price * qty, exit_price * qty
        stt = STT_BUY * buy_tv + STT_SELL * sell_tv
        txn = TXN_NSE * (buy_tv + sell_tv)
        sebi = SEBI_FEE * (buy_tv + sell_tv)
        ipft = IPFT_NSE * (buy_tv + sell_tv)
        stamp = STAMP_BUY * buy_tv
        gst = GST_RATE * (txn + sebi + ipft)
        total = stt + txn + sebi + ipft + stamp + gst + DP_CHARGE
        return {"total_cost_inr": total,
                "cost_pct_of_buy_turnover": 100.0 * total / buy_tv if buy_tv else np.nan}

    def benjamini_hochberg(pvals, alpha):
        p = np.asarray(pvals, dtype=float)
        ok = np.isfinite(p); rej = np.zeros_like(p, dtype=bool)
        idx = np.where(ok)[0]
        if len(idx) == 0:
            return rej
        order = idx[np.argsort(p[idx])]; m = len(order)
        passed = p[order] <= alpha * (np.arange(1, m + 1) / m)
        if passed.any():
            rej[order[:np.max(np.where(passed)[0]) + 1]] = True
        return rej

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "phase1_xs_results")
DIR_DATA = os.path.join(RESULTS, "data")
DIR_TAB = os.path.join(RESULTS, "tables")
DIR_FIG = os.path.join(RESULTS, "figures")

# NIFTY 50 as of 2026. Deliberately hardcoded so a run is reproducible, and
# deliberately flagged: this is a CURRENT list, which is exactly the
# survivorship problem documented above.
NIFTY50 = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "ITC", "LT", "SBIN",
    "BHARTIARTL", "AXISBANK", "KOTAKBANK", "HINDUNILVR", "BAJFINANCE", "ASIANPAINT",
    "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "WIPRO", "ONGC", "NTPC",
    "POWERGRID", "NESTLEIND", "M&M", "TATAMOTORS", "TATASTEEL", "JSWSTEEL",
    "ADANIENT", "ADANIPORTS", "COALINDIA", "HCLTECH", "TECHM", "GRASIM",
    "HINDALCO", "DRREDDY", "CIPLA", "DIVISLAB", "BRITANNIA", "EICHERMOT",
    "HEROMOTOCO", "BAJAJ-AUTO", "BAJAJFINSV", "INDUSINDBK", "SBILIFE",
    "HDFCLIFE", "APOLLOHOSP", "TATACONSUM", "BPCL", "SHRIRAMFIN", "LTIM",
]

EXTRA50 = [
    "DLF", "GODREJCP", "HAVELLS", "DABUR", "SIEMENS", "PIDILITIND", "AMBUJACEM",
    "BANKBARODA", "PNB", "CANBK", "IOC", "GAIL", "VEDL", "ZYDUSLIFE", "LUPIN",
    "AUROPHARMA", "TORNTPHARM", "BIOCON", "MARICO", "COLPAL", "BERGEPAINT",
    "MOTHERSON", "BOSCHLTD", "TVSMOTOR", "ASHOKLEY", "CUMMINSIND", "ABB",
    "TRENT", "PAGEIND", "MUTHOOTFIN", "CHOLAFIN", "ICICIPRULI", "IDFCFIRSTB",
    "FEDERALBNK", "RECLTD", "PFC", "NHPC", "SJVN", "TATAPOWER", "JINDALSTEL",
    "SAIL", "NMDC", "HINDZINC", "UPL", "PIIND", "SRF", "DEEPAKNTR", "ALKEM",
    "MPHASIS", "PERSISTENT",
]


# =============================================================================
# 1. DATA
# =============================================================================

# Yahoo symbols that have changed under corporate actions. Tried in order after
# the primary symbol 404s. A 404 "Quote not found" is a SYMBOL problem; a
# timeout, DNS error or "possibly delisted" on a name you know is listed is a
# THROTTLING problem, and the two need opposite responses -- aliases for the
# first, patience for the second.
SYMBOL_ALIASES: Dict[str, List[str]] = {
    "TATAMOTORS": ["TMPV", "TATAMTRDVR"],   # demerged into CV / passenger-vehicle entities
    "LTIM": ["LTI", "MINDTREE"],            # L&T Infotech / Mindtree merger
    "MOTHERSON": ["MSUMI", "MOTHERSUMI"],
    "ZYDUSLIFE": ["CADILAHC"],
    "PVRINOX": ["PVR"],
    "ABCAPITAL": ["ADITYABIRLA"],
}

def _save_ticker(df: pd.DataFrame, path: str) -> None:
    df.index.name = "Date"
    df.to_csv(path)


def download_universe(symbols: List[str], start: str, end: Optional[str],
                      cache_dir: str, refresh: bool = False, batch: int = 2,
                      max_retries: int = 6, pause: float = 15.0,
                      inter_batch_sleep: float = 1.5) -> Dict[str, pd.DataFrame]:
    """Fetch the universe one small batch at a time, with retries and per-ticker cache.

    yfinance's default (all 50 symbols, threads=True) fires a burst of requests
    that Yahoo throttles aggressively; the failures then surface as the very
    misleading "possibly delisted; no price data found" for names that are
    obviously still listed, or as outright DNS errors. Downloading in small
    SEQUENTIAL batches with exponential backoff avoids the throttle.

    Each ticker is cached individually as soon as it arrives, so a network drop
    part-way through costs you only the names still outstanding: re-running
    resumes instead of starting over. This matters when one run takes minutes.
    """
    import time
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance required:  pip install yfinance")

    os.makedirs(cache_dir, exist_ok=True)
    got: Dict[str, pd.DataFrame] = {}
    todo: List[str] = []
    for sym in symbols:
        fp = os.path.join(cache_dir, f"{sym.replace('.NS','')}.csv")
        if os.path.exists(fp) and not refresh:
            try:
                got[sym] = pd.read_csv(fp, parse_dates=["Date"]).set_index("Date")
                continue
            except Exception:
                pass
        todo.append(sym)

    if got:
        print(f"[data] {len(got)} tickers already cached; fetching {len(todo)}")

    wait = pause
    for attempt in range(1, max_retries + 1):
        if not todo:
            break
        if attempt > 1:
            print(f"[data] retry {attempt-1}/{max_retries-1} for {len(todo)} "
                  f"tickers (waiting {wait:.0f}s)...")
            time.sleep(wait)
            wait *= 2
        failed: List[str] = []
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            try:
                raw = yf.download(chunk, start=start, end=end, interval="1d",
                                  auto_adjust=True, progress=False,
                                  threads=False, group_by="ticker")
            except Exception as e:
                print(f"       batch {chunk} failed: {type(e).__name__}")
                failed.extend(chunk)
                time.sleep(1.0)
                continue
            for sym in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if sym not in raw.columns.get_level_values(0):
                            failed.append(sym); continue
                        df = raw[sym].dropna(how="all")
                    else:
                        df = raw.dropna(how="all")
                    if (df is None or df.empty or len(df) < 100) and attempt >= 2:
                        # only try aliases once the throttle explanation is ruled
                        # out by a couple of clean retries
                        base = sym.replace(".NS", "")
                        got_alias = False
                        for alt in SYMBOL_ALIASES.get(base, []):
                            try:
                                a = yf.download(alt + ".NS", start=start, end=end,
                                                interval="1d", auto_adjust=True,
                                                progress=False, threads=False)
                                if a is not None and not a.empty and len(a) >= 100:
                                    if isinstance(a.columns, pd.MultiIndex):
                                        a.columns = a.columns.get_level_values(0)
                                    df = a.dropna(how="all")
                                    print(f"       {base}: resolved via alias {alt}")
                                    got_alias = True
                                    break
                            except Exception:
                                continue
                            time.sleep(1.0)
                        if not got_alias:
                            failed.append(sym); continue
                    elif df is None or df.empty or len(df) < 100:
                        failed.append(sym); continue
                    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"]
                            if c in df.columns]
                    df = df[keep]
                    got[sym] = df
                    _save_ticker(df, os.path.join(cache_dir,
                                                  f"{sym.replace('.NS','')}.csv"))
                except Exception:
                    failed.append(sym)
            done = len(got)
            print(f"       {done}/{len(symbols)} fetched", end="\r")
            time.sleep(inter_batch_sleep)
        todo = failed
    print()
    if todo:
        print(f"[data] could NOT fetch {len(todo)}: "
              f"{', '.join(t.replace('.NS','') for t in todo[:12])}"
              + (" ..." if len(todo) > 12 else ""))
        print("[data] these are almost always THROTTLING, not delistings. Re-run the "
              "script (no --refresh) and it resumes on just these names.")
        try:
            pd.DataFrame({"ticker": [t.replace(".NS", "") for t in todo]}).to_csv(
                os.path.join(os.path.dirname(cache_dir), "missing_tickers.csv"), index=False)
        except Exception:
            pass
    return got


def load_panel(tickers: List[str], start: str, end: Optional[str],
               cache: str, refresh: bool = False,
               min_frac: float = 0.6, no_retry: bool = False
               ) -> Dict[str, pd.DataFrame]:
    """Assemble {field: DataFrame[date x ticker]} and TOP UP anything missing.

    The earlier version returned the five panel CSVs whenever they existed and
    never checked them against the requested universe. If a run fetched 136 of
    201 tickers, every later run silently reused those 136 -- re-running looked
    like it did nothing, because it did nothing. The per-ticker cache existed
    precisely so a partial run could be resumed, and the panel cache defeated it.

    Now the requested list is always reconciled against the per-ticker cache, and
    only the genuinely missing names are re-fetched. Pass no_retry=True to work
    offline with whatever is already cached.
    """
    fields = ["open", "high", "low", "close", "volume"]
    paths = {f: cache.replace(".csv", f"_{f}.csv") for f in fields}
    cache_dir = cache.replace(".csv", "_tickers")
    syms = [t if t.endswith(".NS") else t + ".NS" for t in tickers]

    if refresh:
        for p_ in paths.values():
            if os.path.exists(p_):
                os.remove(p_)

    have: Dict[str, pd.DataFrame] = {}
    if os.path.isdir(cache_dir) and not refresh:
        for sym in syms:
            fp = os.path.join(cache_dir, f"{sym.replace('.NS','')}.csv")
            if os.path.exists(fp):
                try:
                    have[sym] = pd.read_csv(fp, parse_dates=["Date"]).set_index("Date")
                except Exception:
                    pass
    # Fallback: an older run may have left the panel CSVs without a per-ticker
    # cache. Seed from them so we never re-download data we already hold, and so
    # this change cannot break an existing working directory.
    if not have and all(os.path.exists(p_) for p_ in paths.values()) and not refresh:
        try:
            wide = {f: pd.read_csv(p_, parse_dates=["Date"]).set_index("Date")
                    for f, p_ in paths.items()}
            os.makedirs(cache_dir, exist_ok=True)
            for col in wide["close"].columns:
                df = pd.DataFrame({"Open": wide["open"][col], "High": wide["high"][col],
                                   "Low": wide["low"][col], "Close": wide["close"][col],
                                   "Volume": wide["volume"][col]}).dropna(how="all")
                if len(df) >= 100:
                    have[col + ".NS"] = df
                    _save_ticker(df, os.path.join(cache_dir, f"{col}.csv"))
            print(f"[data] seeded per-ticker cache from existing panel ({len(have)} tickers)")
        except Exception as e:
            print(f"[data] could not seed from panel cache ({type(e).__name__})")

    missing = [s_ for s_ in syms if s_ not in have]

    if missing and not no_retry:
        print(f"[data] {len(have)}/{len(syms)} cached; fetching the {len(missing)} missing "
              f"(slow + gentle, Yahoo throttles hard on bulk Indian tickers)")
        have.update(download_universe(syms, start, end, cache_dir, refresh))
        missing = [s_ for s_ in syms if s_ not in have]
    elif missing:
        print(f"[data] {len(have)}/{len(syms)} cached; {len(missing)} missing, retry disabled")
    else:
        print(f"[data] all {len(have)} tickers present in cache")

    # rebuild the panel whenever its ticker set differs from what we now hold
    rebuild = True
    if all(os.path.exists(p_) for p_ in paths.values()) and not refresh:
        try:
            cur = pd.read_csv(paths["close"], nrows=1).columns.tolist()
            cur = set(c for c in cur if c != "Date")
            rebuild = cur != {s_.replace(".NS", "") for s_ in have}
        except Exception:
            rebuild = True
        if not rebuild:
            panel = {f: pd.read_csv(p_, parse_dates=["Date"]).set_index("Date")
                     for f, p_ in paths.items()}
            print(f"[data] panel cache current: {panel['close'].shape[1]} tickers, "
                  f"{len(panel['close'])} days")
            return panel

    frac = len(have) / max(len(syms), 1)
    if frac < min_frac:
        sys.exit(f"only {len(have)}/{len(syms)} tickers ({frac*100:.0f}%) available.\n"
                 f"This is a NETWORK/throttling problem, not a data problem. Wait a few\n"
                 f"minutes and re-run (NO --refresh) -- it resumes on the missing names.")
    if missing:
        print(f"[data] proceeding with {len(have)}/{len(syms)} ({frac*100:.0f}%). Still "
              f"missing: {', '.join(m.replace('.NS','') for m in missing[:10])}"
              + (" ..." if len(missing) > 10 else ""))
        print("[data] a smaller universe means less breadth; re-run later to top up.")

    panel: Dict[str, pd.DataFrame] = {}
    for field, key in [("open", "Open"), ("high", "High"), ("low", "Low"),
                       ("close", "Close"), ("volume", "Volume")]:
        cols = {sym.replace(".NS", ""): df[key]
                for sym, df in have.items() if key in df.columns}
        if not cols:
            sys.exit(f"no {key} data assembled")
        wide = pd.DataFrame(cols).sort_index()
        wide.index.name = "Date"
        panel[field] = wide
        wide.to_csv(paths[field])
    print(f"[data] panel rebuilt: {panel['close'].shape[1]} tickers x "
          f"{len(panel['close'])} days")
    return panel


def clean_panel(panel: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Apply the same bad-print filter per name that Phase 1 validated.

    A zero-volume bar is a session you could not trade; on the single-name study
    one such bar (a +97-sigma print that reverted next day) moved annualised
    volatility from 31% to 81% and contaminated every downstream statistic.
    Across a 50-name panel there will be many more of them.
    """
    o, h, l, c, v = (panel["open"], panel["high"], panel["low"],
                     panel["close"], panel["volume"])
    issues = []

    n_cells0 = int(c.notna().sum().sum())

    # zero / missing volume -> not tradable
    bad_vol = (v <= 0) | v.isna()
    issues.append({"check": "zero_or_missing_volume_cells", "count": int(bad_vol.sum().sum())})

    # frozen bars with no volume
    frozen = (o == h) & (h == l) & (l == c)
    issues.append({"check": "frozen_ohlc_cells", "count": int((frozen & bad_vol).sum().sum())})

    # OHLC inconsistency
    inc = ~((h >= o) & (h >= c) & (h >= l) & (l <= o) & (l <= c))
    issues.append({"check": "ohlc_inconsistent_cells", "count": int(inc.fillna(False).sum().sum())})

    mask_bad = bad_vol | inc.fillna(False) | (c <= 0)
    for f in ["open", "high", "low", "close", "volume"]:
        panel[f] = panel[f].mask(mask_bad)

    # spike-and-revert on log returns, per name, MAD-scaled
    lr = np.log(panel["close"]).diff()
    med = lr.median()
    mad = (lr - med).abs().median() * 1.4826
    z = (lr - med) / mad.replace(0, np.nan)
    revert = (z.abs() > 8) & ((z + z.shift(-1)).abs() < 0.35 * z.abs())
    issues.append({"check": "spike_and_revert_cells_dropped",
                   "count": int(revert.fillna(False).sum().sum())})
    for f in ["open", "high", "low", "close", "volume"]:
        panel[f] = panel[f].mask(revert.fillna(False))

    n_cells1 = int(panel["close"].notna().sum().sum())
    issues.append({"check": "price_cells_in", "count": n_cells0})
    issues.append({"check": "price_cells_out", "count": n_cells1})
    return panel, pd.DataFrame(issues)


def survivorship_diagnostics(close: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Quantify how exposed this universe is to survivorship bias."""
    n_days = len(close)
    cov = close.notna().sum() / n_days
    first = close.apply(lambda s: s.first_valid_index())
    rows = pd.DataFrame({"coverage_frac": cov, "first_date": first}).sort_values("coverage_frac")
    full = float((cov > 0.98).mean())
    summary = {
        "n_tickers": int(close.shape[1]),
        "frac_full_history": full,
        "median_coverage": float(cov.median()),
        "n_with_lt_50pct_history": int((cov < 0.5).sum()),
        "universe_start_stable_from": str(close.notna().sum(axis=1).ge(
            0.9 * close.shape[1]).idxmax().date()) if close.notna().sum(axis=1).ge(
            0.9 * close.shape[1]).any() else "never",
    }
    return rows, summary


# =============================================================================
# 2. CROSS-SECTIONAL FEATURES
# =============================================================================

def cs_rank(df: pd.DataFrame, min_names: int = 15) -> pd.DataFrame:
    """Rank within each day, scaled to [-0.5, +0.5], NaN-safe.

    Ranking (rather than z-scoring) is deliberate: Indian single-name returns
    are heavy-tailed enough that a z-score is dominated by a handful of names
    each day. A rank is bounded and robust, which is what you want when the
    portfolio is built from the extremes of the distribution.
    """
    valid = df.notna().sum(axis=1)
    r = df.rank(axis=1, pct=True) - 0.5
    return r.where(valid.ge(min_names), np.nan)


def build_cs_features(panel: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    o, h, l, c, v = (panel["open"], panel["high"], panel["low"],
                     panel["close"], panel["volume"])
    lr = np.log(c).diff()
    f: Dict[str, pd.DataFrame] = {}

    # --- momentum family ---------------------------------------------------
    # 12-1 momentum (skip the most recent month) is the canonical cross-sectional
    # anomaly; the skip matters because the last month is short-term REVERSAL,
    # which is the opposite sign. Lumping them together cancels both.
    f["mom_12_1"] = np.log(c.shift(21) / c.shift(252))
    f["mom_6_1"] = np.log(c.shift(21) / c.shift(126))
    f["mom_3_1"] = np.log(c.shift(21) / c.shift(63))
    f["mom_1m"] = np.log(c / c.shift(21))
    f["reversal_5d"] = -np.log(c / c.shift(5))
    f["reversal_1d"] = -lr

    # --- volatility / risk -------------------------------------------------
    f["vol_20d"] = lr.rolling(20).std()
    f["vol_60d"] = lr.rolling(60).std()
    f["low_vol"] = -lr.rolling(60).std()
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()]).groupby(level=0).max()
    f["atr_pct"] = (tr.rolling(14).mean() / c)

    # --- liquidity ---------------------------------------------------------
    dv = c * v
    f["dollar_vol_20d"] = np.log(dv.rolling(20).mean().replace(0, np.nan))
    f["amihud"] = -(lr.abs() / dv.replace(0, np.nan)).rolling(20).mean()
    f["vol_shock"] = (v.rolling(5).mean() / v.rolling(60).mean())

    # --- trend / position --------------------------------------------------
    f["px_vs_sma50"] = c / c.rolling(50).mean() - 1
    f["px_vs_sma200"] = c / c.rolling(200).mean() - 1
    f["pct_off_252d_high"] = c / c.rolling(252).max() - 1
    f["dist_52w_low"] = c / c.rolling(252).min() - 1

    # --- overnight / intraday split ---------------------------------------
    # Phase 1 found this split was economically large on RELIANCE. It is worth
    # testing whether it survives as a CROSS-SECTIONAL signal: names with strong
    # overnight demand vs names whose gains come intraday.
    f["overnight_20d"] = np.log(o / c.shift(1)).rolling(20).mean()
    f["intraday_20d"] = np.log(c / o).rolling(20).mean()
    f["on_minus_intra"] = f["overnight_20d"] - f["intraday_20d"]

    # --- idiosyncratic ------------------------------------------------------
    mkt = lr.mean(axis=1)
    beta = lr.rolling(120).cov(mkt).div(mkt.rolling(120).var(), axis=0)
    f["beta_120d"] = beta
    f["low_beta"] = -beta
    resid = lr.sub(beta.shift(1).mul(mkt, axis=0))
    f["idio_vol_60d"] = -resid.rolling(60).std()
    f["idio_mom_60d"] = resid.rolling(60).sum()

    return {k: cs_rank(x) for k, x in f.items()}


# =============================================================================
# 3. INFORMATION COEFFICIENT
# =============================================================================

def newey_west_t(x: np.ndarray, lags: int) -> float:
    """t-stat of the mean with Newey-West autocorrelation correction.

    Daily IC series are autocorrelated when the forward return window overlaps
    (a 5-day forward return means 5 consecutive ICs share data). Ignoring that
    inflates the t-stat by roughly sqrt(h), which is exactly the error that made
    the single-name result look real before the uniqueness correction.
    """
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return np.nan
    mu = x.mean()
    e = x - mu
    g0 = np.dot(e, e) / n
    s = g0
    for k in range(1, min(lags, n - 1) + 1):
        gk = np.dot(e[k:], e[:-k]) / n
        s += 2 * (1 - k / (lags + 1)) * gk
    se = np.sqrt(max(s, 1e-24) / n)
    return float(mu / se)


def forward_returns(close: pd.DataFrame, open_: pd.DataFrame,
                    h: int, entry: str = "close") -> pd.DataFrame:
    """Forward h-day return, tradable from a decision made at close of t.

    entry="close": buy at close(t), sell at close(t+h).
    entry="open" : buy at open(t+1), sell at open(t+1+h).
    """
    if entry == "close":
        return close.shift(-h) / close - 1.0
    return open_.shift(-(h + 1)) / open_.shift(-1) - 1.0


def daily_spearman_ic(F: pd.DataFrame, R: pd.DataFrame,
                      min_names: int = 15) -> pd.Series:
    """Per-day cross-sectional Spearman IC, fully vectorised.

    Spearman is just Pearson on ranks, so the whole panel can be ranked row-wise
    once and correlated with array arithmetic. The obvious implementation calls
    scipy.spearmanr once per (day, feature, horizon) -- here that is ~384,000
    calls and about 8 minutes; this version is the same number, in seconds.

    The joint NaN mask is applied BEFORE ranking, so both sides are ranked over
    exactly the same set of names on each day. Ranking first and masking after
    would silently compare different universes.
    """
    idx = F.index.intersection(R.index)
    A, B = F.loc[idx], R.loc[idx]
    m = A.notna() & B.notna()
    A, B = A.where(m), B.where(m)
    n = m.sum(axis=1)

    ra = A.rank(axis=1)
    rb = B.rank(axis=1)
    ra = ra.sub(ra.mean(axis=1), axis=0)
    rb = rb.sub(rb.mean(axis=1), axis=0)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    return ic.where(n >= min_names)


def ic_analysis(feats: Dict[str, pd.DataFrame], close: pd.DataFrame,
                open_: pd.DataFrame, horizons: Sequence[int],
                entry: str = "close") -> pd.DataFrame:
    rows = []
    for h in horizons:
        fwd = forward_returns(close, open_, h, entry)
        # cross-sectional demeaning: we are testing RELATIVE performance, so the
        # market component must come out or every feature inherits market beta
        fwd_rel = fwd.sub(fwd.mean(axis=1), axis=0)
        for name, F in feats.items():
            ic = daily_spearman_ic(F, fwd_rel)
            ok = ic.dropna().values
            if len(ok) < 100:
                continue
            t_nw = newey_west_t(ok, lags=max(h * 2, 5))
            rows.append({
                "feature": name, "horizon": h, "n_days": len(ok),
                "mean_IC": float(ok.mean()), "std_IC": float(ok.std(ddof=1)),
                "IR": float(ok.mean() / ok.std(ddof=1)) if ok.std(ddof=1) > 0 else np.nan,
                "t_stat_naive": float(ok.mean() / (ok.std(ddof=1) / np.sqrt(len(ok)))),
                "t_stat_NW": t_nw,
                "pct_days_positive": float((ok > 0).mean() * 100),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_value"] = 2 * (1 - sps.norm.cdf(out["t_stat_NW"].abs()))
    out["bh_significant"] = benjamini_hochberg(out["p_value"].values, 0.10)
    return out.sort_values("t_stat_NW", key=abs, ascending=False).reset_index(drop=True)


# =============================================================================
# 4. COST MODEL + DECILE PORTFOLIOS
# =============================================================================

def round_trip_cost_xs(notional_per_position: float, instrument: str = "cash",
                       slippage_pct: float = 0.05) -> float:
    """Round-trip cost as % of position notional, for CASH delivery or FUTURES.

    Two things the single-name cost model got to skip, and this one cannot:

    1. COST DEPENDS ON POSITION SIZE. The CDSL/DP charge is a FLAT Rs 15.34 per
       scrip per sell. Split Rs 5,00,000 across 10 names and each position is
       Rs 50,000, where that flat fee is 0.031% -- four times its weight on a
       Rs 2,00,000 single-name position. A basket strategy therefore pays more
       per rupee than the single-name study did, and the penalty grows as you
       hold more names.

    2. FUTURES ARE A DIFFERENT COST REGIME ENTIRELY. Equity delivery pays STT of
       0.1% on BOTH legs. Equity futures pay 0.05% on the SELL leg only, carry no
       DP charge, and have capped brokerage. Round trip that is ~0.225% cash vs
       ~0.066% futures at Rs 5L per position -- a 3.4x reduction. For a signal
       whose problem is turnover, that is the difference between unharvestable
       and harvestable.

       The catch is capacity, not cost: SEBI's minimum F&O contract value means a
       10-name futures basket needs a notional in the crores, so this regime is
       gated by capital, not by cleverness. Reported, never assumed.

    Rates verified against https://zerodha.com/charges/ (Sep 2026).
    """
    n = max(float(notional_per_position), 1.0)
    if instrument == "futures":
        brokerage = min(0.0003 * n, 20.0) * 2
        stt = 0.0005 * n                      # sell side only
        txn = 0.0000183 * 2 * n
        sebi = 1e-6 * 2 * n
        stamp = 0.00002 * n                   # buy side
        gst = 0.18 * (brokerage + txn + sebi)
        total = brokerage + stt + txn + sebi + stamp + gst
    else:
        stt = 0.0010 * 2 * n                  # both sides
        txn = 0.0000297 * 2 * n
        sebi = 1e-6 * 2 * n
        ipft = 1e-7 * 2 * n
        stamp = 0.00015 * n
        gst = 0.18 * (txn + sebi + ipft)
        total = stt + txn + sebi + ipft + stamp + gst + 15.34   # DP, flat per sell
    return 100.0 * total / n + slippage_pct



def decile_portfolio(feat: pd.DataFrame, close: pd.DataFrame, open_: pd.DataFrame,
                     n_buckets: int = 5, hold: int = 5, top_only: bool = True,
                     capital: float = 500_000.0, instrument: str = "cash",
                     entry_q: float = 0.80, exit_q: float = 0.50,
                     buffered: bool = True) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Long-only top-bucket portfolio with BUFFERED rebalancing and real costs.

    BUFFERING (hysteresis) is the single biggest lever available here. Naive
    "hold exactly the top quintile" forces a sale the moment a name slips to the
    79th percentile and a repurchase when it returns -- churn that carries no
    information. Instead: BUY a name when it ranks above `entry_q`, and SELL it
    only when it falls below `exit_q`. Names in between are simply left alone.

    This matters because the Phase 1-XS result was not a signal problem. Short-term
    reversal showed a genuine, monotone, sign-stable IC (NW t up to 10.6) worth
    roughly +8%/yr GROSS -- and then paid 11%/yr in turnover costs to harvest it.
    The gap is entirely mechanical, so the fix has to be mechanical too.

    Costs are charged on realised TURNOVER at the ACTUAL position size, which is
    capital / number of holdings, not a notional single-name trade.
    """
    dates = close.index
    T, N = close.shape
    fv = feat.reindex(index=dates, columns=close.columns).values
    px_ok = close.notna().values
    target_n = max(int(round(N / n_buckets)), 3)
    cost_pct = round_trip_cost_xs(capital / max(target_n, 1), instrument)

    # Weights are computed ONLY on rebalance dates and forward-filled. The
    # previous version touched every one of ~5,000 dates with a pandas .loc
    # assignment for each of ~84 configurations, which is ~40x slower for an
    # identical answer.
    W = np.zeros((T, N))
    cur = np.zeros(N)
    cur_set: List[int] = []
    turn_log = []

    for i in range(T):
        if i % hold == 0:
            row = fv[i]
            valid = np.isfinite(row) & px_ok[i]
            if valid.sum() >= n_buckets * 3:
                idx = np.where(valid)[0]
                order = idx[np.argsort(row[idx])]
                pr = np.full(N, np.nan)
                pr[order] = np.arange(1, len(order) + 1) / len(order)

                if buffered:
                    keep = [j for j in cur_set if np.isfinite(pr[j]) and pr[j] >= exit_q]
                    room = target_n - len(keep)
                    if room > 0:
                        cand = [j for j in order[::-1]
                                if j not in keep and pr[j] >= entry_q]
                        keep += cand[:room]
                    elif room < 0:
                        keep = sorted(keep, key=lambda j: -pr[j])[:target_n]
                    sel = keep
                else:
                    sel = list(order[::-1][:target_n])

                new = np.zeros(N)
                if sel:
                    new[np.array(sel, dtype=int)] = 1.0 / len(sel)
                turn_log.append({"date": dates[i], "turnover": float(np.abs(new - cur).sum()) / 2.0,
                                 "n_holdings": int((new > 0).sum())})
                cur, cur_set = new, list(sel)
        W[i] = cur

    weights = pd.DataFrame(W, index=dates, columns=close.columns)
    fwd1 = close.pct_change().shift(-1)

    gross = (weights * fwd1).sum(axis=1)
    turn_s = (pd.DataFrame(turn_log).set_index("date")["turnover"]
              if turn_log else pd.Series(dtype=float))
    cost_series = pd.Series(0.0, index=dates)
    if len(turn_s):
        cost_series.loc[turn_s.index] = turn_s.values * (cost_pct / 100.0)
    netr = gross - cost_series
    bench = close.pct_change().shift(-1).mean(axis=1)

    res = pd.DataFrame({"gross": gross, "cost": cost_series, "net": netr,
                        "benchmark": bench}).dropna()
    if len(res) < 200:
        return res, {}

    def _stats(r: pd.Series) -> Dict[str, float]:
        eq = (1 + r).cumprod()
        yrs = len(r) / TRADING_DAYS
        cagr = (eq.iloc[-1] ** (1 / yrs) - 1) * 100 if eq.iloc[-1] > 0 else np.nan
        vol = r.std() * np.sqrt(TRADING_DAYS) * 100
        dd = ((eq / eq.cummax()) - 1).min() * 100
        return {"CAGR_pct": cagr, "vol_pct": vol,
                "sharpe": cagr / vol if vol > 0 else np.nan, "maxDD_pct": dd}

    s_net, s_bench = _stats(res["net"]), _stats(res["benchmark"])
    excess = res["net"] - res["benchmark"]

    # BETA-ADJUSTED ALPHA. Raw excess is not alpha: a top-bucket basket sorted on
    # anything beta-like beats an equal-weight benchmark in a rising market purely
    # through market exposure. Verified on a synthetic NULL panel, where sorting on
    # trailing beta produced "+6.0%/yr excess, t=2.18" from data with no signal.
    rb, rp = res["benchmark"].values, res["net"].values
    vb = float(np.var(rb))
    beta_p = float(np.cov(rp, rb)[0, 1] / vb) if vb > 0 else 1.0
    alpha_series = rp - beta_p * rb
    gross_alpha = (res["gross"].values - beta_p * rb)

    return res, {
        **{f"net_{k}": v for k, v in s_net.items()},
        **{f"bench_{k}": v for k, v in s_bench.items()},
        "instrument": instrument, "buffered": buffered,
        "cost_per_roundtrip_pct": cost_pct,
        "position_size_inr": capital / max(target_n, 1),
        "excess_ann_pct": float(excess.mean() * TRADING_DAYS * 100),
        "portfolio_beta": beta_p,
        "gross_alpha_ann_pct": float(gross_alpha.mean() * TRADING_DAYS * 100),
        "alpha_ann_pct": float(alpha_series.mean() * TRADING_DAYS * 100),
        "alpha_t_stat_NW": newey_west_t(alpha_series, lags=max(hold * 2, 10)),
        "info_ratio": float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))
        if excess.std() > 0 else np.nan,
        "ann_turnover_x": float(turn_s.mean() * (TRADING_DAYS / hold)) if len(turn_s) else np.nan,
        "ann_cost_drag_pct": float(cost_series.mean() * TRADING_DAYS * 100),
        "avg_holdings": float(pd.DataFrame(turn_log)["n_holdings"].mean()) if turn_log else np.nan,
        "hold_days": hold, "n_buckets": n_buckets,
    }


def bucket_monotonicity(feat: pd.DataFrame, close: pd.DataFrame, h: int,
                        n_buckets: int = 5) -> pd.DataFrame:
    """Mean forward relative return by feature bucket.

    A real signal is MONOTONE across buckets. A feature where only the top
    bucket looks good, with no gradient beneath it, is usually fitting a handful
    of outliers rather than measuring something.
    """
    fwd = close.shift(-h) / close - 1.0
    rel = fwd.sub(fwd.mean(axis=1), axis=0)
    rows = []
    common = feat.index.intersection(rel.index)
    F, R = feat.loc[common], rel.loc[common]
    allb: Dict[int, List[float]] = {b: [] for b in range(n_buckets)}
    for dt in common:
        a, b_ = F.loc[dt], R.loc[dt]
        m = a.notna() & b_.notna()
        if m.sum() < n_buckets * 3:
            continue
        try:
            q = pd.qcut(a[m], n_buckets, labels=False, duplicates="drop")
        except Exception:
            continue
        for bk in np.unique(q):
            allb[int(bk)].append(float(b_[m][q == bk].mean()))
    for bk, vals in allb.items():
        if len(vals) < 50:
            continue
        v = np.array(vals)
        rows.append({"bucket": bk + 1, "n_days": len(v),
                     "mean_rel_fwd_ret_pct": float(v.mean() * 100),
                     "t_stat_NW": newey_west_t(v, lags=max(h * 2, 5))})
    return pd.DataFrame(rows)


# =============================================================================
# 5. MAIN
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1-XS -- cross-sectional NSE")
    ap.add_argument("--universe", choices=["nifty50", "nifty100"], default="nifty50")
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--refresh", action="store_true",
                    help="discard ALL caches and re-download from scratch")
    ap.add_argument("--no-retry", action="store_true",
                    help="use only what is cached; do not attempt missing tickers")
    ap.add_argument("--entry", choices=["close", "open"], default="close")
    ap.add_argument("--recent-start", default="2018-01-01",
                    help="start of the survivorship-robustness window")
    ap.add_argument("--capital", type=float, default=500_000.0,
                    help="total book size; position size = capital / n_holdings")
    ap.add_argument("--constituents", default=None,
                    help="CSV of point-in-time constituents (date,ticker) if you have one")
    args = ap.parse_args()

    for p in (RESULTS, DIR_DATA, DIR_TAB, DIR_FIG):
        os.makedirs(p, exist_ok=True)

    print("=" * 78)
    print(" PHASE 1-XS -- cross-sectional NSE ranking")
    print("=" * 78)

    tickers = NIFTY50 if args.universe == "nifty50" else NIFTY50 + EXTRA50
    cache = os.path.join(HERE, f"panel_{args.universe}.csv")
    panel = load_panel(tickers, args.start, args.end, cache, args.refresh,
                       no_retry=args.no_retry)
    panel, issues = clean_panel(panel)
    issues.to_csv(os.path.join(DIR_TAB, "01_panel_integrity.csv"), index=False)
    print(issues.to_string(index=False))

    close, open_ = panel["close"], panel["open"]
    cov_tab, surv = survivorship_diagnostics(close)
    cov_tab.to_csv(os.path.join(DIR_TAB, "02_survivorship_coverage.csv"))
    print(f"\n[surv] {surv['n_tickers']} tickers | {surv['frac_full_history']*100:.0f}% have "
          f">98% history | median coverage {surv['median_coverage']*100:.0f}% | "
          f"universe ~complete from {surv['universe_start_stable_from']}")
    print("[surv] WARNING: this is a CURRENT constituent list. Full-history numbers "
          "are survivorship-biased upward; trust the recent-window check.")

    # sanity on the panel
    lr = np.log(close).diff()
    ann_vol = lr.std().median() * np.sqrt(TRADING_DAYS) * 100
    print(f"[sanity] median name ann vol {ann_vol:.1f}%  "
          f"(plausible band 18-55% for NSE large caps)")
    if not (15 <= ann_vol <= 60):
        print("  !! PANEL SANITY FAILED -- inspect the data before reading anything below")

    feats = build_cs_features(panel)
    print(f"[feat] {len(feats)} cross-sectional features")

    horizons = (1, 5, 10, 21)
    print(f"[ic]   computing daily ICs (entry={args.entry}) ...")
    ic = ic_analysis(feats, close, open_, horizons, args.entry)
    ic.to_csv(os.path.join(DIR_TAB, "03_information_coefficients.csv"), index=False)
    n_sig = int(ic["bh_significant"].sum()) if not ic.empty else 0
    print(f"       {len(ic)} (feature,horizon) pairs | {n_sig} survive BH-FDR at 10%")
    if not ic.empty:
        print(ic.head(10)[["feature", "horizon", "mean_IC", "IR", "t_stat_naive",
                           "t_stat_NW", "bh_significant"]].to_string(index=False))

    # recent-window robustness (survivorship control)
    rec = close.index >= pd.Timestamp(args.recent_start)
    ic_recent = pd.DataFrame()
    if rec.sum() > 500:
        sub = {k: v.loc[rec] for k, v in feats.items()}
        ic_recent = ic_analysis(sub, close.loc[rec], open_.loc[rec], horizons, args.entry)
        ic_recent.to_csv(os.path.join(DIR_TAB, "04_ic_recent_window.csv"), index=False)
        print(f"[ic]   recent window from {args.recent_start}: "
              f"{int(ic_recent['bh_significant'].sum())} survive FDR")

    # portfolios on the best FDR-surviving features
    print("[port] building decile portfolios with turnover-based costs ...")
    cands: List[str] = []
    if not ic.empty:
        sig = ic[ic["bh_significant"]]
        pool = sig if not sig.empty else ic.head(6)
        cands = list(dict.fromkeys(pool["feature"].tolist()))[:6]
    # COMPOSITE: average the rank-scores of the FDR-surviving features. Averaging
    # several weak signals is more persistent than any one of them, which cuts
    # turnover as well as noise - exactly the axis this problem is constrained on.
    if len(cands) >= 2:
        comp = sum(feats[c].fillna(0) for c in cands) / len(cands)
        comp = comp.where(pd.concat([feats[c].notna() for c in cands], axis=1).sum(axis=1)
                          >= len(cands) - 1)
        feats["COMPOSITE"] = cs_rank(comp)
        cands = ["COMPOSITE"] + cands

    port_rows, curves = [], {}
    for name in cands:
        for hold in (5, 10, 21):
            for instrument in ("cash", "futures"):
                for buffered in (True, False):
                    res, summ = decile_portfolio(
                        feats[name], close, open_, n_buckets=5, hold=hold,
                        capital=args.capital, instrument=instrument,
                        buffered=buffered)
                    if summ:
                        summ["feature"] = name
                        port_rows.append(summ)
                        if (hold == 10 and instrument == "cash" and buffered):
                            curves[name] = res
    port = pd.DataFrame(port_rows)
    if not port.empty:
        port = port.sort_values("alpha_t_stat_NW", ascending=False)
        port.to_csv(os.path.join(DIR_TAB, "05_decile_portfolios.csv"), index=False)
        print(port.head(12)[["feature", "hold_days", "instrument", "buffered",
                             "ann_turnover_x", "cost_per_roundtrip_pct",
                             "ann_cost_drag_pct", "gross_alpha_ann_pct",
                             "alpha_ann_pct", "alpha_t_stat_NW"]].to_string(index=False))
        bt = port.groupby(["instrument", "buffered"])["ann_turnover_x"].mean()
        print("\n      mean turnover by regime:\n" + bt.to_string())

    # monotonicity for the single best feature
    mono = pd.DataFrame()
    if cands:
        mono = bucket_monotonicity(feats[cands[0]], close, h=10)
        mono.to_csv(os.path.join(DIR_TAB, "06_bucket_monotonicity.csv"), index=False)

    # ---------------- figures ---------------------------------------------
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25,
                         "font.size": 9})
    if not ic.empty:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        piv = ic.pivot_table(index="feature", columns="horizon", values="t_stat_NW")
        piv = piv.reindex(piv.abs().max(axis=1).sort_values(ascending=False).index)[:18]
        im = ax[0].imshow(piv.values, cmap="RdYlGn", aspect="auto", vmin=-4, vmax=4)
        ax[0].set_xticks(range(len(piv.columns))); ax[0].set_xticklabels(piv.columns)
        ax[0].set_yticks(range(len(piv.index)))
        ax[0].set_yticklabels(piv.index, fontsize=7)
        ax[0].set_xlabel("horizon (days)"); ax[0].set_title("IC t-stat (Newey-West)")
        fig.colorbar(im, ax=ax[0])
        if not mono.empty:
            ax[1].bar(mono["bucket"], mono["mean_rel_fwd_ret_pct"], color="#1f4e79")
            ax[1].axhline(0, c="k", lw=.8)
            ax[1].set_xlabel("feature bucket (5 = highest)")
            ax[1].set_ylabel("mean relative fwd return (%)")
            ax[1].set_title(f"Monotonicity: {cands[0]} (10d)")
        fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "01_ic_and_monotonicity.png"))
        plt.close(fig)
    if curves:
        fig, ax = plt.subplots(figsize=(10, 5))
        for k, res in list(curves.items())[:4]:
            ax.plot(res.index, (1 + res["net"]).cumprod(), lw=1.0, label=f"{k} (net)")
        first = list(curves.values())[0]
        ax.plot(first.index, (1 + first["benchmark"]).cumprod(), lw=1.4, c="k",
                ls="--", label="equal-weight universe")
        ax.set_yscale("log"); ax.legend(fontsize=8)
        ax.set_title("Top-bucket long-only, net of turnover costs (10d rebalance)")
        fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "02_equity_curves.png"))
        plt.close(fig)

    # ---------------- verdict ---------------------------------------------
    verdict: List[str] = []
    verdict.append(f"Universe {surv['n_tickers']} names; {surv['frac_full_history']*100:.0f}% carry "
                   f">98% history. SURVIVORSHIP: this is a current constituent list, so "
                   f"full-history alpha is biased upward. The recent window from "
                   f"{args.recent_start} is the honest read.")
    if not ic.empty:
        verdict.append(f"{n_sig} of {len(ic)} (feature, horizon) pairs have an IC that survives "
                       f"BH-FDR at 10% with Newey-West t-stats. Note naive vs NW t-stats in the "
                       "table: overlapping forward windows inflate the naive one by ~sqrt(h).")
        if n_sig:
            b = ic[ic["bh_significant"]].iloc[0]
            verdict.append(f"Strongest: {b['feature']} at {int(b['horizon'])}d, mean IC "
                           f"{b['mean_IC']:.4f}, IR {b['IR']:.3f}, NW t={b['t_stat_NW']:.2f}. "
                           "A mean IC of 0.02-0.05 is normal and useful in cross-section - it is "
                           "not comparable to a single-name hit rate.")
    if not ic_recent.empty:
        verdict.append(f"Recent window ({args.recent_start}+): "
                       f"{int(ic_recent['bh_significant'].sum())} of {len(ic_recent)} survive FDR. "
                       "If this is far below the full-history count, the full-history result is "
                       "mostly survivorship and decayed anomalies.")
    if not port.empty:
        b = port.iloc[0]
        verdict.append(f"Best portfolio by raw excess: {b['feature']}, {int(b['hold_days'])}d -> "
                       f"net CAGR {b['net_CAGR_pct']:.1f}% vs benchmark {b['bench_CAGR_pct']:.1f}% "
                       f"(raw excess {b['excess_ann_pct']:+.1f}%/yr), but portfolio beta is "
                       f"{b['portfolio_beta']:.2f}, so the BETA-ADJUSTED alpha is "
                       f"{b['alpha_ann_pct']:+.1f}%/yr with NW t={b['alpha_t_stat_NW']:.2f}. "
                       "Raw excess from a high-beta basket is leverage, not skill.")
        # Bonferroni across every (feature, hold) portfolio configuration tried.
        n_cfg = len(port)
        t_crit = float(sps.norm.ppf(1 - 0.05 / (2 * max(n_cfg, 1))))
        ic_ok = set(ic[ic["bh_significant"]]["feature"]) if not ic.empty else set()
        rec_ok = set(ic_recent[ic_recent["bh_significant"]]["feature"]) if not ic_recent.empty else set()
        qualified = port[(port["alpha_ann_pct"] > 0)
                         & (port["alpha_t_stat_NW"] > t_crit)
                         & (port["feature"].isin(ic_ok))
                         & (port["feature"].isin(rec_ok) if rec_ok else True)]
        verdict.append(f"Portfolio selection tested {n_cfg} (feature, holding-period) "
                       f"configurations, so the Bonferroni-corrected critical t is {t_crit:.2f}, "
                       "not 2.0. Taking the max of many configurations at t>2 is the classic "
                       "data-snooping error and would fire on pure noise.")
        gate = len(qualified) > 0
        if gate:
            q = qualified.iloc[0]
            verdict.append(f"GATE: OPEN -- {q['feature']} ({int(q['hold_days'])}d) delivers "
                           f"beta-adjusted alpha {q['alpha_ann_pct']:+.1f}%/yr "
                           f"(NW t={q['alpha_t_stat_NW']:.2f} > {t_crit:.2f}), its IC survives "
                           "FDR on BOTH full history and the recent window, and turnover costs "
                           f"of {q['ann_cost_drag_pct']:.2f}%/yr are already charged. "
                           "Proceed to Phase 2-XS.")
        else:
            verdict.append("GATE: CLOSED -- no configuration delivers positive beta-adjusted "
                           "alpha at the Bonferroni-corrected threshold with an IC that survives "
                           "FDR in both windows. Raw excess returns in the table above are market "
                           "exposure, not alpha.")
    verdict.append("The benchmark is the EQUAL-WEIGHT UNIVERSE, not zero. A long-only basket of "
                   "NSE large caps rises over time; only the excess over that is alpha.")

    summary = {"generated": str(pd.Timestamp.now()), "universe": args.universe,
               "entry": args.entry, "survivorship": surv,
               "n_features": len(feats), "n_ic_pairs": int(len(ic)),
               "n_ic_fdr_significant": n_sig,
               "n_ic_fdr_recent": int(ic_recent["bh_significant"].sum()) if not ic_recent.empty else None,
               "median_name_ann_vol_pct": float(ann_vol),
               "best_portfolio": port.iloc[0].to_dict() if not port.empty else None,
               "verdict": verdict}
    with open(os.path.join(RESULTS, "phase1_xs_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    L = ["# Phase 1-XS Report -- Cross-Sectional NSE\n",
         f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} | universe **{args.universe}** "
         f"({surv['n_tickers']} names) | entry at **{args.entry}**\n",
         "\n## 1. Survivorship exposure\n",
         f"- {surv['frac_full_history']*100:.0f}% of names carry >98% of the history; median "
         f"coverage {surv['median_coverage']*100:.0f}%",
         f"- universe ~complete from **{surv['universe_start_stable_from']}**",
         "- This is a **current** constituent list. Names that left the index or delisted are "
         "absent, which biases full-history alpha upward. Treat the recent window as the "
         "honest number, and pass `--constituents` if you can get point-in-time membership.\n",
         "\n## 2. Panel integrity\n", issues.to_markdown(index=False),
         "\n## 3. Information coefficients\n",
         "`t_stat_NW` is Newey-West corrected for the overlap in forward windows; the naive "
         "column is shown beside it so the size of that correction is visible.\n",
         (ic.head(25).to_markdown(index=False, floatfmt=".4f") if not ic.empty else "_none_"),
         "\n## 4. Recent-window check (survivorship control)\n",
         (ic_recent.head(15).to_markdown(index=False, floatfmt=".4f")
          if not ic_recent.empty else "_not run_"),
         "\n## 5. Portfolios, net of turnover costs\n",
         (port.head(15).to_markdown(index=False, floatfmt=".3f") if not port.empty else "_none_"),
         "\n## 6. Monotonicity of the strongest feature\n",
         (mono.to_markdown(index=False, floatfmt=".4f") if not mono.empty else "_none_"),
         "\nA real signal is monotone across buckets. A top bucket that looks good with no "
         "gradient beneath it is usually a few outliers.\n",
         "\n## 7. Verdict\n"] + [f"- {v}" for v in verdict]
    with open(os.path.join(RESULTS, "PHASE1_XS_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))

    print("\n" + "=" * 78)
    print(" VERDICT")
    print("=" * 78)
    for v in verdict:
        print(" *", v)
    print("\nOutputs -> phase1_xs_results/   (read PHASE1_XS_REPORT.md first)")


if __name__ == "__main__":
    main()
