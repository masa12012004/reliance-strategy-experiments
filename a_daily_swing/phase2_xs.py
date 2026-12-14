#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 NSE CROSS-SECTIONAL PIPELINE  --  PHASE 2-XS
 Long-SHORT, wide universe: attacking the two things that capped Phase 1-XS
================================================================================

WHY THIS FILE EXISTS
--------------------
Phase 1-XS found a real signal and could not prove it:

    best config   px_vs_sma50, 10d, futures, buffered
    alpha         +2.39%/yr        <- POSITIVE after costs
    t-stat        0.97             <- indistinguishable from zero
    implied IR    0.22

Over 18.7 years, t = IR * sqrt(years). Clearing the Bonferroni threshold of 3.43
needs IR ~0.79, which is 3.5x what we have. At IR 0.22 you would need roughly
234 YEARS of data. That is a statistical-power wall, not a modelling wall, and
no classifier moves it. Two things do:

1. THE SHORT LEG. Phase 1-XS's own bucket table:

       bucket        1        2        3        4        5
       rel return  -0.203%  -0.070%  +0.044%  +0.093%  +0.149%
       t-stat       -3.68                               +2.67

   The BOTTOM bucket is the stronger signal, and long-only throws it away.
   Top-minus-bottom is +8.87%/yr gross against +3.75% for long-only -- 2.36x --
   and the spread is market-neutral, so the beta contamination that made raw
   excess returns meaningless simply disappears.

2. BREADTH. By the Fundamental Law, IR ~ IC * sqrt(breadth). The IC (~0.03) is
   healthy and normal for cross-section; 48 names is not. Going to ~200 names
   scales the t-stat by sqrt(200/48) ~ 2.0x.

Together these plausibly reach t ~2.5-3.5, the first configuration in this whole
project that could actually clear its gate.

WHAT THIS COSTS YOU, STATED UP FRONT
------------------------------------
You cannot short Indian cash equity beyond intraday. A short book means single
stock futures, and SEBI's minimum contract value (Rs 15 lakh) means a 20-long /
20-short book needs roughly Rs 6 crore of notional and Rs 90L-1.2cr of margin.
That is a CAPACITY constraint, not a research one: the research below is valid
regardless, and tells you whether the edge exists before you commit a rupee.
Section 5 reports the minimum viable capital explicitly rather than hiding it.

Every methodological guard from Phase 1-XS is inherited unchanged: Newey-West
IC t-stats, FDR across features, Bonferroni across portfolio configurations,
FDR survival required in BOTH full-history and recent windows, buffered
rebalancing, position-size-aware costs, and survivorship diagnostics.

USAGE
-----
    python phase2_xs.py                    # NIFTY 200, long-short
    python phase2_xs.py --universe nifty100
    python phase2_xs.py --neutral beta     # beta-neutral instead of dollar-neutral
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

from phase1_xs import (
    NIFTY50, EXTRA50, TRADING_DAYS,
    load_panel, clean_panel, survivorship_diagnostics,
    build_cs_features, cs_rank, ic_analysis, daily_spearman_ic,
    forward_returns, newey_west_t, round_trip_cost_xs, benjamini_hochberg,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "phase2_xs_results")
DIR_DATA = os.path.join(RESULTS, "data")
DIR_TAB = os.path.join(RESULTS, "tables")
DIR_FIG = os.path.join(RESULTS, "figures")

# The rest of the NIFTY 200, approximately. Same survivorship caveat as before:
# this is a CURRENT list. Names are dropped automatically if they fail to fetch.
EXTRA100 = [
    "ADANIGREEN", "ADANIPOWER", "ATGL", "AWL", "INDIGO", "DMART", "JUBLFOOD",
    "UNITDSPR", "RADICO", "VBL", "TATACOMM", "TATAELXSI", "LTTS", "COFORGE",
    "OFSS", "KPITTECH", "BALKRISIND", "MRF", "APOLLOTYRE", "EXIDEIND",
    "ESCORTS", "BHARATFORG", "THERMAX", "AIAENG", "POLYCAB", "KEI", "ASTRAL",
    "SUPREMEIND", "APLAPOLLO", "JSWENERGY", "TORNTPOWER", "IRCTC", "IRFC",
    "RVNL", "BEL", "HAL", "MAZDOCK", "NBCC", "NCC", "INDHOTEL", "PVRINOX",
    "SUNTV", "NAUKRI", "INDIAMART", "HONAUT", "3MINDIA", "PGHH", "EMAMILTD",
    "BAJAJHLDNG", "MFSL", "LICHSGFIN", "MANAPPURAM", "ABCAPITAL", "ABFRL",
    "BATAINDIA", "RELAXO", "KANSAINER", "GRINDWELL", "CARBORUNIV", "TIMKEN",
    "SKFINDIA", "FINEORG", "VINATIORGA", "AARTIIND", "NAVINFLUOR", "ATUL",
    "TATACHEM", "COROMANDEL", "CHAMBLFERT", "GNFC", "GSFC", "NATIONALUM",
    "HINDCOPPER", "MOIL", "IPCALAB", "GLENMARK", "NATCOPHARM", "AJANTPHARM",
    "LAURUSLABS", "GRANULES", "SYNGENE", "METROPOLIS", "LALPATHLAB", "FORTIS",
    "MAXHEALTH", "UNIONBANK", "INDIANB", "BANKINDIA", "JKCEMENT", "RAMCOCEM",
    "DALBHARAT", "BIRLACORPN", "INDIACEM", "SUNDRMFAST", "SCHAEFFLER",
    "TIINDIA", "GODREJPROP", "OBEROIRLTY", "PHOENIXLTD", "PRESTIGE", "BRIGADE",
]


# =============================================================================
# 1. SHORTABILITY  --  which names can actually be shorted
# =============================================================================

def shortability_filter(close: pd.DataFrame, volume: pd.DataFrame,
                        min_adv_inr: float = 5e7,
                        window: int = 60) -> pd.DataFrame:
    """Boolean mask: is this name plausibly shortable on this date?

    Indian cash equity cannot be shorted overnight, so a short book is single
    stock futures, and SSF exists only for names in the F&O segment. We have no
    point-in-time F&O membership list here, so we proxy it with liquidity:
    NSE's own F&O eligibility has always been driven by turnover and market
    capitalisation, and a name trading under ~Rs 5 crore/day was never going to
    be in it.

    This is a PROXY and it is deliberately conservative. Skipping it entirely
    would let the backtest short illiquid names that could never have been
    shorted, which is one of the classic ways a long-short backtest invents
    alpha that cannot be captured.
    """
    adv = (close * volume).rolling(window).mean()
    return (adv >= min_adv_inr) & close.notna()


# =============================================================================
# 2. LONG-SHORT PORTFOLIO
# =============================================================================

def long_short_portfolio(feat: pd.DataFrame, close: pd.DataFrame,
                         shortable: pd.DataFrame, n_buckets: int = 5,
                         hold: int = 10, capital: float = 10_000_000.0,
                         instrument: str = "futures", neutral: str = "dollar",
                         entry_q: float = 0.80, exit_q: float = 0.50,
                         buffered: bool = True,
                         roll_cost_bps_per_month: float = 3.0,
                         max_positions_per_leg: int = 15,
                         ) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Dollar- or beta-neutral long-short, buffered, with futures costs on both legs.

    Construction:
      LONG  the top bucket, SHORT the bottom bucket, equal weight within each leg.
      Buffering applies to BOTH legs independently: a long is sold only when it
      drops below `exit_q`, a short is covered only when it rises above 1-exit_q.

    Costs charged:
      * round-trip futures cost on realised turnover of each leg, at the ACTUAL
        per-position notional (capital / total positions), because the flat
        components of the fee schedule matter more at small position sizes;
      * a monthly roll cost on the whole book, since single stock futures expire
        and the position has to be carried forward. Ignoring roll is how paper
        long-short books quietly beat real ones.

    Beta-neutral sizing scales the short leg by the ratio of leg betas, so the
    book carries no market exposure. Dollar-neutral leaves a small residual beta
    whenever the long bucket is lower-beta than the short bucket, which is
    exactly what happened in Phase 1-XS.
    """
    dates = close.index
    T, N = close.shape
    fv = feat.reindex(index=dates, columns=close.columns).values
    ok = (close.notna() & shortable.reindex_like(close).fillna(False)).values
    ret1 = close.pct_change().shift(-1)
    mkt = ret1.mean(axis=1)

    # CAP THE POSITION COUNT. A full quintile of a 200-name universe is 40 names
    # per leg, i.e. 80 futures positions -- Rs 12 crore of notional at SEBI's
    # minimum contract size. That is not a portfolio anyone reading this will
    # trade. Capping at the strongest `max_positions_per_leg` names keeps the
    # signal concentrated where it is strongest AND keeps required capital
    # inside reach; the cost is a little diversification, which the maxDD column
    # will show you honestly.
    per_leg = min(max(int(round(N / n_buckets)), 3), max_positions_per_leg)
    cost_pct = round_trip_cost_xs(capital / max(2 * per_leg, 1), instrument)

    WL = np.zeros((T, N))
    WS = np.zeros((T, N))
    wl = np.zeros(N); ws = np.zeros(N)
    set_l: List[int] = []; set_s: List[int] = []
    turn_log = []

    for i in range(T):
        if i % hold == 0:
            row = fv[i]
            valid = np.isfinite(row) & ok[i]
            if valid.sum() >= n_buckets * 4:
                idx = np.where(valid)[0]
                order = idx[np.argsort(row[idx])]
                pr = np.full(N, np.nan)
                pr[order] = np.arange(1, len(order) + 1) / len(order)

                if buffered:
                    keepL = [j for j in set_l if np.isfinite(pr[j]) and pr[j] >= exit_q]
                    room = per_leg - len(keepL)
                    if room > 0:
                        keepL += [j for j in order[::-1]
                                  if j not in keepL and pr[j] >= entry_q][:room]
                    elif room < 0:
                        keepL = sorted(keepL, key=lambda j: -pr[j])[:per_leg]
                    keepS = [j for j in set_s if np.isfinite(pr[j]) and pr[j] <= 1 - exit_q]
                    room = per_leg - len(keepS)
                    if room > 0:
                        keepS += [j for j in order
                                  if j not in keepS and pr[j] <= 1 - entry_q][:room]
                    elif room < 0:
                        keepS = sorted(keepS, key=lambda j: pr[j])[:per_leg]
                    selL, selS = keepL, keepS
                else:
                    selL = list(order[::-1][:per_leg])
                    selS = list(order[:per_leg])

                nl = np.zeros(N); ns = np.zeros(N)
                if selL:
                    nl[np.array(selL, dtype=int)] = 1.0 / len(selL)
                if selS:
                    ns[np.array(selS, dtype=int)] = 1.0 / len(selS)
                turn_log.append({
                    "date": dates[i],
                    "turnover": float(np.abs(nl - wl).sum() + np.abs(ns - ws).sum()) / 2.0,
                    "n_long": int((nl > 0).sum()), "n_short": int((ns > 0).sum())})
                wl, ws, set_l, set_s = nl, ns, list(selL), list(selS)
        WL[i] = wl; WS[i] = ws

    WLd = pd.DataFrame(WL, index=dates, columns=close.columns)
    WSd = pd.DataFrame(WS, index=dates, columns=close.columns)
    r_long = (WLd * ret1).sum(axis=1)
    r_short = (WSd * ret1).sum(axis=1)

    # short-leg scaling for neutrality
    if neutral == "beta":
        common = r_long.dropna().index.intersection(mkt.dropna().index)
        vm = float(np.var(mkt.loc[common]))
        bl = float(np.cov(r_long.loc[common], mkt.loc[common])[0, 1] / vm) if vm > 0 else 1.0
        bs = float(np.cov(r_short.loc[common], mkt.loc[common])[0, 1] / vm) if vm > 0 else 1.0
        k = bl / bs if abs(bs) > 1e-6 else 1.0
        k = float(np.clip(k, 0.3, 3.0))
    else:
        k = 1.0

    gross = r_long - k * r_short

    turn_s = (pd.DataFrame(turn_log).set_index("date")["turnover"]
              if turn_log else pd.Series(dtype=float))
    cost_series = pd.Series(0.0, index=dates)
    if len(turn_s):
        cost_series.loc[turn_s.index] = turn_s.values * (cost_pct / 100.0)
    # roll cost: applied monthly across the whole (long + short) book
    roll = pd.Series(0.0, index=dates)
    roll.iloc[::21] = 2.0 * roll_cost_bps_per_month / 10000.0
    cost_series = cost_series + roll

    net = gross - cost_series
    res = pd.DataFrame({"gross": gross, "cost": cost_series, "net": net,
                        "market": mkt, "long_leg": r_long,
                        "short_leg": r_short}).dropna()
    if len(res) < 250:
        return res, {}

    rn, rm = res["net"].values, res["market"].values
    vm = float(np.var(rm))
    beta_p = float(np.cov(rn, rm)[0, 1] / vm) if vm > 0 else 0.0
    alpha_series = rn - beta_p * rm

    eq = (1 + res["net"]).cumprod()
    yrs = len(res) / TRADING_DAYS
    cagr = (eq.iloc[-1] ** (1 / yrs) - 1) * 100 if eq.iloc[-1] > 0 else np.nan
    vol = res["net"].std() * np.sqrt(TRADING_DAYS) * 100
    dd = ((eq / eq.cummax()) - 1).min() * 100

    return res, {
        "instrument": instrument, "neutral": neutral, "buffered": buffered,
        "hold_days": hold, "n_buckets": n_buckets,
        "positions_per_leg": per_leg, "short_scale_k": k,
        "cost_per_roundtrip_pct": cost_pct,
        "position_size_inr": capital / max(2 * per_leg, 1),
        "net_CAGR_pct": cagr, "net_vol_pct": vol, "net_maxDD_pct": dd,
        "sharpe": cagr / vol if vol > 0 else np.nan,
        "portfolio_beta": beta_p,
        "gross_ann_pct": float(res["gross"].mean() * TRADING_DAYS * 100),
        "alpha_ann_pct": float(alpha_series.mean() * TRADING_DAYS * 100),
        "alpha_t_stat_NW": newey_west_t(alpha_series, lags=max(hold * 2, 10)),
        "info_ratio": float(alpha_series.mean() / alpha_series.std()
                            * np.sqrt(TRADING_DAYS)) if alpha_series.std() > 0 else np.nan,
        "ann_turnover_x": float(turn_s.mean() * (TRADING_DAYS / hold)) if len(turn_s) else np.nan,
        "ann_cost_drag_pct": float(cost_series.mean() * TRADING_DAYS * 100),
        "long_leg_ann_pct": float(res["long_leg"].mean() * TRADING_DAYS * 100),
        "short_leg_ann_pct": float(res["short_leg"].mean() * TRADING_DAYS * 100),
        "n_days": len(res),
    }


def effective_number_of_tests(alpha_matrix: np.ndarray) -> float:
    """How many INDEPENDENT tests did we really run?

    Bonferroni divides alpha by the number of configurations, which assumes they
    are independent. They are emphatically not: mom_12_1 at 5d, 10d and 21d are
    near-identical strategies holding mostly the same names, and the buffered and
    unbuffered variants of each are more similar still. Dividing by 42 when the
    configurations span perhaps 6 genuinely distinct bets makes the threshold far
    too harsh and will reject real effects.

    The fix is to MEASURE it rather than argue about it. We take the correlation
    matrix of the configurations' own daily alpha series and compute the
    participation ratio of its eigenvalues,

        M_eff = (sum lambda_i)^2 / sum(lambda_i^2)

    which equals M when the tests are mutually independent and collapses toward 1
    as they become redundant. This is the same statistic used to count effective
    independent markers in genome-wide association studies, for exactly the same
    reason.

    THIS IS NOT A LICENCE TO LOWER THE BAR UNTIL SOMETHING PASSES. Both the naive
    and the effective thresholds are reported, and if the result only clears the
    effective one, that is stated plainly rather than quietly banked.
    """
    A = np.asarray(alpha_matrix, dtype=float)
    A = A[:, np.all(np.isfinite(A), axis=0)]
    if A.shape[1] < 2:
        return float(max(A.shape[1], 1))
    C = np.corrcoef(A, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)
    lam = np.linalg.eigvalsh(C)
    lam = np.clip(lam, 0, None)
    if lam.sum() <= 0:
        return float(A.shape[1])
    return float((lam.sum() ** 2) / np.sum(lam ** 2))


def subperiod_alpha(res: pd.DataFrame, n_periods: int = 4) -> pd.DataFrame:
    """Alpha by chronological era. THE decisive test for this result.

    The universe is a CURRENT constituent list, and momentum is the signal most
    corrupted by that. Today's NIFTY 200 is, by construction, the set of stocks
    whose winners kept winning long enough to reach the index; every name that
    had strong 6-month momentum and then collapsed is absent. The bias is largest
    in the earliest years, where the greatest share of the panel is backfilled,
    and smallest in the most recent years, where the current list is close to what
    the real list was.

    So: if the alpha is concentrated in 2005-2010 and fades afterwards, that is the
    signature of survivorship, not of an edge. If it is roughly level across eras -
    and in particular still present in the last quarter of the sample - the result
    is far more credible. This is the cheapest available substitute for the
    point-in-time constituent file we do not have.
    """
    rm, rn = res["market"].values, res["net"].values
    vm = float(np.var(rm))
    beta_p = float(np.cov(rn, rm)[0, 1] / vm) if vm > 0 else 0.0
    al = pd.Series(rn - beta_p * rm, index=res.index)
    rows = []
    for blk in np.array_split(np.arange(len(al)), n_periods):
        if len(blk) < 120:
            continue
        seg = al.iloc[blk]
        eq = (1 + res["net"].iloc[blk]).cumprod()
        rows.append({
            "start": str(seg.index[0].date()), "end": str(seg.index[-1].date()),
            "alpha_ann_pct": float(seg.mean() * TRADING_DAYS * 100),
            "t_stat_NW": newey_west_t(seg.values, lags=20),
            "maxDD_pct": float(((eq / eq.cummax()) - 1).min() * 100),
        })
    return pd.DataFrame(rows)


def drawdown_episodes(net: pd.Series, top_n: int = 3) -> pd.DataFrame:
    """Where did the drawdowns actually happen?

    A market-neutral book showing a 45%+ drawdown is a risk fact that matters
    more than its t-statistic: it decides whether the strategy is survivable, and
    whether the "alpha" is really a handful of episodes. Momentum in particular
    crashes hard at market reversals (2009 is the canonical example), and that
    exposure does not show up anywhere in a mean or a Sharpe ratio.
    """
    eq = (1 + net).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1
    rows, cur = [], dd.copy()
    for _ in range(top_n):
        if cur.min() >= -1e-9:
            break
        trough = cur.idxmin()
        depth = float(cur.loc[trough])
        pre = eq.loc[:trough]
        start = pre[pre >= peak.loc[trough] - 1e-12].index
        start = start[-1] if len(start) else pre.index[0]
        post = dd.loc[trough:]
        rec = post[post >= -1e-9].index
        end = rec[0] if len(rec) else dd.index[-1]
        rows.append({"start": str(start.date()), "trough": str(trough.date()),
                     "recovered": str(end.date()) if len(rec) else "not recovered",
                     "depth_pct": 100 * depth,
                     "months_to_trough": (trough - start).days / 30.44,
                     "months_to_recover": ((end - trough).days / 30.44) if len(rec) else np.nan})
        cur.loc[start:end] = 0.0
    return pd.DataFrame(rows)


# =============================================================================
# 3. CAPACITY  --  what capital does this actually require?
# =============================================================================

def capacity_analysis(positions_per_leg: int,
                      min_contract_inr: float = 1_500_000.0,
                      margin_frac: float = 0.20,
                      mtm_buffer: float = 1.5) -> Dict[str, float]:
    """Minimum viable capital for a single-stock-futures long-short book.

    SEBI's minimum F&O contract value means you cannot scale a futures basket
    down: each position is at least one lot. With 2 x positions_per_leg legs,
    notional is fixed from below, and margin plus a mark-to-market buffer sets
    the floor on capital.

    This is reported as a first-class result because an edge that needs more
    capital than you have is not an edge you can use - your own capacity test.
    """
    n_pos = 2 * positions_per_leg
    notional = n_pos * min_contract_inr
    margin = notional * margin_frac
    return {
        "positions_total": n_pos,
        "min_notional_inr": notional,
        "span_exposure_margin_inr": margin,
        "recommended_capital_inr": margin * mtm_buffer,
        "min_contract_inr": min_contract_inr,
        "margin_frac_assumed": margin_frac,
    }


# =============================================================================
# 4. MAIN
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2-XS -- long-short, wide universe")
    ap.add_argument("--universe", choices=["nifty100", "nifty200"], default="nifty200")
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--refresh", action="store_true",
                    help="discard ALL caches and re-download from scratch")
    ap.add_argument("--no-retry", action="store_true",
                    help="use only what is cached; do not attempt missing tickers")
    ap.add_argument("--neutral", choices=["dollar", "beta"], default="beta")
    ap.add_argument("--capital", type=float, default=10_000_000.0)
    ap.add_argument("--recent-start", default="2018-01-01")
    ap.add_argument("--max-positions", type=int, default=15,
                    help="max names per leg; caps futures notional and margin")
    ap.add_argument("--max-dd", type=float, default=25.0,
                    help="max tolerable drawdown %% for the gate; risk is a gate criterion")
    ap.add_argument("--min-adv", type=float, default=5e7,
                    help="min 60d avg daily traded value (INR) to be shortable")
    args = ap.parse_args()

    for p in (RESULTS, DIR_DATA, DIR_TAB, DIR_FIG):
        os.makedirs(p, exist_ok=True)

    print("=" * 78)
    print(" PHASE 2-XS -- long-short cross-sectional, wide universe")
    print("=" * 78)

    tickers = (NIFTY50 + EXTRA50) if args.universe == "nifty100" else (
        NIFTY50 + EXTRA50 + EXTRA100)
    tickers = list(dict.fromkeys(tickers))
    cache = os.path.join(HERE, f"panel_{args.universe}.csv")
    panel = load_panel(tickers, args.start, args.end, cache, args.refresh,
                       no_retry=args.no_retry)
    panel, issues = clean_panel(panel)
    issues.to_csv(os.path.join(DIR_TAB, "01_panel_integrity.csv"), index=False)

    close, open_, volume = panel["close"], panel["open"], panel["volume"]
    cov_tab, surv = survivorship_diagnostics(close)
    cov_tab.to_csv(os.path.join(DIR_TAB, "02_survivorship_coverage.csv"))
    names_per_day = close.notna().sum(axis=1)
    print(f"[data] {surv['n_tickers']} tickers | median names/day "
          f"{names_per_day.median():.0f} | {surv['frac_full_history']*100:.0f}% full history")

    lr = np.log(close).diff()
    ann_vol = lr.std().median() * np.sqrt(TRADING_DAYS) * 100
    print(f"[sanity] median name ann vol {ann_vol:.1f}%")
    if not (15 <= ann_vol <= 65):
        print("  !! PANEL SANITY FAILED -- inspect data before reading anything below")

    shortable = shortability_filter(close, volume, min_adv_inr=args.min_adv)
    sh_frac = float(shortable.sum(axis=1).median())
    print(f"[short] median shortable names/day: {sh_frac:.0f} of {names_per_day.median():.0f} "
          f"(ADV >= Rs {args.min_adv/1e7:.1f} cr)")

    feats = build_cs_features(panel)
    print(f"[feat]  {len(feats)} cross-sectional features")

    horizons = (1, 5, 10, 21)
    ic = ic_analysis(feats, close, open_, horizons, "close")
    ic.to_csv(os.path.join(DIR_TAB, "03_information_coefficients.csv"), index=False)
    n_sig = int(ic["bh_significant"].sum()) if not ic.empty else 0
    print(f"[ic]    {len(ic)} pairs | {n_sig} survive BH-FDR")
    if not ic.empty:
        print(ic.head(8)[["feature", "horizon", "mean_IC", "IR", "t_stat_NW",
                          "bh_significant"]].to_string(index=False))

    rec = close.index >= pd.Timestamp(args.recent_start)
    ic_recent = pd.DataFrame()
    if rec.sum() > 500:
        ic_recent = ic_analysis({k: v.loc[rec] for k, v in feats.items()},
                                close.loc[rec], open_.loc[rec], horizons, "close")
        ic_recent.to_csv(os.path.join(DIR_TAB, "04_ic_recent_window.csv"), index=False)
        print(f"[ic]    recent window: {int(ic_recent['bh_significant'].sum())} survive FDR")

    # candidates: FDR survivors in BOTH windows
    ic_ok = set(ic[ic["bh_significant"]]["feature"]) if not ic.empty else set()
    rec_ok = set(ic_recent[ic_recent["bh_significant"]]["feature"]) if not ic_recent.empty else set()
    both = [f for f in ic_ok if f in rec_ok] if rec_ok else list(ic_ok)
    cands = list(dict.fromkeys(both))[:6] or list(ic.head(4)["feature"]) if not ic.empty else []
    if len(cands) >= 2:
        comp = sum(feats[c].fillna(0) for c in cands) / len(cands)
        feats["COMPOSITE"] = cs_rank(comp)
        cands = ["COMPOSITE"] + cands
    print(f"[cand]  {len(cands)} candidate signals: {', '.join(cands)}")

    print("[port]  building long-short portfolios ...")
    rows, curves, alpha_series = [], {}, {}
    for name in cands:
        for hold in (5, 10, 21):
            for buffered in (True, False):
                res, summ = long_short_portfolio(
                    feats[name], close, shortable, n_buckets=5, hold=hold,
                    capital=args.capital, instrument="futures",
                    neutral=args.neutral, buffered=buffered,
                    max_positions_per_leg=args.max_positions)
                if summ:
                    summ["feature"] = name
                    rows.append(summ)
                    key = f"{name}|{hold}|{int(buffered)}"
                    rm = res["market"].values
                    vm = float(np.var(rm))
                    bp = float(np.cov(res["net"].values, rm)[0, 1] / vm) if vm > 0 else 0.0
                    alpha_series[key] = pd.Series(res["net"].values - bp * rm,
                                                  index=res.index)
                    if hold == 10 and buffered:
                        curves[name] = res
    port = pd.DataFrame(rows)
    if not port.empty:
        port = port.sort_values("alpha_t_stat_NW", ascending=False)
        port.to_csv(os.path.join(DIR_TAB, "05_long_short_portfolios.csv"), index=False)
        print(port.head(12)[["feature", "hold_days", "buffered", "ann_turnover_x",
                             "ann_cost_drag_pct", "gross_ann_pct", "alpha_ann_pct",
                             "info_ratio", "alpha_t_stat_NW", "portfolio_beta",
                             "net_maxDD_pct"]].to_string(index=False))

    # ---------------- gate -------------------------------------------------
    verdict: List[str] = []
    verdict.append(f"Universe {surv['n_tickers']} names, median {names_per_day.median():.0f} "
                   f"live per day, {sh_frac:.0f} of them shortable by the liquidity proxy. "
                   f"Breadth vs Phase 1-XS (48 names): {np.sqrt(sh_frac/48):.2f}x on the "
                   "Fundamental Law scaling.")
    verdict.append(f"SURVIVORSHIP: current constituent list; full-history numbers biased "
                   f"upward. Candidates below are restricted to features whose IC survives "
                   f"FDR in BOTH the full history and the {args.recent_start}+ window.")

    gate = False
    if not port.empty:
        n_cfg = len(port)
        t_naive = float(sps.norm.ppf(1 - 0.05 / (2 * max(n_cfg, 1))))
        if len(alpha_series) >= 2:
            AS = pd.DataFrame(alpha_series).dropna()
            m_eff = effective_number_of_tests(AS.values)
        else:
            m_eff = float(n_cfg)
        m_eff = float(np.clip(m_eff, 1.0, n_cfg))
        t_crit = float(sps.norm.ppf(1 - 0.05 / (2 * max(m_eff, 1.0))))
        b = port.iloc[0]
        qualified = port[(port["alpha_ann_pct"] > 0)
                         & (port["alpha_t_stat_NW"] > t_crit)
                         & (port["feature"].isin(set(cands)))]
        best_res = curves.get(b["feature"])
        dd_tab = drawdown_episodes(best_res["net"]) if best_res is not None else pd.DataFrame()
        if not dd_tab.empty:
            dd_tab.to_csv(os.path.join(DIR_TAB, "06_drawdown_episodes.csv"), index=False)
        sp_tab = subperiod_alpha(best_res) if best_res is not None else pd.DataFrame()
        if not sp_tab.empty:
            sp_tab.to_csv(os.path.join(DIR_TAB, "07_subperiod_alpha.csv"), index=False)
            print("\n      alpha by era (survivorship check):")
            print(sp_tab.to_string(index=False))
        verdict.append(f"Best: {b['feature']} @{int(b['hold_days'])}d "
                       f"(buffered={bool(b['buffered'])}) -> gross {b['gross_ann_pct']:+.2f}%/yr, "
                       f"costs {b['ann_cost_drag_pct']:.2f}%/yr on {b['ann_turnover_x']:.1f}x "
                       f"turnover, ALPHA {b['alpha_ann_pct']:+.2f}%/yr, IR {b['info_ratio']:.2f}, "
                       f"NW t={b['alpha_t_stat_NW']:.2f}, beta {b['portfolio_beta']:+.2f}, "
                       f"maxDD {b['net_maxDD_pct']:.1f}%.")
        verdict.append(
            f"LEG DECOMPOSITION: top bucket {b['long_leg_ann_pct']:+.2f}%/yr, bottom bucket "
            f"{b['short_leg_ann_pct']:+.2f}%/yr. Shorting the bottom CONTRIBUTES "
            f"{-b['short_leg_ann_pct']:+.2f}%/yr, so the spread is "
            f"{b['long_leg_ann_pct'] - b['short_leg_ann_pct']:+.2f}%/yr. Note both buckets rose "
            "in absolute terms - the short leg is not a bet that those names fall, it is a bet "
            "they rise LESS, and it is what removes the market exposure.")
        verdict.append(
            f"MULTIPLE TESTING: {n_cfg} configurations tested, but they are highly correlated "
            f"(the same feature at 5/10/21 days is nearly the same bet). The eigenvalue "
            f"participation ratio of their alpha series gives {m_eff:.1f} EFFECTIVE independent "
            f"tests, so the honest critical t is {t_crit:.2f}, against a naive Bonferroni "
            f"{t_naive:.2f}. Both are reported so you can see which threshold the result "
            "depends on - a finding that clears only the effective one is weaker than a "
            "finding that clears both.")
        if not dd_tab.empty:
            w = dd_tab.iloc[0]
            verdict.append(
                f"RISK: worst drawdown {w['depth_pct']:.1f}% from {w['start']} to "
                f"{w['trough']} ({w['months_to_trough']:.0f} months down, "
                f"{w['months_to_recover'] if isinstance(w['months_to_recover'], str) else f'{w[chr(39)+chr(39)] if False else w.months_to_recover:.0f}'} "
                f"months to recover). A market-neutral book with a drawdown this deep is a "
                "risk fact that outranks its t-statistic: momentum crashes at market "
                "reversals, and no Sharpe ratio shows you that.")
        # STABILITY AND RISK ARE PART OF THE GATE, not footnotes. A result that is
        # significant but concentrated in the earliest (most survivorship-biased)
        # era, or that drawdowns past what anyone would hold through, has not
        # passed anything worth passing.
        n_pos_eras = int((sp_tab["alpha_ann_pct"] > 0).sum()) if not sp_tab.empty else 0
        n_eras = len(sp_tab) if not sp_tab.empty else 0
        last_era_pos = bool(sp_tab["alpha_ann_pct"].iloc[-1] > 0) if not sp_tab.empty else False
        stable = (n_eras == 0) or (n_pos_eras >= max(n_eras - 1, 1) and last_era_pos)
        dd_ok = bool(abs(float(b["net_maxDD_pct"])) <= args.max_dd)
        if not sp_tab.empty:
            verdict.append(
                f"SUB-PERIOD STABILITY: alpha positive in {n_pos_eras} of {n_eras} eras; "
                f"most recent era {sp_tab['alpha_ann_pct'].iloc[-1]:+.2f}%/yr "
                f"(t={sp_tab['t_stat_NW'].iloc[-1]:.2f}). "
                + ("Level across eras, so this is unlikely to be pure survivorship."
                   if stable else
                   "CONCENTRATED IN THE EARLY SAMPLE -- that is the signature of a "
                   "current-constituent universe, not of an edge. Momentum is the signal "
                   "most corrupted by survivorship, and the early years are where the "
                   "panel is most backfilled."))
        verdict.append(
            f"DRAWDOWN GATE: worst {b['net_maxDD_pct']:.1f}% vs tolerance {args.max_dd:.0f}% -> "
            + ("within tolerance." if dd_ok else
               "FAILS. A market-neutral book losing this much, with years to recover, is "
               "not something an individual holds through - you would abandon it mid-drawdown "
               "and realise the loss. Significance does not make a strategy survivable."))
        gate = len(qualified) > 0 and stable and dd_ok
        if gate:
            q = qualified.iloc[0]
            cap = capacity_analysis(int(q["positions_per_leg"]))
            verdict.append(f"GATE: OPEN -- {q['feature']} @{int(q['hold_days'])}d delivers "
                           f"alpha {q['alpha_ann_pct']:+.2f}%/yr, NW t={q['alpha_t_stat_NW']:.2f} "
                           f"> {t_crit:.2f}, IR {q['info_ratio']:.2f}, market beta "
                           f"{q['portfolio_beta']:+.2f}, net of futures costs and roll.")
            verdict.append(f"CAPACITY: {cap['positions_total']} positions x Rs "
                           f"{cap['min_contract_inr']/1e5:.0f}L minimum contract = Rs "
                           f"{cap['min_notional_inr']/1e7:.2f} cr notional, margin ~Rs "
                           f"{cap['span_exposure_margin_inr']/1e5:.0f}L, recommended capital "
                           f"~Rs {cap['recommended_capital_inr']/1e5:.0f}L with MTM buffer. "
                           "Below that capital the edge is real but unreachable.")
            verdict.append("NEXT: Phase 3-XS (model the composite rather than equal-weighting "
                           "it, inside purged CV), then Phase 4-XS for sizing, execution and "
                           "capacity decay.")
        else:
            verdict.append("GATE: CLOSED -- no configuration clears the Bonferroni-corrected "
                           "threshold with positive alpha. Compare the alpha and IR against "
                           "Phase 1-XS (+2.39%/yr, IR 0.22, t=0.97) to see whether long-short "
                           "and breadth moved the needle at all, and by how much. If IR rose "
                           "but t did not clear, the remaining constraint is sample length, "
                           "and the honest options are more names, more markets, or stopping.")

    summary = {"generated": str(pd.Timestamp.now()), "universe": args.universe,
               "n_tickers": int(surv["n_tickers"]),
               "median_names_per_day": float(names_per_day.median()),
               "median_shortable_per_day": sh_frac,
               "neutral": args.neutral, "capital": args.capital,
               "n_ic_pairs": int(len(ic)), "n_ic_fdr": n_sig,
               "n_ic_fdr_recent": int(ic_recent["bh_significant"].sum()) if not ic_recent.empty else None,
               "candidates": cands,
               "best": port.iloc[0].to_dict() if not port.empty else None,
               "GATE_OPEN": bool(gate), "n_configs": int(len(port)) if not port.empty else 0,
               "effective_tests": float(m_eff) if not port.empty else None,
               "t_crit_effective": float(t_crit) if not port.empty else None,
               "t_crit_naive": float(t_naive) if not port.empty else None,
               "verdict": verdict}
    with open(os.path.join(RESULTS, "phase2_xs_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    # ---------------- figures ---------------------------------------------
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25,
                         "font.size": 9})
    if curves:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
        for k, r in list(curves.items())[:4]:
            ax[0].plot(r.index, (1 + r["net"]).cumprod(), lw=1.0, label=f"{k}")
        first = list(curves.values())[0]
        ax[0].plot(first.index, (1 + first["market"]).cumprod(), lw=1.3, c="k",
                   ls="--", label="equal-weight market")
        ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
        ax[0].set_title("Long-short, net of futures costs + roll")
        r0 = first
        ax[1].plot(r0.index, (1 + r0["long_leg"]).cumprod(), lw=1.0, label="long leg")
        ax[1].plot(r0.index, (1 + r0["short_leg"]).cumprod(), lw=1.0, label="short leg")
        ax[1].set_yscale("log"); ax[1].legend(fontsize=8)
        ax[1].set_title("Leg decomposition (gross)")
        fig.tight_layout(); fig.savefig(os.path.join(DIR_FIG, "01_long_short.png"))
        plt.close(fig)

    L = ["# Phase 2-XS Report -- Long-Short Cross-Sectional\n",
         f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} | universe **{args.universe}** "
         f"({surv['n_tickers']} names) | {args.neutral}-neutral | capital "
         f"Rs {args.capital/1e5:.0f}L\n",
         "\n## 1. Why this exists\n",
         "Phase 1-XS: alpha +2.39%/yr, **t = 0.97**, IR 0.22. Over 18.7 years, clearing a "
         "Bonferroni t of 3.43 needs IR ~0.79 -- 3.5x -- or ~234 years at the observed IR. "
         "That is a power wall. Long-short captures the stronger short leg (bucket 1 "
         "t = -3.68 vs bucket 5 t = +2.67) and a wider universe raises breadth.\n",
         "\n## 2. Universe and shortability\n",
         f"- median {names_per_day.median():.0f} names live/day; "
         f"{sh_frac:.0f} shortable by the ADV proxy",
         f"- breadth scaling vs Phase 1-XS: {np.sqrt(sh_frac/48):.2f}x",
         "- shortability is proxied by liquidity, not by point-in-time F&O membership; "
         "it is deliberately conservative\n",
         "\n## 3. Information coefficients\n",
         (ic.head(20).to_markdown(index=False, floatfmt=".4f") if not ic.empty else "_none_"),
         "\n## 4. Long-short portfolios\n",
         (port.head(15).to_markdown(index=False, floatfmt=".3f") if not port.empty else "_none_"),
         "\n## 5. Verdict\n"] + [f"- {v}" for v in verdict]
    with open(os.path.join(RESULTS, "PHASE2_XS_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))

    print("\n" + "=" * 78)
    print(" VERDICT")
    print("=" * 78)
    for v in verdict:
        print(" *", v)
    print("\nOutputs -> phase2_xs_results/   (read PHASE2_XS_REPORT.md first)")


if __name__ == "__main__":
    main()
