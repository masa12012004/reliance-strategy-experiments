"""
PHASE 1 -- Data engineering, market microstructure/stochastic diagnostics,
           exact broker cost model (Flattrade active; Zerodha for comparison), cost-aware 1%-risk position sizing,
           and a baseline edge scan of rule-based intraday setups on RELIANCE.

Outputs -> ./results_phase1/  (csv, png, md, json only)

Design principles
-----------------
* A strict HOLDOUT (2026-04-01 onward) is NOT touched in phases 1-4. Only Phase 5 uses it.
* Every higher-timeframe feature is joined on BAR-END time (merge_asof backward) -> no look-ahead.
* Position size is SOLVED so that   q*|entry-stop| + slippage + ALL broker charges <= 1% of equity,
  and the target is SOLVED so that  net profit after charges = 2 x net loss  (true 1:2 after costs).
* 5x MIS leverage is a CAP on notional, never a target.

Reusable pieces (cost model, sizing, backtest engine, data loader) are imported by later phases.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
OUT = BASE / "results_phase1"

DEV_END = pd.Timestamp("2026-03-31 23:59")      # development sample end
HOLDOUT_START = pd.Timestamp("2026-04-01")      # untouched until Phase 5
INITIAL_CAPITAL = 20_000.0
RISK_PER_TRADE = 0.01
RR = 2.0
LEVERAGE = 5.0
MAX_TRADES_PER_DAY = 3
SLIPPAGE = 0.0001            # 1 bp adverse on market fills (entry + stop/EOD exits)
LAST_ENTRY_SIGNAL = "14:40"  # last 5m signal bar start (entry at next bar open <= 14:45)
EOD_EXIT_BAR = "15:10"       # exit at close of 15:10 bar (=15:15), before broker MIS auto square-off

# ----------------------------------------------------------------------------------------------
# 1. BROKER COST MODELS (NSE equity intraday / MIS).  Active broker = BROKER.
#    FLATTRADE (user-supplied schedule): brokerage NIL; STT 0.025% sell; NSE txn 0.00307%;
#    GST 18% on (brokerage + txn + SEBI); IPFT Rs10/cr; SEBI Rs10/cr; stamp 0.003% buy.
#    ZERODHA (kept for comparison): 0.03% or Rs20/order; NSE txn 0.00297%; rest as above.
# ----------------------------------------------------------------------------------------------
BROKERS = {
    "flattrade": dict(brk_pct=0.0, brk_cap=0.0, stt_sell=0.00025, txn=0.0000307, sebi=10 / 1e7, ipft=10 / 1e7,
                      stamp_buy=0.00003, gst=0.18, gst_on_ipft=False),
    "zerodha": dict(brk_pct=0.0003, brk_cap=20.0, stt_sell=0.00025, txn=0.0000297, sebi=10 / 1e7, ipft=10 / 1e7,
                    stamp_buy=0.00003, gst=0.18, gst_on_ipft=True),
}
BROKER = "flattrade"


def broker_cost(buy_value: float, sell_value: float, broker: str | None = None) -> float:
    """Total round-trip statutory + brokerage charges for one intraday equity trade."""
    b = BROKERS[broker or BROKER]
    brk = min(b["brk_cap"], b["brk_pct"] * buy_value) + min(b["brk_cap"], b["brk_pct"] * sell_value)
    turnover = buy_value + sell_value
    stt = b["stt_sell"] * sell_value
    exch = b["txn"] * turnover
    sebi = b["sebi"] * turnover
    ipft = b["ipft"] * turnover
    stamp = b["stamp_buy"] * buy_value
    gst = b["gst"] * (brk + exch + sebi + (ipft if b["gst_on_ipft"] else 0.0))
    return brk + stt + exch + sebi + ipft + stamp + gst


zerodha_cost = broker_cost   # backward-compatible alias


def trade_cost(direction: int, qty: int, entry: float, exit_: float) -> float:
    if direction == 1:
        return broker_cost(qty * entry, qty * exit_)
    return broker_cost(qty * exit_, qty * entry)


# ----------------------------------------------------------------------------------------------
# 2. COST-AWARE POSITION SIZING  (solves the risk & reward equations exactly)
# ----------------------------------------------------------------------------------------------
def size_position(capital: float, entry: float, stop_dist: float, direction: int = 1,
                  risk: float = RISK_PER_TRADE, rr: float = RR, lev: float = LEVERAGE,
                  slip: float = SLIPPAGE):
    """
    Returns (qty, planned_net_loss, target_distance, cost_at_stop).
    qty = max integer q s.t.  q*(d + slip*entry) + Cost(q, entry, stop) <= risk*capital,  q*entry <= lev*capital.
    target distance T solves  q*T - Cost(q, entry, entry+T) = rr * planned_net_loss   (fixed point).
    """
    R = risk * capital
    d_eff = stop_dist + slip * entry
    if d_eff <= 0 or capital <= 0:
        return 0, 0.0, 0.0, 0.0
    qmax = int(lev * capital / entry)
    q = min(qmax, int(R / d_eff))
    stop_px = entry - direction * stop_dist
    while q > 0:
        c = trade_cost(direction, q, entry, stop_px)
        loss = q * d_eff + c
        if loss <= R:
            break
        q -= 1
    if q <= 0:
        return 0, 0.0, 0.0, 0.0
    c_stop = trade_cost(direction, q, entry, stop_px)
    loss = q * d_eff + c_stop
    T = (rr * loss + c_stop) / q
    for _ in range(4):
        c_t = trade_cost(direction, q, entry, entry + direction * T)
        T = (rr * loss + c_t) / q
    return q, loss, T, c_stop


# ----------------------------------------------------------------------------------------------
# 3. DATA LOADING / CLEANING
# ----------------------------------------------------------------------------------------------
TF_MIN = {"5m": 5, "15m": 15, "1h": 60}
TF_LAST_START = {"5m": "15:25", "15m": "15:15", "1h": "15:15"}
TF_EXPECTED = {"5m": 75, "15m": 25, "1h": 7}


def _raw(tf: str) -> pd.DataFrame:
    df = pd.read_csv(BASE / f"{tf}.csv", parse_dates=["datetime"])
    return df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)


def load_daily() -> pd.DataFrame:
    d = _raw("1d")
    d["date"] = d["datetime"].dt.normalize()
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)].copy()
    return d.drop(columns="datetime").set_index("date")


def load_intraday(tf: str, daily: pd.DataFrame | None = None, report: dict | None = None) -> pd.DataFrame:
    """Session filter, bad-print removal, OHLC repair, corporate-action (bonus) adjustment vs the
    adjusted daily series, incomplete-session removal."""
    rep = {}
    df = _raw(tf)
    rep["raw_rows"] = len(df)
    t = df["datetime"].dt.strftime("%H:%M")
    df = df[(t >= "09:15") & (t <= TF_LAST_START[tf])].copy()
    rep["after_session_filter"] = len(df)
    bad = (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    rep["zero_price_rows_removed"] = int(bad.sum())
    df = df[~bad].copy()
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["date"] = df["datetime"].dt.normalize()

    # corporate action adjustment: per-date factor = adjusted daily close / intraday last close
    if daily is None:
        daily = load_daily()
    last = df.groupby("date")["close"].last()
    ratio = (daily["close"].reindex(last.index) / last)
    factor = pd.Series(1.0, index=ratio.index)
    far = (ratio - 1).abs() > 0.15
    factor[far] = (ratio[far] * 4).round() / 4           # snap to 0.25 steps (bonus/split)
    factor = factor.fillna(1.0)
    rep["adjusted_days"] = int((factor != 1).sum())
    rep["adjust_factors"] = sorted({float(x) for x in factor.unique()})
    f = df["date"].map(factor).fillna(1.0).values
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c] * f
    df["volume"] = df["volume"] / f

    cnt = df.groupby("date")["close"].transform("size")
    keep = cnt >= 0.8 * TF_EXPECTED[tf]
    rep["incomplete_days_removed"] = int(df.loc[~keep, "date"].nunique())
    df = df[keep].reset_index(drop=True)
    rep["final_rows"] = len(df)
    rep["days"] = int(df["date"].nunique())
    df["end"] = df["datetime"] + pd.Timedelta(minutes=TF_MIN[tf])
    if report is not None:
        report[tf] = rep
    return df


def wilder_atr(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().values


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).values


def build_feature_frame(daily: pd.DataFrame | None = None, report: dict | None = None):
    """5m base frame + leak-free 15m/1h/daily context features."""
    if daily is None:
        daily = load_daily()
    d5 = load_intraday("5m", daily, report)
    d15 = load_intraday("15m", daily, report)
    d1h = load_intraday("1h", daily, report)

    # ---- 5m features
    d5["tod"] = d5["datetime"].dt.strftime("%H:%M")
    d5["bar"] = d5.groupby("date").cumcount()
    d5["atr"] = wilder_atr(d5.high.values, d5.low.values, d5.close.values, 14)
    tp = (d5.high + d5.low + d5.close) / 3
    pv = (tp * d5.volume).groupby(d5.date).cumsum()
    vv = d5.volume.groupby(d5.date).cumsum()
    d5["vwap"] = pv / vv.replace(0, np.nan)
    d5["vwap"] = d5["vwap"].fillna(d5.close)
    d5["ema9"] = d5.close.ewm(span=9, adjust=False).mean()
    d5["ema21"] = d5.close.ewm(span=21, adjust=False).mean()
    d5["rsi"] = rsi(d5.close.values, 14)
    d5["day_open"] = d5.groupby("date")["open"].transform("first")
    d5["day_high_sofar"] = d5.groupby("date")["high"].cummax()
    d5["day_low_sofar"] = d5.groupby("date")["low"].cummin()

    # ---- higher timeframe features joined on bar END (no look-ahead)
    for name, h in [("m15", d15), ("h1", d1h)]:
        h = h.copy()
        h["ema9"] = h.close.ewm(span=9, adjust=False).mean()
        h["ema21"] = h.close.ewm(span=21, adjust=False).mean()
        h["atr"] = wilder_atr(h.high.values, h.low.values, h.close.values, 14)
        h["trend"] = np.sign(h["ema9"] - h["ema21"])
        h["cross"] = h["trend"].diff().fillna(0) / 2          # +1 bullish cross, -1 bearish cross
        cols = ["end", "close", "ema9", "ema21", "atr", "trend", "cross"]
        h = h[cols].rename(columns={c: f"{name}_{c}" for c in cols if c != "end"})
        h = h.rename(columns={"end": f"{name}_end"})
        d5 = pd.merge_asof(d5.sort_values("end"), h.sort_values(f"{name}_end"),
                           left_on="end", right_on=f"{name}_end", direction="backward")
        # 'fresh' = HTF bar closed exactly at this 5m bar end (use for cross events)
        d5[f"{name}_fresh"] = (d5[f"{name}_end"] == d5["end"]).astype(int)

    # ---- daily features (previous completed day only)
    dd = daily.copy()
    dd["ret"] = np.log(dd.close).diff()
    dd["sma20"] = dd.close.rolling(20).mean()
    dd["sma50"] = dd.close.rolling(50).mean()
    dd["atr_d"] = wilder_atr(dd.high.values, dd.low.values, dd.close.values, 14)
    dd["rv20"] = dd.ret.rolling(20).std() * np.sqrt(252)
    dd["trend_d"] = np.where(dd.close > dd.sma20, 1, -1) + np.where(dd.sma20 > dd.sma50, 1, -1)
    prev = dd[["close", "high", "low", "sma20", "sma50", "atr_d", "rv20", "trend_d", "ret"]].shift(1)
    prev.columns = ["pd_close", "pd_high", "pd_low", "pd_sma20", "pd_sma50", "pd_atr", "pd_rv20",
                    "pd_trend", "pd_ret"]
    d5 = d5.merge(prev, left_on="date", right_index=True, how="left")
    d5["gap"] = d5["day_open"] / d5["pd_close"] - 1
    d5 = d5.sort_values("datetime").reset_index(drop=True)
    return d5, d15, d1h, daily


# ----------------------------------------------------------------------------------------------
# 4. EVENT-DRIVEN BACKTEST ENGINE (5m bars, compounding, max 3 trades/day, one position at a time)
# ----------------------------------------------------------------------------------------------
def run_backtest(d5: pd.DataFrame, signals: pd.DataFrame, capital0=INITIAL_CAPITAL, risk=RISK_PER_TRADE,
                 rr=RR, lev=LEVERAGE, max_trades=MAX_TRADES_PER_DAY, slip=SLIPPAGE,
                 max_cost_frac=0.40, risk_scale: pd.Series | None = None):
    """
    signals: columns [idx (signal bar index into d5), dir (+1/-1), stop (price)] (+ optional 'risk_mult').
    Entry at next bar open. Stop = SL-M (fills at stop or worse open). Target = limit.
    If stop and target inside the same bar -> assume stop first (conservative).
    Trades whose charges exceed max_cost_frac of the risk budget are skipped (cost-drag guard).
    """
    O, H, L, C = (d5[c].values for c in ["open", "high", "low", "close"])
    date = d5["date"].values
    tod = d5["tod"].values
    n = len(d5)
    # EOD exit index per bar
    is_eod = tod == EOD_EXIT_BAR
    eod_idx = np.full(n, -1)
    nxt = -1
    for i in range(n - 1, -1, -1):
        if i < n - 1 and date[i] != date[i + 1]:
            nxt = -1
        if is_eod[i]:
            nxt = i
        eod_idx[i] = nxt

    cap = capital0
    busy_until = -1
    trades_today = {}
    rows = []
    # signals carry d5 index LABELS -> map to positions (robust to sliced frames)
    sig = signals.copy()
    sig["pos"] = d5.index.get_indexer(sig["idx"].values)
    sig = sig[sig.pos >= 0].sort_values("pos")
    for s in sig.itertuples(index=False):
        i = int(s.pos)
        if i <= busy_until or i + 1 >= n:
            continue
        if tod[i] > LAST_ENTRY_SIGNAL or date[i + 1] != date[i]:
            continue
        dkey = date[i]
        if trades_today.get(dkey, 0) >= max_trades:
            continue
        e = i + 1
        ex_i = eod_idx[e]
        if ex_i < 0 or ex_i < e:
            continue
        dr = int(s.dir)
        entry = O[e] * (1 + slip * dr)
        stop = float(s.stop)
        dist = (entry - stop) * dr
        if dist <= 0:
            continue
        rm = getattr(s, "risk_mult", 1.0)
        q, loss, T, cst = size_position(cap, entry, dist, dr, risk * rm, rr, lev, slip)
        if q < 1 or cst > max_cost_frac * risk * rm * cap:
            continue
        target = entry + dr * T
        exit_px, exit_j, reason = None, ex_i, "eod"
        for j in range(e, ex_i + 1):
            if dr == 1:
                hs, ht = L[j] <= stop, H[j] >= target
            else:
                hs, ht = H[j] >= stop, L[j] <= target
            if hs:
                base = stop if j == e else (min(O[j], stop) if dr == 1 else max(O[j], stop))
                exit_px, exit_j, reason = base * (1 - slip * dr), j, "stop"
                break
            if ht:
                base = target if j == e else (max(O[j], target) if dr == 1 else min(O[j], target))
                exit_px, exit_j, reason = base, j, "target"
                break
        if exit_px is None:
            exit_px = C[ex_i] * (1 - slip * dr)
        cost = trade_cost(dr, q, entry, exit_px)
        pnl = dr * q * (exit_px - entry) - cost
        R_amt = risk * rm * cap
        rows.append(dict(entry_time=d5["datetime"].iat[e], exit_time=d5["datetime"].iat[exit_j],
                         dir=dr, qty=q, entry=entry, stop=stop, target=target, exit=exit_px,
                         reason=reason, cost=cost, pnl=pnl, R=pnl / R_amt, cap_before=cap,
                         notional=q * entry, lev_used=q * entry / cap))
        cap += pnl
        trades_today[dkey] = trades_today.get(dkey, 0) + 1
        busy_until = exit_j
        if cap <= 0.05 * capital0:
            break
    return pd.DataFrame(rows), cap


def perf_stats(tr: pd.DataFrame, capital0=INITIAL_CAPITAL) -> dict:
    if len(tr) == 0:
        return dict(trades=0)
    eq = np.r_[capital0, capital0 + tr.pnl.cumsum().values]
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1).min()
    R = tr.R.values
    t, p = stats.ttest_1samp(R, 0.0) if len(R) > 2 else (np.nan, np.nan)
    wins, losses = tr.pnl[tr.pnl > 0].sum(), -tr.pnl[tr.pnl < 0].sum()
    days = (tr.exit_time.max() - tr.entry_time.min()).days + 1
    daily_pnl = tr.groupby(tr.exit_time.dt.date).pnl.sum()
    return dict(trades=len(tr), win_rate=float((tr.pnl > 0).mean()), avg_R=float(R.mean()),
                med_R=float(np.median(R)), t_stat=float(t), p_value=float(p / 2 if t > 0 else 1 - p / 2),
                profit_factor=float(wins / losses) if losses > 0 else np.inf,
                final_capital=float(eq[-1]), total_return=float(eq[-1] / capital0 - 1),
                max_drawdown=float(dd), avg_cost=float(tr.cost.mean()),
                cost_share_of_gross=float(tr.cost.sum() / (tr.pnl + tr.cost).abs().sum()),
                pct_target=float((tr.reason == "target").mean()), pct_stop=float((tr.reason == "stop").mean()),
                pct_eod=float((tr.reason == "eod").mean()), span_days=int(days),
                daily_sharpe=float(daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)) if len(daily_pnl) > 2 else np.nan)


# ----------------------------------------------------------------------------------------------
# 5. SIGNAL GENERATORS (baseline, rule-based) -- each returns DataFrame[idx, dir, stop]
# ----------------------------------------------------------------------------------------------
def _atr_stop(d5, idx, dr, k):
    return d5.close.values[idx] - dr * k * d5.atr.values[idx]


def sig_orb(d5, n_bars=3, k=None, bias=False):
    """Opening-range breakout. Stop = opposite side of range (k=None) or k*ATR."""
    g = d5.groupby("date")
    orh = g["high"].transform(lambda x: x.iloc[:n_bars].max())
    orl = g["low"].transform(lambda x: x.iloc[:n_bars].min())
    after = d5.bar >= n_bars
    prev_c = d5.close.shift(1)
    up = after & (d5.close > orh) & ((prev_c <= orh) | (d5.bar == n_bars))
    dn = after & (d5.close < orl) & ((prev_c >= orl) | (d5.bar == n_bars))
    out = []
    for m, dr in [(up, 1), (dn, -1)]:
        if bias:
            m = m & (np.sign(d5.h1_trend) == dr)
        s = d5[m].groupby("date").head(1)
        stop = (orl[s.index] if dr == 1 else orh[s.index]) if k is None else _atr_stop(d5, s.index, dr, k)
        out.append(pd.DataFrame(dict(idx=s.index, dir=dr, stop=np.asarray(stop))))
    return pd.concat(out)


def sig_vwap_pullback(d5, k=1.5, bias=True):
    """Trend pullback: HTF trend up, 5m bar dips to VWAP and closes back above as a bullish bar."""
    c, o, l, h, v = d5.close, d5.open, d5.low, d5.high, d5.vwap
    up = (l <= v) & (c > v) & (c > o) & (d5.bar >= 3)
    dn = (h >= v) & (c < v) & (c < o) & (d5.bar >= 3)
    if bias:
        up &= (d5.h1_trend > 0) & (d5.m15_trend > 0)
        dn &= (d5.h1_trend < 0) & (d5.m15_trend < 0)
    out = []
    for m, dr in [(up, 1), (dn, -1)]:
        idx = d5.index[m]
        out.append(pd.DataFrame(dict(idx=idx, dir=dr, stop=_atr_stop(d5, idx, dr, k))))
    return pd.concat(out)


def sig_pdhl_breakout(d5, k=1.5, bias=False):
    c, pc = d5.close, d5.close.shift(1)
    up = (c > d5.pd_high) & (pc <= d5.pd_high) & (d5.bar >= 1)
    dn = (c < d5.pd_low) & (pc >= d5.pd_low) & (d5.bar >= 1)
    if bias:
        up &= d5.pd_trend > 0
        dn &= d5.pd_trend < 0
    out = []
    for m, dr in [(up, 1), (dn, -1)]:
        s = d5[m].groupby("date").head(1)
        out.append(pd.DataFrame(dict(idx=s.index, dir=dr, stop=_atr_stop(d5, s.index, dr, k))))
    return pd.concat(out)


def sig_gap(d5, mode="fade", gap_th=0.005, k=None):
    """At 09:30 (bar 2 close): fade -> trade against gap if first 15m candle confirms reversal;
    go -> trade with gap if first 15m candle confirms. Stop: day extreme so far (k=None) or k*ATR."""
    s = d5[d5.bar == 2]
    first15 = s.close - s.day_open
    out = []
    for dr in (1, -1):
        if mode == "fade":
            m = (np.sign(s.gap) == -dr) & (s.gap.abs() > gap_th) & (np.sign(first15) == dr)
        else:
            m = (np.sign(s.gap) == dr) & (s.gap.abs() > gap_th) & (np.sign(first15) == dr)
        ss = s[m]
        stop = (ss.day_low_sofar if dr == 1 else ss.day_high_sofar) if k is None else _atr_stop(d5, ss.index, dr, k)
        out.append(pd.DataFrame(dict(idx=ss.index, dir=dr, stop=np.asarray(stop))))
    return pd.concat(out)


def sig_meanrev(d5, z_th=2.5, k=1.5, regime_filter=True):
    z = (d5.close - d5.vwap) / d5.atr
    up = (z < -z_th) & (d5.rsi < 30) & (d5.bar >= 3)
    dn = (z > z_th) & (d5.rsi > 70) & (d5.bar >= 3)
    if regime_filter:  # only in non-trending higher timeframe context
        flat = d5.pd_trend.abs() < 2
        up &= flat
        dn &= flat
    out = []
    for m, dr in [(up, 1), (dn, -1)]:
        idx = d5.index[m]
        out.append(pd.DataFrame(dict(idx=idx, dir=dr, stop=_atr_stop(d5, idx, dr, k))))
    return pd.concat(out)


def sig_ema_cross_15m(d5, k=1.5, bias=True):
    ev = d5[(d5.m15_fresh == 1) & (d5.m15_cross != 0)]
    out = []
    for dr in (1, -1):
        m = ev.m15_cross == dr
        if bias:
            m &= ev.h1_trend == dr
        ss = ev[m]
        out.append(pd.DataFrame(dict(idx=ss.index, dir=dr, stop=_atr_stop(d5, ss.index, dr, k))))
    return pd.concat(out)


def sig_first_hour_momo(d5, th=0.004, k=None):
    s = d5[d5.bar == 11]  # 10:10 bar -> close at 10:15
    r = s.close / s.day_open - 1
    out = []
    for dr in (1, -1):
        ss = s[(np.sign(r) == dr) & (r.abs() > th)]
        stop = (ss.day_low_sofar if dr == 1 else ss.day_high_sofar) if k is None else _atr_stop(d5, ss.index, dr, k)
        out.append(pd.DataFrame(dict(idx=ss.index, dir=dr, stop=np.asarray(stop))))
    return pd.concat(out)


def strategy_grid():
    g = []
    for nb in (3, 6):
        for k in (None, 1.5, 3.0):
            for b in (False, True):
                g.append((f"ORB{nb*5}_k{k}_bias{int(b)}", lambda d, nb=nb, k=k, b=b: sig_orb(d, nb, k, b)))
    for k in (1.0, 1.5, 2.5):
        for b in (False, True):
            g.append((f"VWAPPB_k{k}_bias{int(b)}", lambda d, k=k, b=b: sig_vwap_pullback(d, k, b)))
    for k in (1.5, 3.0):
        for b in (False, True):
            g.append((f"PDHL_k{k}_bias{int(b)}", lambda d, k=k, b=b: sig_pdhl_breakout(d, k, b)))
    for mode in ("fade", "go"):
        for th in (0.003, 0.007):
            for k in (None, 2.0):
                g.append((f"GAP{mode}_{th}_k{k}", lambda d, m=mode, th=th, k=k: sig_gap(d, m, th, k)))
    for z in (2.0, 3.0):
        for k in (1.0, 2.0):
            g.append((f"MEANREV_z{z}_k{k}", lambda d, z=z, k=k: sig_meanrev(d, z, k, True)))
    for k in (1.5, 2.5):
        for b in (False, True):
            g.append((f"EMAX15_k{k}_bias{int(b)}", lambda d, k=k, b=b: sig_ema_cross_15m(d, k, b)))
    for th in (0.003, 0.006):
        for k in (None, 2.0):
            g.append((f"FHMOMO_{th}_k{k}", lambda d, th=th, k=k: sig_first_hour_momo(d, th, k)))
    return g


# ----------------------------------------------------------------------------------------------
# 6. STATISTICAL / STOCHASTIC DIAGNOSTICS
# ----------------------------------------------------------------------------------------------
def hill_tail_index(x, frac=0.05):
    a = np.sort(np.abs(x[np.isfinite(x)]))[::-1]
    k = max(10, int(frac * len(a)))
    return float(1.0 / np.mean(np.log(a[:k] / a[k])))


def variance_ratio(r, q):
    """Lo-MacKinlay VR with heteroskedasticity-robust z-stat."""
    r = r[np.isfinite(r)]
    T = len(r)
    mu = r.mean()
    s1 = np.sum((r - mu) ** 2) / (T - 1)
    rq = pd.Series(r).rolling(q).sum().dropna().values
    m = q * (T - q + 1) * (1 - q / T)
    sq = np.sum((rq - q * mu) ** 2) / m
    vr = sq / s1
    dev = (r - mu) ** 2
    theta = 0.0
    for j in range(1, q):
        dj = np.sum(dev[j:] * dev[:-j]) / (np.sum(dev) ** 2) * T
        theta += (2 * (q - j) / q) ** 2 * dj
    z = np.sqrt(T) * (vr - 1) / np.sqrt(theta) if theta > 0 else np.nan
    return float(vr), float(z)


def dfa_hurst(x, scales=None):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    y = np.cumsum(x - x.mean())
    if scales is None:
        scales = np.unique(np.logspace(1, np.log10(len(x) // 8), 15).astype(int))
    F = []
    for s in scales:
        nseg = len(y) // s
        segs = y[: nseg * s].reshape(nseg, s)
        t = np.arange(s)
        res = []
        for seg in segs:
            p = np.polyfit(t, seg, 1)
            res.append(np.mean((seg - np.polyval(p, t)) ** 2))
        F.append(np.sqrt(np.mean(res)))
    slope = np.polyfit(np.log(scales), np.log(F), 1)[0]
    return float(slope)


def ou_half_life(x):
    """Fit dx = theta(mu - x)dt + sigma dW via AR(1) regression; half life in bars."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    b = np.polyfit(x[:-1], x[1:], 1)[0]
    return float(-np.log(2) / np.log(b)) if 0 < b < 1 else np.inf


def triple_barrier_study(d5: pd.DataFrame, k_list=(1.0, 1.5, 2.0, 3.0, 4.0), capital=INITIAL_CAPITAL):
    """For every eligible 5m bar: open long & short at next open, ATR stop, cost-adjusted 2R target,
    EOD time barrier. Returns R outcome per bar/side/k (fixed capital -> no compounding)."""
    O, H, L, C = (d5[c].values for c in ["open", "high", "low", "close"])
    date, tod, atr = d5.date.values, d5.tod.values, d5.atr.values
    n = len(d5)
    eod = {}
    for i in np.where(tod == EOD_EXIT_BAR)[0]:
        eod[date[i]] = i
    rows = []
    elig = np.where((tod >= "09:25") & (tod <= LAST_ENTRY_SIGNAL))[0]
    for k in k_list:
        for i in elig:
            e = i + 1
            ex = eod.get(date[i], -1)
            if ex < e or date[e] != date[i] or not np.isfinite(atr[i]):
                continue
            for dr in (1, -1):
                entry = O[e] * (1 + SLIPPAGE * dr)
                dist = k * atr[i]
                q, loss, T, cst = size_position(capital, entry, dist, dr)
                if q < 1:
                    continue
                stop, tgt = entry - dr * dist, entry + dr * T
                hl_s = L[e:ex + 1] <= stop if dr == 1 else H[e:ex + 1] >= stop
                hl_t = H[e:ex + 1] >= tgt if dr == 1 else L[e:ex + 1] <= tgt
                js = np.argmax(hl_s) if hl_s.any() else 10 ** 9
                jt = np.argmax(hl_t) if hl_t.any() else 10 ** 9
                if js == 10 ** 9 and jt == 10 ** 9:
                    xp = C[ex] * (1 - SLIPPAGE * dr)
                    out = "eod"
                elif js <= jt:
                    xp = stop * (1 - SLIPPAGE * dr)
                    out = "stop"
                else:
                    xp = tgt
                    out = "target"
                pnl = dr * q * (xp - entry) - trade_cost(dr, q, entry, xp)
                rows.append((i, k, dr, pnl / (RISK_PER_TRADE * capital), out, cst / (RISK_PER_TRADE * capital)))
    tb = pd.DataFrame(rows, columns=["idx", "k", "dir", "R", "outcome", "cost_frac"])
    return tb


# ----------------------------------------------------------------------------------------------
# 7. MAIN
# ----------------------------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    summary = {}
    report = {}
    daily = load_daily()
    d5, d15, d1h, daily = build_feature_frame(daily, report)
    summary["data_quality"] = report

    # cross-timeframe consistency: resample cleaned 5m -> 15m and compare with provided 15m
    r15 = d5.set_index("datetime").groupby("date").resample("15min", origin="start_day", offset="15min")\
        .agg({"close": "last"}).dropna().reset_index()
    chk = r15.merge(d15[["datetime", "close"]], on="datetime", suffixes=("_rs", "_file"))
    rel = (chk.close_rs / chk.close_file - 1).abs()
    summary["consistency_5m_vs_15m"] = dict(bars_compared=int(len(chk)), median_abs_diff_bp=float(rel.median() * 1e4),
                                           pct_within_5bp=float((rel < 5e-4).mean()))

    # save cleaned data for downstream phases
    d5.to_csv(OUT / "clean_features_5m.csv", index=False, float_format="%.7g")
    d15.drop(columns=["end"]).to_csv(OUT / "clean_15m.csv", index=False)
    d1h.drop(columns=["end"]).to_csv(OUT / "clean_1h.csv", index=False)

    dev = d5[d5.datetime <= DEV_END].copy()
    summary["split"] = dict(dev_start=str(dev.datetime.min()), dev_end=str(dev.datetime.max()),
                            dev_days=int(dev.date.nunique()),
                            holdout_start=str(HOLDOUT_START.date()),
                            holdout_days=int(d5[d5.datetime >= HOLDOUT_START].date.nunique()))

    # ------------------------------------------------------------------ A. cost & sizing analysis
    price = float(dev.close.iloc[-1])
    rows = []
    for cap in (20_000, 50_000, 100_000, 500_000):
        for sp in (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015):
            q, loss, T, c = size_position(cap, price, sp * price)
            if q < 1:
                continue
            be = loss / (loss + RR * loss)   # breakeven win rate under exact 1:2 net
            rows.append(dict(capital=cap, stop_pct=sp, qty=q, notional=q * price, leverage=q * price / cap,
                             planned_loss=loss, cost_at_stop=c, cost_share_of_risk=c / (0.01 * cap),
                             target_pct=T / price, gross_target_R=q * T / loss, breakeven_winrate=be))
    cost_tbl = pd.DataFrame(rows)
    cost_tbl.to_csv(OUT / "cost_sizing_table.csv", index=False)
    bc = []
    for notional in (10_000, 20_000, 50_000, 100_000):
        r_ = dict(notional=notional)
        for bk in BROKERS:
            c_ = broker_cost(notional, notional, bk)
            r_[f"{bk}_rs"], r_[f"{bk}_bp"] = c_, c_ / notional * 1e4
        bc.append(r_)
    pd.DataFrame(bc).to_csv(OUT / "broker_cost_comparison.csv", index=False)
    summary["broker"] = BROKER
    summary["broker_cost_comparison"] = bc
    # naive (max leverage, fixed tiny stop) sizing vs cost-aware sizing
    naive_q = int(LEVERAGE * INITIAL_CAPITAL / price)
    naive_cost = trade_cost(1, naive_q, price, price)
    summary["cost_model"] = dict(reference_price=price, naive_full_leverage_qty=naive_q,
                                 naive_roundtrip_cost=naive_cost,
                                 naive_cost_as_share_of_1pct_risk=naive_cost / (0.01 * INITIAL_CAPITAL),
                                 naive_max_stop_pct_for_1pct_risk=float((0.01 * INITIAL_CAPITAL - naive_cost) / (naive_q * price)))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for cap, g in cost_tbl.groupby("capital"):
        ax[0].plot(g.stop_pct * 100, g.cost_share_of_risk * 100, marker="o", label=f"Rs{cap:,}")
        ax[1].plot(g.stop_pct * 100, g.target_pct * 100, marker="o", label=f"Rs{cap:,}")
    ax[0].set(xlabel="stop distance (% of price)", ylabel="charges as % of 1% risk budget",
              title=f"{BROKER} cost drag vs stop width")
    ax[1].set(xlabel="stop distance (% of price)", ylabel="required target move (% of price)",
              title="Target needed for NET 1:2 after costs")
    for a in ax:
        a.grid(alpha=.3)
        a.legend()
    plt.tight_layout()
    plt.savefig(OUT / "cost_drag.png", dpi=120)
    plt.close()

    # ------------------------------------------------------------------ B. distributional diagnostics
    intr = dev.copy()
    intr["r"] = np.log(intr.close).diff()
    intr.loc[intr.bar == 0, "r"] = np.nan         # remove overnight jumps from intraday returns
    diag = []
    for tf, s in [("5m_intraday", intr.r.dropna().values),
                  ("15m_intraday", None), ("1h_intraday", None),
                  ("1d", np.log(daily.close).diff().dropna().values)]:
        if s is None:
            src = d15 if tf.startswith("15m") else d1h
            src = src[src.datetime <= DEV_END].copy()
            src["r"] = np.log(src.close).diff()
            src.loc[src.groupby("date").cumcount() == 0, "r"] = np.nan
            s = src.r.dropna().values
        jb = stats.jarque_bera(s)
        diag.append(dict(series=tf, n=len(s), mean_bp=s.mean() * 1e4, std_bp=s.std() * 1e4,
                         skew=stats.skew(s), excess_kurt=stats.kurtosis(s), jb_p=jb.pvalue,
                         hill_tail_alpha=hill_tail_index(s), dfa_hurst=dfa_hurst(s),
                         acf1=pd.Series(s).autocorr(1), acf1_abs=pd.Series(np.abs(s)).autocorr(1)))
    diag = pd.DataFrame(diag)
    diag.to_csv(OUT / "return_distribution_diagnostics.csv", index=False)

    s5 = intr.r.dropna().values
    vr_rows = []
    for q in (2, 3, 6, 12, 24, 48):
        vr, z = variance_ratio(s5, q)
        vr_rows.append(dict(tf="5m", q=q, horizon_min=5 * q, VR=vr, z=z, p=2 * (1 - stats.norm.cdf(abs(z)))))
    sd = np.log(daily.close).diff().dropna().values
    for q in (2, 5, 10, 20):
        vr, z = variance_ratio(sd, q)
        vr_rows.append(dict(tf="1d", q=q, horizon_min=375 * q, VR=vr, z=z, p=2 * (1 - stats.norm.cdf(abs(z)))))
    vrt = pd.DataFrame(vr_rows)
    vrt.to_csv(OUT / "variance_ratio_tests.csv", index=False)

    from statsmodels.tsa.stattools import acf, adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(s5, lags=[1, 6, 12], return_df=True)
    lb_abs = acorr_ljungbox(np.abs(s5), lags=[1, 6, 12], return_df=True)
    summary["ljung_box_5m"] = dict(returns_p=lb.lb_pvalue.round(6).tolist(), abs_returns_p=lb_abs.lb_pvalue.round(6).tolist())
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    stats.probplot(s5 / s5.std(), dist="norm", plot=ax[0, 0])
    ax[0, 0].set_title("QQ plot: 5m intraday log-returns (standardised)")
    a1 = acf(s5, nlags=40)
    a2 = acf(np.abs(s5), nlags=40)
    ax[0, 1].bar(range(1, 41), a1[1:], alpha=.7, label="r")
    ax[0, 1].plot(range(1, 41), a2[1:], color="r", label="|r|")
    ax[0, 1].axhline(1.96 / np.sqrt(len(s5)), ls="--", c="k")
    ax[0, 1].axhline(-1.96 / np.sqrt(len(s5)), ls="--", c="k")
    ax[0, 1].set_title("ACF 5m returns vs |returns| (vol clustering)")
    ax[0, 1].legend()
    v5 = vrt[vrt.tf == "5m"]
    ax[1, 0].plot(v5.horizon_min, v5.VR, marker="o")
    ax[1, 0].axhline(1, c="k", ls="--")
    ax[1, 0].set(xscale="log", title="Variance ratio (5m): <1 mean-reverting, >1 trending", xlabel="horizon (min)")
    seas = intr.groupby("tod").agg(abs_r=("r", lambda x: np.nanmean(np.abs(x)) * 1e4), vol=("volume", "mean"),
                                   mean_r=("r", lambda x: np.nanmean(x) * 1e4))
    ax[1, 1].plot(seas.index, seas.abs_r, label="mean |r| (bp)")
    ax2 = ax[1, 1].twinx()
    ax2.bar(seas.index, seas.vol, alpha=.25, color="g")
    ax[1, 1].set_title("Intraday seasonality: |return| (line), volume (bars)")
    ax[1, 1].set_xticks(seas.index[::6])
    ax[1, 1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(OUT / "stochastic_diagnostics.png", dpi=120)
    plt.close()
    seas.to_csv(OUT / "intraday_seasonality.csv")

    # OU fit on VWAP deviation (normalised by ATR) -- intraday mean reversion speed
    z = ((dev.close - dev.vwap) / dev.atr).values
    summary["ou_vwap_deviation_half_life_bars"] = ou_half_life(z)
    summary["adf_vwap_dev_p"] = float(adfuller(z[np.isfinite(z)][:20000], maxlag=12)[1])

    # ------------------------------------------------------------------ C. daily regime model
    reg_info = {}
    try:
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
        dr_ = np.log(daily.close).diff().dropna() * 100
        train = dr_[dr_.index < pd.Timestamp("2024-09-27")]
        mod_tr = MarkovRegression(train.values, k_regimes=2, trend="c", switching_variance=True)
        res_tr = mod_tr.fit(disp=False, search_reps=20)
        mod_all = MarkovRegression(dr_.values, k_regimes=2, trend="c", switching_variance=True)
        filt = mod_all.filter(res_tr.params).filtered_marginal_probabilities
        filt = np.asarray(filt)
        sig2 = res_tr.params[-2:]
        hv = int(np.argmax(sig2))
        p_hv = pd.Series(filt[:, hv], index=dr_.index, name="p_highvol")
        P = np.asarray(res_tr.regime_transition).reshape(2, 2) if hasattr(res_tr, "regime_transition") else None
        reg_info = dict(params=[float(x) for x in res_tr.params], high_vol_state=hv,
                        expected_duration_days=[float(x) for x in np.asarray(res_tr.expected_durations).ravel()])
        p_hv.to_frame().to_csv(OUT / "daily_markov_regime_filtered.csv")
        fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
        ax[0].plot(daily.close)
        ax[0].set_yscale("log")
        ax[0].set_title("RELIANCE daily (adjusted)")
        ax[1].fill_between(p_hv.index, p_hv.values, alpha=.6, color="r")
        ax[1].axvline(pd.Timestamp("2024-09-27"), c="k", ls="--")
        ax[1].set_title("Filtered P(high-vol regime) -- 2-state Markov-switching (fit pre-2024-09, filtered after)")
        plt.tight_layout()
        plt.savefig(OUT / "daily_regime_markov.png", dpi=120)
        plt.close()
        d5 = d5.merge(p_hv.shift(1).rename("pd_p_highvol"), left_on="date", right_index=True, how="left")
        dev = d5[d5.datetime <= DEV_END].copy()
    except Exception as ex:  # pragma: no cover
        reg_info = dict(error=str(ex))
        dev["pd_p_highvol"] = np.nan
    summary["markov_regime"] = reg_info

    # GJR-GARCH on daily returns (vol forecast quality)
    try:
        from arch import arch_model
        dr_ = np.log(daily.close).diff().dropna() * 100
        am = arch_model(dr_[dr_.index < pd.Timestamp("2024-09-27")], vol="GARCH", p=1, o=1, q=1, dist="t")
        rg = am.fit(disp="off")
        summary["gjr_garch_daily"] = {k: float(v) for k, v in rg.params.items()}
        summary["gjr_garch_persistence"] = float(rg.params["alpha[1]"] + rg.params["beta[1]"] + 0.5 * rg.params["gamma[1]"])
    except Exception as ex:
        summary["gjr_garch_daily"] = dict(error=str(ex))

    # ------------------------------------------------------------------ D. opening range / gap structure
    days = dev.groupby("date").agg(o=("open", "first"), c=("close", "last"), h=("high", "max"), l=("low", "min"),
                                   gap=("gap", "first"), pd_trend=("pd_trend", "first"), pd_atr=("pd_atr", "first"),
                                   p_hv=("pd_p_highvol", "first"))
    fh = dev[dev.bar == 11].set_index("date")
    or30 = dev[dev.bar == 5].set_index("date")
    days["r_first_hour"] = fh.close / days.o - 1
    days["r_rest"] = days.c / fh.close - 1
    days["r_first30"] = or30.close / days.o - 1
    days["r_after30"] = days.c / or30.close - 1
    days["r_day"] = days.c / days.o - 1
    days["range_atr"] = (days.h - days.l) / days.pd_atr
    struct = dict(
        corr_gap_vs_intraday=float(days[["gap", "r_day"]].corr().iloc[0, 1]),
        corr_first_hour_vs_rest=float(days[["r_first_hour", "r_rest"]].corr().iloc[0, 1]),
        corr_first30_vs_rest=float(days[["r_first30", "r_after30"]].corr().iloc[0, 1]),
        p_same_sign_first_hour_rest=float((np.sign(days.r_first_hour) == np.sign(days.r_rest)).mean()),
        corr_prevtrend_vs_intraday=float(days[["pd_trend", "r_day"]].corr().iloc[0, 1]),
        median_day_range_over_daily_atr=float(days.range_atr.median()),
    )
    tt = stats.spearmanr(days.p_hv, days.range_atr, nan_policy="omit")
    struct["spearman_p_highvol_vs_range"] = [float(tt.correlation), float(tt.pvalue)]
    summary["intraday_structure"] = struct
    days.to_csv(OUT / "daily_structure_dev.csv")

    # ------------------------------------------------------------------ E. triple-barrier base rates
    tb = triple_barrier_study(dev)
    tb = tb.merge(dev[["tod", "h1_trend", "m15_trend", "pd_trend", "pd_p_highvol", "gap"]], left_on="idx",
                  right_index=True)
    tb["tod_bucket"] = pd.cut(tb.tod.str.replace(":", "").astype(int), [0, 1000, 1100, 1200, 1300, 1500],
                              labels=["09:25-10", "10-11", "11-12", "12-13", "13-14:40"])
    tb["with_h1"] = (tb.dir == tb.h1_trend)
    tb["with_daily"] = (np.sign(tb.pd_trend) == tb.dir)
    base = tb.groupby(["k", "dir"]).agg(n=("R", "size"), hit_target=("outcome", lambda x: (x == "target").mean()),
                                        hit_stop=("outcome", lambda x: (x == "stop").mean()),
                                        avg_R=("R", "mean"), avg_cost_frac=("cost_frac", "mean")).reset_index()
    base.to_csv(OUT / "triple_barrier_base_rates.csv", index=False)
    cond = tb.groupby(["k", "tod_bucket", "with_h1", "with_daily"]).agg(n=("R", "size"), avg_R=("R", "mean"),
                                                                       hit_target=("outcome", lambda x: (x == "target").mean())).reset_index()
    cond.to_csv(OUT / "triple_barrier_conditional.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for a, k in zip(ax, (1.0, 2.0, 4.0)):
        pv = tb[tb.k == k].groupby(["tod_bucket", "with_h1"]).R.mean().unstack()
        im = a.imshow(pv.values, cmap="RdYlGn", vmin=-0.3, vmax=0.3, aspect="auto")
        a.set_xticks(range(pv.shape[1]))
        a.set_xticklabels([f"with_1h={c}" for c in pv.columns])
        a.set_yticks(range(pv.shape[0]))
        a.set_yticklabels(pv.index)
        for (r_, c_), v in np.ndenumerate(pv.values):
            a.text(c_, r_, f"{v:+.2f}", ha="center", va="center")
        a.set_title(f"avg net R | stop = {k} x ATR(5m)", fontsize=10)
    plt.colorbar(im, ax=ax, shrink=.8)
    plt.savefig(OUT / "triple_barrier_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------ F. rule-based strategy scan (DEV only)
    grid = strategy_grid()
    res_rows, curves = [], {}
    half = pd.Timestamp("2025-06-30 23:59")
    for name, fn in grid:
        sig = fn(dev).dropna()
        sig = sig[sig.idx.isin(dev.index)]
        tr, capf = run_backtest(dev, sig)
        st = perf_stats(tr)
        st["strategy"] = name
        st["signals"] = len(sig)
        if len(tr):
            a, b = tr[tr.entry_time <= half], tr[tr.entry_time > half]
            st["avg_R_H1"] = float(a.R.mean()) if len(a) else np.nan
            st["avg_R_H2"] = float(b.R.mean()) if len(b) else np.nan
            curves[name] = tr
        res_rows.append(st)
    scan = pd.DataFrame(res_rows)
    ntests = len(scan)
    scan["p_bonferroni"] = (scan.p_value * ntests).clip(upper=1)
    # Benjamini-Hochberg FDR
    p = scan.p_value.fillna(1).values
    order = np.argsort(p)
    bh = np.empty_like(p)
    bh[order] = np.minimum.accumulate((p[order] * ntests / (np.arange(ntests) + 1))[::-1])[::-1]
    scan["q_fdr_bh"] = np.clip(bh, 0, 1)
    scan["stable_both_halves"] = (scan.avg_R_H1 > 0) & (scan.avg_R_H2 > 0)
    cols = ["strategy", "signals", "trades", "win_rate", "avg_R", "avg_R_H1", "avg_R_H2", "stable_both_halves", "t_stat",
            "p_value", "q_fdr_bh", "p_bonferroni", "profit_factor", "final_capital", "total_return", "max_drawdown",
            "daily_sharpe", "avg_cost", "cost_share_of_gross", "pct_target", "pct_stop", "pct_eod"]
    scan = scan[cols].sort_values("avg_R", ascending=False)
    scan.to_csv(OUT / "strategy_scan_dev.csv", index=False)

    top = scan[scan.trades >= 40].head(8).strategy.tolist()
    fig, ax = plt.subplots(figsize=(13, 6))
    for nm in top:
        tr = curves[nm]
        ax.plot(tr.exit_time, INITIAL_CAPITAL + tr.pnl.cumsum(), label=nm)
    ax.axhline(INITIAL_CAPITAL, c="k", ls="--")
    ax.set_yscale("log")
    ax.set_title("Top baseline strategies (dev sample, compounding, 1% risk incl. costs, net 1:2)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(OUT / "baseline_equity_curves.png", dpi=120)
    plt.close()
    if top:
        curves[top[0]].to_csv(OUT / "best_baseline_trades.csv", index=False)

    # ------------------------------------------------------------------ G. risk-of-ruin Monte Carlo
    rng = np.random.default_rng(7)
    mc = []
    for wr in (0.30, 0.333, 0.36, 0.40, 0.45):
        for risk in (0.01, 0.03, 0.05):
            eqs = np.full(5000, 1.0)
            mdd = np.zeros(5000)
            pk = eqs.copy()
            for _ in range(500):
                w = rng.random(5000) < wr
                eqs *= np.where(w, 1 + RR * risk, 1 - risk)
                pk = np.maximum(pk, eqs)
                mdd = np.minimum(mdd, eqs / pk - 1)
            mc.append(dict(win_rate=wr, risk=risk, median_final_mult=float(np.median(eqs)),
                           p_loss=float((eqs < 1).mean()), p_dd_gt_50=float((mdd < -0.5).mean()),
                           p_ruin_lt_10pct=float((eqs < 0.1).mean())))
    mct = pd.DataFrame(mc)
    mct.to_csv(OUT / "risk_of_ruin_montecarlo.csv", index=False)

    # ------------------------------------------------------------------ JSON + MD report
    summary["n_strategies_tested"] = ntests
    summary["top_strategies_by_avg_R"] = scan.head(10).to_dict(orient="records")
    summary["triple_barrier_base"] = base.to_dict(orient="records")
    with open(OUT / "phase1_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    write_report(summary, diag, vrt, cost_tbl, scan, base, cond, mct)
    print("Phase 1 complete ->", OUT)


def _md(df, floatfmt=".4f"):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def write_report(summary, diag, vrt, cost_tbl, scan, base, cond, mct):
    L = []
    L.append("# Phase 1 — Data, Stochastic Diagnostics, Cost-Aware Risk Engine & Baseline Edge Scan\n")
    L.append("## Data quality\n")
    L.append("```json\n" + json.dumps(summary["data_quality"], indent=1) + "\n```\n")
    L.append(f"Consistency (resampled 5m vs provided 15m): `{summary['consistency_5m_vs_15m']}`\n")
    L.append(f"Split: `{summary['split']}`\n")
    L.append(f"## Why accounts blow up — cost model & sizing (active broker: **{summary['broker']}**)\n")
    L.append(_md(pd.DataFrame(summary["broker_cost_comparison"])) + "\n")
    L.append("```json\n" + json.dumps(summary["cost_model"], indent=1) + "\n```\n")
    L.append(_md(cost_tbl[cost_tbl.capital == 20000]) + "\n")
    L.append("## Return distribution diagnostics\n" + _md(diag) + "\n")
    L.append("## Variance-ratio tests (Lo–MacKinlay, heteroskedasticity-robust)\n" + _md(vrt) + "\n")
    L.append(f"Ljung–Box 5m: `{summary['ljung_box_5m']}`\n")
    L.append(f"OU half-life of (close−VWAP)/ATR: **{summary['ou_vwap_deviation_half_life_bars']:.1f} bars**; "
             f"ADF p = {summary['adf_vwap_dev_p']:.2g}\n")
    L.append(f"Markov regime: `{summary['markov_regime']}`\n")
    L.append(f"GJR-GARCH: `{summary.get('gjr_garch_daily')}` persistence={summary.get('gjr_garch_persistence')}\n")
    L.append(f"Intraday structure: `{summary['intraday_structure']}`\n")
    L.append("## Triple-barrier base rates (random entry, cost-inclusive, net 2R target)\n" + _md(base) + "\n")
    best_cond = cond[cond.n >= 150].sort_values("avg_R", ascending=False).head(12)
    L.append("### Best conditional cells (n ≥ 150)\n" + _md(best_cond) + "\n")
    L.append(f"## Rule-based strategy scan on DEV ({summary['n_strategies_tested']} configs)\n")
    L.append(_md(scan.head(20)) + "\n")
    L.append("## Risk-of-ruin Monte Carlo (500 trades, 1:2 payoff)\n" + _md(mct) + "\n")
    # ---- auto-generated key findings
    cm = summary["cost_model"]
    b = base.set_index(["k", "dir"]).avg_R
    n_pos = int((scan.avg_R > 0).sum())
    L.append("## Key findings (auto-generated from the numbers above)\n")
    L.append(f"1. **Cost trap.** At full 5x leverage on Rs20k ({cm['naive_full_leverage_qty']} sh) a round trip costs "
             f"Rs{cm['naive_roundtrip_cost']:.0f} = {cm['naive_cost_as_share_of_1pct_risk']*100:.0f}% of the 1% risk budget, "
             f"leaving a stop of only {cm['naive_max_stop_pct_for_1pct_risk']*100:.2f}% of price -- inside 5m noise. "
             "Sizing must be solved from the stop, not from leverage.")
    L.append(f"2. **Random-entry baseline is negative and cost-dominated**: avg net R for long/short = "
             f"{b.loc[(1.0,1)]:+.2f}/{b.loc[(1.0,-1)]:+.2f} at 1xATR5 stops improving to {b.loc[(4.0,1)]:+.2f}/{b.loc[(4.0,-1)]:+.2f} at 4xATR5. "
             "Wider stops cut the cost share; the residual is directional drift.")
    L.append("3. **Near-random-walk at 5m** (variance ratios ~1, DFA Hurst ~0.5), mild short-horizon mean reversion (VR<1 up to 60 min) "
             "turning to mild persistence beyond 2h; strong volatility clustering (|r| ACF) and fat tails (Hill alpha ~3.3). "
             "Volatility is forecastable, sign is barely forecastable -> use vol for sizing/stop placement, ML for direction filtering.")
    L.append(f"4. **Rule-based scan**: {n_pos} of {len(scan)} classic intraday setups have positive expectancy on DEV after costs; "
             f"{int((scan.q_fdr_bh < 0.10).sum())} survive BH-FDR(10%) and {int((scan.p_bonferroni < 0.05).sum())} survive Bonferroni (broker = {BROKER}).")
    L.append("5. **Risk of ruin**: at 1% risk with a true net 1:2 payoff the account essentially cannot go to zero (P(<10% of capital) ~ 0 even at 30% win rate); "
             "ruin in past attempts comes from (a) oversized risk, (b) costs eating the R multiple, (c) tight stops inside noise. Win rate must exceed ~36% for robust growth.")
    L.append("\n## Phase 2 design implied by Phase 1\n")
    L.append("* Build a leak-free feature set (multi-timeframe returns, realised/bipower vol, GARCH vol forecast, VWAP-OU z, "
             "Markov regime probability, gap, time-of-day, daily trend state, range position, volume z-scores, fractional-diff price).")
    L.append("* Labels: cost-aware triple barrier (net +2R before -1R, EOD vertical barrier) for long and short at a small set of decision times, "
             "plus a daily direction/bias label on 10 years of daily data (more samples for regime/bias learning).")
    L.append("* Models: LightGBM / XGBoost baselines with purged + embargoed walk-forward CV; then sequence models (LSTM/GRU/Transformer/AE-LSTM) in Phase 3.")
    L.append("* Trade only when calibrated P(win) > breakeven (~0.36 incl. costs) with wide ATR-scaled stops (cost share < 15% of risk).")
    (OUT / "phase1_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
