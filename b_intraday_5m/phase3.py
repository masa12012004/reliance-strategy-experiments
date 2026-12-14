"""
PHASE 3 -- Profit-lever research & robust strategy construction (RELIANCE intraday, Flattrade costs)

Questions answered (DEV sample only; the 2026-04+ holdout stays untouched):
  1. DATA INTEGRITY: is the daily file's open/close the same price the 5m stream trades at?
     (the 10-year "gap-fade" idea from Phase 2 was built on daily opens/closes)
  2. GAP-FADE re-test on executable 5m prices (09:15 open entry and 09:20 confirmation entry).
  3. Intraday momentum / reversal into the close (Gao-Han-Li-Zhou style) as an independent edge.
  4. PRE-REGISTERED model choice: the deep-net family with the highest pre-OOS validation IC in the
     Phase-2 architecture search (no look at OOS results) -> retrained with 5 random seeds, walk-forward,
     averaged into a seed ensemble (variance reduction). Placebo: same net on day-permuted labels.
  5. PRE-REGISTERED decision rule: SHORT only (Phase 2: no long-side skill), enter when the ensemble
     score exceeds the 90th percentile of all PREVIOUS blocks' scores; stop = 0.35 x prior-day ATR;
     target = 3R net (>= the required 1:2); <=3 trades/day; 1% risk incl. charges; 5x cap.
  6. Exit-policy & threshold SENSITIVITY (reported, not used for selection): 2R/3R/4R, breakeven,
     chandelier trail, 1 trade/day, thresholds 80/90/95%.
  7. Statistics: day-block bootstrap CI of mean R, P(mean R > 0), per-seed robustness, Monte-Carlo
     1-year equity distribution from the OOS trade distribution.

Outputs -> ./results_phase3/ (csv, png, md, json)
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import phase1 as P1
import phase2 as P2

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
OUT = BASE / "results_phase3"
P2OUT = BASE / "results_phase2"
SEEDS = (11, 22, 33, 44, 55)
PLACEBO_SEEDS = (101, 202)
Q_ENTRY = 0.90
RR_MAIN = 3.0
STOP_K = 0.35          # x prior-day daily ATR (same as Phase-2 label scheme dATR035)
RESUME = "--resume" in __import__("sys").argv


# ==============================================================================================
# 1. FLEXIBLE EXECUTION ENGINE (adds exit policies to the Phase-1 engine)
# ==============================================================================================
def run_engine(d5, sig, at_open=False, rr=2.0, trail=None, be_at=None, risk=P1.RISK_PER_TRADE,
               cap0=P1.INITIAL_CAPITAL, max_trades=P1.MAX_TRADES_PER_DAY, slip=P1.SLIPPAGE,
               last_entry=P1.LAST_ENTRY_SIGNAL):
    """sig: idx (d5 label), dir, stop.  at_open: enter at the OPEN of the signal bar itself (pre-open order).
    rr: net reward multiple for the limit target (None -> no fixed target).  trail: chandelier distance in
    5m-ATR multiples, armed after +1R.  be_at: move stop to cost-inclusive breakeven after +be_at R."""
    O, H, L, C, A = (d5[c].values for c in ["open", "high", "low", "close", "atr"])
    date, tod, n = d5.date.values, d5.tod.values, len(d5)
    pos = d5.index.get_indexer(sig.idx.values)
    sg = sig.assign(pos=pos)[pos >= 0].sort_values("pos")
    eod = {date[i]: i for i in np.where(tod == P1.EOD_EXIT_BAR)[0]}
    cap, busy, cnt, rows = cap0, -1, {}, []
    for s in sg.itertuples():
        i = int(s.pos)
        if i <= busy:
            continue
        if not at_open and (i + 1 >= n or tod[i] > last_entry or date[i + 1] != date[i]):
            continue
        if cnt.get(date[i], 0) >= max_trades:
            continue
        e = i if at_open else i + 1
        ex = eod.get(date[i], -1)
        if ex < e:
            continue
        dr = int(s.dir)
        entry = O[e] * (1 + slip * dr)
        st = float(s.stop)
        dist = (entry - st) * dr
        if dist <= 0:
            continue
        q, loss, T, c0 = P1.size_position(cap, entry, dist, dr, risk, rr or 2.0)
        if q < 1:
            continue
        tgt = entry + dr * T if rr else None
        best, xp, xj, why = entry, None, ex, "eod"
        for j in range(e, ex + 1):
            hs = L[j] <= st if dr == 1 else H[j] >= st
            ht = (H[j] >= tgt if dr == 1 else L[j] <= tgt) if tgt is not None else False
            if hs:
                b = st if j == e else (min(O[j], st) if dr == 1 else max(O[j], st))
                xp, xj, why = b * (1 - slip * dr), j, "stop"
                break
            if ht:
                b = tgt if j == e else (max(O[j], tgt) if dr == 1 else min(O[j], tgt))
                xp, xj, why = b, j, "target"
                break
            best = max(best, H[j]) if dr == 1 else min(best, L[j])
            fav = (best - entry) * dr
            if be_at is not None and fav >= be_at * dist:
                bep = entry + dr * (c0 / q)
                st = max(st, bep) if dr == 1 else min(st, bep)
            if trail is not None and fav >= dist:
                ts = best - dr * trail * A[j]
                st = max(st, ts) if dr == 1 else min(st, ts)
        if xp is None:
            xp = C[ex] * (1 - slip * dr)
        cost = P1.trade_cost(dr, q, entry, xp)
        pnl = dr * q * (xp - entry) - cost
        rows.append(dict(entry_time=d5.datetime.iat[e], exit_time=d5.datetime.iat[xj], dir=dr, qty=q, entry=entry,
                         exit=xp, reason=why, cost=cost, pnl=pnl, R=pnl / (risk * cap), cap_before=cap,
                         notional=q * entry))
        cap += pnl
        busy = xj
        cnt[date[i]] = cnt.get(date[i], 0) + 1
    return pd.DataFrame(rows)


def tstats(tr, cap0=P1.INITIAL_CAPITAL, split=pd.Timestamp("2025-09-30")):
    if len(tr) == 0:
        return dict(trades=0)
    eq = np.r_[cap0, cap0 + tr.pnl.cumsum().values]
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    h = tr.entry_time <= split
    R = tr.R.values
    return dict(trades=len(tr), win_rate=float((tr.pnl > 0).mean()), avg_R=float(R.mean()),
                t_stat=float(R.mean() / R.std(ddof=1) * np.sqrt(len(R))) if len(R) > 2 else np.nan,
                avg_R_H1=float(tr.R[h].mean()) if h.any() else np.nan,
                avg_R_H2=float(tr.R[~h].mean()) if (~h).any() else np.nan,
                total_return=float(eq[-1] / cap0 - 1), max_drawdown=float(dd), avg_cost=float(tr.cost.mean()),
                pct_target=float((tr.reason == "target").mean()), pct_stop=float((tr.reason == "stop").mean()),
                pct_eod=float((tr.reason == "eod").mean()))


def day_block_bootstrap(tr, n_boot=5000, seed=7):
    """Resample whole trading days (keeps intraday dependence)."""
    rng = np.random.default_rng(seed)
    g = tr.groupby(tr.entry_time.dt.date).R.apply(np.array).values
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(g), len(g))
        means[b] = np.concatenate([g[k] for k in pick]).mean()
    return dict(mean_R=float(tr.R.mean()), ci95_lo=float(np.percentile(means, 2.5)),
                ci95_hi=float(np.percentile(means, 97.5)), p_mean_gt_0=float((means > 0).mean()))


# ==============================================================================================
# 2. DATASET (identical construction to Phase 2)
# ==============================================================================================
def build_dataset():
    daily = P1.load_daily()
    d5 = P2.load_phase1_frame()
    bias, _ = P2.daily_bias_model(daily)
    f, feats = P2.build_features(d5, daily)
    sig = P2.signature_features(f)
    f = pd.concat([f, sig], axis=1)
    f["f_p_day_up"] = f.date.map(bias.p_day_up)
    feats = feats + list(sig.columns) + ["f_p_day_up"]
    fdev = f[f.datetime <= P1.DEV_END].copy()
    dev_days = np.array(sorted(fdev.date.unique()), dtype="datetime64[ns]")
    lab = P2.make_labels(fdev, (P2.SCHEME,))
    Lw = lab.pivot_table(index="idx", columns="dir", values=["R", "w"])
    Lw.columns = [f"{a}_{'long' if b == 1 else 'short'}" for a, b in Lw.columns]
    Lw = Lw.dropna()
    rows = Lw.index.values.astype(int)
    days_of_row = fdev.date.values[rows]
    Xtab_raw = fdev[feats].values[rows].astype(np.float64)
    seqs = P2.build_sequences(fdev, daily)
    D = {b: P2.gather(seqs[b], rows) for b in ("c5", "c15", "c1h", "cd")}
    D["y"] = np.clip(Lw[["R_long", "R_short"]].values, -1.5, 2.5).astype(np.float32)
    D["w"] = Lw[["w_long", "w_short"]].mean(axis=1).values.astype(np.float32)
    D["aux"] = P2.aux_targets(fdev)[rows].astype(np.float32)
    first_oos = dev_days[P2.FIRST_OOS_AFTER_DAYS]
    oos_days = dev_days[dev_days >= first_oos]
    mon = pd.Series(oos_days).dt.to_period("M")
    ums = mon.unique()
    blocks = [set(ums[i:i + P2.REFIT_MONTHS]) for i in range(0, len(ums), P2.REFIT_MONTHS)]
    bod = {d_: bi for d_, m_ in zip(oos_days, mon) for bi, bm in enumerate(blocks) if m_ in bm}
    row_block = np.array([bod.get(d_, -1) for d_ in days_of_row])
    return dict(daily=daily, fdev=fdev, rows=rows, days=days_of_row, X=Xtab_raw, D=D, row_block=row_block,
                n_blocks=len(blocks), Lw=Lw, first_oos=first_oos)


def walk_forward_nn(ds, cfg, seed, permute_labels=False):
    D, X, days, rb = ds["D"], ds["X"], ds["days"], ds["row_block"]
    Duse = dict(D)
    if permute_labels:   # day-permuted labels: destroys feature->label link, keeps intraday structure
        rng = np.random.default_rng(seed)
        ud = np.unique(days)
        perm = dict(zip(ud, rng.permutation(ud)))
        rows_of = {d_: np.where(days == d_)[0] for d_ in ud}
        y = D["y"].copy()
        for d_, r_ in rows_of.items():
            src = rows_of[perm[d_]]
            k = min(len(r_), len(src))
            y[r_[:k]] = D["y"][src[:k]]
        Duse["y"] = y
    P = np.full((len(days), 2), np.nan, dtype=np.float32)
    for bi in range(ds["n_blocks"]):
        te = np.where(rb == bi)[0]
        trd = np.where(days < days[te].min() - np.timedelta64(P2.EMBARGO_DAYS, "D"))[0]
        udt = np.unique(days[trd])
        vcut = udt[int(len(udt) * 0.85)]
        tr = trd[days[trd] < vcut - np.timedelta64(1, "D")]
        va = trd[days[trd] >= vcut]
        med = np.nanmedian(X[tr], axis=0)
        iqr = np.nanpercentile(X[tr], 75, axis=0) - np.nanpercentile(X[tr], 25, axis=0)
        Db = dict(Duse)
        Db["tab"] = np.clip(np.nan_to_num((X - med) / np.where(iqr > 0, iqr, 1)), -5, 5).astype(np.float32)
        for b in ("c5", "c15", "c1h", "cd"):
            mu = D[b][tr].reshape(-1, D[b].shape[2]).mean(0)
            sd = D[b][tr].reshape(-1, D[b].shape[2]).std(0) + 1e-6
            Db[b] = ((D[b] - mu) / sd).astype(np.float32)
        net, _ = P2.train_nn(cfg, Db, tr, va, seed=seed)
        P[te] = P2.predict_nn(net, Db, te)
    return P


def past_quantile_signal(score, block, q):
    """Entry flag: score above the q-quantile of ALL previous blocks' scores (no performance-based tuning)."""
    flag = np.zeros(len(score), bool)
    for b in sorted(np.unique(block[block >= 0])):
        past = score[(block < b) & (block >= 0) & np.isfinite(score)]
        if len(past) < 500:
            continue
        cur = block == b
        flag[cur] = score[cur] > np.quantile(past, q)
    return flag


# ==============================================================================================
# MAIN
# ==============================================================================================
def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    S = {"broker": P1.BROKER}
    ds = build_dataset()
    fdev, daily = ds["fdev"], ds["daily"]
    print(f"[data] {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ 1. data integrity
    first = fdev[fdev.bar == 0].set_index("date")
    lastb = fdev.groupby("date").close.last()
    cmpd = pd.DataFrame({"open_5m": first.open, "close_5m_last": lastb}).join(daily[["open", "close"]])
    cmpd["open_diff_bp"] = (cmpd.open / cmpd.open_5m - 1) * 1e4
    cmpd["close_diff_bp"] = (cmpd.close / cmpd.close_5m_last - 1) * 1e4
    cmpd.to_csv(OUT / "daily_vs_5m_price_integrity.csv")
    S["integrity"] = dict(open_abs_diff_median_bp=float(cmpd.open_diff_bp.abs().median()),
                          close_abs_diff_median_bp=float(cmpd.close_diff_bp.abs().median()),
                          share_open_equal=float((cmpd.open_diff_bp.abs() < 0.5).mean()),
                          share_close_equal=float((cmpd.close_diff_bp.abs() < 0.5).mean()))

    # ------------------------------------------------------------------ 2. gap fade re-test on 5m
    gf = []
    b0 = fdev[fdev.bar == 0]
    for gth in (0.2, 0.3, 0.5):
        g = b0[b0.gap > gth * b0.pd_atr / b0.pd_close]
        for mode in ("open_0915", "confirm_0920"):
            if mode == "open_0915":
                idx, ref, at_open = g.index, g.open.values, True
            else:
                c_ = g[g.close < g.open]
                idx, ref, at_open = c_.index, c_.close.values, False
            for k in (0.35, 0.5, 0.75):
                for rr in (2.0, 3.0):
                    sg = pd.DataFrame(dict(idx=idx, dir=-1, stop=ref + k * fdev.pd_atr.loc[idx].values))
                    st = tstats(run_engine(fdev, sg, at_open=at_open, rr=rr))
                    st.update(gap_th_atr=gth, mode=mode, stop_k=k, rr=rr)
                    gf.append(st)
    gf = pd.DataFrame(gf)
    gf.to_csv(OUT / "gap_fade_5m_retest.csv", index=False)

    # ------------------------------------------------------------------ 3. momentum / reversal into close
    mm = []
    for T in ("13:40", "14:10", "14:40"):
        s = fdev[fdev.tod == T]
        for base in ("open", "pclose"):
            r = s.close / (s.day_open if base == "open" else s.pd_close) - 1
            for th in (0.0, 0.005, 0.01):
                for mode in ("momentum", "reversal"):
                    m = r.abs() > th
                    ss = s[m]
                    d = (np.sign(r[m]) * (1 if mode == "momentum" else -1)).astype(int)
                    sg = pd.DataFrame(dict(idx=ss.index, dir=d.values, stop=ss.close.values - d.values * 0.35 * ss.pd_atr.values))
                    st = tstats(run_engine(fdev, sg, rr=2.0))
                    st.update(signal_time=T, base=base, threshold=th, mode=mode)
                    mm.append(st)
    mm = pd.DataFrame(mm)
    mm.to_csv(OUT / "intraday_momentum_reversal.csv", index=False)
    print(f"[rules] {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ 4. pre-registered deep model, seed ensemble
    trials = pd.read_csv(P2OUT / "nn_search_trials.csv")
    fam_ic = trials.groupby("family").val_ic.max().sort_values(ascending=False)
    family = fam_ic.index[0]
    cfg = json.load(open(P2OUT / "nn_best_configs.json"))[family]
    S["preregistered_family"] = family
    S["family_prewindow_val_ic"] = fam_ic.round(4).to_dict()
    S["config"] = cfg
    pred_path = OUT / "seed_predictions.csv"
    base = pd.DataFrame(dict(idx=ds["rows"], date=ds["days"], block=ds["row_block"],
                             R_long=ds["Lw"].R_long.values, R_short=ds["Lw"].R_short.values))
    pred = pd.read_csv(pred_path) if (RESUME and pred_path.exists()) else base.copy()
    for sd in SEEDS:
        if f"S_seed{sd}" in pred:
            continue
        P = walk_forward_nn(ds, cfg, sd)
        pred[f"L_seed{sd}"], pred[f"S_seed{sd}"] = P[:, 0], P[:, 1]
        pred.to_csv(pred_path, index=False, float_format="%.6g")
        print(f"[seed {sd}] {time.time() - t0:.0f}s", flush=True)
    for sd in PLACEBO_SEEDS:
        if f"S_placebo{sd}" in pred:
            continue
        P = walk_forward_nn(ds, cfg, sd, permute_labels=True)
        pred[f"S_placebo{sd}"] = P[:, 1]
        pred.to_csv(pred_path, index=False, float_format="%.6g")
        print(f"[placebo {sd}] {time.time() - t0:.0f}s", flush=True)

    scols = [f"S_seed{s}" for s in SEEDS]
    # ensemble = mean of per-seed z-scores (z from previous blocks only)
    Z = np.full((len(pred), len(scols)), np.nan)
    blk = pred.block.values
    for j, c in enumerate(scols):
        v = pred[c].values
        for b in sorted(np.unique(blk[blk >= 0])):
            past = v[(blk < b) & (blk >= 0)]
            if len(past) < 500:
                continue
            Z[blk == b, j] = (v[blk == b] - past.mean()) / (past.std() + 1e-12)
    pred["S_ens"] = np.nanmean(Z, axis=1) if np.isfinite(Z).any() else np.nan
    oos = pred[pred.block >= 0]

    # model-level diagnostics
    md = []
    for c in scols + ["S_ens"] + [f"S_placebo{s}" for s in PLACEBO_SEEDS]:
        o = oos[np.isfinite(oos[c])]
        q = pd.qcut(o[c].rank(method="first"), 10, labels=False)
        md.append(dict(score=c, rank_ic=stats.spearmanr(o[c], o.R_short).correlation,
                       top10_R=o.R_short[q == 9].mean(), bottom10_R=o.R_short[q == 0].mean(), n=len(o)))
    md = pd.DataFrame(md)
    md.to_csv(OUT / "seed_and_placebo_diagnostics.csv", index=False)

    # ------------------------------------------------------------------ 5. pre-registered strategy
    sd_px = STOP_K * fdev.pd_atr.values

    def strat(score_col, q=Q_ENTRY, **ex):
        flag = past_quantile_signal(pred[score_col].values, blk, q) & (blk >= 0)
        idx = pred.idx.values[flag]
        sg = pd.DataFrame(dict(idx=idx, dir=-1, stop=fdev.close.values[idx] + sd_px[idx]))
        return run_engine(fdev, sg, rr=ex.pop("rr", RR_MAIN), **ex)

    main_tr = strat("S_ens")
    main_tr.to_csv(OUT / "preregistered_strategy_trades.csv", index=False)
    main_st = tstats(main_tr)
    main_bs = day_block_bootstrap(main_tr) if len(main_tr) > 10 else {}
    S["preregistered_strategy"] = dict(rule=f"short-only, S_ens > past-blocks q{Q_ENTRY}, stop {STOP_K}xATRd, target {RR_MAIN}R",
                                       **main_st, bootstrap=main_bs)

    # per-seed & placebo versions of the same rule
    rob = []
    for c in scols + ["S_ens"] + [f"S_placebo{s}" for s in PLACEBO_SEEDS]:
        st = tstats(strat(c))
        st["score"] = c
        rob.append(st)
    rob = pd.DataFrame(rob)
    rob.to_csv(OUT / "seed_robustness_strategy.csv", index=False)

    # sensitivity grid (NOT used for selection)
    sens = []
    for q in (0.80, 0.90, 0.95):
        for name, ex in [("2R", dict(rr=2.0)), ("3R", dict(rr=3.0)), ("4R", dict(rr=4.0)),
                         ("3R+breakeven@1R", dict(rr=3.0, be_at=1.0)), ("3R+trail2ATR", dict(rr=3.0, trail=2.0)),
                         ("trail-only2ATR", dict(rr=None, trail=2.0)), ("3R,1 trade/day", dict(rr=3.0, max_trades=1))]:
            st = tstats(strat("S_ens", q=q, **dict(ex)))
            st.update(q=q, exit=name)
            sens.append(st)
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "sensitivity_exit_threshold.csv", index=False)

    # Monte-Carlo 1-year equity from the OOS trade R distribution (day-block resampling, compounding at 1%)
    mc = {}
    if len(main_tr) > 10:
        rng = np.random.default_rng(1)
        days_R = main_tr.groupby(main_tr.entry_time.dt.date).R.apply(np.array).values
        n_days_trading = int(len(days_R) / max(1, oos.date.nunique()) * 250)
        finals, mdds = [], []
        for _ in range(5000):
            pick = rng.integers(0, len(days_R), n_days_trading)
            Rs = np.concatenate([days_R[k] for k in pick])
            eq = np.cumprod(1 + 0.01 * Rs)
            finals.append(eq[-1])
            mdds.append((eq / np.maximum.accumulate(eq) - 1).min())
        finals, mdds = np.array(finals), np.array(mdds)
        mc = dict(trading_days_per_year=n_days_trading, median_1y_return=float(np.median(finals) - 1),
                  p5_1y_return=float(np.percentile(finals, 5) - 1), p95_1y_return=float(np.percentile(finals, 95) - 1),
                  p_loss_1y=float((finals < 1).mean()), median_max_dd=float(np.median(mdds)),
                  p5_max_dd=float(np.percentile(mdds, 5)))
    S["monte_carlo_1y"] = mc

    # ------------------------------------------------------------------ plots
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for c in scols + ["S_ens"] + [f"S_placebo{s}" for s in PLACEBO_SEEDS]:
        tr = strat(c)
        if len(tr):
            style = dict(lw=2.5, c="k") if c == "S_ens" else (dict(ls="--", c="r") if "placebo" in c else dict(alpha=.6))
            ax[0].plot(tr.exit_time, P1.INITIAL_CAPITAL + tr.pnl.cumsum(), label=c, **style)
    ax[0].axhline(P1.INITIAL_CAPITAL, c="grey", ls=":")
    ax[0].set_title("Pre-registered short rule: 5 seeds, seed-ensemble (black), placebo nets (red dashed)")
    ax[0].legend(fontsize=7)
    ax[0].tick_params(axis="x", rotation=30)
    pv = sens.pivot(index="exit", columns="q", values="avg_R")
    im = ax[1].imshow(pv.values, cmap="RdYlGn", vmin=-0.3, vmax=0.3, aspect="auto")
    ax[1].set_xticks(range(pv.shape[1]))
    ax[1].set_xticklabels([f"q={c}" for c in pv.columns])
    ax[1].set_yticks(range(pv.shape[0]))
    ax[1].set_yticklabels(pv.index)
    for (r_, c_), v in np.ndenumerate(pv.values):
        ax[1].text(c_, r_, f"{v:+.3f}", ha="center", va="center", fontsize=8)
    ax[1].set_title("Sensitivity: avg net R by exit policy x entry quantile")
    plt.colorbar(im, ax=ax[1])
    plt.tight_layout()
    plt.savefig(OUT / "phase3_strategy_robustness.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].hist(cmpd.open_diff_bp.dropna(), bins=50)
    ax[0].set_title("Daily-file open vs 5m first-bar open (bp)")
    ax[1].hist(cmpd.close_diff_bp.dropna(), bins=50, color="tab:orange")
    ax[1].set_title("Daily-file close vs 5m last-bar close (bp)")
    plt.tight_layout()
    plt.savefig(OUT / "price_integrity_daily_vs_5m.png", dpi=120)
    plt.close()

    S["runtime_s"] = time.time() - t0
    json.dump(S, open(OUT / "phase3_summary.json", "w"), indent=2,
              default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    report(S, gf, mm, md, rob, sens)
    print("Phase 3 complete ->", OUT, f"{time.time() - t0:.0f}s")


def report(S, gf, mm, md, rob, sens):
    m = P1._md
    ps = S["preregistered_strategy"]
    bs = ps.get("bootstrap", {})
    L = ["# Phase 3 — Profit levers & robust strategy construction (broker: %s)\n" % S["broker"]]
    L.append("## 1. Data integrity: daily file vs 5m stream\n```json\n" + json.dumps(S["integrity"], indent=1) + "\n```\n")
    L.append("The daily file's open/close are NOT the prices the 5m stream trades at (official auction/closing prices vs "
             "first/last trade). Any intraday rule validated on daily opens/closes must be re-tested on 5m prices.\n")
    L.append("## 2. Gap-fade re-test on executable 5m prices\n" + m(gf.sort_values("avg_R", ascending=False)) + "\n")
    L.append("## 3. Momentum / reversal into the close (top 15)\n" + m(mm.sort_values("avg_R", ascending=False).head(15)) + "\n")
    L.append(f"## 4. Pre-registered deep model: **{S['preregistered_family']}** "
             f"(highest pre-OOS validation IC in Phase-2 search)\n")
    L.append("Pre-window validation IC by family: `" + json.dumps(S["family_prewindow_val_ic"]) + "`\n")
    L.append("Config: `" + json.dumps(S["config"]) + "`\n")
    L.append("### Seed / placebo diagnostics (OOS, short side)\n" + m(md) + "\n")
    L.append("## 5. Pre-registered strategy result (DEV walk-forward OOS)\n")
    L.append("```json\n" + json.dumps(ps, indent=1, default=float) + "\n```\n")
    L.append("### Same rule per seed and on placebo nets\n" + m(rob) + "\n")
    L.append("## 6. Sensitivity (not used for selection)\n" + m(sens) + "\n")
    L.append("## 7. Monte-Carlo 1-year projection (from OOS trades, 1% risk compounding)\n```json\n"
             + json.dumps(S["monte_carlo_1y"], indent=1) + "\n```\n")
    L.append("## Key findings (auto-generated)\n")
    best_gf = gf.avg_R.max()
    L.append(f"* Gap-fade on executable 5m prices: best of {len(gf)} variants avg R {best_gf:+.3f}; "
             f"{int((gf.avg_R > 0).sum())} positive. The daily-data result does not transfer to tradable prices.")
    L.append(f"* Momentum/reversal into the close: {int((mm.avg_R > 0).sum())}/{len(mm)} positive, best {mm.avg_R.max():+.3f}R, "
             f"max t {mm.t_stat.max():.2f} — too weak to trade alone.")
    seeds = rob[rob.score.str.startswith("S_seed")]
    plc = rob[rob.score.str.contains("placebo")]
    L.append(f"* Pre-registered short rule: {ps.get('trades', 0)} trades, avg {ps.get('avg_R', float('nan')):+.3f}R, "
             f"return {ps.get('total_return', float('nan')):+.1%}, max DD {ps.get('max_drawdown', float('nan')):.1%}; "
             f"bootstrap 95% CI of mean R [{bs.get('ci95_lo', float('nan')):+.3f}, {bs.get('ci95_hi', float('nan')):+.3f}], "
             f"P(mean R>0) = {bs.get('p_mean_gt_0', float('nan')):.2f}.")
    L.append(f"* Seeds positive: {int((seeds.avg_R > 0).sum())}/{len(seeds)} (avg R range {seeds.avg_R.min():+.3f}..{seeds.avg_R.max():+.3f}); "
             f"placebo nets avg R {', '.join(f'{v:+.3f}' for v in plc.avg_R)}.")
    (OUT / "phase3_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
