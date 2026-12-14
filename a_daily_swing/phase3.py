#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 RELIANCE BUY-SIDE SWING PIPELINE  --  PHASE 3
 The model ladder, run as a FALSIFICATION TEST
================================================================================

WHY THIS FILE IS DELIBERATELY SMALL
-----------------------------------
Phases 1 and 2 did not find an edge:

  * Phase 1 permutation test: real RELIANCE beats its own time-shuffled null by
    only 0.4-1.9pp on barrier outcomes.
  * Phase 1 barrier grid: mean net per trade = -0.332% against friction of
    -0.280%. The loss IS the cost.
  * Phase 2 regime x barrier gate: 0 of 96 combinations profitable after costs.
  * Close-entry variant (capturing the overnight drift): best cell -0.025%,
    t = -0.63. Better by 8-13bps, still not positive.

A classifier cannot manufacture an edge that the conditional base rates do not
contain. What it CAN do is something the Phase 2 gate did not test: select a
fine-grained SUBSET of days rather than a whole regime. The average cell being
-0.025% does not logically preclude a profitable subset. It just makes it
unlikely, and makes multiple-testing control essential.

So Phase 3 asks exactly one question:

    Can a model select a subset of entry days whose out-of-sample net return
    is positive, surviving purged CV, cost accounting, and a deflated Sharpe
    that accounts for every configuration tried?

If the answer is no, the project stops here and the deep-learning rungs are
never run -- because no architecture creates information that is not present.

RUNGS ACTUALLY RUN (1-3 of 7)
-----------------------------
  0. Always-trade baseline                      (the thing to beat)
  1. L2 logistic regression                      (linear, ~10 effective params)
  2. Elastic-net logistic                        (sparse linear)
  3. Gradient-boosted trees                      (non-linear, tabular)
  + META-LABELLING on the best of the above      (trade / don't-trade filter)

Rungs 4-7 (ANN, CNN/TCN, LSTM/GRU/BiLSTM, AE-LSTM/AE-GRU, Transformer,
Neural SDE) are GATED. With ~5,300 bars and mean label uniqueness ~0.37, the
effective sample is ~1,950 independent observations. A sequence model has far
more capacity than that can constrain, so it is only justified if the tabular
rungs demonstrate exploitable non-linearity first. This script prints whether
that gate opened.

USAGE
-----
    python phase3.py                     # close-entry (recommended)
    python phase3.py --entry open
    python phase3.py --lag-features      # conservative: features through t-1
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats as sps

from phase1 import (
    Config as P1Config, TRADING_DAYS,
    round_trip_cost_pct, slippage_pct, breakeven_hit_rate,
    triple_barrier_labels, CombinatorialPurgedCV, PurgedKFold,
    average_uniqueness, deflated_sharpe_ratio,
    probability_backtest_overfitting, benjamini_hochberg,
)

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.isotonic import IsotonicRegression
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    HAVE_SK = True
except Exception:
    HAVE_SK = False

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "phase1_results")
P2 = os.path.join(HERE, "phase2_results")
RESULTS = os.path.join(HERE, "phase3_results")
DIR_DATA = os.path.join(RESULTS, "data")
DIR_TAB = os.path.join(RESULTS, "tables")
DIR_FIG = os.path.join(RESULTS, "figures")


# =============================================================================
# 1. THE ECONOMIC OBJECTIVE  --  not accuracy, not AUC
# =============================================================================

def _subperiod_stability(sel: np.ndarray, net: np.ndarray,
                         dates: Optional[pd.DatetimeIndex]) -> Dict[str, float]:
    """Does the result come from the whole sample or from one crisis?

    A strategy whose entire edge is 2008-2010 is not a strategy. We split the
    selected trades into four chronological quarters and report how many have a
    positive mean and the worst one.
    """
    if dates is None or sel.sum() < 40:
        return {}
    idx = np.where(sel)[0]
    q = np.array_split(idx, 4)
    means = [float(net[b].mean()) for b in q if len(b) >= 5]
    if len(means) < 3:
        return {}
    return {"n_positive_quarters": int(sum(m > 0 for m in means)),
            "worst_quarter_net_pct": float(min(means)),
            "best_quarter_net_pct": float(max(means))}


def expected_value_pct(p_hit: np.ndarray, target_pct: float, stop_pct: float,
                       cost_pct: float) -> np.ndarray:
    """E[net return] of taking a trade with hit-probability p.

    This is the decision function. Accuracy and AUC are the wrong objectives
    here: a model can be 60% accurate and lose money if its wins are small and
    its losses are large, and a model with mediocre AUC can be profitable if it
    is well calibrated in the region where the decision flips. We trade when
    and only when expected value net of costs is positive.
    """
    return p_hit * (target_pct - cost_pct) - (1 - p_hit) * (stop_pct + cost_pct)


def economic_report(sel: np.ndarray, net: np.ndarray, hold: np.ndarray,
                    n_total: int, uniq: Optional[np.ndarray] = None,
                    dates: Optional[pd.DatetimeIndex] = None) -> Dict[str, float]:
    """Score a set of selected trades the way a desk would.

    THE T-STATISTIC USES THE EFFECTIVE SAMPLE SIZE, NOT THE TRADE COUNT.
    With a 15-day horizon and ~20% participation, consecutive selected trades
    overlap heavily: the same price path is counted many times. Mean label
    uniqueness here runs ~0.22, so 1,050 trades are roughly 230 independent
    observations. Dividing by sqrt(1050) instead of sqrt(230) inflates every
    t-statistic by more than 2x and turns noise into a discovery. This is the
    single most common way a purged-CV backtest still lies."""
    k = int(sel.sum())
    if k < 20:
        return {"n_trades": k, "verdict": "too few trades to evaluate"}
    r = net[sel]
    hd = hold[sel]
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    n_eff = float(uniq[sel].sum()) if uniq is not None else float(k)
    n_eff = max(n_eff, 1.0)
    avg_hold = float(np.nanmean(hd)) if np.isfinite(hd).any() else 1.0
    trades_per_year = TRADING_DAYS / max(avg_hold, 1.0)
    # participation-adjusted: you only hold on selected days
    ann_ret = mu * (k / n_total) * TRADING_DAYS / max(avg_hold, 1.0) * avg_hold
    sharpe_tr = mu / sd if sd > 0 else np.nan
    return {
        "n_trades": k,
        "participation_pct": 100.0 * k / n_total,
        "mean_net_pct": mu,
        "median_net_pct": float(np.median(r)),
        "std_net_pct": sd,
        "hit_rate_pct": float((r > 0).mean() * 100),
        "avg_hold_days": avg_hold,
        "n_effective": n_eff,
        "t_stat_naive": float(mu / (sd / np.sqrt(k))) if sd > 0 else np.nan,
        "t_stat": float(mu / (sd / np.sqrt(n_eff))) if sd > 0 else np.nan,
        "sharpe_per_trade": float(sharpe_tr) if np.isfinite(sharpe_tr) else np.nan,
        "sharpe_annualised": float(sharpe_tr * np.sqrt(trades_per_year))
        if np.isfinite(sharpe_tr) else np.nan,
        **_subperiod_stability(sel, net, dates),
        "approx_ann_return_pct": float(ann_ret),
        "total_net_pct": float(r.sum()),
    }


# =============================================================================
# 2. MODELS  --  rungs 1-3 only
# =============================================================================

def build_models(seed: int = 0) -> Dict[str, object]:
    if not HAVE_SK:
        sys.exit("scikit-learn required:  pip install scikit-learn")
    return {
        "rung1_logistic_l2": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", LogisticRegression(penalty="l2", C=0.1, max_iter=2000,
                                     class_weight="balanced", random_state=seed)),
        ]),
        "rung2_elasticnet": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", LogisticRegression(penalty="elasticnet", solver="saga",
                                     l1_ratio=0.5, C=0.05, max_iter=3000,
                                     class_weight="balanced", random_state=seed)),
        ]),
        "rung3_gbm": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("m", HistGradientBoostingClassifier(
                max_depth=3, max_iter=200, learning_rate=0.03,
                min_samples_leaf=80, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.15,
                random_state=seed)),
        ]),
    }


# =============================================================================
# 3. PURGED CPCV EVALUATION  --  out-of-sample by construction
# =============================================================================

def cpcv_evaluate(name: str, model, X: pd.DataFrame, y: np.ndarray,
                  net: np.ndarray, hold: np.ndarray, w: np.ndarray,
                  t1: pd.Series, target_pct: float, stop_pct: float,
                  cost_pct: float, n_groups: int = 6, n_test: int = 2,
                  calibrate: bool = True, dates: Optional[pd.DatetimeIndex] = None) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Fit inside Combinatorial Purged CV; return pooled OOS predictions.

    Every fold: fit on purged+embargoed training rows, calibrate the probability
    on a held-out slice OF THE TRAINING DATA (never the test fold), predict the
    test fold. Sample weights are label uniqueness, because overlapping labels
    are not independent observations.
    """
    cv = CombinatorialPurgedCV(n_groups=n_groups, n_test_groups=n_test,
                               t1=t1, embargo_pct=0.01)
    n = len(X)
    pred_sum = np.zeros(n)
    pred_cnt = np.zeros(n)
    path_perf: List[np.ndarray] = []

    for tr, te in cv.split(X):
        if len(tr) < 300 or len(te) < 50:
            continue
        Xtr, ytr, wtr = X.iloc[tr], y[tr], w[tr]
        if len(np.unique(ytr)) < 2:
            continue
        # inner split for calibration, taken from the END of train (time-ordered)
        cut = int(len(tr) * 0.85)
        fit_idx, cal_idx = tr[:cut], tr[cut:]
        if len(cal_idx) < 100:
            fit_idx, cal_idx = tr, tr
        try:
            model.fit(X.iloc[fit_idx], y[fit_idx],
                      **{"m__sample_weight": w[fit_idx]})
        except Exception:
            try:
                model.fit(X.iloc[fit_idx], y[fit_idx])
            except Exception:
                continue
        try:
            p_cal = model.predict_proba(X.iloc[cal_idx])[:, 1]
            p_te = model.predict_proba(X.iloc[te])[:, 1]
        except Exception:
            continue
        if calibrate and len(np.unique(y[cal_idx])) > 1:
            try:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                iso.fit(p_cal, y[cal_idx])
                p_te = iso.predict(p_te)
            except Exception:
                pass
        pred_sum[te] += p_te
        pred_cnt[te] += 1
        # per-path economic performance, for PBO
        ev = expected_value_pct(p_te, target_pct, stop_pct, cost_pct)
        sel = ev > 0
        perf = np.zeros(len(te))
        perf[sel] = net[te][sel]
        path_perf.append(perf)

    p_oos = np.where(pred_cnt > 0, pred_sum / np.maximum(pred_cnt, 1), np.nan)
    covered = pred_cnt > 0

    ev = expected_value_pct(p_oos, target_pct, stop_pct, cost_pct)
    sel = covered & np.isfinite(ev) & (ev > 0)
    econ = economic_report(sel, net, hold, int(covered.sum()), w, dates)
    econ["model"] = name
    econ["n_oos_covered"] = int(covered.sum())
    econ["n_cv_paths"] = len(path_perf)

    # calibration quality on the covered set
    if covered.sum() > 200:
        pc, yc = p_oos[covered], y[covered]
        bins = np.linspace(0, 1, 11)
        bi = np.clip(np.digitize(pc, bins) - 1, 0, 9)
        ece, tot = 0.0, 0
        for b in range(10):
            m = bi == b
            if m.sum() < 10:
                continue
            ece += m.sum() * abs(pc[m].mean() - yc[m].mean())
            tot += m.sum()
        econ["expected_calibration_error"] = float(ece / max(tot, 1))
        try:
            econ["auc"] = float(sps.rankdata(pc)[yc == 1].mean() / len(pc))
        except Exception:
            pass

    # PBO across CV paths
    if len(path_perf) >= 4:
        L = min(len(p) for p in path_perf)
        M = np.column_stack([p[:L] for p in path_perf])
        econ["pbo"] = probability_backtest_overfitting(M)

    return econ, p_oos, sel


# =============================================================================
# 4. MAIN
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 -- gated model ladder")
    ap.add_argument("--entry", choices=["open", "close"], default="close")
    ap.add_argument("--lag-features", action="store_true",
                    help="use features through t-1 (conservative)")
    ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--stop", type=float, default=None)
    ap.add_argument("--horizon", type=int, default=None)
    args = ap.parse_args()

    for p in (RESULTS, DIR_DATA, DIR_TAB, DIR_FIG):
        os.makedirs(p, exist_ok=True)

    print("=" * 78)
    print(" PHASE 3 -- model ladder as a falsification test")
    print("=" * 78)

    # ---------------- inputs ----------------------------------------------
    f_clean = os.path.join(P1, "data", "reliance_1d_clean.csv")
    f_feat = os.path.join(P2, "data", "features.csv")
    for f in (f_clean, f_feat):
        if not os.path.exists(f):
            sys.exit(f"missing {f} -- run phase1.py and phase2.py first.")
    d = pd.read_csv(f_clean, parse_dates=["Date"]).set_index("Date")
    feats = pd.read_csv(f_feat, parse_dates=["Date"]).set_index("Date")

    # keep only features Phase 2 marked STABLE, if that audit exists
    f_stab = os.path.join(P2, "tables", "03_stability_audit.csv")
    stable_cols: List[str] = []
    if os.path.exists(f_stab):
        st = pd.read_csv(f_stab)
        stable_cols = list(st.loc[st["STABLE"] == True, "feature"])
    use_cols = [c for c in feats.columns if c in stable_cols] if stable_cols else list(feats.columns)
    if len(use_cols) < 4:
        print(f"[!] only {len(use_cols)} STABLE features; falling back to all "
              f"{feats.shape[1]} vetted features. Multiple-testing risk rises "
              f"accordingly and the deflated Sharpe below accounts for it.")
        use_cols = list(feats.columns)
    X_all = feats[use_cols].replace([np.inf, -np.inf], np.nan)
    if args.lag_features:
        X_all = X_all.shift(1)

    cfg = P1Config()
    last = float(d["adjClose"].iloc[-1])
    friction = round_trip_cost_pct(last, cfg.capital) + slippage_pct()

    # barrier config: default to the best close-entry cell found in Phase 1/2
    tgt = args.target if args.target else 3.0
    stp = args.stop if args.stop else 3.0
    hor = args.horizon if args.horizon else 15
    be = 100 * breakeven_hit_rate(tgt, stp, friction)
    print(f"[0/5] entry={args.entry}  barriers +{tgt}%/-{stp}%/{hor}d  "
          f"friction {friction:.3f}%  breakeven {be:.2f}%")
    print(f"      features: {len(use_cols)} "
          f"({'STABLE-only' if stable_cols and len(use_cols)==len(stable_cols) else 'all vetted'})"
          f"{'  [lagged 1d]' if args.lag_features else ''}")

    # ---------------- labels ----------------------------------------------
    lab = triple_barrier_labels(d, tgt, stp, hor, friction, entry=args.entry)
    lab = lab.dropna(subset=["net_ret_pct"])

    common = X_all.index.intersection(lab.index)
    X = X_all.loc[common]
    lab = lab.loc[common]
    keep = X.notna().sum(axis=1) >= max(3, int(0.6 * X.shape[1]))
    X, lab = X.loc[keep], lab.loc[keep]

    y = (lab["label"] == 1).astype(int).values
    net = lab["net_ret_pct"].values
    hold = lab["hold_days"].values

    pos = pd.Series(np.arange(len(d)), index=d.index)
    end_pos = (pos.loc[lab.index] + lab["hold_days"].astype(int)).clip(upper=len(d) - 1)
    t1 = pd.Series(d.index[end_pos.values], index=lab.index, name="t1")
    uniq = average_uniqueness(t1, d.index).reindex(lab.index).fillna(1.0).values
    n_eff = float(uniq.sum())
    print(f"[1/5] {len(X)} labelled rows | base rate {y.mean()*100:.2f}% vs breakeven {be:.2f}% "
          f"| effective sample {n_eff:.0f} (uniqueness {uniq.mean():.3f})")

    if y.mean() * 100 >= be:
        print("      NOTE: the unconditional base rate already exceeds breakeven for this "
              "configuration; a model must beat ALWAYS-TRADE, not zero.")

    # ---------------- rung 0: always trade --------------------------------
    base = economic_report(np.ones(len(net), dtype=bool), net, hold, len(net),
                           uniq, lab.index)
    base["model"] = "rung0_always_trade"
    print(f"[2/5] rung0 always-trade: mean net {base['mean_net_pct']:+.4f}%  "
          f"t={base['t_stat']:+.2f}  n={base['n_trades']}")

    # ---------------- rungs 1-3 -------------------------------------------
    print("[3/5] fitting rungs 1-3 inside Combinatorial Purged CV...")
    rows = [base]
    preds: Dict[str, np.ndarray] = {}
    sels: Dict[str, np.ndarray] = {}
    for name, mdl in build_models().items():
        econ, p_oos, sel = cpcv_evaluate(name, mdl, X, y, net, hold, uniq, t1,
                                         tgt, stp, friction, dates=lab.index)
        rows.append(econ)
        preds[name] = p_oos
        sels[name] = sel
        print(f"      {name:22s} trades {econ.get('n_trades',0):5d} "
              f"({econ.get('participation_pct',0):5.1f}%)  "
              f"net {econ.get('mean_net_pct',float('nan')):+.4f}%  "
              f"t_naive={econ.get('t_stat_naive',float('nan')):+.2f} "
              f"t_EFF={econ.get('t_stat',float('nan')):+.2f}  "
              f"pos_qtrs={econ.get('n_positive_quarters','-')}  "
              f"PBO={econ.get('pbo',float('nan')):.2f}")

    # ---------------- meta-labelling --------------------------------------
    # Primary model = always long. Secondary model predicts whether THAT trade
    # will be profitable. This is the construction most likely to help a
    # long-only book: it raises precision and cuts turnover, which attacks the
    # STT constraint directly rather than trying to predict direction better.
    print("[4/5] meta-labelling (secondary trade/no-trade filter)...")
    y_meta = (net > 0).astype(int)
    meta_model = build_models(seed=1)["rung3_gbm"]
    econ_m, p_meta, sel_m = cpcv_evaluate("meta_gbm_on_always_long", meta_model,
                                          X, y_meta, net, hold, uniq, t1,
                                          tgt, stp, friction, calibrate=True,
                                          dates=lab.index)
    # meta decision: trade when P(profitable) implies positive EV directly
    cov = np.isfinite(p_meta)
    for thr in (0.50, 0.55, 0.60, 0.65):
        s = cov & (p_meta > thr)
        e = economic_report(s, net, hold, int(cov.sum()), uniq, lab.index)
        e["model"] = f"meta_gbm_thr{thr:.2f}"
        e["threshold"] = thr
        rows.append(e)
        print(f"      threshold {thr:.2f}: trades {e.get('n_trades',0):5d} "
              f"({e.get('participation_pct',0):5.1f}%)  "
              f"net {e.get('mean_net_pct',float('nan')):+.4f}%  "
              f"t={e.get('t_stat',float('nan')):+.2f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(DIR_TAB, "01_model_ladder.csv"), index=False)

    # ---------------- deflated Sharpe -------------------------------------
    # Every row above is a configuration we tried. The deflated Sharpe corrects
    # the best one for that entire search, plus for non-normality.
    n_trials = len(res)
    cand = res[res["n_trades"].fillna(0) >= 50].copy()
    dsr_rows = []
    if not cand.empty:
        srs = cand["sharpe_per_trade"].astype(float).dropna()
        var_sr = float(srs.var(ddof=1)) if len(srs) > 2 else 0.01
        for _, r in cand.iterrows():
            sr = float(r.get("sharpe_per_trade", np.nan))
            nt = int(r.get("n_trades", 0))
            # DSR's n_obs must be the EFFECTIVE sample, for the same reason the
            # t-statistic must be: overlapping labels are not new information.
            n_eff_r = float(r.get("n_effective", nt))
            if not np.isfinite(sr) or nt < 50:
                continue
            m = sels.get(r["model"])
            sk = ku = 0.0
            if m is not None and m.sum() > 20:
                rr = net[m]
                sk, ku = float(sps.skew(rr)), float(sps.kurtosis(rr) + 3)
            dsr = deflated_sharpe_ratio(sr, var_sr, n_trials, max(int(n_eff_r), 10), sk, ku)
            dsr_rows.append({"model": r["model"], "sharpe_per_trade": sr,
                             "n_trades": nt, "n_effective": n_eff_r,
                             "n_trials": n_trials,
                             "deflated_sharpe_prob": dsr,
                             "mean_net_pct": float(r.get("mean_net_pct", np.nan))})
    dsr_tab = pd.DataFrame(dsr_rows)
    if not dsr_tab.empty:
        dsr_tab = dsr_tab.sort_values("mean_net_pct", ascending=False)
        dsr_tab.to_csv(os.path.join(DIR_TAB, "02_deflated_sharpe.csv"), index=False)

    # ---------------- the gate --------------------------------------------
    print("[5/5] evaluating the gate...")
    ok = res[(res["mean_net_pct"].astype(float) > 0)
             & (res["t_stat"].astype(float) > 2.0)
             & (res["n_trades"].fillna(0) >= 50)]
    gate_open = len(ok) > 0
    if gate_open and not dsr_tab.empty:
        best_dsr = dsr_tab[dsr_tab["model"].isin(ok["model"])]["deflated_sharpe_prob"].max()
        gate_open = bool(np.isfinite(best_dsr) and best_dsr > 0.95)
    else:
        best_dsr = np.nan

    # ---------------- figures ---------------------------------------------
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25,
                         "font.size": 9})
    pr = res[res["n_trades"].fillna(0) >= 20]
    if not pr.empty:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        col = ["#2e7d32" if v > 0 else "#c62828" for v in pr["mean_net_pct"].astype(float)]
        ax[0].barh(range(len(pr)), pr["mean_net_pct"].astype(float), color=col)
        ax[0].set_yticks(range(len(pr))); ax[0].set_yticklabels(pr["model"], fontsize=7)
        ax[0].invert_yaxis(); ax[0].axvline(0, c="k", lw=.8)
        ax[0].set_xlabel("OOS mean net return per trade (%)")
        ax[0].set_title("Model ladder, after costs")
        bn = [c for c in preds if np.isfinite(preds[c]).any()]
        if bn:
            b = bn[-1]; p = preds[b]; m = np.isfinite(p)
            bins = np.linspace(0, 1, 11)
            bi = np.clip(np.digitize(p[m], bins) - 1, 0, 9)
            xs, ys = [], []
            for k in range(10):
                mm = bi == k
                if mm.sum() >= 10:
                    xs.append(p[m][mm].mean()); ys.append(y[m][mm].mean())
            ax[1].plot([0, 1], [0, 1], "k--", lw=.8, label="perfect")
            ax[1].plot(xs, ys, "o-", color="#1f4e79", label=b)
            ax[1].set_xlabel("predicted P(target first)"); ax[1].set_ylabel("observed")
            ax[1].set_title("Calibration (OOS)"); ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(DIR_FIG, "01_ladder_and_calibration.png"))
        plt.close(fig)

    # ---------------- report ----------------------------------------------
    L: List[str] = []
    A = L.append
    A("# Phase 3 Report -- Model Ladder (Falsification Test)\n")
    A(f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} | entry at **{args.entry}** | "
      f"barriers +{tgt}% / -{stp}% / {hor}d | friction {friction:.3f}% | "
      f"breakeven {be:.2f}%\n")
    A(f"Labelled rows {len(X)} | effective sample **{n_eff:.0f}** "
      f"(mean label uniqueness {uniq.mean():.3f}) | features {len(use_cols)}\n")

    A("\n## 1. The ladder\n")
    A("`mean_net_pct` is out-of-sample, after Zerodha costs, inside Combinatorial "
      "Purged CV with embargo and uniqueness-weighted samples. Everything else is "
      "diagnostics.\n")
    show = ["model", "n_trades", "n_effective", "participation_pct", "mean_net_pct",
            "hit_rate_pct", "t_stat_naive", "t_stat", "n_positive_quarters",
            "worst_quarter_net_pct", "pbo"]
    show = [c for c in show if c in res.columns]
    A(res[show].to_markdown(index=False, floatfmt=".4f"))

    A("\n## 2. Deflated Sharpe\n")
    A(f"{n_trials} configurations were evaluated. The deflated Sharpe gives the "
      "probability that the observed Sharpe is real once that search and the "
      "non-normality of the returns are accounted for. Below ~0.95 means the "
      "result is consistent with luck.\n")
    A(dsr_tab.to_markdown(index=False, floatfmt=".4f") if not dsr_tab.empty else "_none_")

    A("\n## 3. THE GATE\n")
    if gate_open:
        A(f"**OPEN.** At least one configuration is profitable out-of-sample after costs "
          f"with t > 2 and a deflated Sharpe probability of {best_dsr:.3f}.\n")
        A("Next: Phase 4 (position sizing, execution, capacity) on this configuration. "
          "Rungs 4-7 become justified only if Phase 4 shows the residual error is "
          "structured rather than noise.")
    else:
        A("**CLOSED.** No configuration is profitable out-of-sample after costs with "
          "t > 2 and a deflated Sharpe above 0.95.\n")
        A("This is the fourth independent test to reach the same conclusion, after the "
          "Phase 1 permutation test, the Phase 1 barrier grid, and the Phase 2 regime gate. "
          "Daily RELIANCE long-only swing entries do not contain a retail-tradable edge at "
          "this cost structure.\n")
        A("**Rungs 4-7 (ANN, CNN/TCN, LSTM, GRU, BiLSTM, AE-LSTM, AE-GRU, Transformer, "
          "Neural SDE) are NOT run, and running them would be a mistake.** The tabular "
          "rungs above already had access to every vetted feature and failed to find a "
          "profitable subset. A sequence model does not add information; it adds capacity, "
          "and with an effective sample of "
          f"~{n_eff:.0f} observations that capacity fits noise. Any apparent improvement "
          "would be selection across architectures, which is exactly what the deflated "
          "Sharpe above is built to expose.")

    A("\n## 4. Where the remaining options are\n")
    A("The constraint is economic, not architectural:\n")
    A(f"- Friction is {friction:.3f}% round trip, ~87% of it STT, against a target of "
      f"{tgt:.1f}%. Cutting cost or extending holding period changes the arithmetic more "
      "than any model can.")
    A("- Buy-and-hold RELIANCE returned ~18.7% CAGR (Sharpe 0.60) over this sample. Any "
      "swing strategy must beat that, not zero.")
    A("- The overnight/intraday split is real (+37.7% vs -20.5% annualised) but has decayed "
      "to insignificance since 2024 (t=1.3), and capturing it directly costs 28bps against "
      "a 15bps gross gain.")
    A("- Options, a higher-frequency book, or a cross-sectional basket have materially "
      "different cost and signal structure and are where this effort is better spent.")

    with open(os.path.join(RESULTS, "PHASE3_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))

    summary = {
        "generated": str(pd.Timestamp.now()), "entry": args.entry,
        "target_pct": tgt, "stop_pct": stp, "horizon": hor,
        "friction_pct": friction, "breakeven_pct": be,
        "n_rows": int(len(X)), "n_features": len(use_cols),
        "effective_sample": n_eff, "mean_uniqueness": float(uniq.mean()),
        "base_rate_pct": float(y.mean() * 100),
        "n_configurations_tried": n_trials,
        "best_dsr": float(best_dsr) if np.isfinite(best_dsr) else None,
        "GATE_OPEN": bool(gate_open),
        "results": res.to_dict(orient="records"),
    }
    with open(os.path.join(RESULTS, "phase3_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("\n" + "=" * 78)
    print(f" GATE: {'OPEN -- proceed to Phase 4' if gate_open else 'CLOSED -- rungs 4-7 not justified'}")
    if not gate_open:
        print(" No configuration is profitable OOS after costs with t>2 and DSR>0.95.")
        print(" This is the 4th independent test agreeing. Deep models add capacity,")
        print(f" not information, and the effective sample is only ~{n_eff:.0f} observations.")
    print(" Outputs -> phase3_results/   (read PHASE3_REPORT.md first)")
    print("=" * 78)


if __name__ == "__main__":
    main()
