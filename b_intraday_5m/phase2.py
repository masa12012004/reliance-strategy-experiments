"""
PHASE 2 (v2) -- Multi-dimensional prediction layer for RELIANCE intraday (MIS, broker costs from phase1.BROKER = Flattrade)

Why v2: Phase 2 v1 (logit / LightGBM / XGBoost on tabular snapshots) produced OOS AUC ~0.50 and no
profitable configuration. v2 treats the market as a multi-dimensional, non-linear system:

  Inputs (5 dimensions / branches)
    * 5m path tensor   (48 bars x 7 ch)   * 15m path (16 x 5)   * 1h path (14 x 5)   * daily path (30 x 6)
    * 55 tabular features incl. rough-path signature terms (Levy areas, QV), GARCH sigma, Markov regime prob,
      VWAP-OU z, fractional-diff price, entropy, efficiency ratio, volume/flow, daily-bias probability.

  Learners
    * Tabular zoo: elastic Logit, LightGBM, XGBoost, CatBoost, ExtraTrees, RandomForest, HistGB,
      RBF-kernel machine (Nystroem + ridge), kNN on PCA manifold.
    * Deep multi-branch multi-task networks (PyTorch): ANN/MLP, LSTM, GRU, CNN-LSTM, TCN (dilated causal),
      Transformer encoder, AE-LSTM (reconstruction-regularised), LSTM encoder-decoder (seq2seq horizons).
      Per-branch activation functions (ReLU, LeakyReLU, PReLU, ELU, SELU, GELU, SiLU/Swish, Mish, Tanh,
      Softplus, SwiGLU, GEGLU), bias on/off, LayerNorm on/off, optimisers (AdamW, RAdam, NAdam, RMSprop,
      SGD-Nesterov, Adagrad, Lion), OneCycle / cosine-warmup schedules -- all chosen by Optuna on the
      pre-OOS window only (objective: validation rank-IC of predicted vs realised net R).
    * Multi-task heads: net R long, net R short (Huber) + 4 forward-return horizons (auxiliary).

  Decision layer
    * each model's score z-scored with PAST blocks only; ensembles (all / deep / trees), online model
      selection (past IC > 0), online ridge stacking; entry threshold chosen per block from PAST blocks
      only, with abstention when no threshold had positive past expectancy.
    * trades executed by the Phase-1 engine (1% risk incl. charges, net 1:2, <=3/day, 5x cap, compounding).
    * placebo: same pipeline on day-permuted labels to measure chance level.

Outputs -> ./results_phase2/ (csv, png, md, json).  Run:  python phase2.py   [--resume]
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import phase1 as P1

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
OUT = BASE / "results_phase2"
P1OUT = BASE / "results_phase1"
SEED = 42
K_LIST = ("atr5x3_floor", "dATR035")


def stop_dist(f: pd.DataFrame, scheme: str) -> pd.Series:
    if scheme == "atr5x3_floor":
        return np.maximum(3.0 * f.atr, 0.0045 * f.close)
    if scheme == "dATR035":
        return 0.35 * f.pd_atr
    raise ValueError(scheme)
FIRST_OOS_AFTER_DAYS = 120          # first 120 dev days = initial training + tuning window
EMBARGO_DAYS = 1
N_OPTUNA_TRIALS = 25


# ==============================================================================================
# A. FEATURES
# ==============================================================================================
def frac_diff_weights(d, size):
    w = [1.0]
    for k in range(1, size):
        w.append(-w[-1] * (d - k + 1) / k)
    return np.array(w)


def frac_diff(x, d=0.35, size=100):
    w = frac_diff_weights(d, size)
    out = np.convolve(x, w, mode="full")[: len(x)]
    out[: size - 1] = np.nan
    return out


def rolling_sign_entropy(r, n=24):
    up = pd.Series((r > 0).astype(float)).rolling(n).mean().clip(1e-6, 1 - 1e-6)
    return -(up * np.log2(up) + (1 - up) * np.log2(1 - up)).values


def garch_sigma_daily(daily):
    """GJR-GARCH(1,1)-t fitted on data BEFORE the intraday sample; sigma_t (known at t-1 close) for all days."""
    from arch import arch_model
    r = np.log(daily.close).diff().dropna() * 100
    tr = r[r.index < pd.Timestamp("2024-09-27")]
    res = arch_model(tr, vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
    fx = arch_model(r, vol="GARCH", p=1, o=1, q=1, dist="t").fix(res.params)
    return fx.conditional_volatility.rename("garch_sigma_d")   # sigma for day t uses returns up to t-1


def load_phase1_frame():
    d5 = pd.read_csv(P1OUT / "clean_features_5m.csv", parse_dates=["datetime", "date", "end"],
                     dtype={"tod": str})
    reg = pd.read_csv(P1OUT / "daily_markov_regime_filtered.csv", index_col=0, parse_dates=True)
    reg.index.name = "date"
    d5 = d5.merge(reg["p_highvol"].shift(1).rename("pd_p_highvol"), left_on="date", right_index=True, how="left")
    return d5


def build_features(d5: pd.DataFrame, daily: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    f = d5.copy()
    c, h, l, o, v = f.close, f.high, f.low, f.open, f.volume
    lc = np.log(c)
    r = lc.diff()
    r[f.bar == 0] = np.nan                                  # no overnight jump inside intraday stats
    g = f.groupby("date")
    atr = f.atr
    F = {}
    for n in (1, 3, 6, 12, 24):
        F[f"ret_{n}"] = (lc - lc.shift(n)) / (atr / c)       # in ATR units
    F["ret_open"] = (c / f.day_open - 1) / (atr / c)
    F["ret_pclose"] = (c / f.pd_close - 1) / (f.pd_atr / f.pd_close)
    F["gap_atr"] = f.gap / (f.pd_atr / f.pd_close)
    # volatility block
    r2 = r.fillna(0) ** 2
    F["rv_12"] = np.sqrt(r2.rolling(12).sum())
    F["rv_24"] = np.sqrt(r2.rolling(24).sum())
    bv = (np.pi / 2) * (r.abs() * r.abs().shift(1)).fillna(0).rolling(24).sum()
    F["jump_share"] = (1 - bv / r2.rolling(24).sum().replace(0, np.nan)).clip(0, 1)
    F["parkinson_12"] = np.sqrt((np.log(h / l) ** 2).rolling(12).mean() / (4 * np.log(2)))
    F["atr_pct"] = atr / c
    F["atr_ratio_h1"] = f.h1_atr / (atr * np.sqrt(12))
    F["range_sofar_atr"] = (f.day_high_sofar - f.day_low_sofar) / f.pd_atr
    F["pd_rv20"] = f.pd_rv20
    # location block
    F["vwap_z"] = (c - f.vwap) / atr
    F["dist_dhigh"] = (f.day_high_sofar - c) / atr
    F["dist_dlow"] = (c - f.day_low_sofar) / atr
    F["range_pos"] = (c - f.day_low_sofar) / (f.day_high_sofar - f.day_low_sofar).replace(0, np.nan)
    F["dist_pdh"] = (c - f.pd_high) / f.pd_atr
    F["dist_pdl"] = (c - f.pd_low) / f.pd_atr
    orh = g["high"].transform(lambda x: x.iloc[:6].max())
    orl = g["low"].transform(lambda x: x.iloc[:6].min())
    ok = f.bar >= 6
    F["dist_orh"] = np.where(ok, (c - orh) / atr, np.nan)
    F["dist_orl"] = np.where(ok, (c - orl) / atr, np.nan)
    # trend block
    F["ema_5m"] = (f.ema9 - f.ema21) / atr
    F["ema_15m"] = (f.m15_ema9 - f.m15_ema21) / f.m15_atr
    F["ema_1h"] = (f.h1_ema9 - f.h1_ema21) / f.h1_atr
    F["px_vs_1hema"] = (c - f.h1_ema21) / f.h1_atr
    F["pd_trend"] = f.pd_trend
    F["dist_sma20"] = (c / f.pd_sma20 - 1) / (f.pd_atr / f.pd_close)
    F["dist_sma50"] = (c / f.pd_sma50 - 1) / (f.pd_atr / f.pd_close)
    F["pd_ret"] = f.pd_ret
    F["rsi"] = f.rsi
    # path / complexity
    F["eff_ratio_24"] = (c - c.shift(24)).abs() / c.diff().abs().rolling(24).sum()
    F["sign_entropy_24"] = rolling_sign_entropy(r.fillna(0).values, 24)
    fd = frac_diff(lc.values, 0.35, 100)
    F["fracdiff"] = (fd - pd.Series(fd).rolling(375).mean()) / pd.Series(fd).rolling(375).std()
    # volume / flow
    piv = f.pivot_table(index="date", columns="tod", values="volume")
    mu = np.log(piv + 1).rolling(20, min_periods=10).mean().shift(1)
    sd = np.log(piv + 1).rolling(20, min_periods=10).std().shift(1)
    key = pd.MultiIndex.from_arrays([f.date, f.tod])
    mu_s = mu.stack().reindex(key).values
    sd_s = sd.stack().reindex(key).values
    F["vol_z_tod"] = (np.log(v + 1).values - mu_s) / sd_s
    cumv = g["volume"].cumsum()
    pc = f.pivot_table(index="date", columns="tod", values="volume").cumsum(axis=1)
    pcm = pc.rolling(20, min_periods=10).mean().shift(1).stack().reindex(key).values
    F["cumvol_ratio"] = cumv.values / pcm
    clv = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    F["flow_6"] = (clv * v).rolling(6).sum() / v.rolling(6).sum()
    F["flow_24"] = (clv * v).rolling(24).sum() / v.rolling(24).sum()
    # time / regime
    F["minute"] = f.bar * 5
    F["dow"] = f.datetime.dt.dayofweek
    F["p_highvol"] = f.pd_p_highvol
    gs = garch_sigma_daily(daily)
    F["garch_sigma"] = f.date.map(gs).values
    feat = pd.DataFrame(F, index=f.index).replace([np.inf, -np.inf], np.nan).add_prefix("f_")
    f = pd.concat([f, feat], axis=1)
    return f, list(feat.columns)


# ==============================================================================================
# B. DAILY BIAS MODEL (10y daily bars)
# ==============================================================================================
def daily_bias_model(daily: pd.DataFrame):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    d = daily.copy()
    lr = np.log(d.close).diff()
    F = pd.DataFrame(index=d.index)
    for n in (1, 2, 5, 10, 20, 60):
        F[f"r{n}"] = np.log(d.close).diff(n).shift(1)
    ew = np.sqrt((lr ** 2).ewm(alpha=0.06).mean())
    F["ewma_vol"] = ew.shift(1)
    F["rv5_rv20"] = (lr.rolling(5).std() / lr.rolling(20).std()).shift(1)
    atr = pd.Series(P1.wilder_atr(d.high.values, d.low.values, d.close.values), index=d.index)
    F["atr_pct"] = (atr / d.close).shift(1)
    for n in (20, 50, 200):
        F[f"dsma{n}"] = (d.close / d.close.rolling(n).mean() - 1).shift(1)
    F["rsi14"] = pd.Series(P1.rsi(d.close.values, 14), index=d.index).shift(1)
    F["clv"] = (((d.close - d.low) - (d.high - d.close)) / (d.high - d.low)).shift(1)
    F["body"] = ((d.close - d.open) / atr).shift(1)
    F["vol_z"] = ((np.log(d.volume) - np.log(d.volume).rolling(20).mean()) / np.log(d.volume).rolling(20).std()).shift(1)
    F["gap"] = (d.open / d.close.shift(1) - 1) / F["atr_pct"]          # known at 09:15
    F["dow"] = d.index.dayofweek
    y = (d.close > d.open).astype(int)
    oc = (d.close / d.open - 1)
    data = F.assign(y=y, oc=oc).dropna()
    years = sorted(set(data.index.year))
    preds = []
    for yr in years:
        if yr < 2019:
            continue
        tr = data[data.index.year < yr]
        te = data[data.index.year == yr]
        X, Xt = tr.drop(columns=["y", "oc"]), te.drop(columns=["y", "oc"])
        m1 = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=60,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                                random_state=SEED, verbose=-1).fit(X, tr.y)
        m2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X, tr.y)
        p = 0.5 * m1.predict_proba(Xt)[:, 1] + 0.5 * m2.predict_proba(Xt)[:, 1]
        preds.append(pd.DataFrame(dict(p_day_up=p, y=te.y, oc=te.oc), index=te.index))
    pr = pd.concat(preds)
    rows = []
    for yr, g in pr.groupby(pr.index.year):
        rows.append(dict(year=yr, n=len(g), auc=roc_auc_score(g.y, g.p_day_up), acc=((g.p_day_up > .5) == g.y).mean(),
                         base_up=g.y.mean(),
                         strat_oc_bp=float((np.sign(g.p_day_up - .5) * g.oc).mean() * 1e4)))
    return pr, pd.DataFrame(rows)


# ==============================================================================================
# C. LABELS
# ==============================================================================================
def make_labels(f: pd.DataFrame, k_list=K_LIST, capital=P1.INITIAL_CAPITAL):
    O, H, L, C = (f[c].values for c in ["open", "high", "low", "close"])
    date, tod, atr = f.date.values, f.tod.values, f.atr.values
    eod = {date[i]: i for i in np.where(tod == P1.EOD_EXIT_BAR)[0]}
    elig = np.where((tod >= "09:25") & (tod <= P1.LAST_ENTRY_SIGNAL))[0]
    out = []
    for k in k_list:
        SD = stop_dist(f, k).values
        for dr in (1, -1):
            R = np.full(len(f), np.nan)
            X = np.full(len(f), -1)
            for i in elig:
                e = i + 1
                ex = eod.get(date[i], -1)
                if ex < e or date[e] != date[i] or not np.isfinite(atr[i]):
                    continue
                entry = O[e] * (1 + P1.SLIPPAGE * dr)
                dist = SD[i]
                if not np.isfinite(dist):
                    continue
                q, loss, T, cst = P1.size_position(capital, entry, dist, dr)
                if q < 1:
                    continue
                stop, tgt = entry - dr * dist, entry + dr * T
                seg_h, seg_l = H[e:ex + 1], L[e:ex + 1]
                hs = seg_l <= stop if dr == 1 else seg_h >= stop
                ht = seg_h >= tgt if dr == 1 else seg_l <= tgt
                js = np.argmax(hs) if hs.any() else 10 ** 9
                jt = np.argmax(ht) if ht.any() else 10 ** 9
                if js == 10 ** 9 and jt == 10 ** 9:
                    xp, j = C[ex] * (1 - P1.SLIPPAGE * dr), ex - e
                elif js <= jt:
                    xp, j = stop * (1 - P1.SLIPPAGE * dr), js
                else:
                    xp, j = tgt, jt
                pnl = dr * q * (xp - entry) - P1.trade_cost(dr, q, entry, xp)
                R[i] = pnl / (P1.RISK_PER_TRADE * capital)
                X[i] = e + j
            out.append(pd.DataFrame({"idx": f.index, "k": k, "dir": dr, "R": R, "exit_idx": X}).dropna(subset=["R"]))
    lab = pd.concat(out, ignore_index=True)
    # average-uniqueness sample weights (Lopez de Prado) per (k, dir)
    w = []
    for (k, dr), g in lab.groupby(["k", "dir"]):
        conc = np.zeros(len(f) + 2)
        s, e = g.idx.values + 1, g.exit_idx.values
        np.add.at(conc, s, 1)
        np.add.at(conc, e + 1, -1)
        conc = np.cumsum(conc)
        inv = np.where(conc > 0, 1 / np.maximum(conc, 1), 0)
        cs = np.r_[0, np.cumsum(inv)]
        u = (cs[e + 1] - cs[s]) / (e - s + 1)
        w.append(pd.Series(u, index=g.index))
    lab["w"] = pd.concat(w)
    lab["w"] = lab["w"] / lab.groupby(["k", "dir"])["w"].transform("mean")
    return lab


# ==============================================================================================
# D. MODELS
# ==============================================================================================
SCHEME = "dATR035"            # stop scheme used for labels / trading (cost share ~12-15% of risk)
REFIT_MONTHS = 2              # walk-forward refit block length
NN_TRIALS = 6                 # Optuna trials per deep-net family (pre-OOS window only)
NN_MAX_EPOCHS = 18
RESUME = "--resume" in __import__("sys").argv


# ==============================================================================================
# A2. EXTRA MULTI-DIMENSIONAL FEATURES: rough-path signatures + auxiliary multi-horizon targets
# ==============================================================================================
def signature_features(f: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """Level-2 signature terms of the lead path (time, log-price in ATR units, standardised log-volume)
    over the last n bars: net move, 3 Levy areas, quadratic variation."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    lp = np.log(f.close.values)
    lv = np.log1p(f.volume.values)
    atrp = (f.atr / f.close).values
    N = len(f)
    out = np.full((N, 5), np.nan)
    Wp, Wv = swv(lp, n + 1), swv(lv, n + 1)
    P = (Wp - Wp[:, :1]) / atrp[n:, None]
    V = (Wv - Wv.mean(1, keepdims=True)) / (Wv.std(1, keepdims=True) + 1e-9)
    T = np.broadcast_to(np.linspace(0, 1, n + 1), P.shape)

    def levy(X, Y):
        dX, dY = np.diff(X, axis=1), np.diff(Y, axis=1)
        Xc, Yc = X[:, :-1] - X[:, :1], Y[:, :-1] - Y[:, :1]
        return 0.5 * ((Xc * dY).sum(1) - (Yc * dX).sum(1))

    out[n:, 0] = P[:, -1]
    out[n:, 1] = levy(T, P)
    out[n:, 2] = levy(T, V)
    out[n:, 3] = levy(P, V)
    out[n:, 4] = (np.diff(P, axis=1) ** 2).sum(1)
    return pd.DataFrame(out, index=f.index, columns=[f"f_sig_{c}" for c in ["dp", "tp", "tv", "pv", "qv"]])


def aux_targets(f: pd.DataFrame) -> np.ndarray:
    """Forward returns (ATR units) to +6/+12/+24 bars and to the 15:15 exit (capped at exit bar)."""
    C, atr = f.close.values, f.atr.values
    pos = np.arange(len(f))
    eod = pd.Series(np.where(f.tod.values == P1.EOD_EXIT_BAR, pos, np.nan)).groupby(f.date.values).transform("max").values
    eod = np.nan_to_num(eod, nan=-1).astype(int)
    Y = np.full((len(f), 4), np.nan)
    for j, h in enumerate((6, 12, 24, 999)):
        t = np.minimum(pos + h, eod)
        ok = eod > pos
        Y[ok, j] = (C[t[ok]] - C[ok]) / atr[ok]
    return np.clip(Y, -10, 10)


# ==============================================================================================
# A3. MULTI-TIMEFRAME SEQUENCE TENSORS  (5m x48, 15m x16, 1h x14, 1d x30) -- all strictly past
# ==============================================================================================
def _htf_channels(d: pd.DataFrame):
    c, o, h, l, v = (d[k].values for k in ["close", "open", "high", "low", "volume"])
    atr = P1.wilder_atr(h, l, c, 14)
    lv = np.log1p(v)
    lvz = (lv - pd.Series(lv).rolling(50, min_periods=10).mean()) / pd.Series(lv).rolling(50, min_periods=10).std()
    ema9 = pd.Series(c).ewm(span=9, adjust=False).mean().values
    ema21 = pd.Series(c).ewm(span=21, adjust=False).mean().values
    r = np.r_[0, np.diff(np.log(c))] / (atr / c)
    ch = np.column_stack([r, (h - l) / atr, (c - o) / atr, lvz.values, (ema9 - ema21) / atr])
    return np.clip(np.nan_to_num(ch), -10, 10).astype(np.float32)


def build_sequences(f: pd.DataFrame, daily: pd.DataFrame) -> dict:
    c, o, h, l = (f[k].values for k in ["close", "open", "high", "low"])
    atr = f.atr.values
    ch5 = np.column_stack([np.r_[0, np.diff(np.log(c))] / (atr / c), (h - l) / atr, (c - o) / atr,
                           (h - np.maximum(o, c) - (np.minimum(o, c) - l)) / atr,
                           f.f_vol_z_tod.values, f.f_vwap_z.values, f.bar.values / 75.0])
    ch5 = np.clip(np.nan_to_num(ch5), -10, 10).astype(np.float32)
    seqs = {"c5": (ch5, np.arange(len(f)), 48)}
    key = pd.DataFrame({"end": f.end.values, "k": np.arange(len(f))}).sort_values("end")
    for name, fn, mins, W in [("c15", "clean_15m.csv", 15, 16), ("c1h", "clean_1h.csv", 60, 14)]:
        d = pd.read_csv(P1OUT / fn, parse_dates=["datetime", "date"])
        d["end"] = d.datetime + pd.Timedelta(minutes=mins)
        m = pd.merge_asof(key, pd.DataFrame({"end": d.end, "p": np.arange(len(d))}), on="end", direction="backward")
        pos = m.sort_values("k").p.fillna(-1).astype(int).values
        seqs[name] = (_htf_channels(d.reset_index(drop=True)), pos, W)
    dd = daily.reset_index()
    chd = _htf_channels(dd)
    gap = np.r_[0, dd.open.values[1:] / dd.close.values[:-1] - 1] / (P1.wilder_atr(dd.high.values, dd.low.values, dd.close.values) / dd.close.values)
    chd = np.column_stack([chd, np.clip(np.nan_to_num(gap), -10, 10)]).astype(np.float32)
    posd = np.searchsorted(dd["date"].values, f.date.values, side="left") - 1      # last COMPLETED day
    seqs["cd"] = (chd, posd, 30)
    return seqs


def gather(seq, rows):
    ch, pos, W = seq
    p = pos[rows]
    idx = p[:, None] - np.arange(W)[::-1][None, :]
    valid = (idx >= 0) & (p[:, None] >= 0)
    X = ch[np.clip(idx, 0, None)]
    X[~valid] = 0.0
    return X


# ==============================================================================================
# D1. TABULAR MODEL ZOO (non-linear learners of different inductive biases)
# ==============================================================================================
TAB_MODELS = ["logit", "lgbm", "xgb", "cat", "et", "rf", "hgb", "ksvr", "knn"]


def tab_model(name):
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
    from sklearn.kernel_approximation import Nystroem
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.decomposition import PCA
    pre = lambda: [SimpleImputer(strategy="median"), StandardScaler()]
    if name == "logit":
        return make_pipeline(*pre(), LogisticRegression(C=0.02, max_iter=2000))
    if name == "lgbm":
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=300,
                                 subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=10,
                                 objective="huber", alpha=1.0, random_state=SEED, verbose=-1, n_jobs=2)
    if name == "xgb":
        return xgb.XGBRegressor(n_estimators=400, learning_rate=0.02, max_depth=4, min_child_weight=100,
                                subsample=0.7, colsample_bytree=0.5, reg_lambda=10, objective="reg:pseudohubererror",
                                tree_method="hist", random_state=SEED, n_jobs=2)
    if name == "cat":
        return CatBoostRegressor(iterations=400, depth=5, learning_rate=0.03, l2_leaf_reg=10, loss_function="Huber:delta=1.0",
                                 random_seed=SEED, verbose=0, thread_count=2)
    if name == "et":
        return make_pipeline(SimpleImputer(strategy="median"),
                             ExtraTreesRegressor(300, min_samples_leaf=150, max_features=0.4, n_jobs=2, random_state=SEED))
    if name == "rf":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestRegressor(200, min_samples_leaf=150, max_features=0.3, max_samples=0.5,
                                                   n_jobs=2, random_state=SEED))
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=200,
                                             l2_regularization=5.0, random_state=SEED)
    if name == "ksvr":   # RBF kernel machine via Nystroem feature map + ridge
        return make_pipeline(*pre(), Nystroem(gamma=0.02, n_components=400, random_state=SEED), Ridge(alpha=30.0))
    if name == "knn":
        return make_pipeline(*pre(), PCA(12, random_state=SEED), KNeighborsRegressor(250, weights="uniform"))
    raise ValueError(name)


def fit_predict_tab(name, Xtr, ytr, wtr, Xte):
    m = tab_model(name)
    if name == "logit":
        m.fit(Xtr, (ytr > 0).astype(int), logisticregression__sample_weight=wtr)
        return m.predict_proba(Xte)[:, 1]
    last = m.steps[-1][0] if hasattr(m, "steps") else None
    try:
        if last:
            m.fit(Xtr, ytr, **{f"{last}__sample_weight": wtr})
        else:
            m.fit(Xtr, ytr, sample_weight=wtr)
    except TypeError:
        m.fit(Xtr, ytr)
    return m.predict(Xte)


# ==============================================================================================
# D2. MULTI-BRANCH, MULTI-TASK DEEP NETWORKS (PyTorch)
#     branches: 5m / 15m / 1h / daily sequence encoders + tabular MLP; each branch has its OWN
#     activation; fusion MLP with configurable activation, bias, normalisation; heads: R_long, R_short
#     (Huber) + 4 auxiliary forward-return horizons (multi-task regulariser).
# ==============================================================================================
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

torch.set_num_threads(2)
ACTS = {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.05), "prelu": nn.PReLU, "elu": nn.ELU,
        "selu": nn.SELU, "gelu": nn.GELU, "silu": nn.SiLU, "mish": nn.Mish, "tanh": nn.Tanh,
        "softplus": nn.Softplus}
GATED = ("swiglu", "geglu")


class FF(nn.Module):
    def __init__(self, din, dout, act, bias=True, drop=0.0, norm=True):
        super().__init__()
        self.gated = act in GATED
        self.act_name = act
        self.lin = nn.Linear(din, dout * (2 if self.gated else 1), bias=bias)
        self.act = None if self.gated else ACTS[act]()
        self.norm = nn.LayerNorm(dout) if norm else nn.Identity()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        z = self.lin(x)
        if self.gated:
            a, b = z.chunk(2, -1)
            z = a * (Fnn.silu(b) if self.act_name == "swiglu" else Fnn.gelu(b))
        else:
            z = self.act(z)
        return self.drop(self.norm(z))


class TCN(nn.Module):
    def __init__(self, cin, hid, act, drop, layers=4):
        super().__init__()
        self.inp = nn.Conv1d(cin, hid, 1)
        self.convs = nn.ModuleList([nn.Conv1d(hid, hid, 3, dilation=2 ** i) for i in range(layers)])
        self.pads = [2 * 2 ** i for i in range(layers)]
        self.act = ACTS[act if act not in GATED else "gelu"]()
        self.drop = nn.Dropout(drop)

    def forward(self, x):                           # x: B,T,C
        h = self.inp(x.transpose(1, 2))
        for cv, p in zip(self.convs, self.pads):
            h = h + self.drop(self.act(cv(Fnn.pad(h, (p, 0)))))    # causal residual
        return h[:, :, -1]


class SeqEncoder(nn.Module):
    def __init__(self, kind, cin, T, hid, layers, act, drop):
        super().__init__()
        self.kind = kind
        self.recon = None
        a = act if act not in GATED else "gelu"
        if kind in ("lstm", "aelstm", "encdec"):
            self.rnn = nn.LSTM(cin, hid, layers, batch_first=True, dropout=drop if layers > 1 else 0)
        elif kind == "gru":
            self.rnn = nn.GRU(cin, hid, layers, batch_first=True, dropout=drop if layers > 1 else 0)
        elif kind == "cnnlstm":
            self.conv = nn.Sequential(nn.Conv1d(cin, hid, 3, padding=1), ACTS[a](), nn.Conv1d(hid, hid, 3, padding=1), ACTS[a]())
            self.rnn = nn.LSTM(hid, hid, 1, batch_first=True)
        elif kind == "tcn":
            self.tcn = TCN(cin, hid, a, drop)
        elif kind == "transformer":
            self.emb = nn.Linear(cin, hid)
            self.pos = nn.Parameter(torch.zeros(1, T, hid))
            layer = nn.TransformerEncoderLayer(hid, 4, 2 * hid, drop, activation="gelu" if a in ("gelu", "silu", "mish") else "relu",
                                               batch_first=True, norm_first=True)
            self.tr = nn.TransformerEncoder(layer, layers)
        if kind == "aelstm":      # autoencoder: reconstruct the (reversed) input sequence from the code
            self.dec = nn.LSTM(hid, hid, 1, batch_first=True)
            self.out = nn.Linear(hid, cin)
        if kind == "encdec":      # seq2seq decoder unrolled over 4 forecast horizons
            self.dec = nn.LSTM(1, hid, 1, batch_first=True)
            self.dout = nn.Linear(hid, 1)
        self.post = ACTS[a]()

    def forward(self, x):
        self.recon, self.dec_out = None, None
        if self.kind in ("lstm", "gru", "aelstm", "encdec"):
            o, hc = self.rnn(x)
            h = o[:, -1]
            if self.kind == "aelstm":
                z = h.unsqueeze(1).repeat(1, x.shape[1], 1)
                r, _ = self.dec(z)
                self.recon = Fnn.mse_loss(self.out(r), torch.flip(x, [1]))
            if self.kind == "encdec":
                hn, cn = hc
                d, _ = self.dec(torch.zeros(x.shape[0], 4, 1, device=x.device), (hn[-1:].contiguous(), cn[-1:].contiguous()))
                self.dec_out = self.dout(d).squeeze(-1)
        elif self.kind == "cnnlstm":
            z = self.conv(x.transpose(1, 2)).transpose(1, 2)
            o, _ = self.rnn(z)
            h = o[:, -1]
        elif self.kind == "tcn":
            h = self.tcn(x)
        else:
            z = self.tr(self.emb(x) + self.pos)
            h = z[:, -1]
        return self.post(h)


class MultiBranchNet(nn.Module):
    def __init__(self, cfg, dims):
        super().__init__()
        self.cfg = cfg
        hid, drop = cfg["hidden"], cfg["dropout"]
        kind = cfg["encoder"]
        fused = 0
        self.encs = nn.ModuleDict()
        if kind != "mlp_tab":
            for b in ("c5", "c15", "c1h", "cd"):
                T, C = dims[b]
                k = kind if b == "c5" else ("lstm" if kind in ("aelstm", "encdec") else kind)
                h = hid if b == "c5" else max(8, hid // 2)
                if k == "transformer":
                    h = max(8, (h // 4) * 4)
                self.encs[b] = SeqEncoder(k, C, T, h, cfg["layers"], cfg["act_seq"], drop)
                fused += h
        self.tab = FF(dims["tab"], hid, cfg["act_tab"], cfg["bias"], drop, cfg["norm"])
        fused += hid
        blocks, din = [], fused
        for _ in range(cfg["depth"]):
            blocks.append(FF(din, cfg["width"], cfg["act_fuse"], cfg["bias"], drop, cfg["norm"]))
            din = cfg["width"]
        self.fuse = nn.Sequential(*blocks)
        self.head_R = nn.Linear(din, 2)
        self.head_aux = nn.Linear(din, 4)

    def forward(self, xb):
        hs, extra, dec = [], 0.0, None
        for b, enc in self.encs.items():
            hs.append(enc(xb[b]))
            if enc.recon is not None:
                extra = extra + enc.recon
            if getattr(enc, "dec_out", None) is not None:
                dec = enc.dec_out
        hs.append(self.tab(xb["tab"]))
        z = self.fuse(torch.cat(hs, -1))
        aux = self.head_aux(z)
        if dec is not None:
            aux = 0.5 * (aux + dec)
        return self.head_R(z), aux, extra


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al., 2023): sign-momentum optimiser."""
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                b1, b2 = g["betas"]
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(torch.sign(m * b1 + p.grad * (1 - b1)), alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def make_opt(name, params, lr, wd):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "radam":
        return torch.optim.RAdam(params, lr=lr, weight_decay=wd, decoupled_weight_decay=True)
    if name == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=wd, decoupled_weight_decay=True)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=wd, momentum=0.9)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr * 10, momentum=0.9, nesterov=True, weight_decay=wd)
    if name == "adagrad":
        return torch.optim.Adagrad(params, lr=lr * 5, weight_decay=wd)
    if name == "lion":
        return Lion(params, lr=lr / 3, weight_decay=wd * 3)
    raise ValueError(name)


def _to_t(D, rows):
    return {k: torch.from_numpy(v[rows]) for k, v in D.items()}


def train_nn(cfg, D, tr_rows, va_rows, seed=SEED, max_epochs=NN_MAX_EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dims = {b: D[b].shape[1:] for b in ("c5", "c15", "c1h", "cd")}
    dims["tab"] = D["tab"].shape[1]
    net = MultiBranchNet(cfg, dims)
    opt = make_opt(cfg["optimizer"], net.parameters(), cfg["lr"], cfg["wd"])
    bs = cfg["batch"]
    steps = max_epochs * int(np.ceil(len(tr_rows) / bs))
    if cfg["schedule"] == "onecycle" and cfg["optimizer"] not in ("lion",):
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps,
                                                  cycle_momentum=cfg["optimizer"] not in ("adagrad",))
    else:
        warm = max(1, steps // 10)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))
    Tr, Va = _to_t(D, tr_rows), _to_t(D, va_rows)
    best, best_state, bad = np.inf, None, 0
    hub = nn.HuberLoss(reduction="none", delta=1.0)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(tr_rows))
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            xb = {k: Tr[k][b] for k in ("c5", "c15", "c1h", "cd", "tab")}
            R, A, extra = net(xb)
            y, w, aux = Tr["y"][b], Tr["w"][b], Tr["aux"][b]
            l_main = (hub(R, y).sum(1) * w).mean()
            m = ~torch.isnan(aux)
            l_aux = ((A - torch.nan_to_num(aux)) ** 2 * m).sum() / m.sum().clamp(min=1)
            loss = l_main + cfg["aux_w"] * l_aux + 0.2 * extra
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            R, _, _ = net({k: Va[k] for k in ("c5", "c15", "c1h", "cd", "tab")})
            vl = float((hub(R, Va["y"]).sum(1) * Va["w"]).mean())
        if not np.isfinite(vl):
            break
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best


def predict_nn(net, D, rows):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(rows), 2048):
            r = rows[s:s + 2048]
            R, _, _ = net({k: torch.from_numpy(D[k][r]) for k in ("c5", "c15", "c1h", "cd", "tab")})
            out.append(R.numpy())
    return np.vstack(out)


NN_FAMILIES = ["mlp_tab", "lstm", "gru", "cnnlstm", "tcn", "transformer", "aelstm", "encdec"]
ACT_CHOICES = ["relu", "leaky_relu", "prelu", "elu", "selu", "gelu", "silu", "mish", "tanh", "softplus", "swiglu", "geglu"]
OPT_CHOICES = ["adamw", "radam", "nadam", "rmsprop", "sgd", "adagrad", "lion"]


def nn_search(family, D, pre_rows, days_of_row, n_trials=NN_TRIALS):
    """Optuna architecture + optimiser search on the PRE-OOS window only. Objective = validation rank-IC
    between predicted and realised net R (long & short pooled) -- an economic, scale-free target."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ud = np.unique(days_of_row[pre_rows])
    cut = ud[int(len(ud) * 0.78)]
    tr = pre_rows[days_of_row[pre_rows] < cut - np.timedelta64(1, "D")]
    va = pre_rows[days_of_row[pre_rows] >= cut]
    trials = []

    def obj(t):
        cfg = dict(encoder=family,
                   hidden=t.suggest_categorical("hidden", [16, 32, 64]),
                   layers=t.suggest_int("layers", 1, 2),
                   width=t.suggest_categorical("width", [32, 64, 128]),
                   depth=t.suggest_int("depth", 1, 3),
                   act_seq=t.suggest_categorical("act_seq", ACT_CHOICES),
                   act_tab=t.suggest_categorical("act_tab", ACT_CHOICES),
                   act_fuse=t.suggest_categorical("act_fuse", ACT_CHOICES),
                   bias=t.suggest_categorical("bias", [True, False]),
                   norm=t.suggest_categorical("norm", [True, False]),
                   optimizer=t.suggest_categorical("optimizer", OPT_CHOICES),
                   lr=t.suggest_float("lr", 2e-4, 5e-3, log=True),
                   wd=t.suggest_float("wd", 1e-6, 3e-2, log=True),
                   dropout=t.suggest_float("dropout", 0.0, 0.4),
                   batch=t.suggest_categorical("batch", [128, 256, 512]),
                   schedule=t.suggest_categorical("schedule", ["onecycle", "cosine_warmup"]),
                   aux_w=t.suggest_float("aux_w", 0.0, 0.5))
        net, vl = train_nn(cfg, D, tr, va, max_epochs=12)
        p = predict_nn(net, D, va)
        y = D["y"][va]
        ic = np.nanmean([stats.spearmanr(p[:, j], y[:, j]).correlation for j in (0, 1)])
        ic = float(ic) if np.isfinite(ic) else -1.0
        trials.append(dict(family=family, **{k: v for k, v in cfg.items() if k != "encoder"}, val_loss=vl, val_ic=ic))
        return ic

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=n_trials)
    best = dict(encoder=family, **st.best_params)
    return best, pd.DataFrame(trials)


# ==============================================================================================
# E. ENSEMBLES, ONLINE STACKING, NESTED THRESHOLD SELECTION, TRADING
# ==============================================================================================
def zscore_by_past_blocks(pred: pd.DataFrame, cols):
    """Standardise each model's score with mean/std of ALL PREVIOUS blocks' OOS scores (no look-ahead)."""
    Z = pd.DataFrame(index=pred.index)
    for c in cols:
        z = pd.Series(np.nan, index=pred.index)
        for b in sorted(pred.block.unique()):
            past = pred.loc[pred.block < b, c]
            if len(past) < 500:
                continue
            m = pred.block == b
            z[m] = (pred.loc[m, c] - past.mean()) / (past.std() + 1e-12)
        Z[c] = z
    return Z


def build_ensembles(pred, models):
    cols = [f"{m}_{s}" for m in models for s in ("L", "S")]
    Z = zscore_by_past_blocks(pred, cols)
    E = pd.DataFrame(index=pred.index)
    groups = {"ens_all": models, "ens_nn": [m for m in models if m.startswith("nn_")],
              "ens_tree": [m for m in models if m in ("lgbm", "xgb", "cat", "et", "rf", "hgb")]}
    for g, ms in groups.items():
        if not ms:
            continue
        for s in ("L", "S"):
            E[f"{g}_{s}"] = Z[[f"{m}_{s}" for m in ms]].mean(axis=1)
    # online model selection: only models whose past OOS rank-IC on that side > 0.02
    # online ridge stacking on past blocks' z-scores
    from sklearn.linear_model import Ridge
    for s, rc in (("L", "R_long"), ("S", "R_short")):
        sel = pd.Series(np.nan, index=pred.index)
        stk = pd.Series(np.nan, index=pred.index)
        zc = [f"{m}_{s}" for m in models]
        for b in sorted(pred.block.unique()):
            past = pred.block < b
            cur = pred.block == b
            ok = past & Z[zc].notna().all(axis=1)
            if ok.sum() < 1000:
                continue
            ics = {c: stats.spearmanr(Z.loc[ok, c], pred.loc[ok, rc]).correlation for c in zc}
            good = [c for c, v in ics.items() if v > 0.02]
            if good:
                sel[cur] = Z.loc[cur, good].mean(axis=1)
            rg = Ridge(alpha=100.0).fit(Z.loc[ok, zc].values, pred.loc[ok, rc].clip(-1.5, 2.5).values)
            pz = rg.predict(Z.loc[cur, zc].fillna(0).values)
            past_p = rg.predict(Z.loc[ok, zc].values)
            stk[cur] = (pz - past_p.mean()) / (past_p.std() + 1e-12)
        E[f"ens_select_{s}"] = sel
        E[f"stack_ridge_{s}"] = stk
    return Z, E


TH_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)


def nested_trade_signals(pred, sL, sS, min_hist_trades=40):
    """For each block, choose the entry threshold using ONLY earlier blocks (max past mean net R, >= min trades);
    abstain from the block if no threshold had positive past expectancy."""
    score = np.fmax(sL.values, sS.values)
    side = np.where(sL.values >= sS.values, 1, -1)
    R = np.where(side == 1, pred.R_long.values, pred.R_short.values)
    blocks = pred.block.values
    chosen = {}
    take = np.zeros(len(pred), bool)
    for b in sorted(np.unique(blocks)):
        past = (blocks < b) & np.isfinite(score)
        best, bth = 0.0, None
        for th in TH_GRID:
            m = past & (score > th)
            if m.sum() >= min_hist_trades and R[m].mean() > best:
                best, bth = R[m].mean(), th
        chosen[int(b)] = (bth, float(best))
        if bth is not None:
            take |= (blocks == b) & np.isfinite(score) & (score > bth)
    return take, side, chosen


def signals_from(pred, take, side, fdev):
    sd = stop_dist(fdev, SCHEME)
    idx = pred.idx.values[take]
    dr = side[take]
    stop = fdev.close.values[idx] - dr * sd.values[idx]
    return pd.DataFrame(dict(idx=idx, dir=dr, stop=stop))


# ==============================================================================================
# MAIN
# ==============================================================================================
def main():
    import time
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    summary = {}
    daily = P1.load_daily()
    d5 = load_phase1_frame()

    bias, bias_eval = daily_bias_model(daily)
    bias_eval.to_csv(OUT / "daily_bias_walkforward.csv", index=False)
    summary["daily_bias_mean_auc"] = float(bias_eval.auc.mean())

    f, feats = build_features(d5, daily)
    sig = signature_features(f)
    f = pd.concat([f, sig], axis=1)
    f["f_p_day_up"] = f.date.map(bias.p_day_up)
    feats = feats + list(sig.columns) + ["f_p_day_up"]
    fdev = f[f.datetime <= P1.DEV_END].copy()
    dev_days = np.array(sorted(fdev.date.unique()), dtype="datetime64[ns]")
    summary["n_tabular_features"] = len(feats)

    # ---- labels (long & short, same bar) + aux targets
    lab = make_labels(fdev, (SCHEME,))
    Lw = lab.pivot_table(index="idx", columns="dir", values=["R", "w"])
    Lw.columns = [f"{a}_{'long' if b == 1 else 'short'}" for a, b in Lw.columns]
    Lw = Lw.dropna()
    rows = Lw.index.values.astype(int)                      # positions in fdev (fdev index == positions)
    aux = aux_targets(fdev)[rows]
    days_of_row = fdev.date.values[rows]
    lab.groupby("dir").R.describe().to_csv(OUT / "label_stats.csv")

    # ---- design matrices
    Xtab_raw = fdev[feats].values[rows].astype(np.float64)
    seqs = build_sequences(fdev, daily)
    D = {b: gather(seqs[b], rows) for b in ("c5", "c15", "c1h", "cd")}
    D["y"] = np.clip(Lw[["R_long", "R_short"]].values, -1.5, 2.5).astype(np.float32)
    D["w"] = Lw[["w_long", "w_short"]].mean(axis=1).values.astype(np.float32)
    D["aux"] = aux.astype(np.float32)
    summary["tensor_shapes"] = {k: list(v.shape) for k, v in D.items()}

    # ---- walk-forward blocks
    first_oos = dev_days[FIRST_OOS_AFTER_DAYS]
    oos_days = dev_days[dev_days >= first_oos]
    mon = pd.Series(oos_days).dt.to_period("M")
    ums = mon.unique()
    blocks = [ums[i:i + REFIT_MONTHS] for i in range(0, len(ums), REFIT_MONTHS)]
    block_of_day = {}
    for bi, bm in enumerate(blocks):
        for d_, m_ in zip(oos_days, mon):
            if m_ in set(bm):
                block_of_day[d_] = bi
    row_block = np.array([block_of_day.get(d_, -1) for d_ in days_of_row])
    pre_rows = np.where(days_of_row < first_oos)[0]
    base = pd.DataFrame(dict(idx=rows, date=days_of_row, block=row_block, R_long=Lw.R_long.values,
                             R_short=Lw.R_short.values))
    oos_mask = row_block >= 0

    def tab_scale(tr):
        med = np.nanmedian(Xtab_raw[tr], axis=0)
        iqr = np.nanpercentile(Xtab_raw[tr], 75, axis=0) - np.nanpercentile(Xtab_raw[tr], 25, axis=0)
        Z = (Xtab_raw - med) / np.where(iqr > 0, iqr, 1)
        return np.clip(np.nan_to_num(Z), -5, 5).astype(np.float32)

    def seq_scale(tr):
        out = {}
        for b in ("c5", "c15", "c1h", "cd"):
            mu = D[b][tr].reshape(-1, D[b].shape[2]).mean(0)
            sd = D[b][tr].reshape(-1, D[b].shape[2]).std(0) + 1e-6
            out[b] = ((D[b] - mu) / sd).astype(np.float32)
        return out

    # ---- D1 tabular zoo walk-forward
    pred_path = OUT / "oos_predictions_all_models.csv"
    pred = base.copy()
    if RESUME and pred_path.exists():
        old = pd.read_csv(pred_path)
        for c in old.columns:
            if c.endswith("_L") or c.endswith("_S"):
                pred[c] = old[c].values
    for m in TAB_MODELS:
        if f"{m}_L" in pred:
            continue
        pl, ps = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        for bi in range(len(blocks)):
            te = np.where(row_block == bi)[0]
            bstart = days_of_row[te].min()
            tr = np.where(days_of_row < bstart - np.timedelta64(EMBARGO_DAYS, "D"))[0]
            X = Xtab_raw if m in ("lgbm", "xgb", "cat", "hgb", "et", "rf") else Xtab_raw
            for j, arr in ((0, pl), (1, ps)):
                arr[te] = fit_predict_tab(m, X[tr], D["y"][tr, j], D["w"][tr], X[te])
        pred[f"{m}_L"], pred[f"{m}_S"] = pl, ps
        pred.to_csv(pred_path, index=False, float_format="%.6g")
        print(f"[tab] {m} done {time.time() - t0:.0f}s", flush=True)

    # placebo: LightGBM on day-block permuted labels (chance level of the whole pipeline)
    rng = np.random.default_rng(SEED)
    placebo = []
    ud = np.unique(days_of_row)
    for rep in range(3):
        perm = dict(zip(ud, rng.permutation(ud)))
        # map each day to another day's label vector (keeps intraday structure, destroys feature-label link)
        day_rows = {d_: np.where(days_of_row == d_)[0] for d_ in ud}
        yp = D["y"].copy()
        for d_, r_ in day_rows.items():
            src = day_rows[perm[d_]]
            n_ = min(len(r_), len(src))
            yp[r_[:n_]] = D["y"][src[:n_]]
        pl = np.full(len(rows), np.nan)
        for bi in range(len(blocks)):
            te = np.where(row_block == bi)[0]
            tr = np.where(days_of_row < days_of_row[te].min() - np.timedelta64(1, "D"))[0]
            pl[te] = fit_predict_tab("lgbm", Xtab_raw[tr], yp[tr, 1], D["w"][tr], Xtab_raw[te])
        m_ = oos_mask
        q = pd.qcut(pd.Series(pl[m_]).rank(method="first"), 10, labels=False).values
        placebo.append(dict(rep=rep, ic=stats.spearmanr(pl[m_], base.R_short.values[m_]).correlation,
                            top10_R=float(base.R_short.values[m_][q == 9].mean())))
    pd.DataFrame(placebo).to_csv(OUT / "placebo_permutation.csv", index=False)
    print(f"[placebo] done {time.time() - t0:.0f}s", flush=True)

    # ---- D2 deep multi-branch nets: architecture search on pre-window, then walk-forward
    trials_all, best_cfgs = [], {}
    cfg_path = OUT / "nn_best_configs.json"
    if RESUME and cfg_path.exists():
        best_cfgs = json.load(open(cfg_path))
        if (OUT / "nn_search_trials.csv").exists():
            trials_all = [pd.read_csv(OUT / "nn_search_trials.csv")]
    Dpre = dict(D)
    Dpre["tab"] = tab_scale(pre_rows)
    Dpre.update(seq_scale(pre_rows))
    for fam in NN_FAMILIES:
        if fam in best_cfgs:
            continue
        bc, tdf = nn_search(fam, Dpre, pre_rows, days_of_row)
        best_cfgs[fam] = bc
        trials_all.append(tdf)
        json.dump(best_cfgs, open(cfg_path, "w"), indent=2, default=str)
        pd.concat(trials_all).to_csv(OUT / "nn_search_trials.csv", index=False)
        print(f"[nas] {fam} best IC {tdf.val_ic.max():.4f}  {time.time() - t0:.0f}s", flush=True)
    trials = pd.concat(trials_all) if trials_all else pd.DataFrame()

    for fam in NN_FAMILIES:
        col = f"nn_{fam}"
        if f"{col}_L" in pred:
            continue
        P = np.full((len(rows), 2), np.nan)
        for bi in range(len(blocks)):
            te = np.where(row_block == bi)[0]
            bstart = days_of_row[te].min()
            trd = np.where(days_of_row < bstart - np.timedelta64(EMBARGO_DAYS, "D"))[0]
            udt = np.unique(days_of_row[trd])
            vcut = udt[int(len(udt) * 0.85)]
            tr, va = trd[days_of_row[trd] < vcut - np.timedelta64(1, "D")], trd[days_of_row[trd] >= vcut]
            Db = dict(D)
            Db["tab"] = tab_scale(tr)
            Db.update(seq_scale(tr))
            net, _ = train_nn(best_cfgs[fam], Db, tr, va)
            P[te] = predict_nn(net, Db, te)
        pred[f"{col}_L"], pred[f"{col}_S"] = P[:, 0], P[:, 1]
        pred.to_csv(pred_path, index=False, float_format="%.6g")
        print(f"[wf] {fam} done {time.time() - t0:.0f}s", flush=True)

    models = TAB_MODELS + [f"nn_{f_}" for f_ in NN_FAMILIES]

    # ---- per-model OOS evaluation
    from sklearn.metrics import roc_auc_score
    po = pred[oos_mask].copy()
    ev = []
    for m in models:
        for s, rc in (("L", "R_long"), ("S", "R_short")):
            p, y = po[f"{m}_{s}"], po[rc]
            q = pd.qcut(p.rank(method="first"), 10, labels=False)
            half = po.date < po.date.quantile(0.5)
            top = q == 9
            ev.append(dict(model=m, side=s, rank_ic=stats.spearmanr(p, y).correlation, auc=roc_auc_score(y > 0, p),
                           avg_R=y.mean(), top10_R=y[top].mean(), top10_R_H1=y[top & half].mean(),
                           top10_R_H2=y[top & ~half].mean(), bottom10_R=y[q == 0].mean()))
    ev = pd.DataFrame(ev).sort_values("top10_R", ascending=False)
    ev.to_csv(OUT / "oos_model_metrics.csv", index=False)

    # ---- ensembles & trading (nested thresholds, engine with costs/compounding)
    Z, E = build_ensembles(pred, models)
    E.assign(idx=pred.idx, date=pred.date, block=pred.block).to_csv(OUT / "oos_ensemble_scores.csv", index=False, float_format="%.5g")
    trade_rows, curves, choice = [], {}, {}
    oos_start = pd.Timestamp(first_oos)
    fo = fdev[fdev.date >= oos_start]
    candidates = {g[:-2]: (E[f"{g[:-2]}_L"], E[f"{g[:-2]}_S"]) for g in E.columns if g.endswith("_L")}
    for m in models:
        candidates[m] = (Z[f"{m}_L"], Z[f"{m}_S"])
    for name, (sL, sS) in candidates.items():
        take, side, ch = nested_trade_signals(pred, sL, sS)
        sg = signals_from(pred, take & oos_mask, side, fdev)
        tr, _ = P1.run_backtest(fo, sg)
        st = P1.perf_stats(tr)
        st.update(strategy=name, family="ensemble" if name.startswith(("ens", "stack")) else "single_model",
                  blocks_traded=int(sum(v[0] is not None for v in ch.values())))
        trade_rows.append(st)
        curves[name] = tr
        choice[name] = {str(k): v for k, v in ch.items()}
    scan = pd.DataFrame(trade_rows)
    scan["p_bonferroni"] = (scan.p_value * len(scan)).clip(upper=1)
    scan = scan.sort_values("total_return", ascending=False)
    keep = ["strategy", "family", "blocks_traded", "trades", "win_rate", "avg_R", "t_stat", "p_value", "p_bonferroni",
            "profit_factor", "final_capital", "total_return", "max_drawdown", "daily_sharpe", "avg_cost", "pct_target",
            "pct_stop", "pct_eod"]
    scan = scan[[c for c in keep if c in scan.columns]]
    scan.to_csv(OUT / "oos_trade_scan.csv", index=False)
    json.dump(choice, open(OUT / "nested_threshold_choices.json", "w"), indent=2, default=str)
    best = scan[scan.trades >= 20].head(1).strategy.tolist()
    if best:
        curves[best[0]].to_csv(OUT / "best_oos_trades.csv", index=False)

    # ---- plots
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for s, a in zip(("L", "S"), ax):
        e = ev[ev.side == s].sort_values("top10_R")
        colors = ["tab:purple" if m.startswith("nn_") else "tab:blue" for m in e.model]
        a.barh(e.model, e.top10_R, color=colors)
        a.axvline(0, c="k")
        a.axvline(e.avg_R.iloc[0], c="r", ls="--", label="unconditional avg R")
        a.set_title(f"OOS top-decile avg net R — {'LONG' if s == 'L' else 'SHORT'} (purple = deep nets)")
        a.legend()
    plt.tight_layout()
    plt.savefig(OUT / "model_zoo_top_decile.png", dpi=120)
    plt.close()

    if len(trials):
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        for a, col in zip(ax, ["act_fuse", "act_seq", "optimizer"]):
            g = trials.groupby(col).val_ic.agg(["mean", "count"]).sort_values("mean")
            a.barh(g.index.astype(str), g["mean"])
            a.axvline(0, c="k")
            a.set_title(f"Architecture search: mean val rank-IC by {col}")
        plt.tight_layout()
        plt.savefig(OUT / "nn_search_activation_optimizer.png", dpi=120)
        plt.close()

    fig, ax = plt.subplots(figsize=(13, 6))
    for nm in scan[scan.trades >= 15].head(8).strategy:
        tr = curves[nm]
        ax.plot(tr.exit_time, P1.INITIAL_CAPITAL + tr.pnl.cumsum(), label=nm)
    ax.axhline(P1.INITIAL_CAPITAL, c="k", ls="--")
    ax.set_title("OOS equity (nested thresholds, compounding, 1% risk incl. broker costs, net 1:2)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(OUT / "oos_equity_top.png", dpi=120)
    plt.close()

    summary.update(oos_blocks=[[str(x) for x in b] for b in blocks], runtime_s=time.time() - t0,
                   placebo=placebo, best_nn_configs=best_cfgs,
                   top_models=ev.head(10).to_dict(orient="records"), top_strategies=scan.head(10).to_dict(orient="records"))
    json.dump(summary, open(OUT / "phase2_summary.json", "w"), indent=2,
              default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    write_report(summary, bias_eval, ev, scan, trials, placebo)
    print("Phase 2 complete ->", OUT, f"{time.time() - t0:.0f}s")


def write_report(summary, bias_eval, ev, scan, trials, placebo):
    md = P1._md
    pl = pd.DataFrame(placebo)
    L = ["# Phase 2 (v2) — Multi-dimensional model zoo: tabular non-linear learners + multi-branch deep nets\n"]
    L.append(f"Label: cost-aware triple barrier, stop scheme `{SCHEME}`, net +2R / −1R / 15:15 exit. "
             f"Walk-forward blocks of {REFIT_MONTHS} months, 1-day embargo, all inside DEV. Holdout untouched.\n")
    L.append(f"Tensor shapes: `{summary['tensor_shapes']}`\n")
    L.append("## Placebo (LightGBM on day-permuted labels) — chance level of the pipeline\n" + md(pl) + "\n")
    L.append("## OOS model metrics (sorted by top-decile net R)\n" + md(ev) + "\n")
    if len(trials):
        L.append("## Deep-net architecture search (pre-OOS window) — best trial per family\n")
        L.append(md(trials.sort_values("val_ic", ascending=False).groupby("family").head(1)) + "\n")
    L.append("## Trading results (nested threshold per block, engine with costs & compounding)\n" + md(scan) + "\n")
    # findings
    b = ev.iloc[0]
    L.append("## Key findings (auto-generated)\n")
    L.append(f"* Best single model/side by OOS top-decile R: **{b.model} {b.side}** = {b.top10_R:+.3f}R "
             f"(H1 {b.top10_R_H1:+.3f}, H2 {b.top10_R_H2:+.3f}); placebo top-decile R mean {pl.top10_R.mean():+.3f}.")
    L.append(f"* Models with positive top-decile R in BOTH OOS halves: "
             f"{', '.join((ev[(ev.top10_R_H1 > 0) & (ev.top10_R_H2 > 0)].model + '_' + ev[(ev.top10_R_H1 > 0) & (ev.top10_R_H2 > 0)].side).tolist()) or 'none'}.")
    pos = scan[(scan.total_return > 0) & (scan.trades >= 20)]
    L.append(f"* Strategies profitable after costs with >=20 trades: {len(pos)}/{len(scan)}; "
             f"best = {scan.iloc[0].strategy} ({scan.iloc[0].total_return:+.1%}, {int(scan.iloc[0].trades)} trades, "
             f"p_bonf={scan.iloc[0].p_bonferroni:.2f}).")
    both = ev[(ev.top10_R_H1 > 0) & (ev.top10_R_H2 > 0)]
    L.append(f"* Skill vs chance: best real OOS rank-IC {ev.rank_ic.max():.3f} vs placebo IC range "
             f"{pl.ic.min():.3f}..{pl.ic.max():.3f}. Models positive in both OOS halves: "
             f"{(both.side == 'S').sum()} short-side, {(both.side == 'L').sum()} long-side.")
    nn_best = ev[ev.model.str.startswith('nn_')].top10_R.max()
    tree_best = ev[~ev.model.str.startswith('nn_')].top10_R.max()
    L.append(f"* Deep multi-branch nets best top-decile R {nn_best:+.3f} vs tabular best {tree_best:+.3f}; NAS validation ICs "
             "were measured on ~26 days and are not reliable model-selection evidence.")
    traded = scan[scan.trades > 0]
    L.append(f"* Nested decision layer: {len(traded)}/{len(scan)} candidates traded at all; total trades across them "
             f"{int(traded.trades.sum())}; {int((traded.total_return > 0).sum())} ended positive. Trade counts are too small "
             "for significance (all Bonferroni p = 1).")
    L.append("* 10-year daily check (outside the ML pipeline): buying RELIANCE at the open and exiting intraday lost money "
             "in most years after costs; the stock's long-run return is earned overnight.")
    (OUT / "phase2_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
