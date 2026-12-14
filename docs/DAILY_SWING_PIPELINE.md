# RELIANCE Buy-Side Swing — Pipeline Design

**Objective.** Long-only swing trades in RELIANCE on the daily timeframe, entered only on
days the system predicts a move of roughly **₹15–20 or more**, held a few days, exited on a
target/stop/time barrier. Net of Zerodha CNC costs.

**Scope discipline.** One asset, one direction, one timeframe. That is a narrow search space,
which is good for execution realism and bad for statistical power. Every design decision below
is shaped by that trade-off.

---

## 0. The three numbers that govern everything

Run `phase1.py` and these come out exact for the live data. The order of magnitude, from the
current RELIANCE level (~₹1,230–1,320 in Aug–Sep 2026):

| Quantity | Value | Consequence |
|---|---|---|
| Daily σ | ~1.3–1.6% ≈ **₹16–20** | Your ₹15–20 target is a **~1σ day**. Not a fantasy, but not free either. |
| Zerodha CNC round trip | **~0.23%** statutory (STT is ~85–90% of it) | On a 1.2% gross target, costs eat ~20% of the move. |
| Breakeven hit rate (+1.2% / −1.0% / 5d) | **~58%** | This is the number every model must beat out-of-sample. |

**STT at 0.1% on both legs is the binding constraint of this entire project.** Not the model
architecture. If a design choice saves 0.05% of cost it is worth more than a 0.01 improvement
in AUC. Keep that ratio in mind through every phase.

A second number worth internalising: with ~5,000 daily bars and overlapping multi-day labels,
mean label uniqueness runs ~0.25–0.35, so your **effective** sample is closer to 1,300–1,700
independent observations. That is the real budget a deep network has to learn from, and it is
why the complexity ladder below is gated rather than assumed.

---

## Phase 1 — Does an edge exist, and what must it beat?
`phase1.py` → `phase1_results/`

No machine learning. Establishes falsifiable ground truth.

1. **Data integrity** — corporate-action detection (1:1 bonus Oct-2017, Jio Financial demerger
   Jul-2023), OHLC consistency, incomplete-bar removal, full back-adjustment of O/H/L/C.
2. **Exact Zerodha CNC cost model** — STT, transaction, SEBI, IPFT, GST, stamp duty, DP charge.
   Produces the breakeven hit-rate surface over the (target, stop) grid.
3. **Distribution** — Parkinson / Garman-Klass / Rogers-Satchell / Yang-Zhang / bipower vol
   estimators, Hill tail index, Jarque-Bera.
4. **Predictability battery** — ADF, KPSS, **heteroskedasticity-robust Ljung-Box**,
   Lo–MacKinlay variance ratio, Hurst via R/S and DFA **calibrated against shuffled surrogates**,
   runs test, BDS.
5. **Test calibration** — every test re-run on 200 simulated GARCH paths with zero mean-memory,
   to measure its actual false-rejection rate. *This is not ceremony. Measured on realistic
   parameters, the textbook Ljung-Box falsely finds autocorrelation **~35–75%** of the time.
   A pipeline that trusts it builds a momentum model on noise.*
6. **Fractional differentiation** — minimum `d` giving stationarity while retaining memory.
7. **Triple-barrier labelling** with a leak-free timing contract and a pessimistic same-bar
   tie-break.
8. **Conditional lift scan** over ~120 feature buckets with Benjamini-Hochberg FDR control.
9. **Validation machinery** exported for later phases: `PurgedKFold`, `CombinatorialPurgedCV`,
   `average_uniqueness`, `deflated_sharpe_ratio`, `probability_backtest_overfitting`.

**Gate to Phase 2:** at least one conditioning variable survives FDR, *or* BDS rejects IID on
vol-standardised returns. If neither holds, the honest conclusion is that daily RELIANCE has no
retail-accessible edge and the project should move to a different timeframe or instrument
rather than to a bigger model.

---

## Phase 2 — Regime, trend, bias, and a vetted feature matrix
`phase2.py` → `phase2_results/`

> **RESULT (run 2026-09-22): GATE FAILED.** 0 of 96 (regime x target x stop x horizon)
> combinations produce a positive expected net return; every cell is negative, best edge
> −2.8pp vs breakeven. Only 2 of 38 features are stable and none survive FDR on their IC.
> GJR-GARCH wins the volatility contest (QLIKE 1.61), confirming variance is forecastable
> while direction is not. **Phase 3 is not authorised on the current strategy definition.**
> See "Where this leaves the project" at the end of this document.

Phase 1 almost always shows the same thing: **volatility is far more predictable than
direction.** Phase 2 therefore models the variance first.

- **Volatility layer** — GJR-GARCH with skew-t innovations (captures the leverage effect), HAR-RV
  on range-based realised vol, EWMA. Output: σ̂(t+1), which sets barrier widths and position size.
- **Regime layer** — Gaussian and Student-t HMM (2–4 states), Markov-switching AR, Bayesian
  online change-point detection, CUSUM structural breaks, and a volatility/trend cluster labelling.
  *Fitted on a rolling basis only* — a regime model fit on the full sample and applied
  historically is the most common silent look-ahead in this kind of work.
- **Trend layer** — Kalman local-level-and-slope (gives a trend estimate *and* its uncertainty),
  SSA, DMD/Koopman, wavelet decomposition.
- **Bias layer** — RELIANCE is oil- and index-linked. NIFTY 50, NIFTY Energy, Brent, USDINR,
  India VIX; rolling beta and the idiosyncratic residual. Much of what looks like a
  RELIANCE signal is a market signal, and the residual is where the stock-specific edge lives.
- **Feature engineering** — FFD price, microstructure proxies (Amihud, Roll spread, Kyle λ),
  volume/order-flow, momentum/mean-reversion, path signatures, entropy, calendar.
- **Vetting** — every feature passes a leakage test (shift-invariance and a shuffled-target
  control), a stability test (rolling IC, sign persistence), and clustered feature importance
  (MDA with clustering, since correlated features individually look useless).

**Gate to Phase 3:** features with stable out-of-sample IC and no leakage. Anything that only
works in one sub-period is dropped, not tuned.

---

## Phase 3 — The model ladder, gated by evidence
`phase3.py` → `phase3_results/`

> **RESULT (run 2026-09-23): GATE CLOSED.** Rungs 0–3 + meta-labelling run inside
> Combinatorial Purged CV on the close-entry specification. Best configuration
> (L2 logistic, 19.9% participation) shows +0.334% net per trade — but its t-statistic
> falls from 3.72 to **1.83** once corrected for label overlap (mean uniqueness 0.216,
> so 1,050 trades ≈ 230 independent observations), only **2 of 4** chronological
> quarters are positive, and its deflated Sharpe probability is **0.03**. Meta-labelling
> at threshold 0.60 reaches +0.861% but on 55 trades, t_eff=1.20.
> **Rungs 4–7 (ANN/CNN/LSTM/GRU/AE-LSTM/AE-GRU/Transformer) are NOT run.**

Models are attempted **in this order**, and each rung must beat the previous one on purged
out-of-sample CPCV, on deflated Sharpe, and on PBO. This is your own research hierarchy, applied
literally.

| Rung | Model | Why you would climb here |
|---|---|---|
| 1 | Logistic / ridge on FFD + regime dummies | The honest baseline. Often not beaten. |
| 2 | GJR-GARCH-in-mean, Markov-switching regression | Econometric structure, few parameters |
| 3 | **LightGBM / XGBoost** with monotonic constraints | Tabular, non-linear, ~1,500 effective samples — *this is the rung most likely to win* |
| 4 | ANN / residual MLP | Only if 3 shows non-linearity GBM can't express |
| 5 | 1D-CNN, dilated/causal TCN, **LSTM, GRU, BiLSTM**, CNN-LSTM, CNN-GRU | Sequence structure |
| 6 | **AE-LSTM, AE-GRU** (denoising autoencoder → recurrent head), VAE latents | Compress to a low-dim latent first — the right way to use deep nets on a small sample |
| 7 | Temporal Transformer, cross-asset attention, Neural SDE/ODE, state-space (Mamba-style) | Only with a demonstrated gain |

**On the deep models you asked for, straight:** LSTM/GRU/CNN/AE-LSTM/AE-GRU are all in the
pipeline and will be fit and measured. But with ~1,300–1,700 effective independent observations
and a signal-to-noise ratio where a genuinely good daily directional model reaches **53–56%**
accuracy, a sequence network has far more capacity than the data can constrain. The published
papers reporting 65%+ on daily Indian equities almost universally have look-ahead through
unpurged CV, scaling fit on the full sample, or a non-tradable target. Expect the GBM at rung 3
to win, expect the autoencoder-compressed recurrent models at rung 6 to be the most competitive
deep variant, and let the gates decide rather than the preference. If rung 5 or 6 does win on
CPCV with a deflated Sharpe that holds up, that is a real finding and we take it.

Essential details:
- **Cost-aware custom loss.** Not plain BCE. The objective is expected net profit per trade with
  a turnover penalty, so the model is punished for marginal trades that costs will kill.
- **Meta-labelling.** A primary model decides *direction*; a secondary model decides *whether to
  take the trade*. This is usually where the real improvement in a buy-only strategy comes from —
  it raises precision and cuts turnover, which attacks the STT constraint directly.
- **Calibration.** Isotonic / Platt / temperature scaling, plus reliability diagrams. A model
  saying P=0.73 must be right 73% of the time or position sizing is built on sand.
- **Uncertainty.** Conformal prediction and deep ensembles → interval width feeds position size.
- **Sample weights** by label uniqueness and by return magnitude.

**Gate to Phase 4:** out-of-sample precision above the breakeven hit rate from Phase 1, with a
deflated Sharpe that accounts for every configuration tried, and PBO below ~0.5.

---

## Phase 4 — Strategy, sizing, execution, backtest
`phase4.py` → `phase4_results/`

- **Regime-conditional policy.** Different regimes get different playbooks: trend-continuation
  entries in low-vol uptrends, pullback entries in high-vol uptrends, **no trade** in the regimes
  where Phase 1/2 show a negative edge. Choosing to sit out is most of the value.
- **Barriers** scaled by σ̂(t+1) from Phase 2, not fixed rupees — ₹15 in a calm regime and ₹15 in
  a panic are entirely different bets.
- **Position sizing** — fractional Kelly (capped, typically ≤0.25×), volatility targeting, and
  scaling by conformal interval width. Capped by a per-trade risk limit.
- **Full cost & impact model** — statutory charges, spread, square-root market impact, and a
  capacity curve answering "at what capital does this edge disappear?"
- **Backtest** — walk-forward plus CPCV producing many paths, not one equity curve.
- **The benchmark is buy-and-hold RELIANCE, not zero.** A long-only strategy in a stock that
  drifts upward will show positive returns from the risk premium alone. Alpha is what is left
  after that, and after costs.

**Gate to Phase 5:** beats buy-and-hold on risk-adjusted terms, net of all costs, across regimes.

---

## Phase 5 — Robustness, risk, and deployment
`phase5.py` → `phase5_results/`

- White's Reality Check and Hansen's SPA for data-snooping across everything tried.
- Stationary and block bootstrap of the trade sequence → drawdown distribution, not a point estimate.
- EVT (POT / generalised Pareto) on the tail; CVaR and max-drawdown limits.
- Parameter sensitivity surfaces — an edge that only exists at one parameter setting is an artifact.
- Regime stress tests: 2008, 2013 taper, 2020 COVID, 2023 demerger.
- Drift and degradation monitoring, with predefined kill switches.
- Kite Connect wiring, paper-trading harness, logging, reconciliation.

**Gate to live capital:** paper-trades in line with backtested distribution for a defined period.

---

## Folder contract

```
RELIANCE_BuySide/
├── PIPELINE.md
├── phase1.py → phase1_results/{data,tables,figures}/ + PHASE1_REPORT.md + phase1_summary.json
├── phase2.py → phase2_results/
├── phase3.py → phase3_results/
├── phase4.py → phase4_results/
└── phase5.py → phase5_results/
```

Each phase reads the prior phase's `*_results/data/` and writes its own. Phases 2–5 import the
validation machinery from `phase1.py` (`PurgedKFold`, `CombinatorialPurgedCV`,
`average_uniqueness`, `deflated_sharpe_ratio`, `probability_backtest_overfitting`,
`zerodha_cnc_costs`) so the cost model and the CV scheme are defined exactly once.

---

## Running Phase 1

```bash
pip install yfinance pandas numpy scipy statsmodels matplotlib tabulate
cd a_daily_swing
python phase1.py --refresh
```

Takes a few minutes (the surrogate and GARCH calibrations dominate). Read
`phase1_results/PHASE1_REPORT.md` first, then the verdict block at the end of the console output.

**What to look at, in order:** the breakeven hit rate in §1, the test-calibration table in §4b,
the `edge_vs_breakeven_pp` column in §6, and the `bh_significant` column in §7 — *not* the t-stats.

A likely Phase 1 outcome is that no unconditional barrier configuration clears costs. That is
the expected and healthy result. It means the edge, if there is one, is conditional — which is
precisely what Phases 2 and 3 are built to find.


---

## Where this leaves the project (post-Phase-2)

Phases 1 and 2 did their job: they falsified the strategy as specified, cheaply, before any
model was fit.

**What is solid.** Volatility is forecastable (GJR-GARCH beats EWMA/HAR on QLIKE; leverage
term γ=0.050 > α=0.016; persistence 0.973). The 3-state HMM finds an economically sensible
structure including a persistent calm-uptrend state. Data is clean and the validation
machinery works.

**What failed.** Direction is not forecastable at the daily scale, and stop-based long swings
in RELIANCE lose money in every regime and every barrier geometry tested, by roughly the
friction. Two independent routes reach the same place: the Phase 1 permutation test and the
Phase 2 conditional gate.

**The benchmark comparison that settles it.** Buy-and-hold RELIANCE returned 18.7% CAGR
(Sharpe 0.60) over the sample. Every stop-based swing configuration returned less than zero
per trade. Stops truncate the upside and realise the downside; on an asset whose edge is a
slow upward drift, that is subtractive before costs and badly so after them.

### The close-entry redirect: tested, and it is not enough

Phase 1 found the overnight gap earns +37.7%/yr while the cash session earns −20.5%/yr,
so entering at the close rather than the open should help. It does, by exactly the
predicted amount — **8 to 13 bps per trade across every barrier configuration** — and
`entry="close"` is now the supported option in `phase1.py`. But the best close-entry cell
is still **−0.025%, t = −0.63**. Free improvement, insufficient edge.

Two further findings close this line off:
- **Direct overnight capture is dead on arrival**: +15.0 bps gross per day against 28.0 bps
  round-trip friction = −13 bps/day.
- **The effect has decayed.** By era the overnight return is +58.7 / +31.8 / +37.5 / +38.5
  %/yr (t = 5.5, 5.8, 8.0, 4.9) for 2005–2024, then **+9.0%/yr with t = 1.3 for 2024–2027**.
  It is not significant in the most recent period, which is the only one that matters.

It is not a timestamp artifact: only 0.09% of gaps are exactly zero and gap autocorrelation
is +0.007.

### The original redirect note (superseded by the test above)

Phase 1 found that the overnight gap earns **+37.7%/yr (t=11.0)** while the cash session earns
**−20.5%/yr (t=−3.2)**. `overnight_ret` is also one of only two features surviving the Phase 2
stability audit (IC 0.032, t=4.74, sign-consistent across every era).

Every backtest so far **enters at the open**, which starts each holding period against the
negative component. A close-entry strategy holding the overnight gap is a structurally
different bet that the evidence actively points toward, and it has a far smaller cost problem
because it needs no stop inside intraday noise.

Before building it, test the obvious objection: the overnight/intraday split may be an
artifact of how the vendor timestamps the open, and gap-capture strategies are notoriously
hard to execute. That test is cheap and comes first.

### Options, ranked

1. **Re-specify to close-entry / overnight-hold** and re-run Phases 1–2 against it. Cheapest,
   and the data points here.
2. **Attack the cost constraint.** Friction is 0.28% round trip against a 1.2% target, with
   STT ~0.2% of it. Longer holds amortise it; MTF changes the arithmetic.
3. **Drop the stop**, use time-based exits and position sizing for risk instead. Stops are
   what make this configuration lose.
4. **Change instrument or timeframe.** Index options or a higher-frequency book have different
   cost and signal structure.

### What would NOT help

Fitting LSTM/GRU/CNN/AE-LSTM to the current specification. A classifier can only reweight the
conditional cells that Phase 2 enumerated, and all 96 are negative. No architecture creates an
edge that the conditional base rates do not contain. This is the Phase 1/2 gate doing exactly
what it was built to do — and it cost two scripts instead of two months.

---

# BRANCH: Cross-Sectional NSE (`phase1_xs.py`)

The single-name track is closed. This branch re-poses the problem as **ranking stocks against
each other**, which fixes the two structural defects that killed it: ~50x more observations,
and market-wide moves cancel inside the ranking so you measure relative strength rather than
market direction.

**Validated in both directions before use.** On a synthetic panel with a planted 12-1 momentum
effect it recovers exactly that feature (29/96 IC pairs survive FDR, beta-adjusted alpha
+9.1%/yr, t=3.37 > critical 2.99 → GATE OPEN). On a synthetic panel with *no* signal it reports
0/96 surviving FDR and closes the gate. Building that null test caught two real bugs:

1. **Raw excess return is not alpha.** A long-only top-bucket portfolio sorted on anything
   beta-like beats an equal-weight benchmark in a rising market purely through market exposure.
   On the null panel, sorting on trailing beta produced "+6.0%/yr excess, t=2.18" from data
   containing no signal at all. The portfolio is now regressed on the benchmark and only the
   intercept counts.
2. **No multiple-testing control on portfolio selection.** Taking the max of 18
   (feature × holding-period) configurations and testing at t>2 fires on noise. The gate now
   uses a Bonferroni-corrected critical t (~3.0) and additionally requires the feature's IC to
   survive FDR in **both** the full history and the recent window.

**Survivorship bias is the live risk.** The ticker list is current NIFTY constituents, so names
that left the index are absent and full-history alpha is biased upward. The script measures the
exposure, re-runs everything on a recent window, and refuses to open the gate on full-history
numbers alone. Pass `--constituents` with point-in-time membership to remove the problem.

**Also corrected here:** IC t-stats use Newey-West, because overlapping forward-return windows
inflate the naive t-stat by roughly √h. On the signal panel the naive t was 25.8 against a
Newey-West t of 9.3 — the same class of error as the label-overlap inflation that made the
single-name Phase 3 result look real.

```
python phase1_xs.py --refresh                 # NIFTY 50, full history
python phase1_xs.py --universe nifty100
```

Gate to Phase 2-XS: positive beta-adjusted alpha at the Bonferroni threshold, with an IC
surviving FDR in both windows, net of turnover costs.
