# RELIANCE — Three Independent Attempts on One Stock, Three Different Failures

Three separate systematic research programmes on **RELIANCE (NSE)**, at three
different frequencies, built months apart. None produced a tradable edge, and each
died for a **different, well-identified reason**.

Taken together they are a case study in why a single stock is a hard place to look,
and in how the binding constraint changes with holding period.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Daily swing](https://img.shields.io/badge/daily%20swing-GATE%20CLOSED-critical.svg)](#a--daily-swing-the-gate-is-closed)
[![Intraday](https://img.shields.io/badge/intraday%205m-t%20%3D%200.85-critical.svg)](#b--intraday-5-minute-a-null-result-with-a-data-bug-attached)
[![Microstructure](https://img.shields.io/badge/LFT-15%20days%2C%20inconclusive-orange.svg)](#c--microstructure-lft-the-sample-is-15-days)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

| | Frequency | Hold | What killed it |
|---|---|---|---|
| **A** `a_daily_swing` | Daily | ≤15 days | **Costs.** 0.280% round trip (87% STT) against a 3.0% target |
| **B** `b_intraday_5m` | 5-minute | Intraday | **No signal.** Best rule t = 0.85; five seeds of the same model bracket the placebos |
| **C** `c_microstructure_lft` | Level-5 depth, 1s | ~20 seconds | **No sample.** 15 trading days total |

---

## A — Daily swing: the gate is closed

`a_daily_swing/` — long-only entries at the close, +3% / −3% barriers, 15-day
horizon, Zerodha costs, Combinatorial Purged CV with embargo and
uniqueness-weighted samples.

4,660 labelled rows reduce to an **effective sample of 995** once label uniqueness
(mean 0.214) is accounted for — overlapping 15-day barriers are not independent
observations, and the code says so rather than quoting 4,660.

| Model rung | Trades | Participation | **Mean net %** | Hit % | t-stat | **Deflated Sharpe** |
|---|---:|---:|---:|---:|---:|---:|
| rung 0 — always trade | 4,660 | 100% | **−0.1006** | 52.79 | −1.07 | 0.0005 |
| rung 1 — logistic L2 | 739 | 15.9% | **+0.2088** | 57.92 | 0.96 | **0.5053** |
| rung 2 — elastic net | 259 | 5.6% | −0.2832 | 49.42 | −0.79 | 0.0863 |
| rung 3 — GBM | 672 | 14.4% | −0.1958 | 51.19 | −0.83 | 0.0434 |
| meta-GBM @ 0.50 / 0.55 / 0.60 / 0.65 | 1,670 / 793 / 228 / 105 | — | all negative | ~52 | all < 0 | 0.017 – 0.290 |

The only positive rung is a plain **logistic regression**, at t = 0.96 and a
deflated Sharpe of 0.51 against a 0.95 bar. Breakeven hit rate is **54.67%**.

> **THE GATE: CLOSED.** No configuration is profitable out-of-sample after costs
> with t > 2 and a deflated Sharpe above 0.95.
>
> This is the **fourth independent test** to reach the same conclusion, after the
> Phase 1 permutation test, the Phase 1 barrier grid and the Phase 2 regime gate.

### Refusing to run the deep-learning rungs, and saying why

The ladder was designed to run through ANN, CNN/TCN, LSTM, GRU, BiLSTM, AE-LSTM,
AE-GRU, Transformer and Neural SDE. **It stopped and did not run them:**

> The tabular rungs above already had access to every vetted feature and failed to
> find a profitable subset. A sequence model does not add information; **it adds
> capacity, and with an effective sample of ~995 observations that capacity fits
> noise.** Any apparent improvement would be selection across architectures, which
> is exactly what the deflated Sharpe above is built to expose.

That is the single most valuable paragraph in this repository. Nine more model
families would have produced a better-looking number and no more evidence.

### The constraint is economic, not architectural

- Friction is **0.280% round trip, ~87% of it STT**, against a 3.0% target.
- **Buy-and-hold RELIANCE returned ~18.7% CAGR at Sharpe 0.60** over this sample.
  Any swing strategy has to beat *that*, not zero — a benchmark most single-stock
  research quietly omits.
- The overnight/intraday split is real (**+37.7% vs −20.5%** annualised) but has
  decayed to insignificance since 2024 (t = 1.3), and capturing it directly costs
  **28 bps against a 15 bps gross gain**.

The recommendation it makes is to move to options, a higher-frequency book, or a
cross-sectional basket — all of which have materially different cost structures.

---

## B — Intraday 5-minute: a null result, with a data bug attached

`b_intraday_5m/` — gap-fade and close-momentum rules on executable 5-minute prices,
plus a **pre-registered** deep model chosen before the out-of-sample window.

### The data-integrity finding comes first, because it invalidates other work

<p align="center"><img src="figures/price_integrity_daily_vs_5m.png" width="760" alt="Distribution of absolute differences in basis points between the daily OHLC file and the 5-minute stream for RELIANCE"></p>

Comparing the daily OHLC file against the 5-minute stream for the same sessions:

| | Median absolute difference | Share exactly equal |
|---|---:|---:|
| Open | **16.9 bp** | **1.35%** |
| Close | **7.9 bp** | **4.04%** |

The daily file and the executable intraday stream **disagree on the open by about
17 basis points at the median, and agree exactly on barely 1% of sessions.**

Any intraday rule validated on daily bars is being validated against prices that
could not have been traded. On a strategy whose entire gross edge is measured in
tens of basis points, that is not a rounding error — it is the result.

### The pre-registered model, and the honest outcome

The architecture family was fixed **before** the out-of-sample window, by validation
IC in an earlier phase: `cnnlstm` (IC 0.1553), ahead of `aelstm` (0.1175),
`transformer` (0.0766), `tcn` (0.0719), `gru` (0.0362), `lstm` (0.0330).

Pre-registered rule: short-only, ensemble score above the past-blocks 0.9 quantile,
stop 0.35 × daily ATR, target 3.0 R.

| | Value |
|---|---:|
| Trades | 129 |
| Win rate | 49.6% |
| Average R | +0.0736 |
| **t-statistic** | **0.850** |
| Bootstrap 95% CI on mean R | **[−0.0898, +0.2449]** |
| P(mean R > 0) | 0.809 |
| Exits at end of day | **69.0%** |
| Exits at target | **1.55%** |

A 3.0 R target that is reached 1.55% of the time is not a target; 69% of trades
simply run out of day. And the confidence interval contains zero comfortably.

### The seed and placebo test that settles it

<p align="center"><img src="figures/intraday_strategy_robustness.png" width="900" alt="Robustness of the intraday strategy across random seeds and placebo signals"></p>

The same architecture trained on five different seeds, against two placebo nets:

| Signal | Rank IC |
|---|---:|
| seed 11 | **+0.0454** |
| seed 22 | **−0.0253** |
| seed 33 | +0.0040 |
| seed 44 | +0.0226 |
| seed 55 | +0.0309 |
| ensemble | +0.0231 |
| **placebo 101** | **−0.0634** |
| **placebo 202** | −0.0337 |

Five seeds of the *same model on the same data* produce rank ICs from −0.025 to
+0.045 — a range that **overlaps the placebos**. Whatever the model is finding is
not stable across initialisation, which is the definition of fitting noise.

A Monte Carlo projection is still reported (median 1-year +9.2%, 5th percentile
−8.0%, P(loss) 19.1%) — and labelled for what it is: a projection from trades whose
own t-statistic is 0.85.

---

## C — Microstructure LFT: the sample is 15 days

`c_microstructure_lft/` — six phases on **level-5 order-book depth at 1-second
resolution**: cleaning and splits, microstructure features, triple-barrier labels,
a model with 126 final features, signals, and an event-driven backtest.

| Split | Days | Trades | P&L | Win % | Profit factor | Sharpe (ann) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 8 | 183 | ₹4,299 | 58.5 | 2.31 | 0.371 |
| Test | 4 | 96 | ₹2,043 | 55.2 | 2.71 | 0.811 |
| Validation | 3 | 73 | ₹2,525 | 63.0 | 2.44 | 0.857 |
| **Overall** | **15** | **352** | **₹8,867** | 58.5 | 2.42 | **0.592** |

Average holding time **19.6 seconds**, 23.5 trades per day, **99.1% passive fills**,
cross-validated directional accuracy 0.632.

Profitable in all three splits — and **15 trading days is not a sample.** The
clearest evidence of that is in the output itself: the reported annualised Sortino
ratios are **25,935,707**, which happens when the downside deviation in the window
is very nearly zero. A number like that is not a performance metric, it is a flag
that the sample contains almost no adverse observations.

This project is **inconclusive rather than negative**. It is the only one of the
three whose question remains genuinely open, and the honest next step is more days,
not more model.

---

## Reproduce

```bash
git clone https://github.com/masa12012004/reliance-strategy-experiments.git
cd reliance-strategy-experiments
pip install -r requirements.txt

cd a_daily_swing      && python phase1.py && python phase2.py && python phase3.py
cd ../b_intraday_5m   && python phase1.py && python phase2.py && python phase3.py
cd ../c_microstructure_lft && python phase1_ingest.py && ... && python phase6_backtest.py
```

**Data is not redistributed.** A requires daily OHLCV plus a Nifty-200 panel for
cross-sectional context; B requires 5-minute bars; C requires authorised
one-second level-5 depth snapshots named `reliance_depth_YYYYMMDD_HHMMSS.csv` whose
42-column layout is documented in `c_microstructure_lft/phase1_ingest.py`.

`fetch_reliance_orderbook.py` is an optional broker-connected collector that reads
ICICI credentials from environment variables. It was not run for this publication,
and no `.env`, session file or token is included.

[`docs/DAILY_SWING_PIPELINE.md`](docs/DAILY_SWING_PIPELINE.md) documents project A
phase by phase.

---

## What the three together actually show

**The binding constraint moves with holding period.** At daily frequency the
problem is cost — a 28 bp toll against a 15 bp gross gain, where no model can help.
At 5-minute frequency the cost problem recedes and the problem becomes signal
stability — five seeds of one model bracket a placebo. At sub-minute frequency with
real depth data a signal does appear, and the problem becomes sample size.

**None of the three failures would have been visible from a Sharpe ratio.** They
were found by a deflated Sharpe over a declared trial count, a seed-and-placebo
test, and a look at how many days were actually in the window.

### What I would check first, as a reviewer

**(a)** Project C with 60+ days rather than 15 — it is the only open question here,
and the Sortino tell suggests the current window is unrepresentative rather than
merely short. **(b)** Whether project A's 0.280% friction estimate matches realised
Zerodha fills, since the entire conclusion rests on a cost number taken from a
schedule. **(c)** Whether project B's daily-vs-5m price discrepancy also affects
projects that *were* validated on daily bars elsewhere in this author's portfolio —
the finding may generalise beyond this repository.

---

## Repository layout

```
.
├── a_daily_swing/              daily long-only swing, model ladder, GATE CLOSED
│   ├── phase1.py … phase3.py
│   └── phase1_xs.py, phase2_xs.py     cross-sectional Nifty-200 variant
├── b_intraday_5m/              gap fade, close momentum, pre-registered cnnlstm
│   └── phase1.py … phase3.py
├── c_microstructure_lft/       level-5 depth, 6 phases, ~20-second holds
│   ├── phase1_ingest.py … phase6_backtest.py
│   └── fetch_reliance_orderbook.py    optional ICICI collector (not run)
├── docs/DAILY_SWING_PIPELINE.md
├── results/{a_daily_swing,b_intraday_5m,c_microstructure_lft}/
└── figures/
```

## References

López de Prado — triple-barrier labelling, label uniqueness, combinatorially purged
cross-validation, deflated Sharpe. The effective-sample correction in project A
(995 from 4,660) comes directly from the uniqueness weighting.

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice.** Projects A and B conclude with no tradable edge; project
C is inconclusive on 15 days of data. No live trading result is claimed.
