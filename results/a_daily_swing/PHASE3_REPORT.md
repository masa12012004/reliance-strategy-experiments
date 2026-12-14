# Phase 3 Report -- Model Ladder (Falsification Test)

Generated 2026-09-23 18:28 | entry at **close** | barriers +3.0% / -3.0% / 15d | friction 0.280% | breakeven 54.67%

Labelled rows 4660 | effective sample **995** (mean label uniqueness 0.214) | features 56


## 1. The ladder

`mean_net_pct` is out-of-sample, after Zerodha costs, inside Combinatorial Purged CV with embargo and uniqueness-weighted samples. Everything else is diagnostics.

| model              |   n_trades |   n_effective |   participation_pct |   mean_net_pct |   hit_rate_pct |   t_stat_naive |   t_stat |   n_positive_quarters |   worst_quarter_net_pct |      pbo |
|:-------------------|-----------:|--------------:|--------------------:|---------------:|---------------:|---------------:|---------:|----------------------:|------------------------:|---------:|
| rung0_always_trade |       4660 |      995.4261 |            100.0000 |        -0.1006 |        52.7897 |        -2.3227 |  -1.0735 |                     2 |                 -0.4839 | nan      |
| rung1_logistic_l2  |        739 |      181.6496 |             15.8584 |         0.2088 |        57.9161 |         1.9356 |   0.9596 |                     3 |                 -0.0543 |   0.4429 |
| rung2_elasticnet   |        259 |       69.1933 |              5.5579 |        -0.2832 |        49.4208 |        -1.5319 |  -0.7918 |                     1 |                 -1.8319 |   0.4857 |
| rung3_gbm          |        672 |      158.9423 |             14.4206 |        -0.1958 |        51.1905 |        -1.7162 |  -0.8347 |                     1 |                 -0.4912 |   0.4857 |
| meta_gbm_thr0.50   |       1670 |      345.6290 |             35.8369 |        -0.1299 |        52.1557 |        -1.8033 |  -0.8204 |                     1 |                 -0.4614 | nan      |
| meta_gbm_thr0.55   |        793 |      152.4364 |             17.0172 |        -0.0990 |        52.4590 |        -0.9507 |  -0.4168 |                     2 |                 -0.3262 | nan      |
| meta_gbm_thr0.60   |        228 |       56.4571 |              4.8927 |        -0.1524 |        52.1930 |        -0.7690 |  -0.3827 |                     1 |                 -0.3326 | nan      |
| meta_gbm_thr0.65   |        105 |       29.6219 |              2.2532 |        -0.1026 |        53.3333 |        -0.3508 |  -0.1863 |                     2 |                 -0.6020 | nan      |

## 2. Deflated Sharpe

8 configurations were evaluated. The deflated Sharpe gives the probability that the observed Sharpe is real once that search and the non-normality of the returns are accounted for. Below ~0.95 means the result is consistent with luck.

| model              |   sharpe_per_trade |   n_trades |   n_effective |   n_trials |   deflated_sharpe_prob |   mean_net_pct |
|:-------------------|-------------------:|-----------:|--------------:|-----------:|-----------------------:|---------------:|
| rung1_logistic_l2  |             0.0712 |        739 |      181.6496 |          8 |                 0.5053 |         0.2088 |
| meta_gbm_thr0.55   |            -0.0338 |        793 |      152.4364 |          8 |                 0.1007 |        -0.0990 |
| rung0_always_trade |            -0.0340 |       4660 |      995.4261 |          8 |                 0.0005 |        -0.1006 |
| meta_gbm_thr0.65   |            -0.0342 |        105 |       29.6219 |          8 |                 0.2902 |        -0.1026 |
| meta_gbm_thr0.50   |            -0.0441 |       1670 |      345.6290 |          8 |                 0.0170 |        -0.1299 |
| meta_gbm_thr0.60   |            -0.0509 |        228 |       56.4571 |          8 |                 0.1844 |        -0.1524 |
| rung3_gbm          |            -0.0662 |        672 |      158.9423 |          8 |                 0.0434 |        -0.1958 |
| rung2_elasticnet   |            -0.0952 |        259 |       69.1933 |          8 |                 0.0863 |        -0.2832 |

## 3. THE GATE

**CLOSED.** No configuration is profitable out-of-sample after costs with t > 2 and a deflated Sharpe above 0.95.

This is the fourth independent test to reach the same conclusion, after the Phase 1 permutation test, the Phase 1 barrier grid, and the Phase 2 regime gate. Daily RELIANCE long-only swing entries do not contain a retail-tradable edge at this cost structure.

**Rungs 4-7 (ANN, CNN/TCN, LSTM, GRU, BiLSTM, AE-LSTM, AE-GRU, Transformer, Neural SDE) are NOT run, and running them would be a mistake.** The tabular rungs above already had access to every vetted feature and failed to find a profitable subset. A sequence model does not add information; it adds capacity, and with an effective sample of ~995 observations that capacity fits noise. Any apparent improvement would be selection across architectures, which is exactly what the deflated Sharpe above is built to expose.

## 4. Where the remaining options are

The constraint is economic, not architectural:

- Friction is 0.280% round trip, ~87% of it STT, against a target of 3.0%. Cutting cost or extending holding period changes the arithmetic more than any model can.
- Buy-and-hold RELIANCE returned ~18.7% CAGR (Sharpe 0.60) over this sample. Any swing strategy must beat that, not zero.
- The overnight/intraday split is real (+37.7% vs -20.5% annualised) but has decayed to insignificance since 2024 (t=1.3), and capturing it directly costs 28bps against a 15bps gross gain.
- Options, a higher-frequency book, or a cross-sectional basket have materially different cost and signal structure and are where this effort is better spent.