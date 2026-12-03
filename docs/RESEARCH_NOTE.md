# Order Book Imbalance and Short-Horizon Forecast Reliability

## Research question

Does displayed queue imbalance add information about short-horizon mid-price changes beyond spread, total depth, and recent price movements? Does the reliability of forecast probabilities persist across liquidity conditions?

[Gould and Bonart](https://arxiv.org/abs/1512.03492) provide a close reference for predicting the next mid-price movement from queue imbalance. This pilot instead predicts a fixed-event-horizon outcome, retaining unchanged prices. [Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402) motivate examining depth and order flow, although their order flow imbalance differs from the snapshot imbalance used here. Probability calibration is examined separately from classification accuracy.

## Data and design

The [official LOBSTER samples](https://php.lobsterdata.com/info/DataSamples.php) contain five-level books for AAPL and INTC on 21 June 2012, with 301,587 and 581,030 message rows, respectively. File dimensions match. The implemented checks find no missing values, decreasing timestamps, dummy levels, negative volumes, or locked/crossed books. A restricted consistency check verifies 11,555 AAPL and 27,503 INTC visible executions against volume reductions, with no mismatches. These checks do not establish completeness of the exchange feed.

Features are observed after event i. The target is down, unchanged, or up at i+h, with h=50 primary and h=10/100 supplementary. All horizons refer to original file rows. Fifty events have test median durations of 1.973 seconds for AAPL and 0.443 seconds for INTC.

Common chronological boundaries separate training, validation, calibration, and test at 12:45, 13:43:30, and 14:42 exchange-local time. Complete [i−50,i+100] windows must lie within one partition. Preprocessing is trained only on training data; regularization is selected using validation; a single full-model temperature is fitted on calibration. The retained test sets contain 77,994 AAPL and 148,755 INTC observations.

Controls comprise spread, log total depth at one and five levels, and past mid-price changes over 10 and 50 events. The full logistic regression adds best-level and five-level queue imbalance. Models are fitted separately for each stock and horizon. The [protocol](PROTOCOL_EN.md) specifies all comparisons and cutoffs.

## Findings

At h=50, adding imbalance reduces test log loss from **0.8831 to 0.8808 for AAPL** and from **0.5011 to 0.4023 for INTC**. Corresponding accuracy changes are 54.08% to 54.71% and 84.95% to 85.01%. INTC has 84.95% unchanged targets, making its high aggregate accuracy a weak measure of directional skill. Its full-model macro F1 is 0.3161 versus 0.3062 for controls.

| Model | AAPL log loss | INTC log loss |
| --- | ---: | ---: |
| Training class frequencies | 0.8918 | 0.5475 |
| Imbalance-only logistic regression | 0.8904 | 0.4558 |
| Controls | 0.8831 | 0.5011 |
| Controls plus imbalance | 0.8808 | 0.4023 |
| Full model after calibration | 0.8805 | 0.4029 |

The full model outperforms controls in four of five consecutive AAPL test blocks and all five INTC blocks. Overall full-model log loss is also lower at horizons 10 and 100 for both stocks. These comparisons are descriptive, without a statistical significance claim.

Calibration transfer is uneven. For INTC at spreads above the training median of $0.01, the uncalibrated full model improves log loss over controls from 0.8381 to 0.7994, but temperature scaling increases it to **0.8565**. For AAPL at spreads above $0.18, the full model slightly underperforms controls: 0.8692 versus 0.8673.

A further distribution shift limits the INTC depth comparison: its lowest training-depth group is empty on test, while the middle and highest groups contain 2,109 and 146,646 observations. The cutoffs are preserved rather than recomputed on test.

See the [calibration figure](../reports/reliability.png), [liquidity figure](../reports/liquidity.png), [time-block figure](../reports/time_blocks.png), and [complete metrics](../reports/metrics.csv).

## Interpretation and next experiment

On this record, imbalance adds predictive information, particularly for INTC's probability forecasts. This does not imply uniformly reliable confidence: global calibration can deteriorate within a liquidity regime.

The experiment covers two stocks, one historical day, and one venue. Adjacent observations and overlapping targets are dependent; row counts are not independent sample sizes. No p-values or confidence intervals are claimed. Displayed spread and depth do not fully characterize liquidity, and the results establish neither causality nor profitability after trading costs.

The next experiment should keep the procedure frozen, evaluate additional trading days, examine day-level variation and paired block-bootstrap sensitivity, and compare fixed-second targets with event horizons. The central question is whether the observed information gain and probability reliability transfer to genuinely new market periods.
