# Experiment protocol

This is an English account of the [original protocol](PROTOCOL.md), which was recorded on 2 December 2026 before model fitting and inspection of test metrics. The original file and its recorded hash are retained. This translation does not introduce new model choices.

## Question and target

Does queue imbalance improve short-horizon mid-price forecasts beyond spread, total displayed depth, and recent price changes? Do forecast probabilities remain reliable across liquidity conditions and later time blocks?

Use the official five-level LOBSTER samples for AAPL and INTC on 21 June 2012. Fit each stock separately. The unit of event time is one original message-file row at the selected book depth, not an economic trade or every NASDAQ message.

Observe features after event i. Define the target as the sign of mid-price[i+h] minus mid-price[i], preserving three classes: 0 down, 1 unchanged, 2 up. Compute the sign using integer doubled mid-prices, without rounding. The primary horizon is h=50; h=10 and h=100 are supplementary checks.

## Data checks

Require aligned N×6 message and N×20 book files, no missing values, nondecreasing timestamps, integer prices and volumes, known event codes, and valid resting-order directions. Preserve repeated timestamps and unchanged book states in the original order. Check visible executions at an unchanged best price against the volume reduction when the previous volume exceeds execution size.

Mark rows invalid for dummy levels, nonpositive real prices, negative or zero displayed depth, invalid level ordering, locked/crossed quotes, cross trades, and trading halts. A type-7 message with price −1 or 0 starts/continues a pause; +1 resumes trading, but the marker row remains invalid. Keep ordinary event types 1–5. Reject every information window touching an invalid row; do not delete rows and compress the event axis before computing targets.

Order IDs identify orders rather than participants. Execution direction identifies the resting order side, so a resting ask execution is buyer initiated. See the [official format](https://php.lobsterdata.com/info/DataStructure.php).

## Chronological partitions

Use identical exchange-local boundaries for both stocks:

| Partition | Interval | Purpose |
| --- | --- | --- |
| Train | [09:30, 12:45) | Fit preprocessing, coefficients, class frequencies, liquidity cutoffs |
| Validation | [12:45, 13:43:30) | Select C |
| Calibration | [13:43:30, 14:42) | Fit temperature |
| Test | [14:42, 16:00) | Final evaluation |

Retain i only when the full original-row window [i−50,i+100] is valid and lies inside one partition. Use the same retained indices for all three horizons. Fit StandardScaler on training data only. Do not refit on validation or calibration after selecting parameters.

## Features and models

Controls: spread in dollars, log(1+total best-level depth), log(1+total five-level depth), and past mid-price changes over 10 and 50 original events. Add I1, the bid-minus-ask volume divided by total volume at the best quotes, and I5, the analogous ratio after summing each side over five levels. Separate bid/ask volumes are excluded from controls because jointly they would already encode imbalance.

Compare:

1. Constant training-class probabilities; its argmax is the training-majority classifier.
2. Sign rule: positive I1 predicts up, negative predicts down, zero predicts unchanged. It has no assigned probability scores.
3. Logistic regression using I1 only.
4. Logistic regression using controls only.
5. Logistic regression using controls plus I1 and I5.
6. The same full model after temperature scaling.

Select C separately for each logistic model and horizon from {0.1,1,10}, minimizing validation log loss; choose the first C on a tie. Use equal observation weights, without class rebalancing. Fit a single T in [0.25,4] by minimizing calibration log loss of softmax(log(p)/T), for the full model only. Freeze all choices before test evaluation.

## Evaluation

Primary probability metric: log loss. Also report multiclass Brier score, summing over classes without dividing by three; accuracy; macro F1; recall and prevalence of each class. Compare the uncalibrated full model with controls to assess added predictive information, then examine calibration separately.

For confidence=max(p), use fixed bins with edges {1/3,0.4,0.5,0.6,0.7,0.8,0.9,1}, reporting counts, mean confidence, and observed accuracy. Report coverage and performance for thresholds {0,0.5,0.6,0.7,0.8,0.9}. ECE is descriptive and bin dependent; top-label calibration does not ensure calibration of every class.

Split spread at the training median and total five-level depth at training tertiles. Merge identical depth cutoffs and retain empty groups as empty. Report group counts, class shares, log loss, Brier score, accuracy, and ECE. Flag groups below 200 rows. Do not learn regime-specific models or adjust cutoffs using test data.

Divide test time into five equal consecutive intervals of 15 minutes 36 seconds. Also evaluate original indices satisfying i mod h=0, yielding nonoverlapping target intervals without claiming full independence. Report the 10th, 50th, and 90th percentiles of elapsed seconds for each event horizon.

No confidence intervals or p-values are claimed in this pilot. Neighboring events share information and targets; even nonoverlapping targets can remain dependent. A subsequent experiment should use additional days and paired block-bootstrap sensitivity analysis.

## Interpretation

A lower test log loss establishes an advantage on this record. Persistence across blocks and observed regimes is descriptive evidence, not independent confirmation across dates. Retain unfavorable outcomes, including worse test calibration and empty liquidity groups. Changes motivated by test results require new data for confirmation.

Do not infer participant identities, causality, modern-market performance, or trading profitability from this experiment.
