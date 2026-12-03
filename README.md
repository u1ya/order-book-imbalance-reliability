# Order Book Imbalance and Short-Horizon Forecast Reliability

Does order book imbalance help predict the next change in the mid-price, and do forecast probabilities remain reliable under different liquidity conditions?

This reproducible pilot studies **AAPL and INTC on 21 June 2012**, using the official free LOBSTER samples with five book levels. It compares simple baselines and logistic regressions, then examines probability calibration, liquidity regimes, and later time blocks.

**Finding:** adding imbalance improves test log loss for both stocks on this historical day. The improvement is small for AAPL and larger for INTC. Calibration does not improve every liquidity regime, so predictive information and reliable confidence need separate evaluation. These results describe one day; they do not establish performance on contemporary markets.

**Read first:** [Research note](docs/RESEARCH_NOTE.md) · [Experiment protocol](docs/PROTOCOL_EN.md) · [Russian guide](docs/GUIDE_RU.md) · [Русская версия](README.ru.md)

## Experiment

The target is the direction of the mid-price change after **10, 50, or 100 original file events**: down, unchanged, or up. The primary horizon is 50 events. Event horizons are measured separately in seconds; they are not fixed clock-time horizons.

The main comparison holds spread, total depth, and recent price changes constant, then adds best-level and five-level queue imbalance:

$$I_t = \frac{V_t^{bid}-V_t^{ask}}{V_t^{bid}+V_t^{ask}}.$$

Each stock has its own model. Both stocks use the same chronological boundaries in exchange-local time:

| Partition | Time | Role |
| --- | --- | --- |
| Train | 09:30–12:45 | Fit preprocessing, coefficients, class frequencies, liquidity cutoffs |
| Validation | 12:45–13:43:30 | Select regularization |
| Calibration | 13:43:30–14:42 | Fit a single temperature for the full model |
| Test | 14:42–16:00 | Evaluate frozen models and five consecutive time blocks |

Only observations whose complete information window `[i − 50, i + 100]` belongs to one partition are retained. Horizons use the original row indices, including repeated timestamps and unchanged book states. No random train/test split or full-day normalization is used.

## Main results

Test performance at **50 events**. Lower log loss is better. Accuracy alone is misleading for INTC, where **84.95% of test targets are unchanged**.

| Model | AAPL accuracy | AAPL log loss | INTC accuracy | INTC log loss |
| --- | ---: | ---: | ---: | ---: |
| Training class frequencies | 50.41% | 0.8918 | 84.95% | 0.5475 |
| Sign of best-level imbalance | 43.14% | — | 13.14% | — |
| Logistic regression with imbalance only | 50.25% | 0.8904 | 85.19% | 0.4558 |
| Logistic regression with controls | 54.08% | 0.8831 | 84.95% | 0.5011 |
| Controls and imbalance | **54.71%** | **0.8808** | 85.01% | **0.4023** |
| Full model after calibration | 54.71% | 0.8805 | 85.01% | 0.4029 |

The full model improves log loss over the controls in four of five AAPL test blocks and all five INTC blocks. The comparisons are descriptive: neighboring events are dependent, and no significance claim is made. [All metrics](reports/metrics.csv), including macro F1, class recall, Brier score, and ECE, are available as CSV.

## Reliability and liquidity

![Forecast confidence versus observed accuracy](reports/reliability.png)

The diagonal represents perfect top-label calibration. Counts below each panel show how many events fall into each confidence bin; these are not independent sample sizes. Temperature scaling preserves the predicted class, so it does not change accuracy.

![Log loss across spread and depth regimes](reports/liquidity.png)

Liquidity cutoffs come exclusively from training data. For INTC at spreads above $0.01, calibration increases the full model's log loss from **0.7994 to 0.8565**. The lowest training-depth group has no INTC test observations, preventing a complete three-group depth comparison. See [liquidity results](reports/liquidity.csv) for counts, class shares, and cutoffs.

![Log loss in consecutive test time blocks](reports/time_blocks.png)

## Reproduce

Tested with Python 3.12. The committed reports can be reviewed without downloading data. A full run requires installing dependencies and downloading two official sample archives.

```bash
git clone https://github.com/u1ya/order-book-imbalance-reliability.git
cd order-book-imbalance-reliability
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in PowerShell. Alternatively, invoke its Python executable directly.

```bash
python -m pip install -r requirements-lock.txt
python scripts/download_samples.py
python -m pytest -q tests
python src/pilot.py
python scripts/audit_results.py
```

`requirements-lock.txt` pins the six primary packages used for the recorded run; transitive dependencies are resolved by pip. `requirements.txt` provides broader version ranges. Running the pipeline overwrites `reports/`; preserve a copy before changing the experiment.

The audit reconstructs saved probabilities from fitted coefficients and checks input hashes, original indices, targets, and training-only scaler statistics. The original run passed five unit tests and the probability reconstruction audit. Raw data and row-level predictions are generated locally and excluded from Git.

## Repository map

| Path | Contents |
| --- | --- |
| [`docs/RESEARCH_NOTE.md`](docs/RESEARCH_NOTE.md) | Concise question, methods, findings, and limitations |
| [`docs/PROTOCOL_EN.md`](docs/PROTOCOL_EN.md) | English explanation of the frozen experiment |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | Original protocol, retained for its recorded hash |
| [`config.json`](config.json) | Fixed horizons, time boundaries, and tuning grid |
| [`src/pilot.py`](src/pilot.py) | Data checks, features, splits, models, metrics, and figures |
| [`tests/test_leakage.py`](tests/test_leakage.py) | Tests of causality, boundaries, event indexing, and format semantics |
| [`reports/`](reports/) | Aggregate metrics, plots, and fitted-model manifest |
| [`data/sources.json`](data/sources.json) | Official archive URLs and SHA-256 hashes |

The manifest records the executed source hash and fitted parameters. The source used for the initial run is preserved in `reports/pilot_at_fit.py`; the subsequent plotting-only change moves confidence-bin counts into a readable table. Model probabilities and metrics are unchanged.

## Scope and next experiment

This is a research pilot on two stocks from one historical day and one venue. Overlapping targets and dependent events preclude treating row counts as independent observations. Spread and displayed depth are incomplete liquidity measures; observed associations do not establish causality. Mid-price prediction does not account for executable prices, fees, queue position, latency, or trading impact.

The next experiment is to freeze this procedure and evaluate additional trading days, report day-level variation and paired block-bootstrap sensitivity, and compare event horizons with fixed-second horizons.

## Data and references

- [LOBSTER official samples](https://php.lobsterdata.com/info/DataSamples.php), [output format](https://php.lobsterdata.com/info/DataStructure.php), and [FAQ](https://php.lobsterdata.com/info/help_faq_general.php). The repository provides download instructions rather than redistributing market-data files.
- [Gould and Bonart — Queue Imbalance as a One-Tick-Ahead Price Predictor in a Limit Order Book](https://arxiv.org/abs/1512.03492). Closest reference for queue imbalance; its next-movement target differs from this project's fixed-event target.
- [Cont, Kukanov and Stoikov — The Price Impact of Order Book Events](https://arxiv.org/abs/1011.6402). Motivation for considering order flow and depth; queue imbalance and order flow imbalance are distinct.
- [Guo et al. — On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). A methodological reference for temperature scaling; its empirical findings do not establish calibration performance for financial data.
