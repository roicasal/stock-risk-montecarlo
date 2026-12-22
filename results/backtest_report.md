# Backtest: Monte Carlo vs. the z·σ baseline

Window: 365 days from 31 Dec 2024. Target: 95% of cycles without a
stockout. Generated with `python -m src.backtest`; the data is synthetic.

## Conclusions

Based on 30 independent histories (section 4), not on the single history in `data/`.

- **Stockouts:** Monte Carlo avoids stockouts by a statistically clear margin for: Whole milk 1L, Craft beer, Printer toner and Industrial filter.
- **95% target:** the confidence interval of the service level lies entirely below target with Monte Carlo for: none; with the baseline for: Whole milk 1L, Craft beer and Industrial filter.
- **Cost:** Monte Carlo is clearly cheaper for: Whole milk 1L and Spare valve; clearly more expensive for: Industrial filter. Elsewhere the difference is within noise.
- **90% calibration:** mean absolute error of 2.6 points with Monte Carlo and 3.3 with the baseline.
- **95% calibration:** mean absolute error of 1.3 points with Monte Carlo and 0.9 with the baseline.
- **The tail that causes stockouts:** actual demand exceeds the upper 95% limit 2.6% of the time with Monte Carlo and 4.3% with the baseline (nominal: 2.5%).

![Achieved service level](plots/service_level.png)

## How it is evaluated

- **Rolling.** Both methods are refitted every 30 days and each policy is applied until the next cutoff.
- **No data leakage.** Only sales before the cutoff are used, and only lead times of orders
  already *received* before the cutoff. The lot size Q also comes from past data only.
- **Fair comparison.** Both methods share Q, demand, lead times and costs. Only the reorder
  point differs.
- **Why 365 days.** Slow movers complete very few cycles in 180 days.
- **Actual lead time.** A simulated order gets the lead time of the next historical order.
- **Initial stock.** The history is replayed with 200 initial levels and averaged, which is
  why stockouts have decimals. These are not 200 independent samples.

### Cost assumptions

| Item | Assumption |
|---|---|
| Holding | mean stock × unit cost × annual holding rate (`products.csv`) |
| Lost sales | unmet units × unit cost × **0.50** (lost margin) |
| Ordering | excluded: Q is the same for both methods and the number of orders is almost identical |
| Not included | customer churn, penalties, machine downtime, expiry |

The **break-even factor** is the cost of each lost unit, as a multiple of unit cost, above
which Monte Carlo becomes cheaper. If a stockout costs you more than that, it pays off.

## 1. Service and stockouts (history in `data/`)

| Product | Cycles | Reorder point (MC / z·σ) | Cycles without stockout (MC / z·σ) | Fill rate (MC / z·σ) | Stockouts (MC / z·σ) | Stockouts avoided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole milk 1L | 23.6 | 192 / 166 | 97.3% / 87.7% | 99.83% / 99.69% | 0.64 / 2.90 | +2.27 |
| Craft beer | 6.0 | 253 / 222 | 95.5% / 89.0% | 99.84% / 99.62% | 0.27 / 0.67 | +0.40 |
| Printer toner | 11.5 | 49 / 44 | 95.8% / 92.6% | 99.11% / 98.81% | 0.48 / 0.85 | +0.37 |
| Industrial filter | 4.7 | 36 / 29 | 84.8% / 75.0% | 97.83% / 95.42% | 0.71 / 1.08 | +0.38 |
| Spare valve | 1.9 | 5 / 5 | 100.0% / 100.0% | 100.00% / 100.00% | 0.00 / 0.00 | +0.00 |

## 2. Total cost (history in `data/`)

| Product | Holding € (MC / z·σ) | Lost sales € (MC / z·σ) | Total € (MC / z·σ) | Saving with MC € | Break-even factor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole milk 1L | 85 / 80 | 9 / 18 | 95 / 97 | +3 | 0.33× |
| Craft beer | 268 / 256 | 9 / 20 | 277 / 277 | +0 | 0.50× |
| Printer toner | 665 / 618 | 183 / 243 | 848 / 861 | +13 | 0.39× |
| Industrial filter | 337 / 296 | 83 / 175 | 420 / 471 | +51 | 0.22× |
| Spare valve | 431 / 431 | 0 / 0 | 431 / 431 | +0 | always |

![Total cost](plots/total_cost.png)

## 3. Interval calibration (history in `data/`)

Share of days on which actual lead time demand fell inside the interval. Windows of
neighbouring days overlap, so the effective sample is much smaller than 365. The "above"
column (nominal: 2.5%) only counts the misses that can cause stockouts: a normal interval
can offset them with a lower limit that is too low and still appear well covered.

| Product | Independent windows (approx.) | 90% coverage (MC / z·σ) | 95% coverage (MC / z·σ) | Above the 95% limit (MC / z·σ) | Mean 95% width, units (MC / z·σ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole milk 1L | 133 | 91.7% / 95.0% | 95.0% / 97.0% | 2.8% / 3.0% | 117.6 / 124.1 |
| Craft beer | 54 | 91.7% / 93.6% | 96.7% / 96.4% | 1.9% / 3.6% | 226.2 / 235.3 |
| Printer toner | 48 | 95.3% / 95.8% | 96.4% / 97.2% | 2.2% / 2.8% | 45.3 / 47.0 |
| Industrial filter | 24 | 80.3% / 77.5% | 82.0% / 78.4% | 18.0% / 21.6% | 36.9 / 32.0 |
| Spare valve | 10 | 97.9% / 94.4% | 97.9% / 94.4% | 2.1% / 5.6% | 5.4 / 4.6 |

![Fan chart](plots/lead_time_demand_fan.png)

## 4. Robustness: 30 independent histories

A single history contains too few stockouts to tell skill from luck. Here the full backtest
is repeated on 30 histories from the same generator (refitting every 90 days with
2,000 paths). Brackets show 95% intervals from a bootstrap of histories.

| Product | MC service % | z·σ service % | Stockouts avoided/year | Saving with MC €/year | Break-even factor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole milk 1L | 95.2 [94.1, 96.2] | 86.6 [84.8, 88.4] | 2.05 [1.73, 2.38] | 15 [11, 18] | 0.14× |
| Craft beer | 94.5 [92.4, 96.4] | 91.8 [89.2, 94.0] | 0.17 [0.13, 0.21] | -2 [-3, 0] | 0.65× |
| Printer toner | 95.5 [93.5, 97.3] | 93.1 [90.9, 95.1] | 0.27 [0.22, 0.33] | 2 [-14, 19] | 0.48× |
| Industrial filter | 94.8 [93.0, 96.4] | 88.7 [86.0, 91.4] | 0.26 [0.20, 0.32] | -9 [-18, -1] | 0.67× |
| Spare valve | 97.8 [96.2, 99.2] | 98.2 [96.6, 99.6] | -0.01 [-0.03, 0.00] | 12 [6, 19] | always |

Actual interval coverage (%):

| Product | 90% MC | 90% z·σ | 95% MC | 95% z·σ | Above 95% limit, MC | Above 95% limit, z·σ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole milk 1L | 90.5 [89.1, 91.8] | 92.8 [91.4, 94.2] | 95.4 [94.3, 96.5] | 96.2 [95.1, 97.1] | 2.3 [1.4, 3.4] | 3.7 [2.8, 4.8] |
| Craft beer | 90.1 [88.0, 91.8] | 93.4 [91.4, 95.2] | 94.5 [93.0, 95.9] | 95.9 [94.2, 97.2] | 3.3 [2.0, 4.8] | 4.1 [2.8, 5.8] |
| Printer toner | 91.1 [89.4, 92.7] | 93.9 [92.1, 95.6] | 95.2 [93.6, 96.5] | 96.1 [94.4, 97.5] | 2.6 [1.3, 4.1] | 3.9 [2.4, 5.5] |
| Industrial filter | 93.9 [92.2, 95.6] | 91.9 [90.0, 93.8] | 96.8 [95.6, 97.8] | 94.4 [92.7, 96.0] | 3.2 [2.2, 4.4] | 5.6 [4.0, 7.3] |
| Spare valve | 97.2 [95.6, 98.6] | 94.5 [92.1, 96.7] | 98.5 [97.3, 99.5] | 96.0 [94.0, 97.7] | 1.5 [0.5, 2.7] | 4.0 [2.3, 6.0] |

![Calibration](plots/calibration.png)

## Limitations

- The histories come from a stable generator with no trend, promotions or yearly seasonality.
  Both methods may do worse on real data.
- The baseline is the usual formula, which ignores that stock is already somewhat below the
  reorder point when the order is placed. Monte Carlo accounts for it, and part of its service
  advantage comes from there, not from the shape of the distribution.
- Lead times of orders still in transit are left out of training, which slightly
  underrepresents long delays in both methods.
