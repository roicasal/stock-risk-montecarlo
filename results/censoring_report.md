# Demand hidden by stockouts

30 independent histories of 730 days from a store that reorders too late
(at 0.5 times the mean lead time demand). True demand is known because the data is synthetic.
Generated with `python -m src.censoring_experiment`.

![Bias by method](plots/censoring_bias.png)

| Product | Censored days | Mean demand: true / not corrected / MLE | Reorder point: true / not corrected / MLE |
| --- | ---: | ---: | ---: |
| Whole milk 1L | 13.7% | 42.00 / 37.39 / 41.99 | 206.1 / 194.1 / 205.9 |
| Craft beer | 5.9% | 18.00 / 17.01 / 17.97 | 213.5 / 205.9 / 214.0 |
| Printer toner | 13.5% | 3.18 / 2.75 / 3.18 | 55.7 / 50.9 / 55.9 |
| Industrial filter | 8.4% | 1.00 / 0.90 / 1.01 | 38.2 / 35.8 / 38.4 |
| Spare valve | 12.0% | 0.05 / 0.04 / 0.05 | 4.2 / 3.8 / 4.1 |

Values are averages over histories. Censored days are those that closed without stock.

## Error in mean daily demand (%)

| Product | Not corrected | Days excluded | Censored MLE |
| --- | ---: | ---: | ---: |
| Whole milk 1L | -11.0 [-11.3, -10.7] | -0.2 [-0.3, -0.1] | 0.0 [-0.1, 0.1] |
| Craft beer | -5.5 [-5.8, -5.2] | -0.7 [-0.9, -0.5] | -0.2 [-0.4, 0.0] |
| Printer toner | -13.4 [-14.2, -12.7] | -3.3 [-3.9, -2.8] | -0.1 [-0.6, 0.4] |
| Industrial filter | -10.4 [-11.6, -9.3] | -7.0 [-8.3, -5.9] | 0.5 [-0.7, 1.6] |
| Spare valve | -11.5 [-13.3, -9.5] | -11.1 [-13.0, -9.1] | 0.6 [-1.2, 2.5] |

## Error in the reorder point (%)

| Product | Not corrected | Days excluded | Censored MLE |
| --- | ---: | ---: | ---: |
| Whole milk 1L | -5.8 [-6.1, -5.6] | -0.1 [-0.3, 0.1] | -0.1 [-0.4, 0.1] |
| Craft beer | -3.5 [-4.3, -2.8] | -1.0 [-1.5, -0.5] | 0.2 [-0.4, 0.9] |
| Printer toner | -8.6 [-9.4, -7.8] | -2.6 [-3.4, -1.9] | 0.4 [-0.3, 1.0] |
| Industrial filter | -6.4 [-7.5, -5.3] | -4.4 [-5.5, -3.3] | 0.4 [-0.5, 1.4] |
| Spare valve | -8.7 [-12.6, -4.8] | -8.7 [-12.6, -4.8] | -1.6 [-4.8, 1.6] |

## Service level achieved when customers follow the true demand (%, target 95%)

| Product | Not corrected | Days excluded | Censored MLE |
| --- | ---: | ---: | ---: |
| Whole milk 1L | 92.6 [92.4, 92.7] | 95.1 [95.0, 95.1] | 95.1 [95.0, 95.1] |
| Craft beer | 93.9 [93.7, 94.2] | 94.8 [94.6, 94.9] | 95.1 [94.9, 95.3] |
| Printer toner | 92.5 [92.2, 92.8] | 94.5 [94.3, 94.7] | 95.3 [95.2, 95.5] |
| Industrial filter | 93.6 [93.3, 94.0] | 94.2 [93.9, 94.5] | 95.4 [95.1, 95.5] |
| Spare valve | 95.6 [95.0, 96.1] | 95.6 [95.0, 96.1] | 96.8 [96.4, 97.2] |

Brackets show 95% intervals from a bootstrap of histories.

## Method

- **Not corrected:** sales are read as demand, including days with an empty shelf.
- **Days excluded:** censored days are dropped. It removes the zeros of an empty shelf, but also
  the days on which high demand emptied it, so some downward bias remains.
- **Censored MLE:** a censored day contributes P(D >= units sold) to the likelihood of a Poisson
  or Negative Binomial, maximized with an EM algorithm. If neither fits, the Kaplan-Meier
  estimator is used, with a Negative Binomial tail beyond the largest known demand.
- The reference is the same engine fitted to the true demand of the same history, so sampling
  noise is shared. All methods use the true lead times and the same lot size.

## Limitations

- It assumes that a customer who finds no stock leaves without buying a substitute. If they buy
  another product, the sales of that product are inflated, and this is not corrected.
- Stock records are taken as exact. An error in `closing_stock` hides or invents stockouts.
- Demand has no trend in this data. If stockouts cluster in a growing period, the correction
  works on an average that is itself out of date.
