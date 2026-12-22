# Stock risk simulator

**How much should I order today, and how likely am I to run out before it arrives?**

This project answers both with 10,000 Monte Carlo paths of uncertain demand *and* uncertain
supplier lead time, without assuming that either is normal. It includes a statistical engine,
a leakage-free backtest against the textbook formula, and a web app in English, Galician and
Spanish.

![Achieved service level vs. target](results/plots/service_level.png)

## The problem

The usual reorder point is `mean demand × mean lead time + z·σ`. It is easy to compute, but it
breaks down in common situations:

- **Demand is not normal.** Slow movers sell nothing on most days; others sell by the box.
- **Suppliers are late.** Lead times are skewed, with occasional severe delays.
- **Stock overshoots the trigger.** When an order is placed, stock is usually already below the
  reorder point. The formula ignores that gap.

In the backtest below, a nominal 95% service level turns out to be 87% for milk.

## Results

Rolling backtest over one year on 30 independent synthetic histories, with a target of 95% of
replenishment cycles without a stockout. Brackets show 95% confidence intervals.

| Product | Monte Carlo service % | z·σ service % | Stockouts avoided/year | Saving €/year |
| --- | ---: | ---: | ---: | ---: |
| Whole milk 1L | 95.2 [94.1, 96.2] | 86.6 [84.8, 88.4] | 2.05 [1.73, 2.38] | 15 [11, 18] |
| Craft beer | 94.5 [92.4, 96.4] | 91.8 [89.2, 94.0] | 0.17 [0.13, 0.21] | -2 [-3, 0] |
| Printer toner | 95.5 [93.5, 97.3] | 93.1 [90.9, 95.1] | 0.27 [0.22, 0.33] | 2 [-14, 19] |
| Industrial filter | 94.8 [93.0, 96.4] | 88.7 [86.0, 91.4] | 0.26 [0.20, 0.32] | -9 [-18, -1] |
| Spare valve | 97.8 [96.2, 99.2] | 98.2 [96.6, 99.6] | -0.01 [-0.03, 0.00] | 12 [6, 19] |

- **Service:** Monte Carlo meets the target, within the margin of error, for every product. The
  baseline falls clearly short for three of the five.
- **Cost:** mixed when a lost unit costs half its unit cost, because avoiding stockouts takes
  more stock. On average, Monte Carlo is cheaper for every product once a lost unit costs more
  than about 0.67 times its unit cost.
- **Calibration:** actual lead time demand exceeds the upper 95% limit 2.6% of the time with
  Monte Carlo and 4.3% with the baseline (nominal: 2.5%). On two-sided 95% coverage, the
  baseline is slightly closer to nominal.

Full tables, cost assumptions and limitations:
[results/backtest_report.md](results/backtest_report.md).

| Forecast vs. actual lead time demand | Interval calibration |
| --- | --- |
| ![Fan chart](results/plots/lead_time_demand_fan.png) | ![Calibration](results/plots/calibration.png) |

![Holding and lost-sale cost](results/plots/total_cost.png)

## Method

1. **Fit demand.** A Kruskal-Wallis test detects a weekly profile. Poisson and Negative Binomial
   are fitted by maximum likelihood, ranked by BIC and checked with a parametric bootstrap
   goodness-of-fit test. If neither passes, the observations are resampled.
2. **Model lead time.** Observed lead times are resampled. Without a history, the app uses a
   skewed distribution built from a mean and a standard deviation.
3. **Simulate the policy.** An (s, Q) policy with daily review and lost sales, vectorized with
   NumPy over 10,000 paths. Q is the economic order quantity, optionally capped by days of cover.
4. **Optimize.** The recommended reorder point is the smallest one that reaches the target
   service level in the simulation.

The output includes stockout probability, reorder point, safety stock, service level, fill rate
and capital tied up.

**How the backtest avoids leakage:** at each cutoff, both methods see only past sales and the
lead times of orders *already received*. An order in transit has a known order date but an
unknown lead time. The tests tamper with the future and check that forecasts do not change.

## Quick start

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Or with Docker, then open <http://localhost:8501>:

```bash
docker build -t stock-risk .
docker run --rm -p 8501:8501 stock-risk
```

In the app, pick a sample product or upload a CSV with `date`, `product` and `sales` columns.
"Today" is the last day with data, and no other orders are assumed to be in transit.

### Reproduce the analysis

```bash
pip install -r requirements-dev.txt
python -m src.data_generator     # synthetic data
python -m src.simulation         # recommendations in the terminal
python -m src.backtest           # report and charts, about 4 minutes
python -m pytest
```

## Project structure

```
app/streamlit_app.py     web interface
app/charts.py            Plotly charts
src/simulation.py        demand fitting, Monte Carlo and metrics
src/planning.py          CSV uploads, recommendation and exports
src/backtest.py          rolling backtest
src/reporting.py         backtest report and charts
src/data_generator.py    synthetic data for five products
src/i18n.py              texts in English, Galician and Spanish
src/formatting.py        number formats
tests/                   pytest suite
data/                    synthetic input data
results/                 backtest report, charts and CSV files
```

## Limitations

- **The data is synthetic** and stable: no trend, promotions or yearly seasonality. Results on
  real data may be worse for both methods.
- **Sales are not demand.** If the history contains stockouts, true demand is underestimated.
- **Unseen delays:** resampling lead times cannot produce a delay longer than the worst observed.
- **Lot size:** the economic order quantity ignores warehouse capacity and minimum orders.
- **Part of the advantage is not about distributions:** it comes from accounting for the gap
  between the reorder point and the stock actually left when ordering.

## License

[MIT](LICENSE)
