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

## Demand hidden by stockouts

When the shelf is empty, sales are not demand. Reading them as demand lowers the reorder point,
which causes more stockouts. Days that end without stock are therefore treated as right-censored
data. On 30 synthetic histories of a store that reorders too late, where true demand is known:

| Product | Censored days | Demand error, not corrected | Demand error, corrected | Reorder point error, not corrected | corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole milk 1L | 13.7% | -11.0% | 0.0% | -5.8% | -0.1% |
| Craft beer | 5.9% | -5.5% | -0.2% | -3.5% | 0.2% |
| Printer toner | 13.5% | -13.4% | -0.1% | -8.6% | 0.4% |
| Industrial filter | 8.4% | -10.4% | 0.5% | -6.4% | 0.4% |
| Spare valve | 12.0% | -11.5% | 0.6% | -8.7% | -1.6% |

![Bias by method](results/plots/censoring_bias.png)

Dropping the censored days is not enough: they are the days with the highest demand. Details and
confidence intervals: [results/censoring_report.md](results/censoring_report.md).

## Buying for the whole store

Budgets and shelves are shared, so products compete. `src/optimizer.py` decides today's order for
all of them at once, within a maximum budget and warehouse space, in whole boxes and respecting
minimum orders. On the sample products:

| Policy | Spend today | Weighted fill rate | Margin loss avoided | Products below 95% |
| --- | ---: | ---: | ---: | ---: |
| Each product separately (reorder point and EOQ), no limit | €7,570 | 94.0% | €408 | 0 |
| Same, cut evenly to €1,500 | €1,477 | 85.9% | €299 | 3 |
| **Optimized plan, €1,500** | €1,500 | 90.8% | €313 | 4 |
| Same, cut evenly to €3,500 | €3,409 | 93.4% | €391 | 1 |
| **Optimized plan, €3,500** | €3,495 | 93.4% | €398 | 0 |

- **If the limits allow 95% for every product,** all of them reach it, and what is left goes to
  the lots that save the most.
- **If they do not,** money goes where it avoids the largest expected loss of margin. The plan
  lists which products were cut and how much more budget or space would be needed.
- **Idle capital:** stock above a chosen number of days of demand is flagged, with the capital
  that could be released without going below the reorder point.

Units added when an order arrives are only used once the shelf would be empty, so ordering *q*
units avoids exactly the first *q* lost ones. One simulation per product prices every quantity,
and choosing one per product is a knapsack that a mixed-integer solver (`scipy.optimize.milp`)
solves to optimality.

## Method

1. **Fit demand.** A Kruskal-Wallis test detects a weekly profile. Poisson and Negative Binomial
   are fitted by maximum likelihood, ranked by BIC and checked with a parametric bootstrap
   goodness-of-fit test. If neither passes, the observations are resampled. With stockouts, each
   step has a censored version: maximum likelihood by EM, and Kaplan-Meier for the resampling.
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

In the app, pick a sample store or upload a CSV with `date`, `product` and `sales` columns, and
optionally `stock`, a product file and a file of supplier orders. Dirty files are cleaned and the
data quality report is shown. "Today" is the last day with data.

- **Single product:** risk, reorder point and projected stock. Orders in transit are not counted.
- **Portfolio plan:** set the limits and press *Run batch optimization*. Orders in transit count.

### Data pipeline

```bash
python -m src.pipeline --data data/stockouts
python -m src.pipeline --data data/stockouts --sales data/stockouts/sales_messy.csv
```

It validates and cleans the files, detects stockouts, stores everything and records one
recommendation per product. Loading the same file again does not duplicate rows. The quality
report and the discarded rows go to `results/pipeline/`.

- **Files:** `sales_history.csv`, `products.csv` and `lead_times.csv`, or `--sales`, `--products`
  and `--orders`. Column names are accepted in English, Spanish and Galician.
- **Stock:** add a `closing_stock` column (units left at closing time, before any evening
  delivery) or a `stockout_flag` to correct for stockouts.
- **Orders in transit:** leave the receipt date empty and give the quantity.
- **Optional product columns:** `unit_price`, `unit_volume` (m³), `min_order_qty` and
  `order_multiple` (units per box). Older files without them still work.
- **Database:** SQLite in `data/stock_risk.db`. For PostgreSQL, install `psycopg[binary]` and set
  `DATABASE_URL=postgresql://user:password@host/database`.

The web app uses the same validation and cleaning, but does not read or write the database.

### Purchase plan from the terminal

```bash
python -m src.portfolio --budget 1500
python -m src.portfolio --data data/stockouts --budget 1000 --space 2.8
```

### Reproduce the analysis

```bash
pip install -r requirements-dev.txt
python -m src.data_generator     # synthetic data
python -m src.simulation         # recommendations in the terminal
python -m src.backtest           # report and charts, about 4 minutes
python -m src.censoring_experiment   # stockout experiment, about 3 minutes
python -m pytest
```

## Project structure

```
app/streamlit_app.py     web interface
app/portfolio_view.py    multi-product plan
app/charts.py            Plotly charts
src/simulation.py        demand fitting, Monte Carlo and metrics
src/planning.py          CSV uploads, recommendation and exports
src/data_validation.py   data contracts, cleaning and quality report
src/censoring.py         demand hidden by stockouts
src/distributions.py     Poisson and Negative Binomial formulas
src/database.py          SQLAlchemy tables, upserts and queries
src/pipeline.py          command line pipeline
src/optimizer.py         purchase plan under budget and space, idle capital
src/portfolio.py         from clean files to a purchase plan
src/backtest.py          rolling backtest
src/censoring_experiment.py   bias caused by stockouts
src/reporting.py         backtest report and charts
src/data_generator.py    synthetic data for five products
src/i18n.py              texts in English, Galician and Spanish
src/formatting.py        number formats
tests/                   pytest suite
data/                    synthetic input data (stockouts/: a store that runs out of stock)
results/                 backtest report, charts and CSV files
```

## Limitations

- **The data is synthetic** and stable: no trend, promotions or yearly seasonality. Results on
  real data may be worse for both methods.
- **Sales are not demand.** Stockouts are corrected only if the history includes stock.
  Substitution between products is not modelled.
- **Unseen delays:** resampling lead times cannot produce a delay longer than the worst observed.
- **Lot size:** the single-product view and `src.pipeline` ignore warehouse capacity, boxes and
  minimum orders. The purchase plan includes them.
- **The purchase plan looks one order ahead.** It assumes the next chance to order comes in a
  fixed number of days (7 by default) and does not plan later budgets or shelf life.
- **Space is counted conservatively,** as if nothing were sold before the orders arrive.
- **Part of the advantage is not about distributions:** it comes from accounting for the gap
  between the reorder point and the stock actually left when ordering.

## License

[MIT](LICENSE)
