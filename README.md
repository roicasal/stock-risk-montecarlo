# Stock risk simulator

**How much should I order today, and how likely am I to run out before it arrives?**

This project answers both with 10,000 Monte Carlo paths of uncertain demand *and* uncertain
supplier lead time, without assuming that either is normal. It goes from a raw CSV to a purchase
plan: data validation, a statistical engine with a leakage-free backtest, an exact optimizer,
drift monitoring, a REST API, and a web app in English, Galician and Spanish.

```bash
docker compose up --build    # app on localhost:8501, API on localhost:8000/docs
```

![Achieved service level vs. target](results/plots/service_level.png)

## The problem

The usual reorder point is `mean demand × mean lead time + z·σ`. It is easy to compute, but it
breaks down in common situations:

- **Demand is not normal.** Slow movers sell nothing on most days; others sell by the box.
- **Suppliers are late.** Lead times are skewed, with occasional severe delays.
- **Stock overshoots the trigger.** When an order is placed, stock is usually already below the
  reorder point. The formula ignores that gap.

In the backtest below, a nominal 95% service level turns out to be 87% for milk.

## Architecture

```mermaid
flowchart LR
    CSV[Sales, products and<br/>supplier orders CSV] --> V[Validate and clean<br/>quality report]
    V --> DB[(PostgreSQL<br/>or SQLite)]
    DB --> C[Correct demand<br/>hidden by stockouts]
    C --> F[Fit demand<br/>and lead time]
    F --> S[Monte Carlo<br/>simulation]
    S --> R[Reorder point<br/>per product]
    S --> O[MILP optimizer<br/>budget and space]
    F --> D[Drift detection]
    D -. fit again .-> F
    R --> APP[Streamlit app]
    O --> APP
    O --> API[FastAPI]
    D --> API
    F --> API
```

| Part | What it does | Code |
| --- | --- | --- |
| Engine | Fits demand and lead time, simulates an (s, Q) policy | `simulation.py` |
| Backtest | Rolling comparison with the z·σ formula, without leakage | `backtest.py` |
| Web app | Single product and whole store, in three languages | `app/` |
| Data | Validation, censored demand, idempotent loads | `data_validation.py`, `censoring.py`, `database.py` |
| Optimizer | One purchase plan for all products, idle capital | `optimizer.py` |
| Monitoring | Tells when a fitted model is out of date | `drift.py` |
| API | Load, forecast and optimize over HTTP | `api.py` |

`docker compose` runs three services: `db` (PostgreSQL 16 with a persistent volume), `api` and
`app`. The app calls the engine directly. With the option *Store database*, it reads what was
loaded through the API.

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

## Knowing when the model is out of date

`src/drift.py` compares the last 8 weeks and the last 8 supplier orders with everything before.
Each recent day is turned into its percentile under the reference model. If nothing changed,
percentiles are uniform, whatever the weekday, and days cut by a stockout are allowed for. A
Kolmogorov-Smirnov test on raw sales would mistake those for drift.

Five checks (demand level, shape, days above the upper 95% limit, lead time level and overdue
orders) give one status per product: `ok`, `warning` or `retrain_needed`, with the reason. PSI is
reported but does not decide, because it is noisy with 8 weeks of data.

Share of 60 synthetic histories with any alert and, in brackets, with `retrain_needed`:

| Scenario | Whole milk 1L | Craft beer | Printer toner | Industrial filter | Spare valve |
| --- | ---: | ---: | ---: | ---: | ---: |
| No change | 0% (0%) | 3% (0%) | 0% (0%) | 0% (0%) | 2% (0%) |
| No change, with stockouts | 0% (0%) | 3% (0%) | 0% (0%) | 2% (0%) | 2% (0%) |
| Demand +40% | 100% (100%) | 90% (80%) | 25% (17%) | 22% (10%) | 2% (2%) |
| Demand -40% | 100% (100%) | 100% (100%) | 75% (45%) | 0% (0%) | 0% (0%) |
| Lead time +60% | 78% (33%) | 87% (45%) | 90% (43%) | 72% (28%) | 88% (50%) |

False alarms are rare. A 40% change in demand is always caught for milk and nearly always for
beer, but slow movers sell too little in 8 weeks to show it: for them, `ok` means "no evidence of
change", not "no change". Reproduced in [results/drift_report.md](results/drift_report.md).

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

### Everything with Docker Compose

```bash
docker compose up --build
```

- **App:** <http://localhost:8501>
- **API documentation (Swagger):** <http://localhost:8000/docs>

The database starts empty. Load the sample store and ask for a plan (in PowerShell, write
`curl.exe` instead of `curl`, or use the Swagger page):

```bash
curl -F sales=@data/stockouts/sales_history.csv -F products=@data/stockouts/products.csv -F orders=@data/stockouts/lead_times.csv http://localhost:8000/ingest
curl http://localhost:8000/products/P001/forecast
curl -X POST "http://localhost:8000/optimize" -H "Content-Type: application/json" -d '{"max_budget": 1000, "max_volume": 2.8}'
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service and database state; 503 if the database is down |
| `POST /ingest` | Validates and loads one to three CSV files. All or nothing, and idempotent |
| `GET /products/{sku}/forecast` | Model, observed and corrected demand, daily forecast, drift |
| `POST /optimize` | Exact purchase plan within `max_budget` and `max_volume`, idle capital |

`docker compose down` stops everything and keeps the data; adding `-v` deletes it. To change the
password or the ports, copy `.env.example` to `.env` before the first start.

### Several shops and Shopify

Work in progress: the API can be installed in a shop and read its data, but it has no screens
inside Shopify, and it has only been tried against a simulated Shopify.

- **Isolation:** every key starts with `shop_id` and every query filters by it. A database made
  before shops existed is upgraded on the first connection, and its rows go to a default shop.
- **`AUTH_MODE=local` (default):** no authentication, every request is the default shop. Only for
  development.
- **`AUTH_MODE=shopify`:** each request needs a Shopify session token and only reaches the data of
  its shop. Shops install the app at `/auth/install?shop=my-store.myshopify.com`, and their access
  tokens are stored encrypted. The variables are in `.env.example`.
- **Tokens:** they last one hour and are renewed when needed. A shop that is not used for 90 days
  has to install the app again.
- **`POST /sync`:** brings products, stock and orders. Run it at least once a day, because Shopify
  does not keep past stock: a stockout is only recorded if a sync sees it.
- **History:** without the `read_all_orders` permission, Shopify shows only the last 60 days. The
  rest is left as unknown, not as 0 sales.
- **`PUT /settings`:** lead time, minimum order and volume for products without their own. Values of
  a single product can be loaded with `/ingest`.
- **Webhooks:** uninstallation, new orders and the three mandatory privacy topics. See
  `shopify.app.example.toml`. No customer data is stored.

### Without Docker

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
uvicorn src.api:app              # optional, in another terminal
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
- **Database:** SQLite in `data/stock_risk.db`. For PostgreSQL, set
  `DATABASE_URL=postgresql://user:password@host/database`.

The web app never writes to the database. It reads it when `DATABASE_URL` is set.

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
python -m src.drift_experiment   # drift detection, about 3 minutes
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
src/drift.py             drift checks on demand and lead times
src/api.py               REST API
src/shopify_auth.py      Shopify OAuth and the shop of each request
src/shopify_security.py  token encryption, HMAC and session tokens
src/shopify_sync.py      products and orders from the GraphQL Admin API
src/shopify_webhooks.py  uninstallation, new orders and privacy
src/backtest.py          rolling backtest
src/censoring_experiment.py   bias caused by stockouts
src/drift_experiment.py  false alarms and power of the drift checks
src/reporting.py         backtest report and charts
src/data_generator.py    synthetic data for five products
src/i18n.py              texts in English, Galician and Spanish
src/formatting.py        number formats
docker-compose.yml       database, API and web app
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
- **Drift is reported, not acted on.** The model is always fitted to the whole history. After a
  change, ask the API for `history_days` to use only recent data. Checks run when requested.
- **The API has no authentication by default.** Compose only opens it to the local computer. Set
  `AUTH_MODE=shopify` and serve it over HTTPS before exposing it.
- **Space is counted conservatively,** as if nothing were sold before the orders arrive.
- **Part of the advantage is not about distributions:** it comes from accounting for the gap
  between the reorder point and the stock actually left when ordering.

## License

[MIT](LICENSE)
