# Grocery Demand Forecasting

A demand backtest comparing LightGBM against a seasonal baseline.

## Key results

<!-- KEY:START -->
| Metric | Value |
|---|---:|
| Seasonal baseline RMSLE | 0.596 |
| LightGBM RMSLE | 0.292 |
| Simulated cost reduction | 32.0% |
<!-- KEY:END -->

![Held-out demand forecast and model feature importance](results/forecast.png)

[![GitHub Actions](https://github.com/cyril-doss14/grocery-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/cyril-doss14/grocery-demand-forecasting/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB) [![MIT licence](https://img.shields.io/badge/Licence-MIT-28704A)](LICENSE)

### Demo preview

![Streamlit demo showing sales forecasts and stock costs](docs/demo.png)

Install with `python -m pip install -r app/requirements.txt` and run `streamlit run app/streamlit_app.py`. The committed demo export comes from a separate simulation (`make demo-data`). A local `make run` writes the original Favorita holdout export, which the app uses when present. The benchmark below uses Favorita.

## Problem

Estimate grocery demand at the ordering horizon and quantify the trade-off between shortages and excess stock.

## Data

[Corporación Favorita Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) contains historical sales across store and product families.

## Approach

Use only sales lags available at the forecast horizon. Score the held-out window with RMSLE, WAPE and a simulated ordering cost.

## Results

<!-- RESULTS:START -->
Last 28 days held out, forecasting 16 days ahead (only sales at least 16 days old are used as features).

| model          |   rmsle |   wape |   fill_rate |   units_short |   units_over |        cost |
|:---------------|--------:|-------:|------------:|--------------:|-------------:|------------:|
| Seasonal naive |   0.596 |  0.198 |       0.911 |   2092953.903 |  2555023.086 | 3114963.137 |
| LightGBM       |   0.292 |  0.129 |       0.935 |   1516733.947 |  1506582.083 | 2119366.780 |

Ordering exactly the forecast, with a lost sale costing 1 unit of margin and leftover stock 0.4: LightGBM cuts the cost by **32.0%** against the seasonal naive.

Best and worst product families (WAPE):

| family                     |   wape_naive |   wape_lgbm |
|:---------------------------|-------------:|------------:|
| PRODUCE                    |        0.124 |       0.089 |
| GROCERY I                  |        0.183 |       0.092 |
| DAIRY                      |        0.151 |       0.115 |
| HOME APPLIANCES            |        2.300 |       0.503 |
| BOOKS                      |        2.773 |       0.612 |
| SCHOOL AND OFFICE SUPPLIES |        0.971 |       0.765 |
<!-- RESULTS:END -->

## What I'd do next

Add rolling-origin backtests across multiple seasons and compare cost assumptions by product family.

## How to run

Join the Kaggle competition and configure your Kaggle credentials before `make data`, or supply the original `data/raw/train.csv` directly.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make setup
make data
make run
make test
```

Metrics and charts go to `results/`. Runs update the results in this README.

## What I learned

- I shift sales features far enough back to respect the forecast horizon.
- I report errors alongside an ordering-cost scenario.
- I inspect product-family results because an aggregate average can hide poor forecasts.
