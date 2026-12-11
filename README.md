# Grocery demand forecasting

Forecasts daily sales for every store and product family of an Ecuadorian supermarket chain 16 days ahead, compares a **seasonal naive** baseline with a **LightGBM** model, and turns forecast error into money: how much stock you'd be short or left with if you ordered exactly the forecast.

## Data

Kaggle's [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Corporación Favorita): daily sales for 54 stores × 33 product families from 2013 to August 2017, with the number of items on promotion. Join the competition on Kaggle, then `make data`.

## Approach

- **Honest horizon**: forecasting 16 days ahead means the newest sales you can use for day *t* are from *t−16*. All lags and rolling means are built from sales shifted by at least 16 days, and a unit test checks it.
- **Baseline**: seasonal naive, same weekday from the most recent week you're allowed to see.
- **Model**: one global LightGBM across all series with a Tweedie objective (lots of zeros and skew), using store, family, promotions, calendar, paydays (15th and month end), lags and rolling means.
- **Test**: the last 28 days are held out.
- **Metrics**: RMSLE (the competition metric), WAPE, fill rate, and a stock-out cost where a lost sale costs 1 unit of margin and a leftover unit costs 0.4.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make setup
make data
make run    # writes results/ and updates this README
make test
```

## Results

<!-- RESULTS:START -->
### Results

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

![forecast](results/forecast.png)

Verified on the full 3,000,888-row Corporación Favorita training file. Four tests passed. This is a rolling 16-day-ahead backtest over the final 28 days. The cost is simulated using the stated assumptions.
<!-- RESULTS:END -->

## Why the cost view

A forecast that's 5% better on WAPE is abstract. "Ordering from this model leaves us short on X fewer units and wastes Y fewer" is what a store operations team acts on. The cost weights are assumptions you can change in `src/metrics.py`.
