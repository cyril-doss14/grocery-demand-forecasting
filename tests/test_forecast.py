import numpy as np
import pandas as pd

from src.features import add_features, seasonal_naive
from src.metrics import order_cost, wape


def synth(days=500, seed=0):
    r = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=days)
    rows = []
    for s in [1, 2]:
        for f in ["BREAD", "DAIRY", "PRODUCE"]:
            base = r.uniform(20, 100)
            y = base * (1 + 0.3 * (dates.dayofweek >= 5)) + r.normal(0, 5, days)
            rows.append(pd.DataFrame({"date": dates, "store_nbr": s, "family": f, "sales": np.clip(y, 0, None),
                                      "onpromotion": r.integers(0, 3, days)}))
    return pd.concat(rows, ignore_index=True)


def test_no_leakage_lags():
    d = add_features(synth(), 16)
    one = d[(d.store_nbr == 1) & (d.family == "BREAD")].reset_index(drop=True)
    assert np.isnan(one.lag_16[:16]).all() and one.lag_16[16] == one.sales[0]


def test_seasonal_naive_same_weekday():
    d = synth().sort_values(["store_nbr", "family", "date"])
    n = seasonal_naive(d, 16)
    assert n.isna().sum() == 21 * 6


def test_order_cost():
    c = order_cost([10, 10], [8, 13], under_cost=1, over_cost=0.5)
    assert c["units_short"] == 2 and c["units_over"] == 3 and c["cost"] == 3.5


def test_run(tmp_path, monkeypatch):
    from src import run

    monkeypatch.chdir(tmp_path)
    res = run.main(synth(), write_readme=False)
    assert res.wape[1] < res.wape[0] * 1.2
