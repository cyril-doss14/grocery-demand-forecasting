import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import FEATURES, add_features, seasonal_naive
from .metrics import order_cost, rmsle, wape
from .readme import put_results

RAW = Path("data/raw/train.csv")
OUT = Path("results")
H = 16


def main(df=None, write_readme=True, test_days=28, *, output_dir=OUT, demo_export=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW, parse_dates=["date"]) if df is None else df
    df = add_features(df, H)
    df["naive"] = seasonal_naive(df, H)
    cut = df.date.max() - pd.Timedelta(days=test_days - 1)
    tr = df[(df.date < cut) & df.lag_30.notna()]
    te = df[df.date >= cut].copy()

    model = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.2, n_estimators=800, learning_rate=0.05,
                              num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(tr[FEATURES], tr.sales)
    te["lgbm"] = np.clip(model.predict(te[FEATURES]), 0, None)
    te["naive"] = te["naive"].fillna(0)

    if write_readme or demo_export is not None:
        demo = demo_export or Path("app/data/forecasts.csv.gz")
        demo.parent.mkdir(parents=True, exist_ok=True)
        columns = ["date", "store_nbr", "family", "sales", "naive", "lgbm", "onpromotion"]
        te[columns].to_csv(demo, index=False, compression={"method": "gzip", "mtime": 0})

    rows = []
    for n, c in [("Seasonal naive", "naive"), ("LightGBM", "lgbm")]:
        oc = order_cost(te.sales, te[c])
        rows.append({"model": n, "rmsle": rmsle(te.sales, te[c]), "wape": wape(te.sales, te[c]),
                     "fill_rate": oc["fill_rate"], "units_short": oc["units_short"], "units_over": oc["units_over"], "cost": oc["cost"]})
    res = pd.DataFrame(rows)
    saving = 1 - res.cost[1] / res.cost[0] if res.cost[0] else 0
    by_fam = te.groupby("family", observed=True).apply(lambda g: pd.Series({"wape_naive": wape(g.sales, g.naive), "wape_lgbm": wape(g.sales, g.lgbm)}))
    by_fam = by_fam.sort_values("wape_lgbm").reset_index()
    res.to_csv(output_dir / "scores.csv", index=False)
    by_fam.to_csv(output_dir / "by_family.csv", index=False)
    imp = pd.Series(model.feature_importances_, FEATURES).sort_values()

    daily = te.groupby("date")[["sales", "naive", "lgbm"]].sum()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    daily.plot(ax=ax[0], title="Total daily sales, test period")
    imp.plot.barh(ax=ax[1], title="LightGBM feature importance (splits)")
    fig.tight_layout()
    fig.savefig(output_dir / "forecast.png", dpi=150)
    (output_dir / "metrics.json").write_text(json.dumps({"test_days": test_days, "scores": rows, "cost_saving_vs_naive": saving}, indent=2))

    rep = f"""### Results

Last {test_days} days held out, forecasting {H} days ahead (only sales at least {H} days old are used as features).

{res.to_markdown(index=False, floatfmt='.3f')}

Ordering exactly the forecast, with a lost sale costing 1 unit of margin and leftover stock 0.4: LightGBM cuts the cost by **{saving:.1%}** against the seasonal naive.

Best and worst product families (WAPE):

{pd.concat([by_fam.head(3), by_fam.tail(3)]).to_markdown(index=False, floatfmt='.3f')}

![forecast](results/forecast.png)
"""
    (output_dir / "REPORT.md").write_text(rep)
    if write_readme:
        put_results(rep)
    return res


if __name__ == "__main__":
    print(main())
