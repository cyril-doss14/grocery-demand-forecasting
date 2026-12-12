"""Fit the project pipeline on a publishable simulation, separate from its benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .run import main


def synthetic_sales():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=455)
    records = []
    for store in range(1, 9):
        for family_number, family in enumerate(["BAKERY", "BEVERAGES", "DAIRY", "PRODUCE"]):
            day = np.arange(len(dates))
            promotions = rng.binomial(8, 0.20, len(dates))
            weekly = 0.9 + 0.3 * (dates.dayofweek >= 5)
            trend = 1 + day / 1100
            season = 1 + 0.17 * np.sin(2 * np.pi * day / 365 + family_number)
            demand = (18 + store * 4 + family_number * 12) * weekly * trend * season + 5 * promotions
            records.extend(zip(dates, [store] * len(dates), [family] * len(dates),
                               rng.poisson(demand), promotions))
    return pd.DataFrame(records, columns=["date", "store_nbr", "family", "sales", "onpromotion"])


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(synthetic_sales(), write_readme=False, output_dir=Path(folder),
             demo_export=Path("app/data/synthetic_forecasts.csv.gz"))
