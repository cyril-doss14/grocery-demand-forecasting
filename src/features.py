"""Lag features that respect the forecast horizon: with a 16-day horizon, the
newest sales we may use for day t are from day t-16."""
import numpy as np
import pandas as pd

KEYS = ["store_nbr", "family"]


def add_features(df: pd.DataFrame, horizon: int = 16) -> pd.DataFrame:
    df = df.sort_values(KEYS + ["date"]).copy()
    g = df.groupby(KEYS, observed=True)["sales"]
    for lag in [horizon, horizon + 7, horizon + 14, 364]:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(horizon)
    for w in [7, 28]:
        df[f"mean_{w}"] = shifted.groupby([df[k] for k in KEYS], observed=True).transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["dow"] = df.date.dt.dayofweek
    df["dom"] = df.date.dt.day
    df["month"] = df.date.dt.month
    df["payday"] = ((df.dom == 15) | df.date.dt.is_month_end).astype(int)  # public-sector paydays in Ecuador
    for c in KEYS:
        df[c] = df[c].astype("category")
    return df


FEATURES = ["store_nbr", "family", "onpromotion", "dow", "dom", "month", "payday",
            "lag_16", "lag_23", "lag_30", "lag_364", "mean_7", "mean_28"]


def seasonal_naive(df: pd.DataFrame, horizon: int = 16) -> pd.Series:
    """Same weekday, the most recent week we're allowed to see."""
    k = int(np.ceil(horizon / 7)) * 7
    return df.groupby(KEYS, observed=True)["sales"].shift(k)
