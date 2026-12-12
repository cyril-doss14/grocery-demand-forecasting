import os
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"


@st.cache_data
def load(path):
    return pd.read_csv(path, parse_dates=["date"])


st.set_page_config(page_title="Grocery demand forecasts", layout="wide")
st.title("Grocery demand forecasts")
st.caption("Held-out sales and offline forecasts. Cost inputs represent simulated costs per unit.")
actual = DATA / "forecasts.csv.gz"
public = DATA / "synthetic_forecasts.csv.gz"
if not public.exists() and not actual.exists():
    st.info("Run make run with access to the source dataset to generate the forecast export.")
    st.stop()
source = actual if actual.exists() and os.getenv("DEMO_SYNTHETIC") != "1" else public
if source == public:
    st.info("This public demo uses simulated sales and real model predictions from a separate run.")
df = load(source)
selectors = st.columns(2)
store = selectors[0].selectbox("Store", sorted(df.store_nbr.unique()))
at_store = df[df.store_nbr == store]
family = selectors[1].selectbox("Product family", sorted(at_store.family.unique()))
view = at_store[at_store.family == family].sort_values("date")
st.line_chart(view.set_index("date")[["sales", "naive", "lgbm"]].rename(
    columns={"sales": "Actual", "naive": "Seasonal naive", "lgbm": "LightGBM"}))
controls = st.columns(2)
under = controls[0].slider("Under-stock cost per unit", 0.0, 10.0, 1.0, 0.1)
over = controls[1].slider("Over-stock cost per unit", 0.0, 10.0, 0.4, 0.1)
sales = view.sales.abs().sum()
rows = []
for label, col in [("Seasonal naive", "naive"), ("LightGBM", "lgbm")]:
    error = view.sales - view[col]
    cost = error.clip(lower=0).sum() * under + (-error).clip(lower=0).sum() * over
    rows.append({"Model": label, "WAPE": f"{error.abs().sum() / sales:.1%}" if sales else "Undefined",
                 "Simulated cost": f"{cost:,.2f}"})
    if col == "naive":
        baseline = cost
    else:
        saving = (baseline - cost) / baseline if baseline else None
st.dataframe(rows, hide_index=True)
st.metric("LightGBM saving versus seasonal naive", f"{saving:.1%}" if saving is not None else "Undefined")
