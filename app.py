"""Streamlit demo: estimate a Maricopa County single-family home's sale price.

Run locally:  streamlit run app.py
Assets come from src/build_demo.py (demo/ folder).
"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

DEMO = Path(__file__).resolve().parent / "demo"
REPO = "https://github.com/ZiegenF/maricopa-housing"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Reference palette: one accent hue for data, ink for the user's home.
BLUE, INK, INK2, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"

st.set_page_config(page_title="Maricopa Home Price Estimator", page_icon="🏠", layout="wide")


@st.cache_resource
def load_models():
    return {k: joblib.load(DEMO / f"model_{k}.joblib") for k in ("point", "q10", "q90")}


@st.cache_data
def load_data():
    zips = pd.read_csv(DEMO / "zip_lookup.csv", dtype={"zip": str, "book": str})
    sales = pd.read_csv(DEMO / "sales_lite.csv.gz", dtype={"zip": str})
    sales["sold"] = pd.to_datetime(dict(year=sales.sale_year, month=sales.sale_month, day=1))
    metrics = json.loads((DEMO / "metrics.json").read_text())
    return zips, sales, metrics


def money(x: float) -> str:
    return f"${x / 1e6:,.2f}M" if x >= 1e6 else f"${x:,.0f}"


def month_label(sale_t: int) -> str:
    year, month = 2024 + (sale_t - 1) // 12, (sale_t - 1) % 12 + 1
    return f"{MONTHS[month - 1]} {year}"


models = load_models()
zips, sales, metrics = load_data()
latest_t = metrics["sale_months"][1]

st.title("Maricopa County Home Price Estimator")
st.caption(
    f"Trained on {metrics['n_training_sales']:,} real single-family sales (2024-2026) from the "
    f"Maricopa County Assessor. [Code and full analysis on GitHub]({REPO})."
)

tab_est, tab_market, tab_about = st.tabs(["Estimate a home", "Valley market", "About the model"])

# --------------------------------------------------------------------------- estimate
with tab_est:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("The home")
        zip_labels = {z: f"{z} - {c}" for z, c in zip(zips["zip"], zips["city"])}
        default_zip = "85254" if "85254" in zip_labels else zips["zip"].iloc[0]
        zip_code = st.selectbox("ZIP code", list(zip_labels), index=list(zip_labels).index(default_zip),
                                format_func=zip_labels.get)
        z = zips.set_index("zip").loc[zip_code]
        st.caption(f"Typical home in {zip_code}: {z.med_sqft:,.0f} sq ft, built {z.med_year:.0f}, "
                   f"{z.med_lot:,.0f} sq ft lot - median sale {money(z.med_price)}")
        sqft = st.slider("Living space (sq ft)", 600, 6000, 2000, step=50)
        lot = st.slider("Lot size (sq ft)", 1500, 45000, 7500, step=250)
        year = st.slider("Year built", 1950, 2026, 2000)
        sale_t = st.select_slider("Sale month", options=list(range(1, latest_t + 1)),
                                  value=latest_t, format_func=month_label)

    sale_year = 2024 + (sale_t - 1) // 12
    X = pd.DataFrame([{
        "living_space": sqft, "land_size": lot, "home_age": sale_year - year,
        "latitude": z.latitude, "longitude": z.longitude, "sale_t": sale_t,
        "city": z.city, "book": z.book, "zip": zip_code,
    }])
    point = float(models["point"].predict(X)[0])
    lo = min(float(models["q10"].predict(X)[0]), point)
    hi = max(float(models["q90"].predict(X)[0]), point)

    with right:
        st.subheader("Estimated sale price")
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimate", money(point))
        c2.metric("Likely range", f"{money(lo)} - {money(hi)}")
        c3.metric("Price per sq ft", f"${point / sqft:,.0f}",
                  delta=f"{point / sqft - z.med_price / z.med_sqft:+,.0f} vs ZIP median",
                  delta_color="off")
        st.caption(f"{z.city}, as of {month_label(sale_t)}. In testing, the actual sale price fell "
                   f"inside the likely range {metrics['interval_coverage']:.0%} of the time.")

        zs = sales[sales["zip"] == zip_code]
        you = pd.DataFrame([{"living_space": sqft, "sale_price": point, "label": "Your home"}])
        base = alt.Chart(zs).mark_circle(size=40, opacity=0.45, color=BLUE).encode(
            x=alt.X("living_space:Q", title="Living space (sq ft)", scale=alt.Scale(zero=False)),
            y=alt.Y("sale_price:Q", title="Sale price", scale=alt.Scale(type="log"),
                    axis=alt.Axis(format="$,.0s")),
            tooltip=[alt.Tooltip("sale_price:Q", title="Sold for", format="$,.0f"),
                     alt.Tooltip("living_space:Q", title="Sq ft", format=","),
                     alt.Tooltip("const_year:Q", title="Built"),
                     alt.Tooltip("land_size:Q", title="Lot sq ft", format=",.0f"),
                     alt.Tooltip("sold:T", title="Sold", format="%b %Y")],
        )
        mark = alt.Chart(you).mark_point(shape="diamond", size=260, filled=True, color=INK,
                                         stroke="white", strokeWidth=2).encode(
            x="living_space:Q", y="sale_price:Q",
            tooltip=[alt.Tooltip("sale_price:Q", title="Estimate", format="$,.0f"),
                     alt.Tooltip("living_space:Q", title="Sq ft", format=",")])
        label = mark.mark_text(align="left", dx=12, fontWeight="bold", color=INK).encode(text="label:N")
        st.altair_chart(
            (base + mark + label).properties(
                height=340, title=f"{len(zs):,} sales in {zip_code}, 2024-2026 (hover for details)"
            ).configure_axis(gridColor=GRID, labelColor=INK2, titleColor=INK2)
             .configure_view(strokeWidth=0).configure_title(anchor="start", color=INK),
            width="stretch")

        st.markdown("**Most similar recent sales in this ZIP**")
        comps = zs.assign(score=(zs.living_space - sqft).abs() / 250 + (zs.const_year - year).abs() / 10
                          + (zs.land_size - lot).abs() / 5000)
        comps = comps.nsmallest(8, "score")
        st.dataframe(
            comps.assign(Sold=comps.sold.dt.strftime("%b %Y"))[
                ["Sold", "sale_price", "living_space", "const_year", "land_size"]],
            hide_index=True, width="stretch",
            column_config={
                "sale_price": st.column_config.NumberColumn("Price", format="$%,d"),
                "living_space": st.column_config.NumberColumn("Sq ft", format="%,d"),
                "const_year": st.column_config.NumberColumn("Built", format="%d"),
                "land_size": st.column_config.NumberColumn("Lot sq ft", format="%,d"),
            })

# --------------------------------------------------------------------------- market
with tab_market:
    st.subheader("Median sale price by city")
    band = st.slider("Only homes with living space between (sq ft)", 600, 6000, (1500, 2500), step=100)
    sub = sales[sales.living_space.between(*band)]
    by_city = (sub.groupby("city").agg(median_price=("sale_price", "median"), sales=("sale_price", "size"),
                                       median_sqft=("living_space", "median"))
                  .query("sales >= 30").reset_index())
    by_city["pps"] = by_city.median_price / by_city.median_sqft
    if by_city.empty:
        st.info("Not enough sales in that size range - widen it.")
    else:
        bars = alt.Chart(by_city).mark_bar(color=BLUE, cornerRadiusEnd=4, height=14).encode(
            x=alt.X("median_price:Q", title="Median sale price", axis=alt.Axis(format="$,.0s")),
            y=alt.Y("city:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("city:N", title="City"),
                     alt.Tooltip("median_price:Q", title="Median price", format="$,.0f"),
                     alt.Tooltip("pps:Q", title="Approx. $/sq ft", format="$,.0f"),
                     alt.Tooltip("sales:Q", title="Sales", format=",")])
        text = bars.mark_text(align="left", dx=4, color=INK2, fontSize=11).encode(
            text=alt.Text("median_price:Q", format="$,.0f"))
        st.altair_chart((bars + text).properties(height=24 * len(by_city) + 20)
                        .configure_axis(gridColor=GRID, labelColor=INK2, titleColor=INK2)
                        .configure_view(strokeWidth=0), width="stretch")
        st.caption(f"{len(sub):,} sales between {band[0]:,} and {band[1]:,} sq ft; "
                   "cities with fewer than 30 sales in the range are hidden.")

# --------------------------------------------------------------------------- about
with tab_about:
    st.subheader("How it works")
    st.markdown(f"""
- **Data:** {metrics['n_training_sales']:,} single-family sales from 2024-2026, pulled from the
  Maricopa County Assessor's public parcel service and cleaned to remove non-market transfers
  ($10 deeds, related-party sales), multi-home builder deeds, and price outliers.
- **Model:** scikit-learn gradient boosting trained on log price. Inputs are living space,
  lot size, home age, sale month, and location (city, ZIP, Assessor book, coordinates).
  Two extra quantile models (10th and 90th percentile) produce the likely range.
- **Accuracy on held-out sales:** average error **{metrics['MAPE']:.1%}**, typical (median)
  error **{metrics['MdAPE']:.1%}**, **{metrics['within_10pct']:.0%}** of homes within 10%,
  R² **{metrics['R2']:.2f}**.
""")
    st.markdown("""
**Limitations**
- The public data has no bedrooms, bathrooms, pool, view, or condition, so estimates are
  least reliable for luxury and custom homes (about 12-15% typical error in Scottsdale and
  Paradise Valley vs. under 4% in newer tract-home areas).
- Location is taken from the ZIP code, not an exact address.
- This is a portfolio demonstration, not an appraisal.
""")
    st.markdown(f"Full pipeline, SQL cleaning rules, and analysis: [{REPO}]({REPO})")
