# Maricopa County Residential Valuation & Market Pipeline

An end-to-end data pipeline that pulls real single-family home sales from the public
Maricopa County Assessor parcel service, cleans them into a relational SQLite database,
explores what drives prices across the Phoenix metro, and trains a machine-learning
model that predicts sale prices.

**135,079 clean sales (2024-2026) · 31 cities · 130 Assessor books · Random Forest
MAPE 9.2%, R² 0.90 · 69% of homes priced within 10% of their actual sale price**

![Median price by city and size](reports/figures/04_city_by_size_heatmap.png)

---

## Interactive demo

`app.py` is a Streamlit app for pricing a home. Pick a ZIP code, living space, lot size,
year built and sale month, and it returns:

- an estimated sale price, with an 80% likely range from 10th/90th-percentile quantile models
- price per square foot compared with the ZIP median
- the home plotted against every 2024–2026 sale in that ZIP, with hover details
- the most similar recent sales in the ZIP

A second tab compares median prices by city for any home-size range you choose.

```bash
streamlit run app.py
```

The demo uses a compact gradient-boosting model, about 2 MB per model. On held-out
sales it scores 9.3% MAPE, R² 0.91. `src/build_demo.py` rebuilds its assets in
`demo/`: the models plus an anonymized sales table with no parcel numbers or
addresses. In testing, the 80% range contained the actual sale price 77% of the time.

---

## Pipeline

```
Assessor ArcGIS API ──► data/raw/*.csv ──► raw_parcels ──► stg_sales ──► books / properties / sales ──► EDA + ML
     fetch_data.py         (raw text)       ingest.py       clean.py        (relational model, v_model)   eda.py, model.py
```

| Step | Script | Tools | What it does |
|---|---|---|---|
| 0. Fetch | `src/fetch_data.py` | requests | Pages through the Assessor's public parcel service (1,000 records per request, with retry and rate limiting) for single-family parcels (property use code `01xx`) that sold in each year. Writes one raw CSV per year. Owner names and mailing addresses are never requested. |
| 1. Ingest | `src/ingest.py` | Pandas, SQLite | Reads every raw CSV as text, normalizes irregular headers to `snake_case`, trims padded values (the source stores numbers like `"   1,446"`), converts blank/`None`/`NULL` to real nulls, and loads everything into `raw_parcels` in `data/maricopa_housing.db`. |
| 2. Clean & model | `src/clean.py` | Pandas, SQL | Types and standardizes fields, removes non-market and outlier sales with SQL rules, and builds the relational tables plus a `v_model` view. |
| 3. EDA | `src/eda.py` | SQL, Seaborn, Matplotlib | Runs SQL queries against the database to produce 6 charts and `reports/eda_summary.md`. |
| 4. ML | `src/model.py` | scikit-learn | Trains and compares regression pipelines, evaluates them against baselines and on a future-year holdout, and saves the best model. |

### Data source

[Maricopa County Assessor parcel service](https://gis.mcassessor.maricopa.gov/arcgis/rest/services/Parcels/MapServer/0),
public ArcGIS REST endpoint. Each parcel record carries its most recent sale (price
and month), living area, year built, lot size, property use code, Assessor book/map,
situs city and ZIP, centroid latitude/longitude, and the current full cash value (FCV).

### Cleaning & standardization

Pandas handles typing:

- Strips commas and padding from numeric text.
- Parses `MM/DD/YYYY` sale dates.
- Pulls 5-digit ZIPs out of messy values.
- Zero-pads Assessor book codes.
- Standardizes city names (uppercase variants and abbreviations such as `PHX` and `PARADISE VLY` → `Phoenix` and `Paradise Valley`).
- Fills a missing city from the most common city for its ZIP.
- Nulls out impossible build years.

SQL rules inside Python then remove anomalies. Every removal is recorded in the
`cleaning_log` table:

| Rule | Removed | Remaining |
|---|---:|---:|
| Typed, de-duplicated (latest sale per parcel) | – | 141,348 |
| Missing price, date, living space, or location | 785 | 140,563 |
| Nominal-consideration transfer (< $50k: quitclaims, $10 deeds) | 224 | 140,339 |
| Price < 40% of Assessor FCV (related-party / partial-interest transfer) | 447 | 139,892 |
| Price > 3× Assessor FCV (multi-parcel builder or portfolio deed) | 1,860 | 138,032 |
| Living space outside 400–10,000 sq ft | 105 | 137,927 |
| Price per sq ft outside the 1st–99th percentile *for its city* | 2,797 | 135,130 |
| City with fewer than 30 clean sales | 51 | **135,079** |

The "> 3× FCV" rule matters a lot. The rows it catches have a median recorded price of
about $9.7M on roughly 1,900 sq ft homes. These are multi-parcel deeds: builders and
portfolio buyers record one deed covering many homes, and that combined price gets
attached to every parcel in the deed. About 37% are new construction. Left in, these rows would poison both the
medians and the model.

### Database schema

```
books       (book PK, primary_city, n_parcels, center_lat, center_lon)
properties  (apn PK, book FK→books, map, city, zip, puc, const_year, living_space,
             land_size, latitude, longitude, fcv_cur)
sales       (sale_id PK, apn FK→properties, sale_date, sale_year, sale_month,
             sale_price, price_per_sqft)
cleaning_log(step, rule, rows_removed, rows_remaining)
v_model     view: sales ⨝ properties ⨝ books
```

Foreign keys are checked with `PRAGMA foreign_key_check` at the end of every build.

---

## Findings

The county-wide median single-family sale price is **$500,000**.

**Location sets the price level.** Paradise Valley ($4.2M median, $863/sq ft) and
Scottsdale ($1.2M, $462/sq ft) are in a different market from the West Valley. Sun City
($320k), El Mirage ($355k), Buckeye ($408k) and Tolleson ($416k) sit at the bottom.
Phoenix proper, with 28,795 sales, has a median of $469k.

![Median price by city](reports/figures/02_median_price_by_city.png)

**Size is the strongest single driver, and location multiplies it.**

- Living space has a 0.78 Spearman correlation with log price.
- A 2,250–2,750 sq ft home has a median of about $490k in Buckeye, $680k in Phoenix and $1.1M in Scottsdale.
- In the largest size band, Scottsdale's median ($2.5M) is 3.7× Avondale's ($664k).

![Size vs price](reports/figures/03_size_vs_price_hexbin.png)

**Price per square foot has a clear geographic center.** Mapping Assessor books shows
the most expensive land concentrated in Paradise Valley, the Arcadia/Camelback corridor
and central Scottsdale. Price per square foot falls off steadily west of I-17 and toward
the far East Valley. Longitude alone correlates 0.42 with price per sq ft; latitude
barely registers (0.07).

![Assessor book map](reports/figures/05_assessor_book_price_map.png)

![Correlation heatmap](reports/figures/06_correlation_heatmap.png)

Other charts: [price distribution](reports/figures/01_price_distribution.png). Full
tables are in [`reports/eda_summary.md`](reports/eda_summary.md).

---

## Price model

### Setup

The model's features are:

- living space
- lot size
- home age at sale
- latitude and longitude
- months since January 2024
- city, one-hot encoded
- Assessor book and ZIP, target-encoded with scikit-learn's cross-fitted `TargetEncoder` to avoid leakage

The target is `log(price)`, wrapped in a `TransformedTargetRegressor` so predictions and
metrics are reported in dollars. Preprocessing and the regressor live in a single
scikit-learn `Pipeline`. The Assessor's own valuation (FCV) is **never** used as a feature.

### Results: random 80/20 split (27,016 test sales)

| Model | MAPE | Median APE | Within 10% | MAE | R² |
|---|---:|---:|---:|---:|---:|
| Baseline: book median $/sq ft × living space | 15.7% | 12.3% | 41.9% | $117,749 | 0.745 |
| **Random Forest** (300 trees) | **9.2%** | **5.9%** | **68.6%** | **$70,696** | 0.898 |
| Histogram Gradient Boosting | 9.3% | 6.2% | 68.1% | $70,723 | **0.909** |
| *Reference: Assessor full cash value* | *19.2%* | *19.0%* | *12.1%* | *$135,740* | *0.816* |

The Random Forest cuts the naive comparable-sales baseline's error by about 40% and was
kept as the final model. The Assessor's FCV row is shown for context, not as a
competitor. FCV is a mass appraisal set against a lagged valuation date and tends to
run below market, so its percentage error is expected to be higher.

### Results: temporal holdout (train 2024–2025, test 2026, 41,148 sales)

| Model | MAPE | Median APE | Within 10% | R² |
|---|---:|---:|---:|---:|
| Baseline | 17.2% | 13.2% | 39.4% | 0.743 |
| Random Forest | 11.0% | 7.3% | 61.9% | 0.896 |

When the model has never seen any 2026 sale, error rises by about 2 points, which is a
realistic estimate of how it performs on next year's market.

![Predicted vs actual](reports/figures/07_predicted_vs_actual.png)

**What the model relies on.** In permutation importance, shuffling living space
increases MAPE by 17.5 points. ZIP code (+5.5), Assessor book (+4.8) and lot size (+4.2)
come next. City adds little (+0.6) once ZIP, book and coordinates are present, because
those encode location more precisely.

![Feature importance](reports/figures/08_feature_importance.png)

**Where pricing is hardest.** Median error is under 4% in tract-home markets such as
Tolleson, Avondale, Buckeye and Surprise. It rises to 12% in Scottsdale and 15% in
Paradise Valley. There, views, lot quality, remodel condition and custom construction
drive price, and none of those appear in the Assessor fields.

---

## Limitations

- **No bedroom, bathroom, pool or condition data.** The public parcel layer does not
  include them. Adding them (for example from the Assessor's residential characteristics
  extract) is the most direct way to reduce the luxury-market error.
- **Latest sale only.** The parcel layer keeps only the most recent sale per parcel, so
  this is a cross-section of 2024–2026 sales, not a full repeat-sales history.
- Two of the non-market filters use the Assessor's FCV as a reference point, so the
  cleaned set slightly favors sales that look reasonable relative to the Assessor's value.

---

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py            # fetch → ingest → clean → EDA → model
python src/build_demo.py          # rebuild the demo's model + data (optional)
streamlit run app.py              # launch the demo
```

You can also run the steps one at a time:
`python src/fetch_data.py --years 2024 2025 2026`, then `src/ingest.py`, `src/clean.py`,
`src/eda.py` and `src/model.py`.

- The download makes about 140 polite requests and takes a few minutes. Years that are
  already downloaded are skipped.
- Training takes about 5 minutes on a laptop.
- The raw data, the database and the saved model (`models/random_forest.joblib`, about
  330 MB) are rebuilt by the pipeline and are git-ignored.

## Project layout

```
maricopa-housing/
├── app.py                # Streamlit price-estimator demo
├── run_pipeline.py
├── requirements.txt
├── src/
│   ├── fetch_data.py     # step 0: Assessor API → raw CSV
│   ├── ingest.py         # step 1: raw CSV → SQLite raw_parcels
│   ├── clean.py          # step 2: typing, SQL anomaly filters, relational tables
│   ├── eda.py            # step 3: SQL-driven charts + summary
│   ├── model.py          # step 4: scikit-learn pipelines, evaluation, saved model
│   └── build_demo.py     # compact models + lookup tables for the demo
├── demo/                 # demo assets (~7 MB, committed so the app can deploy)
├── data/                 # raw CSVs + maricopa_housing.db (generated)
├── models/               # trained model (generated)
└── reports/
    ├── eda_summary.md
    ├── model_metrics.json
    └── figures/          # 01–08 PNG charts
```
