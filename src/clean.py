"""Step 2 - Database modeling & cleaning.

raw_parcels (text) --pandas typing/standardizing--> stg_sales
stg_sales --SQL anomaly filters--> relational model:

    books(book PK, primary_city, n_parcels, center_lat, center_lon)
    properties(apn PK, book FK, map, city, zip, puc, const_year, living_space,
               land_size, latitude, longitude, fcv_cur)
    sales(apn FK, sale_date, sale_year, sale_month, sale_price, price_per_sqft)
    cleaning_log(step, rule, rows_removed, rows_remaining)
    v_model  (view joining the three tables for EDA / ML)
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "maricopa_housing.db"

# Spelling / abbreviation variants seen in situs city fields -> canonical name.
CITY_FIXES = {
    "PHX": "PHOENIX", "PHOENIX AZ": "PHOENIX", "SCOTTSDALE AZ": "SCOTTSDALE",
    "MESA AZ": "MESA", "SUN CITY W": "SUN CITY WEST", "FT MCDOWELL": "FORT MCDOWELL",
    "FOUNTAIN HLS": "FOUNTAIN HILLS", "PARADISE VLY": "PARADISE VALLEY",
    "LITCHFIELD PK": "LITCHFIELD PARK", "GOLD CANYON": "GOLD CANYON",
    "CAVE CREEK AZ": "CAVE CREEK", "NO CITY": None, "UNKNOWN": None,
}


def to_number(s: pd.Series) -> pd.Series:
    """'   1,446' -> 1446.0 ; junk -> NaN"""
    return pd.to_numeric(s.str.replace(r"[,$\s]", "", regex=True), errors="coerce")


def standardize_city(s: pd.Series) -> pd.Series:
    s = (s.fillna("").str.upper().str.replace(r"[^A-Z ]", "", regex=True)
          .str.replace(r"\s+", " ", regex=True).str.strip())
    s = s.replace(CITY_FIXES).replace({"": None})
    return s.str.title()


def build_staging(con: sqlite3.Connection) -> pd.DataFrame:
    raw = pd.read_sql("SELECT * FROM raw_parcels", con)
    df = pd.DataFrame({
        "apn": raw["apn"].str.replace(r"[^0-9A-Za-z]", "", regex=True),
        "book": raw["book"].str.zfill(3),
        "map": raw["map"],
        "city": standardize_city(raw["physical_city"]),
        "zip": raw["physical_zip"].str.extract(r"(\d{5})", expand=False),
        "puc": raw["puc"],
        "const_year": to_number(raw["const_year"]),
        "living_space": to_number(raw["living_space"]),
        "land_size": to_number(raw["land_size"]),
        "latitude": to_number(raw["latitude"]),
        "longitude": to_number(raw["longitude"]),
        "fcv_cur": to_number(raw["fcv_cur"]),
        "sale_price": to_number(raw["sale_price"]),
        "sale_date": pd.to_datetime(raw["sale_date"], format="%m/%d/%Y", errors="coerce"),
    })
    # Fill missing city from the most common city for the same ZIP.
    zip_city = df.dropna(subset=["city", "zip"]).groupby("zip")["city"].agg(lambda x: x.mode().iat[0])
    df["city"] = df["city"].fillna(df["zip"].map(zip_city))
    # Impossible values -> missing (handled by filters below).
    df.loc[(df["const_year"] < 1880) | (df["const_year"] > 2027), "const_year"] = np.nan
    df.loc[df["living_space"] <= 0, "living_space"] = np.nan
    df.loc[df["land_size"] <= 0, "land_size"] = np.nan
    df["sale_year"] = df["sale_date"].dt.year
    df["sale_month"] = df["sale_date"].dt.month
    df["sale_date"] = df["sale_date"].dt.strftime("%Y-%m-%d")
    # Keep one record per parcel (latest sale).
    df = df.sort_values("sale_date").drop_duplicates("apn", keep="last")
    return df


FILTERS = [
    ("missing_core", "sale price, sale date, living space or location missing",
     "sale_price IS NULL OR sale_date IS NULL OR living_space IS NULL "
     "OR latitude IS NULL OR longitude IS NULL OR city IS NULL"),
    ("non_market_nominal", "nominal-consideration transfer (price < $50k: quitclaims, $10 deeds)",
     "sale_price < 50000"),
    ("non_market_vs_fcv", "price < 40% of Assessor full cash value (likely related-party/partial-interest)",
     "fcv_cur IS NOT NULL AND sale_price < 0.40 * fcv_cur"),
    ("bulk_or_portfolio", "price > 3x Assessor value (likely multi-parcel/portfolio deed)",
     "fcv_cur IS NOT NULL AND sale_price > 3.0 * fcv_cur"),
    ("implausible_size", "living space outside 400-10,000 sq ft",
     "living_space < 400 OR living_space > 10000"),
]


def apply_filters(con: sqlite3.Connection) -> list[tuple]:
    log = []
    n0 = con.execute("SELECT COUNT(*) FROM stg_sales").fetchone()[0]
    log.append(("staging", "typed, de-duplicated (latest sale per parcel)", 0, n0))
    con.execute("DROP TABLE IF EXISTS stg_filtered")
    con.execute("CREATE TABLE stg_filtered AS SELECT * FROM stg_sales")
    for step, rule, where in FILTERS:
        cur = con.execute(f"DELETE FROM stg_filtered WHERE {where}")
        left = con.execute("SELECT COUNT(*) FROM stg_filtered").fetchone()[0]
        log.append((step, rule, cur.rowcount, left))

    # Extreme price-per-sqft outliers: trim per city using the 1st/99th percentile
    # (SQLite has no percentile function, so compute bounds in pandas, delete in SQL).
    pps = pd.read_sql("SELECT apn, city, sale_price / living_space AS pps FROM stg_filtered", con)
    bounds = pps.groupby("city")["pps"].quantile([0.01, 0.99]).unstack()
    pps = pps.join(bounds, on="city")
    drop = pps.loc[(pps["pps"] < pps[0.01]) | (pps["pps"] > pps[0.99]), ["apn"]]
    con.execute("CREATE TEMP TABLE drop_apn(apn TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO drop_apn VALUES (?)", drop.itertuples(index=False))
    cur = con.execute("DELETE FROM stg_filtered WHERE apn IN (SELECT apn FROM drop_apn)")
    left = con.execute("SELECT COUNT(*) FROM stg_filtered").fetchone()[0]
    log.append(("pps_outlier", "price/sq ft outside 1st-99th percentile for its city", cur.rowcount, left))

    # Tiny-sample cities make unstable groups for EDA/ML.
    cur = con.execute("""DELETE FROM stg_filtered WHERE city IN (
                           SELECT city FROM stg_filtered GROUP BY city HAVING COUNT(*) < 30)""")
    left = con.execute("SELECT COUNT(*) FROM stg_filtered").fetchone()[0]
    log.append(("small_city", "city with fewer than 30 clean sales", cur.rowcount, left))
    return log


SCHEMA = """
DROP VIEW  IF EXISTS v_model;
DROP TABLE IF EXISTS sales;
DROP TABLE IF EXISTS properties;
DROP TABLE IF EXISTS books;

CREATE TABLE books (
    book         TEXT PRIMARY KEY,
    primary_city TEXT,
    n_parcels    INTEGER,
    center_lat   REAL,
    center_lon   REAL
);
CREATE TABLE properties (
    apn          TEXT PRIMARY KEY,
    book         TEXT NOT NULL REFERENCES books(book),
    map          TEXT,
    city         TEXT NOT NULL,
    zip          TEXT,
    puc          TEXT,
    const_year   INTEGER,
    living_space REAL NOT NULL,
    land_size    REAL,
    latitude     REAL NOT NULL,
    longitude    REAL NOT NULL,
    fcv_cur      REAL
);
CREATE TABLE sales (
    sale_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    apn            TEXT NOT NULL REFERENCES properties(apn),
    sale_date      TEXT NOT NULL,
    sale_year      INTEGER NOT NULL,
    sale_month     INTEGER NOT NULL,
    sale_price     REAL NOT NULL,
    price_per_sqft REAL NOT NULL
);

INSERT INTO books (book, primary_city, n_parcels, center_lat, center_lon)
SELECT book,
       (SELECT city FROM stg_filtered s2 WHERE s2.book = s.book
         GROUP BY city ORDER BY COUNT(*) DESC LIMIT 1),
       COUNT(*), AVG(latitude), AVG(longitude)
FROM stg_filtered s GROUP BY book;

INSERT INTO properties
SELECT apn, book, map, city, zip, puc, CAST(const_year AS INTEGER), living_space,
       land_size, latitude, longitude, fcv_cur
FROM stg_filtered;

INSERT INTO sales (apn, sale_date, sale_year, sale_month, sale_price, price_per_sqft)
SELECT apn, sale_date, CAST(sale_year AS INTEGER), CAST(sale_month AS INTEGER),
       sale_price, sale_price / living_space
FROM stg_filtered;

CREATE INDEX ix_prop_book ON properties(book);
CREATE INDEX ix_prop_city ON properties(city);
CREATE INDEX ix_sales_apn ON sales(apn);

CREATE VIEW v_model AS
SELECT s.sale_id, p.apn, p.book, b.primary_city AS book_city, p.city, p.zip,
       SUBSTR(p.zip, 1, 3) AS zip3, p.puc, p.const_year, p.living_space, p.land_size,
       p.latitude, p.longitude, p.fcv_cur, s.sale_date, s.sale_year, s.sale_month,
       s.sale_price, s.price_per_sqft
FROM sales s
JOIN properties p ON p.apn = s.apn
JOIN books b      ON b.book = p.book;

DROP TABLE stg_filtered;
"""


def main() -> None:
    with sqlite3.connect(DB_PATH) as con:
        stg = build_staging(con)
        stg.to_sql("stg_sales", con, if_exists="replace", index=False)
        log = apply_filters(con)
        con.executescript(SCHEMA)
        pd.DataFrame(log, columns=["step", "rule", "rows_removed", "rows_remaining"]) \
          .to_sql("cleaning_log", con, if_exists="replace", index=False)
        con.execute("PRAGMA foreign_keys = ON")
        bad = con.execute("PRAGMA foreign_key_check").fetchall()
        assert not bad, f"foreign key violations: {bad[:5]}"
        for t in ("books", "properties", "sales"):
            print(f"{t:<11}{con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>9,}")
    print()
    print(pd.DataFrame(log, columns=["step", "rule", "removed", "remaining"]).to_string(index=False))


if __name__ == "__main__":
    main()
