"""Build the small, deployable assets the Streamlit demo (app.py) needs.

  demo/model_point.joblib   gradient-boosting price model (median estimate)
  demo/model_q10.joblib     10th-percentile quantile model  } 80% price range
  demo/model_q90.joblib     90th-percentile quantile model  }
  demo/zip_lookup.csv       ZIP -> city, Assessor book, centroid, typical home
  demo/sales_lite.csv.gz    anonymized clean sales (no APN / address) for comps & charts
  demo/metrics.json         holdout accuracy + interval coverage shown in the app

The 300+ MB Random Forest from model.py is too large to deploy; histogram gradient
boosting scores within 0.1 pt MAPE of it and saves to a few MB.
"""
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model import DB_PATH, FEATURES, SEED, load, metrics, preprocessor

OUT = Path(__file__).resolve().parents[1] / "demo"


def hgb(loss="squared_error", quantile=None) -> TransformedTargetRegressor:
    kw = dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20,
              l2_regularization=1.0, early_stopping=True, random_state=SEED, loss=loss)
    if quantile is not None:
        kw["quantile"] = quantile
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", preprocessor()),
                            ("model", HistGradientBoostingRegressor(**kw))]),
        func=np.log, inverse_func=np.exp)


def build_models(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["sale_price"]
    specs = {"point": hgb(), "q10": hgb("quantile", 0.10), "q90": hgb("quantile", 0.90)}

    # Honest evaluation on a held-out 20% before refitting on everything.
    tr, te = train_test_split(df.index, test_size=0.2, random_state=SEED)
    preds = {k: m.fit(X.loc[tr], y.loc[tr]).predict(X.loc[te]) for k, m in specs.items()}
    yt = y.loc[te].to_numpy()
    report = metrics(yt, preds["point"])
    report["interval_coverage"] = float(((yt >= preds["q10"]) & (yt <= preds["q90"])).mean())
    report["median_interval_width_pct"] = float(np.median((preds["q90"] - preds["q10"]) / preds["point"]))
    print(f"point MAPE {report['MAPE']:.1%}  R2 {report['R2']:.3f}  "
          f"80% interval coverage {report['interval_coverage']:.1%}")

    for k, m in specs.items():
        m.fit(X, y)
        joblib.dump(m, OUT / f"model_{k}.joblib", compress=3)
    return report


def build_tables(df: pd.DataFrame) -> None:
    with sqlite3.connect(DB_PATH) as con:
        zips = pd.read_sql("""
            SELECT zip, city, book, COUNT(*) AS n, AVG(latitude) AS lat, AVG(longitude) AS lon
            FROM v_model WHERE zip IS NOT NULL GROUP BY zip, city, book""", con)
    # One row per ZIP: dominant city + dominant Assessor book, sales-weighted centroid.
    zips["wlat"], zips["wlon"] = zips["lat"] * zips["n"], zips["lon"] * zips["n"]
    agg = zips.groupby("zip").agg(n=("n", "sum"), wlat=("wlat", "sum"), wlon=("wlon", "sum"))
    top = zips.sort_values("n", ascending=False).drop_duplicates("zip").set_index("zip")
    look = pd.DataFrame({
        "city": top["city"], "book": top["book"],
        "latitude": agg["wlat"] / agg["n"], "longitude": agg["wlon"] / agg["n"], "n_sales": agg["n"],
    })
    typical = df.groupby("zip").agg(med_sqft=("living_space", "median"),
                                    med_lot=("land_size", "median"),
                                    med_year=("const_year", "median"),
                                    med_price=("sale_price", "median"))
    look = look.join(typical).query("n_sales >= 20").sort_index()
    look.to_csv(OUT / "zip_lookup.csv", index_label="zip", float_format="%.5f")

    lite = df[["city", "zip", "living_space", "land_size", "const_year", "sale_year",
               "sale_month", "sale_price"]].copy()
    lite.to_csv(OUT / "sales_lite.csv.gz", index=False, compression="gzip")
    print(f"zip_lookup: {len(look)} ZIPs | sales_lite: {len(lite):,} rows")


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    df["zip"] = df["zip"].astype(str)
    report = build_models(df)
    build_tables(df)
    report["n_training_sales"] = int(len(df))
    report["sale_months"] = [int(df["sale_t"].min()), int(df["sale_t"].max())]
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:<22}{f.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
