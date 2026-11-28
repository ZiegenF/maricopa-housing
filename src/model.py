"""Step 4 - Machine learning & prediction.

Pulls the clean view from SQLite into a scikit-learn Pipeline and predicts sale
price. Trains on log(price); reports MAPE / MAE / R^2 in dollars.

Evaluations
  * random 80/20 split            - headline metrics
  * temporal holdout              - train on 2024-2025, test on 2026 sales
  * baselines                     - $/sqft-by-Assessor-book rule, and the Assessor's
                                    own full cash value (reference only; FCV is never a feature)
"""
import json
import sqlite3
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

from eda import BLUE, INK, INK2, SEQ, SURFACE, count_colorbar, dollars  # shared chart styling

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "maricopa_housing.db"
FIG = ROOT / "reports" / "figures"
SEED = 42

NUMERIC = ["living_space", "land_size", "home_age", "latitude", "longitude", "sale_t"]
LOW_CARD = ["city"]
HIGH_CARD = ["book", "zip"]
FEATURES = NUMERIC + LOW_CARD + HIGH_CARD


def load() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql("""
            SELECT book, city, zip, const_year, living_space, land_size, latitude, longitude,
                   sale_year, sale_month, sale_price, fcv_cur
            FROM v_model""", con)
    df["home_age"] = df["sale_year"] - df["const_year"]
    df["sale_t"] = (df["sale_year"] - 2024) * 12 + df["sale_month"]  # months since Dec-2023
    return df


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("city", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                               sparse_output=False), LOW_CARD),
        # Book/ZIP have hundreds of levels: cross-fitted target encoding avoids leakage.
        ("geo", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("te", TargetEncoder(target_type="continuous", random_state=SEED))]),
         HIGH_CARD),
    ], verbose_feature_names_out=False)


def make_model(kind: str) -> TransformedTargetRegressor:
    if kind == "random_forest":
        reg = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                    n_jobs=-1, random_state=SEED)
    else:
        reg = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
                                            min_samples_leaf=20, l2_regularization=1.0,
                                            early_stopping=True, random_state=SEED)
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", preprocessor()), ("model", reg)]),
        func=np.log, inverse_func=np.exp)


def metrics(y, pred) -> dict:
    ape = np.abs(pred - y) / y
    return {"MAPE": float(mean_absolute_percentage_error(y, pred)),
            "MdAPE": float(np.median(ape)),
            "within_10pct": float((ape <= 0.10).mean()),
            "MAE": float(mean_absolute_error(y, pred)),
            "R2": float(r2_score(y, pred)),
            "R2_log": float(r2_score(np.log(y), np.log(pred))),
            "n_test": int(len(y))}


def book_pps_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Naive comp rule: median $/sqft of the Assessor book x living space."""
    pps = (train["sale_price"] / train["living_space"])
    book_pps = pps.groupby(train["book"]).median()
    rate = test["book"].map(book_pps).fillna(pps.median())
    return (rate * test["living_space"]).to_numpy()


def fmt(m: dict) -> str:
    return (f"MAPE {m['MAPE']:.1%} | MdAPE {m['MdAPE']:.1%} | within 10% {m['within_10pct']:.1%}"
            f" | MAE ${m['MAE']:,.0f} | R2 {m['R2']:.3f}")


def plot_pred_vs_actual(y, pred, name):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    hb = ax.hexbin(y, pred, gridsize=60, bins="log", cmap=SEQ, mincnt=1, xscale="log",
                   yscale="log", linewidths=0.2, edgecolors=SURFACE)
    lo, hi = np.percentile(y, [0.5, 99.5])
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, ls="--", label="perfect prediction")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ticks = [t for t in (2.5e5, 5e5, 1e6, 2e6, 4e6) if lo <= t <= hi]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mtick.FixedLocator(ticks))
        axis.set_major_formatter(dollars)
        axis.set_minor_formatter(mtick.NullFormatter())
    ax.set(xlabel="Actual sale price", ylabel="Predicted sale price",
           title=f"{name}: predicted vs actual (test set)")
    ax.legend(loc="upper left", frameon=False)
    cb = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.01); count_colorbar(cb)
    cb.set_label("sales per cell (log)")
    fig.tight_layout(); fig.savefig(FIG / "07_predicted_vs_actual.png", dpi=150, bbox_inches="tight", pad_inches=0.2); plt.close(fig)


def plot_importance(model, X, y):
    idx = np.random.default_rng(SEED).choice(len(X), size=min(5000, len(X)), replace=False)
    r = permutation_importance(model, X.iloc[idx], y.iloc[idx], n_repeats=5,
                               random_state=SEED, n_jobs=-1,
                               scoring="neg_mean_absolute_percentage_error")
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values()
    labels = {"living_space": "Living space", "land_size": "Lot size", "home_age": "Home age",
              "latitude": "Latitude", "longitude": "Longitude", "sale_t": "Sale month",
              "city": "City", "book": "Assessor book", "zip": "ZIP code"}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh([labels[c] for c in imp.index], imp.values * 100, color=BLUE, height=0.65)
    for yv, v in enumerate(imp.values * 100):
        ax.text(v, yv, f"  +{v:.1f} pts", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, imp.max() * 100 * 1.25)
    ax.set(xlabel="MAPE increase when feature is shuffled (percentage points)",
           title="Permutation importance - what the model relies on")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "08_feature_importance.png", dpi=150, bbox_inches="tight", pad_inches=0.2); plt.close(fig)
    return imp


def main():
    df = load()
    X, y = df[FEATURES], df["sale_price"]
    tr, te = train_test_split(df.index, test_size=0.2, random_state=SEED)
    results = {"n_rows": int(len(df)), "features": FEATURES, "random_split": {}, "temporal": {}}

    print(f"{len(df):,} clean sales | train {len(tr):,} / test {len(te):,}\n")
    base = book_pps_baseline(df.loc[tr], df.loc[te])
    results["random_split"]["baseline_book_pps"] = metrics(y.loc[te], base)
    print(f"{'baseline $/sqft x book':<24}{fmt(results['random_split']['baseline_book_pps'])}")
    fcv = df.loc[te, "fcv_cur"]
    ok = fcv.notna()
    results["random_split"]["reference_assessor_fcv"] = metrics(y.loc[te][ok], fcv[ok])
    print(f"{'(ref) Assessor FCV':<24}{fmt(results['random_split']['reference_assessor_fcv'])}")

    fitted = {}
    for kind in ("random_forest", "hist_gradient_boosting"):
        m = make_model(kind).fit(X.loc[tr], y.loc[tr])
        pred = m.predict(X.loc[te])
        results["random_split"][kind] = metrics(y.loc[te], pred)
        fitted[kind] = (m, pred)
        print(f"{kind:<24}{fmt(results['random_split'][kind])}")

    best = min(fitted, key=lambda k: results["random_split"][k]["MAPE"])
    results["best_model"] = best
    model, pred = fitted[best]
    pretty = best.replace("_", " ").title()
    plot_pred_vs_actual(y.loc[te].to_numpy(), pred, pretty)
    imp = plot_importance(model, X.loc[te], y.loc[te])
    results["permutation_importance_mape_pts"] = {k: round(float(v) * 100, 2) for k, v in imp.items()}

    # Error by city for the best model - where is the Valley hardest to price?
    err = pd.DataFrame({"city": df.loc[te, "city"], "ape": np.abs(pred - y.loc[te]) / y.loc[te]})
    by_city = err.groupby("city")["ape"].agg(["size", "median"]).query("size >= 100")
    results["mdape_by_city"] = by_city["median"].round(4).sort_values().to_dict()

    # Temporal holdout: can a model trained on 2024-25 price 2026 sales?
    past, future = df.index[df["sale_year"] <= 2025], df.index[df["sale_year"] == 2026]
    if len(future):
        mt = make_model(best).fit(X.loc[past], y.loc[past])
        results["temporal"][best] = metrics(y.loc[future], mt.predict(X.loc[future]))
        results["temporal"]["baseline_book_pps"] = metrics(
            y.loc[future], book_pps_baseline(df.loc[past], df.loc[future]))
        print(f"\nTemporal holdout (train 2024-25 -> test 2026, n={len(future):,})")
        print(f"{'baseline $/sqft x book':<24}{fmt(results['temporal']['baseline_book_pps'])}")
        print(f"{best:<24}{fmt(results['temporal'][best])}")

    # Final model on all data for scoring new homes.
    final = make_model(best).fit(X, y)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / f"{best}.joblib", compress=3)
    (ROOT / "reports" / "model_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nBest: {best}. Saved models/{best}.joblib and reports/model_metrics.json")


if __name__ == "__main__":
    main()
