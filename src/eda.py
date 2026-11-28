"""Step 3 - Exploratory data analysis.

Every chart is driven by a SQL query against maricopa_housing.db.
Figures -> reports/figures/*.png, key numbers -> reports/eda_summary.md
"""
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib import patheffects
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "maricopa_housing.db"
FIG = ROOT / "reports" / "figures"

# Palette (validated reference palette): one sequential hue, blue<->red diverging.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, BLUE_DARK = "#2a78d6", "#104281"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])

sns.set_theme(style="white", rc={
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 13, "text.parse_math": False, "axes.titleweight": "bold", "axes.titlelocation": "left",
})
dollars = mtick.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M" if x >= 1e6 else f"${x/1e3:.0f}k")


def count_colorbar(cb):
    """Plain '1', '10', '1,000' labels on a log-scaled count colorbar."""
    cb.ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    cb.ax.yaxis.set_minor_formatter(mtick.NullFormatter())
    cb.outline.set_visible(False)


def q(con, sql, **params) -> pd.DataFrame:
    return pd.read_sql(sql, con, params=params)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("  wrote", name)


def price_distribution(con):
    df = q(con, "SELECT sale_price FROM v_model")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(df["sale_price"], log_scale=True, bins=70, color=BLUE, edgecolor=SURFACE,
                 linewidth=0.8, ax=ax)
    med = df["sale_price"].median()
    ax.axvline(med, color=INK, lw=1.2, ls="--")
    ax.text(med * 1.04, ax.get_ylim()[1] * 0.92, f"median ${med:,.0f}", color=INK, fontsize=9)
    ax.xaxis.set_major_formatter(dollars)
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax.set(xlabel="Sale price (log scale)", ylabel="Sales",
           title="Single-family sale prices, Maricopa County 2024-2026")
    ax.grid(axis="x", visible=False)
    save(fig, "01_price_distribution.png")
    return med


def city_medians(con):
    df = q(con, "SELECT city, sale_price, price_per_sqft FROM v_model")
    g = (df.groupby("city").agg(n=("sale_price", "size"), median_price=("sale_price", "median"),
                                median_pps=("price_per_sqft", "median"))
           .query("n >= 300").sort_values("median_price"))
    fig, ax = plt.subplots(figsize=(9, max(5, 0.32 * len(g))))
    ax.barh(g.index, g["median_price"], color=BLUE, height=0.7)
    for y, (v, pps, n) in enumerate(zip(g["median_price"], g["median_pps"], g["n"])):
        ax.text(v, y, f"  ${v/1e3:,.0f}k  (${pps:,.0f}/sqft, n={n:,})",
                va="center", fontsize=8, color=INK2)
    ax.xaxis.set_major_formatter(dollars)
    ax.set_xlim(0, g["median_price"].max() * 1.45)
    ax.set(xlabel="Median sale price", ylabel=None,
           title="Median sale price by city (cities with 300+ sales)")
    ax.grid(axis="y", visible=False)
    save(fig, "02_median_price_by_city.png")
    return g


def size_vs_price(con):
    df = q(con, "SELECT living_space, sale_price FROM v_model")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    hb = ax.hexbin(df["living_space"], df["sale_price"], gridsize=70, bins="log",
                   cmap=SEQ, mincnt=1, xscale="linear", yscale="log", linewidths=0.2,
                   edgecolors=SURFACE)
    bands = df.assign(band=(df["living_space"] // 250) * 250 + 125).groupby("band")
    med = bands["sale_price"].median()[bands.size() >= 50]
    ax.plot(med.index, med.values, color=INK, lw=2, label="median price per 250 sq ft band")
    ax.set_xlim(400, 6000)
    ax.yaxis.set_major_formatter(dollars)
    ax.set(xlabel="Living space (sq ft)", ylabel="Sale price (log scale)",
           title="Bigger homes sell for more - but location adds the spread")
    ax.legend(loc="upper left", frameon=False)
    cb = fig.colorbar(hb, ax=ax, pad=0.01)
    cb.set_label("sales per cell (log)")
    count_colorbar(cb)
    save(fig, "03_size_vs_price_hexbin.png")


def size_city_heatmap(con, top_cities):
    df = q(con, "SELECT city, living_space, sale_price FROM v_model")
    df = df[df["city"].isin(top_cities)]
    edges = [0, 1250, 1750, 2250, 2750, 3500, 1e9]
    labels = ["<1,250", "1,250-1,750", "1,750-2,250", "2,250-2,750", "2,750-3,500", "3,500+"]
    df["size_band"] = pd.cut(df["living_space"], edges, labels=labels, right=False)
    pv = df.pivot_table(index="city", columns="size_band", values="sale_price",
                        aggfunc="median", observed=False)
    cnt = df.pivot_table(index="city", columns="size_band", values="sale_price",
                         aggfunc="size", observed=False)
    pv = pv.where(cnt >= 20)  # suppress noisy cells
    pv = pv.loc[pv.median(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(pv) + 1.8))
    sns.heatmap(pv / 1e3, cmap=SEQ, annot=True, fmt=".0f", linewidths=2, linecolor=SURFACE,
                cbar_kws={"label": "median sale price ($k)"}, ax=ax,
                annot_kws={"fontsize": 8})
    ax.set(xlabel="Living space (sq ft)", ylabel=None,
           title="Median price ($k) by city and home size  -  blank = fewer than 20 sales")
    ax.grid(False)
    save(fig, "04_city_by_size_heatmap.png")
    return pv


def book_map(con):
    df = q(con, """
        SELECT p.book, b.primary_city, AVG(p.latitude) AS lat, AVG(p.longitude) AS lon,
               COUNT(*) AS n, AVG(s.price_per_sqft) AS mean_pps
        FROM sales s JOIN properties p USING (apn) JOIN books b USING (book)
        GROUP BY p.book HAVING n >= 30
    """)
    pps = q(con, "SELECT book, price_per_sqft FROM v_model")
    df = df.set_index("book").join(pps.groupby("book")["price_per_sqft"].median().rename("median_pps"))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sc = ax.scatter(df["lon"], df["lat"], c=df["median_pps"], cmap=SEQ, s=np.sqrt(df["n"]) * 6,
                    edgecolors=SURFACE, linewidths=0.8,
                    vmin=df["median_pps"].quantile(0.02), vmax=df["median_pps"].quantile(0.98))
    # Orient the viewer with city names at the centroid of each big city's sales.
    cent = q(con, """SELECT city, AVG(latitude) AS lat, AVG(longitude) AS lon, COUNT(*) AS n
                     FROM v_model GROUP BY city HAVING n >= 2500""")
    halo = [patheffects.withStroke(linewidth=3, foreground=SURFACE)]
    for r in cent.itertuples():
        ax.text(r.lon, r.lat, r.city, fontsize=8, color=INK, ha="center", va="center",
                fontweight="bold", path_effects=halo)
    ax.set_aspect(1 / np.cos(np.radians(33.5)))
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title="Median $/sq ft by Assessor book (dot size = number of sales)")
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.01)
    cb.set_label("median price per sq ft")
    cb.outline.set_visible(False)
    save(fig, "05_assessor_book_price_map.png")
    return df


def correlation(con):
    df = q(con, """SELECT sale_price, price_per_sqft, living_space, land_size, const_year,
                          latitude, longitude, sale_year FROM v_model""")
    df["log_sale_price"] = np.log(df.pop("sale_price"))
    df = df[["log_sale_price", "price_per_sqft", "living_space", "land_size", "const_year",
             "latitude", "longitude", "sale_year"]]
    corr = df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    corr_lt = corr.iloc[1:, :-1]  # drop the trivial 1.00 diagonal
    mask = np.triu(np.ones_like(corr_lt, dtype=bool), k=1)
    sns.heatmap(corr_lt, mask=mask, cmap=DIV, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                linewidths=2, linecolor=SURFACE, square=True, annot_kws={"fontsize": 8},
                cbar_kws={"label": "Spearman correlation", "shrink": 0.8}, ax=ax)
    ax.set_title("What moves with price? (Spearman rank correlation)")
    ax.grid(False)
    save(fig, "06_correlation_heatmap.png")
    return corr


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        n = q(con, "SELECT COUNT(*) AS n FROM v_model")["n"][0]
        med = price_distribution(con)
        cities = city_medians(con)
        size_vs_price(con)
        top = cities.sort_values("n", ascending=False).head(14).index
        size_city_heatmap(con, top)
        books = book_map(con)
        corr = correlation(con)
        log = q(con, "SELECT * FROM cleaning_log")

    lines = [
        "# EDA summary", "",
        f"Clean single-family sales analysed: **{n:,}** (county-wide median **${med:,.0f}**)", "",
        "## Cleaning funnel", "", log.to_markdown(index=False), "",
        "## Median price by city (300+ sales)", "",
        cities.sort_values("median_price", ascending=False)
              .assign(median_price=lambda d: d.median_price.map("${:,.0f}".format),
                      median_pps=lambda d: d.median_pps.map("${:,.0f}".format))
              .to_markdown(), "",
        "## Highest $/sq ft Assessor books (30+ sales)", "",
        books.nlargest(10, "median_pps")[["primary_city", "n", "median_pps"]]
             .assign(median_pps=lambda d: d.median_pps.map("${:,.0f}".format)).to_markdown(), "",
        "## Spearman correlation with log(sale price)", "",
        corr["log_sale_price"].drop("log_sale_price").sort_values(ascending=False)
            .round(3).to_frame("rho").to_markdown(),
    ]
    (ROOT / "reports" / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("  wrote eda_summary.md")


if __name__ == "__main__":
    main()
