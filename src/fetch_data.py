"""Step 0 - Download raw single-family parcel/sale records from the public
Maricopa County Assessor ArcGIS parcel service and write them as raw CSV files.

Only property and sale attributes are requested. Owner names and mailing
addresses are deliberately NOT downloaded.

Usage:  python src/fetch_data.py --years 2024 2025 2026
"""
import argparse
import csv
import time
from pathlib import Path

import requests

URL = "https://gis.mcassessor.maricopa.gov/arcgis/rest/services/Parcels/MapServer/0/query"
FIELDS = [
    "APN", "BOOK", "MAP", "PHYSICAL_CITY", "PHYSICAL_ZIP", "SALE_DATE", "SALE_PRICE",
    "DEED_DATE", "CONST_YEAR", "LIVING_SPACE", "LAND_SIZE", "PUC", "FCV_CUR",
    "LPV_CUR", "TAX_YR_CUR", "LATITUDE", "LONGITUDE", "JURISDICTION", "CITY_ZONING",
    "SUBNAME",
]
PAGE = 1000
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def fetch_year(session: requests.Session, year: int) -> Path:
    out = RAW_DIR / f"parcels_sfr_{year}.csv"
    if out.exists():
        print(f"{out.name} already downloaded - skipping")
        return out
    where = f"PUC LIKE '01%' AND SALE_DATE LIKE '%/{year}'"
    rows, offset = [], 0
    while True:
        params = {
            "where": where, "outFields": ",".join(FIELDS), "returnGeometry": "false",
            "orderByFields": "OBJECTID", "resultOffset": offset,
            "resultRecordCount": PAGE, "f": "json",
        }
        for attempt in range(5):
            try:
                r = session.get(URL, params=params, timeout=90)
                r.raise_for_status()
                data = r.json()
                if "error" in data:
                    raise RuntimeError(data["error"])
                break
            except Exception as exc:  # network hiccup / server busy
                wait = 5 * (attempt + 1)
                print(f"  retry {attempt + 1} after error: {exc} (sleep {wait}s)")
                time.sleep(wait)
        else:
            raise SystemExit(f"Giving up on {year} at offset {offset}")
        feats = data.get("features", [])
        rows.extend(f["attributes"] for f in feats)
        print(f"  {year}: {len(rows):,} rows", end="\r")
        if not feats or not data.get("exceededTransferLimit"):
            break
        offset += PAGE
        time.sleep(0.5)  # be polite to a public county server
    tmp = out.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        # Write the service's raw names (some with odd spacing/case) - ingest cleans them.
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    print(f"\n  wrote {out.name} ({len(rows):,} rows)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2024, 2025, 2026])
    args = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with requests.Session() as s:
        s.headers["User-Agent"] = "maricopa-housing-portfolio/1.0 (educational)"
        for y in args.years:
            fetch_year(s, y)


if __name__ == "__main__":
    main()
