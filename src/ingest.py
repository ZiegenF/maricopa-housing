"""Step 1 - Ingestion & storage.

Reads every raw CSV in data/raw, normalizes irregular headers, and loads the
records *as text* into a `raw_parcels` table in maricopa_housing.db. Typing and
cleaning happen in step 2 so the raw layer stays a faithful copy of the source.
"""
import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "maricopa_housing.db"


def clean_header(name: str) -> str:
    """'  Physical City ' -> 'physical_city', 'FCV_CUR' -> 'fcv_cur'."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)  # camelCase -> camel_case
    return re.sub(r"_+", "_", name).strip("_").lower()


def read_raw(path: Path) -> pd.DataFrame:
    # Everything as string: the source pads numbers ('   1,446') and mixes blanks/None.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [clean_header(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.apply(lambda s: s.str.strip())
    df = df.replace({"": None, "None": None, "null": None, "NULL": None})
    df["source_file"] = path.name
    return df


def main() -> None:
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit("No raw files - run src/fetch_data.py first.")
    frames = [read_raw(f) for f in files]
    raw = pd.concat(frames, ignore_index=True)
    with sqlite3.connect(DB_PATH) as con:
        raw.to_sql("raw_parcels", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_raw_apn ON raw_parcels(apn)")
        n = con.execute("SELECT COUNT(*) FROM raw_parcels").fetchone()[0]
    print(f"Loaded {n:,} raw rows from {len(files)} file(s) into {DB_PATH.name}:raw_parcels")
    print("Columns:", ", ".join(raw.columns))


if __name__ == "__main__":
    main()
