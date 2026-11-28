"""Run the whole pipeline: fetch -> ingest -> clean -> EDA -> model."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
for step in ("fetch_data", "ingest", "clean", "eda", "model"):
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, str(SRC / f"{step}.py")], check=True, cwd=SRC.parent)
