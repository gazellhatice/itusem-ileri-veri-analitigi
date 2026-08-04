# -*- coding: utf-8 -*-
"""Convert elektrik_veri.xlsx sheets to parquet for faster notebook loads."""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "elektrik_veri.xlsx"
OUT = ROOT / "data" / "parquet"
OUT.mkdir(parents=True, exist_ok=True)

MAPPING = {
    "Tahsilat": "tahsilat",
    "Tahsilat 1": "tahsilat_1",
    "Tahakkuk": "tahakkuk_hamamozu",
    "Tahakkuk 1": "tahakkuk_gumushacikoy",
    "Tahakkuk 2": "tahakkuk_goynucek",
}


def sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].astype("string")
    return out


def main() -> None:
    print(f"Reading {SRC}", flush=True)
    xls = pd.ExcelFile(SRC)
    for sheet, name in MAPPING.items():
        dest = OUT / f"{name}.parquet"
        if dest.exists():
            print(f"skip existing {dest.name}", flush=True)
            continue
        print(f"reading {sheet} ...", flush=True)
        df = sanitize_for_parquet(pd.read_excel(xls, sheet_name=sheet))
        print(f"{name}: {df.shape}", flush=True)
        df.to_parquet(dest, index=False)
        print(f"saved {dest}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)
