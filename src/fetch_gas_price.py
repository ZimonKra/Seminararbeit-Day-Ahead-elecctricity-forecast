#!/usr/bin/env python3
"""
fetch_gas_price.py — Rohstoffpreise: TTF Gas + EU ETS CO2 (EUA)

Quelle: Yahoo Finance (yfinance)
  TTF=F  — Dutch TTF Natural Gas Futures (EUR/MWh), europaeischer Gas-Benchmark
  CO2.L  — ICE EUA Futures (EUR/t CO2), EU-Emissionshandel

Beide Preise sind tagesscharf (Handelstage). Beim spaeterem Merge
werden sie per forward-fill auf Stunden uebertragen.

Aufruf:
    python fetch_gas_price.py                          # 2023-01-01 bis heute
    python fetch_gas_price.py --start 2021-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import yfinance as yf

OUT_FILE      = Path(__file__).parent.parent / "data" / "raw" / "commodity_prices.csv"
DEFAULT_START = "2023-01-01"

# (ticker, spaltenname, einheit)
SERIES = [
    ("TTF=F", "ttf_gas_price_eur_mwh", "EUR/MWh"),
    ("CO2.L", "eua_co2_price_eur_t",   "EUR/t CO2"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end",   default=None)
    args = parser.parse_args()

    start = args.start
    end   = args.end or date.today().isoformat()

    print(f"Rohstoffpreise: TTF Gas + EU ETS CO2")
    print(f"Zeitraum: {start} – {end}")
    print(f"Ausgabe:  {OUT_FILE}\n")

    frames = []
    for ticker, col_name, unit in SERIES:
        print(f"  {ticker:8s} ({col_name}) ... ", end="", flush=True)
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            print("KEINE DATEN")
            continue
        s = df["Close"].copy()
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        s.name = col_name
        s.index.name = "date"
        s = s.sort_index().dropna()
        frames.append(s)
        print(f"OK  {len(s)} Handelstage  "
              f"min={s.min():.2f}  max={s.max():.2f}  mean={s.mean():.2f} {unit}")

    if not frames:
        print("Keine Daten erhalten.")
        return

    result = pd.concat(frames, axis=1, sort=True).sort_index()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_FILE)

    print(f"\nGespeichert: {OUT_FILE}")
    print(f"Zeitraum:    {result.index[0].date()}  –  {result.index[-1].date()}")
    print(f"Zeilen:      {len(result)}")
    print(f"Spalten:     {list(result.columns)}")


if __name__ == "__main__":
    main()
