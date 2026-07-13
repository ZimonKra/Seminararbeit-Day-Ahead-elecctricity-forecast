#!/usr/bin/env python3
"""
fetch_smard.py — SMARD Daten: Day-Ahead-Preise + Residuallast

Kein API-Key noetig.

Aufruf:
    python fetch_smard.py                          # 2023-01 bis heute
    python fetch_smard.py --start 2021-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import requests

SMARD_BASE    = "https://www.smard.de/app/chart_data"
RESOLUTION    = "hour"
OUT_FILE      = Path(__file__).parent.parent / "data" / "raw" / "smard.csv"
SLEEP_SEC     = 1.5
DEFAULT_START = "2023-01-01"

# Serien die wir ziehen: (filter_id, region, spaltenname)
SERIES = [
    ("4169", "DE-LU", "da_price_eur_mwh"),   # Day-Ahead Preis DE-LU
    ("4359", "DE",    "residual_load_mw"),    # Residuallast (Netzlast minus EE-Einspeisung)
    ("410",  "DE",    "actual_load_mw"),      # Stromverbrauch: Gesamt (Netzlast)
]


def ms_to_utc(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)


def fetch_series(
    filter_id: str,
    region: str,
    col_name: str,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
) -> pd.Series:
    index_url = f"{SMARD_BASE}/{filter_id}/{region}/index_{RESOLUTION}.json"
    r = requests.get(index_url, timeout=30)
    r.raise_for_status()
    all_ts = r.json()["timestamps"]

    relevant = [
        ts for ts in all_ts
        if ms_to_utc(ts) <= end_dt and ms_to_utc(ts) >= start_dt - pd.Timedelta(days=7)
    ]
    print(f"  {col_name}: {len(relevant)} Wochen-Chunks")

    rows = []
    for i, ts_ms in enumerate(relevant, 1):
        week_start = ms_to_utc(ts_ms).date()
        print(f"    [{i:3d}/{len(relevant)}] {week_start} ... ", end="", flush=True)
        try:
            url = f"{SMARD_BASE}/{filter_id}/{region}/{filter_id}_{region}_{RESOLUTION}_{ts_ms}.json"
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            chunk = r.json().get("series", [])
            valid = [[t, v] for t, v in chunk if v is not None]
            rows.extend(valid)
            print(f"OK ({len(valid)})")
        except Exception as e:
            print(f"FEHLER: {e}")
        time.sleep(SLEEP_SEC)

    if not rows:
        return pd.Series(dtype=float, name=col_name)

    df = pd.DataFrame(rows, columns=["ts_ms", col_name])
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    s = df.drop(columns=["ts_ms"]).set_index("timestamp")[col_name].sort_index()
    s = s[~s.index.duplicated(keep="first")]
    return s.loc[start_dt:end_dt]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end",   default=None)
    args = parser.parse_args()

    start_dt = pd.Timestamp(args.start, tz="UTC")
    end_dt   = pd.Timestamp(args.end, tz="UTC") if args.end else pd.Timestamp.now(tz="UTC")

    print(f"SMARD Datenabruf: {start_dt.date()} – {end_dt.date()}")
    print(f"Ausgabe: {OUT_FILE}\n")

    frames = []
    for filter_id, region, col_name in SERIES:
        print(f"\n--- {col_name} (Filter {filter_id}, Region {region}) ---")
        s = fetch_series(filter_id, region, col_name, start_dt, end_dt)
        if len(s) > 0:
            frames.append(s)
            print(f"  => {len(s)} Zeitschritte, min={s.min():.1f} max={s.max():.1f}")
        else:
            print(f"  => Keine Daten")

    if not frames:
        print("Keine Daten erhalten.")
        return

    result = pd.concat(frames, axis=1).sort_index()
    result = result[~result.index.duplicated(keep="first")]

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_FILE)

    print(f"\nGespeichert: {OUT_FILE}")
    print(f"Zeitraum:    {result.index[0]}  –  {result.index[-1]}")
    print(f"Zeilen:      {len(result)}")
    print(f"Spalten:     {list(result.columns)}")


if __name__ == "__main__":
    main()
