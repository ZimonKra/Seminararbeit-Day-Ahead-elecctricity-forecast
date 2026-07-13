#!/usr/bin/env python3
"""
fetch_history.py — Historische ENTSO-E Trainingsdaten

Zieht Day-Ahead-Forecast-Daten (publizierte Forecasts, keine Istwerte):
  - Load Forecast
  - Solar- und Wind-Forecast

Aufruf:
    python fetch_history.py                          # 2023-01 bis letzten Monat
    python fetch_history.py --start 2021-01 --end 2024-12
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from entsoe import EntsoePandasClient
from dateutil.relativedelta import relativedelta

DE_AREA    = "DE"
OUT_FILE   = Path(__file__).parent.parent / "data" / "raw" / "features_history.csv"
SLEEP_SEC  = 6
DEFAULT_START = "2023-01"


def _load_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        result[key.strip()] = value.strip().strip('"').strip("'")
    return result


def fetch_load_month(year: int, month: int, client: EntsoePandasClient) -> pd.Series | None:
    start = pd.Timestamp(year=year, month=month, day=1, tz="Europe/Berlin")
    end   = start + relativedelta(months=1)
    try:
        result = client.query_load_forecast(country_code=DE_AREA, start=start, end=end)
        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        result = result.sort_index().dropna()
        result.name = "da_load_forecast_mw"
        return result if len(result) > 0 else None
    except Exception as e:
        print(f" FEHLER: {e}")
        return None


def fetch_solar_wind_month(year: int, month: int, client: EntsoePandasClient) -> pd.DataFrame | None:
    start = pd.Timestamp(year=year, month=month, day=1, tz="Europe/Berlin")
    end   = start + relativedelta(months=1)
    try:
        result = client.query_wind_and_solar_forecast(
            country_code=DE_AREA, start=start, end=end, psr_type=None
        )
        if isinstance(result, pd.DataFrame) and result.empty:
            return None

        if isinstance(result.columns, pd.MultiIndex):
            result.columns = [" - ".join(str(c) for c in col).strip(" -") for col in result.columns]

        col_map: dict[str, str] = {}
        for col in result.columns:
            cl = col.lower()
            if "solar" in cl:       col_map[col] = "da_solar_mw"
            elif "onshore" in cl:   col_map[col] = "da_wind_onshore_mw"
            elif "offshore" in cl:  col_map[col] = "da_wind_offshore_mw"
            elif "wind" in cl:      col_map[col] = "da_wind_onshore_mw"
        result = result.rename(columns=col_map).sort_index()

        wind_cols = [c for c in result.columns if "wind" in c]
        if wind_cols:
            result["da_wind_total_mw"] = result[wind_cols].sum(axis=1)

        return result if len(result) > 0 else None
    except Exception as e:
        print(f" FEHLER: {e}")
        return None


def iter_months(start_ym: str, end_ym: str):
    sy, sm = int(start_ym[:4]), int(start_ym[5:7])
    ey, em = int(end_ym[:4]), int(end_ym[5:7])
    cur = date(sy, sm, 1)
    end = date(ey, em, 1)
    while cur <= end:
        yield cur.year, cur.month
        cur = (cur.replace(day=1) + relativedelta(months=1))


def last_complete_month() -> str:
    today = date.today()
    last = today.replace(day=1) - relativedelta(months=1)
    return last.strftime("%Y-%m")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end",   default=None)
    args = parser.parse_args()

    end_ym = args.end or last_complete_month()

    env = _load_env(Path(__file__).parent.parent / ".env")
    entsoe_key = env.get("ENTSOE_API_KEY") or os.environ.get("ENTSOE_API_KEY", "")
    if not entsoe_key:
        print("Fehler: ENTSOE_API_KEY fehlt.")
        raise SystemExit(1)

    client = EntsoePandasClient(api_key=entsoe_key)
    months = list(iter_months(args.start, end_ym))

    print(f"EW1 Historische Daten: {args.start} – {end_ym} ({len(months)} Monate)")
    print(f"Ausgabe: {OUT_FILE}\n")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    all_frames = []
    for i, (year, month) in enumerate(months, 1):
        ym = f"{year}-{month:02d}"
        print(f"[{i:3d}/{len(months)}] {ym} ...", end="  ", flush=True)

        load = fetch_load_month(year, month, client)
        time.sleep(SLEEP_SEC)
        sw   = fetch_solar_wind_month(year, month, client)
        time.sleep(SLEEP_SEC)

        if load is None and sw is None:
            print("KEIN DATEN")
            continue

        parts = [p for p in [load, sw] if p is not None]
        combined = pd.concat(parts, axis=1)
        all_frames.append(combined)

        cols = list(combined.columns)
        print(f"OK  {len(combined)} Zeilen  {cols}")

    if not all_frames:
        print("Keine Daten erhalten.")
        return

    result = pd.concat(all_frames).sort_index()
    result = result[~result.index.duplicated(keep="first")]
    result.to_csv(OUT_FILE)

    print(f"\nGespeichert: {OUT_FILE}")
    print(f"Zeitraum:    {result.index[0]}  –  {result.index[-1]}")
    print(f"Zeilen:      {len(result)}")
    print(f"Spalten:     {list(result.columns)}")


if __name__ == "__main__":
    main()
