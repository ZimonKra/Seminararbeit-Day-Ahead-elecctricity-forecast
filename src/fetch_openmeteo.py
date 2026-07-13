#!/usr/bin/env python3
"""
fetch_openmeteo.py — Historische Wetter-Forecasts von Open-Meteo

Verwendet die Historical Forecast API (nicht ERA5) — damit werden die
tatsaechlich publizierten Forecast-Daten gezogen, so wie sie zum Zeitpunkt
der Day-Ahead-Auktion verfuegbar waren.

Standorte: Hamburg (Wind Nord), Frankfurt (Mitte/Last), Muenchen (Solar Sued)

Aufruf:
    python fetch_openmeteo.py                          # 2023-01-01 bis heute
    python fetch_openmeteo.py --start 2021-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import requests

API_URL       = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OUT_FILE      = Path(__file__).parent.parent / "data" / "raw" / "weather_forecast.csv"
SLEEP_SEC     = 2
DEFAULT_START = "2023-01-01"
CHUNK_MONTHS  = 6   # Anfragen in 6-Monats-Bloecken

# Standorte: (name, latitude, longitude)
# Abdeckung nach Ausbauschwerpunkten: Offshore/Onshore Wind Nord, Solar Sued,
# Lastcentren West/Mitte, Flaechen Brandenburg/Sachsen-Anhalt (viel EE-Zubau)
LOCATIONS = [
    ("hamburg",      53.55, 10.00),  # Offshore-Wind-Hub Nordsee
    ("rostock",      54.09, 12.14),  # Offshore-Wind-Hub Ostsee
    ("hannover",     52.37,  9.73),  # Onshore Wind Niedersachsen
    ("magdeburg",    52.13, 11.63),  # Sachsen-Anhalt — hoechste EE-Dichte DE
    ("berlin",       52.52, 13.41),  # Brandenburg — viel Wind + Solar
    ("dortmund",     51.51,  7.47),  # NRW — groesstes Lastzentrum
    ("leipzig",      51.34, 12.37),  # Sachsen — Wind + Solar Ost
    ("kassel",       51.32,  9.50),  # Hessen Mitte
    ("frankfurt",    50.11,  8.68),  # Mitte — Temperatur / Last
    ("stuttgart",    48.78,  9.18),  # BW — Solar Sued
    ("munich",       48.14, 11.58),  # Bayern — Solar
    ("freiburg",     47.99,  7.84),  # Suedbaden — hoechste Sonnenstunden DE
]

HOURLY_VARS = [
    "temperature_2m",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "windspeed_10m",
    "windspeed_100m",
    "cloudcover",
]


def date_chunks(start: date, end: date, months: int):
    """Gibt (chunk_start, chunk_end) Tupel in Schritten von `months` Monaten."""
    from dateutil.relativedelta import relativedelta
    cur = start
    while cur <= end:
        next_start = cur.replace(day=1) + relativedelta(months=months)
        chunk_end  = min(next_start - relativedelta(days=1), end)
        yield cur, chunk_end
        cur = next_start


def fetch_location_chunk(
    name: str, lat: float, lon: float,
    start: date, end: date,
) -> pd.DataFrame | None:
    params = {
        "latitude":  lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date":   end.isoformat(),
        "hourly":     ",".join(HOURLY_VARS),
        "timezone":   "Europe/Berlin",
        "wind_speed_unit": "ms",   # m/s statt km/h
    }
    try:
        r = requests.get(API_URL, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        hourly = data.get("hourly", {})
        df = pd.DataFrame(hourly)
        df["time"] = pd.to_datetime(df["time"]).dt.tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="NaT")
        df = df.dropna(subset=["time"]).set_index("time")
        df.columns = [f"{name}_{col}" for col in df.columns]
        return df
    except Exception as e:
        print(f" FEHLER: {e}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end",   default=None)
    args = parser.parse_args()

    start_d = date.fromisoformat(args.start)
    end_d   = date.fromisoformat(args.end) if args.end else date.today()

    print(f"Open-Meteo Historical Forecast: {start_d} – {end_d}")
    print(f"Standorte: {[l[0] for l in LOCATIONS]}")
    print(f"Variablen: {HOURLY_VARS}")
    print(f"Ausgabe:   {OUT_FILE}\n")

    location_frames: dict[str, list[pd.DataFrame]] = {name: [] for name, _, _ in LOCATIONS}

    chunks = list(date_chunks(start_d, end_d, CHUNK_MONTHS))
    total  = len(chunks) * len(LOCATIONS)
    step   = 0

    for chunk_start, chunk_end in chunks:
        for name, lat, lon in LOCATIONS:
            step += 1
            print(f"[{step:3d}/{total}] {name:10s} {chunk_start} – {chunk_end} ... ", end="", flush=True)
            df = fetch_location_chunk(name, lat, lon, chunk_start, chunk_end)
            if df is not None:
                location_frames[name].append(df)
                print(f"OK ({len(df)} Stunden)")
            else:
                print("FEHLER")
            time.sleep(SLEEP_SEC)

    # Alle Standorte zusammenfuehren
    loc_series = []
    for name, _, _ in LOCATIONS:
        frames = location_frames[name]
        if frames:
            combined = pd.concat(frames).sort_index()
            combined = combined[~combined.index.duplicated(keep="first")]
            loc_series.append(combined)

    if not loc_series:
        print("Keine Daten erhalten.")
        return

    result = pd.concat(loc_series, axis=1).sort_index()

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_FILE)

    print(f"\nGespeichert: {OUT_FILE}")
    print(f"Zeitraum:    {result.index[0]}  –  {result.index[-1]}")
    print(f"Zeilen:      {len(result)}")
    print(f"Spalten ({len(result.columns)}): {list(result.columns)}")


if __name__ == "__main__":
    main()
