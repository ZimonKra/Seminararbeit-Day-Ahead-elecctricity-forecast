#!/usr/bin/env python3
"""
fetch_calendar.py — Schulferien DE + Installierte PV/Wind-Kapazitaet

Schulferien:
    Quelle: ferien-api.maxleistner.de (kostenlos, kein Key)
    Output: taeglich, Anteil der Bevoelkerung in Schulferien (0–1)
    Bundeslaender gewichtet nach Einwohnerzahl.

Installierte Kapazitaet:
    Quelle: ENTSO-E query_installed_generation_capacity
    Output: jaehrlich (Wind Onshore, Wind Offshore, Solar) in MW
    Wird auf Monatsbasis interpoliert fuer spaetere Normierung.

Aufruf:
    python fetch_calendar.py
    python fetch_calendar.py --start 2023 --end 2026
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import requests
from entsoe import EntsoePandasClient

ROOT     = Path(__file__).parent.parent
RAW      = ROOT / "data" / "raw"
OUT_HOL  = RAW / "school_holidays.csv"
OUT_CAP  = RAW / "installed_capacity.csv"

# Einwohnerzahl DE-Bundeslaender 2023 (Destatis), fuer Gewichtung
STATE_POPULATION = {
    "BB": 2_573_000,  # Brandenburg
    "BE": 3_769_000,  # Berlin
    "BW": 11_280_000, # Baden-Wuerttemberg
    "BY": 13_370_000, # Bayern
    "HB": 676_000,    # Bremen
    "HE": 6_391_000,  # Hessen
    "HH": 1_910_000,  # Hamburg
    "MV": 1_628_000,  # Mecklenburg-Vorpommern
    "NI": 8_140_000,  # Niedersachsen
    "NW": 18_139_000, # Nordrhein-Westfalen
    "RP": 4_161_000,  # Rheinland-Pfalz
    "SH": 2_953_000,  # Schleswig-Holstein
    "SL": 987_000,    # Saarland
    "SN": 4_086_000,  # Sachsen
    "ST": 2_186_000,  # Sachsen-Anhalt
    "TH": 2_126_000,  # Thueringen
}
TOTAL_POP = sum(STATE_POPULATION.values())


# ============================================================
# 1. Schulferien
# ============================================================

def fetch_school_holidays_year(year: int) -> list[dict]:
    url = f"https://ferien-api.maxleistner.de/api/v1/{year}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def build_holiday_series(start_year: int, end_year: int) -> pd.Series:
    """
    Erstellt eine taegl. Serie: Anteil der Bevoelkerung in Schulferien (0..1).
    """
    all_entries = []
    for year in range(start_year, end_year + 1):
        print(f"  Schulferien {year} ... ", end="", flush=True)
        try:
            entries = fetch_school_holidays_year(year)
            all_entries.extend(entries)
            print(f"OK ({len(entries)} Eintraege)")
        except Exception as e:
            print(f"FEHLER: {e}")
        time.sleep(0.5)

    if not all_entries:
        return pd.Series(dtype=float, name="school_holiday_pop_share")

    # Fuer jeden Tag: Summe Bevoelkerungsanteil der Bundeslaender in Ferien
    dates_min = pd.Timestamp(f"{start_year}-01-01")
    dates_max = pd.Timestamp(f"{end_year}-12-31")
    date_range = pd.date_range(dates_min, dates_max, freq="D")

    pop_on_holiday = pd.Series(0.0, index=date_range)

    for entry in all_entries:
        state = entry.get("stateCode", "")
        weight = STATE_POPULATION.get(state, 0) / TOTAL_POP
        if weight == 0:
            continue
        start = pd.Timestamp(entry["start"]).tz_localize(None).normalize()
        end   = pd.Timestamp(entry["end"]).tz_localize(None).normalize()
        mask  = (pop_on_holiday.index >= start) & (pop_on_holiday.index <= end)
        pop_on_holiday[mask] += weight

    # Clamp auf 1.0 (bei Ueberlappungen mehrerer Eintraege)
    pop_on_holiday = pop_on_holiday.clip(upper=1.0)
    pop_on_holiday.name = "school_holiday_pop_share"
    pop_on_holiday.index.name = "date"
    return pop_on_holiday


# ============================================================
# 2. Installierte Kapazitaet (ENTSO-E)
# ============================================================

CAPACITY_TYPES = {
    "Solar":            "installed_solar_mw",
    "Wind Onshore":     "installed_wind_onshore_mw",
    "Wind Offshore":    "installed_wind_offshore_mw",
}


def fetch_installed_capacity(start_year: int, end_year: int, client: EntsoePandasClient) -> pd.DataFrame:
    rows = []
    for year in range(start_year, end_year + 1):
        print(f"  Kapazitaet {year} ... ", end="", flush=True)
        start = pd.Timestamp(f"{year}-01-01", tz="Europe/Berlin")
        end   = pd.Timestamp(f"{year}-12-31", tz="Europe/Berlin")
        try:
            df = client.query_installed_generation_capacity(
                country_code="DE", start=start, end=end, psr_type=None
            )
            row = {"year": year}
            for col in df.columns:
                col_str = str(col).strip()
                for cap_name, out_col in CAPACITY_TYPES.items():
                    if cap_name.lower() in col_str.lower():
                        val = df[col].dropna()
                        if len(val) > 0:
                            row[out_col] = float(val.iloc[-1])
            rows.append(row)
            print(f"OK  Solar={row.get('installed_solar_mw', '?'):.0f} MW  "
                  f"WindOn={row.get('installed_wind_onshore_mw', '?'):.0f} MW  "
                  f"WindOff={row.get('installed_wind_offshore_mw', '?'):.0f} MW")
        except Exception as e:
            print(f"FEHLER: {e}")
            rows.append({"year": year})
        time.sleep(4)

    df_cap = pd.DataFrame(rows).set_index("year")

    # Jaehrliche Werte -> monatliche Interpolation
    # Monatsraster erstellen und jaehrliche Werte auf Jan des Jahres mappen
    monthly_idx = pd.date_range(
        start=f"{start_year}-01-01",
        end=f"{end_year}-12-31",
        freq="MS"
    )
    df_monthly = pd.DataFrame(index=monthly_idx)
    for col in df_cap.columns:
        year_series = pd.Series(
            df_cap[col].values,
            index=pd.to_datetime([f"{y}-01-01" for y in df_cap.index])
        )
        df_monthly[col] = year_series.reindex(monthly_idx).interpolate(method="time")

    df_monthly.index.name = "month"
    return df_monthly


# ============================================================
# Main
# ============================================================

def _load_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=2023)
    parser.add_argument("--end",   type=int, default=2026)
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)

    # --- Schulferien ---
    print(f"\nSchulferien {args.start}–{args.end} ...")
    holidays = build_holiday_series(args.start, args.end)
    if len(holidays) > 0:
        holidays.to_csv(OUT_HOL, header=True)
        print(f"  => {OUT_HOL.name}  ({len(holidays)} Tage)")
        print(f"     Ferientage (>0): {(holidays > 0).sum()}")
        print(f"     Max Bevoelkerungsanteil: {holidays.max():.2%}")

    # --- Installierte Kapazitaet ---
    print(f"\nInstallierte Kapazitaet {args.start}–{args.end} (ENTSO-E) ...")
    env = _load_env(ROOT / ".env")
    entsoe_key = env.get("ENTSOE_API_KEY") or os.environ.get("ENTSOE_API_KEY", "")
    if not entsoe_key:
        print("  ENTSOE_API_KEY fehlt — Kapazitaet wird uebersprungen.")
    else:
        client = EntsoePandasClient(api_key=entsoe_key)
        cap = fetch_installed_capacity(args.start, args.end, client)
        cap.to_csv(OUT_CAP)
        print(f"  => {OUT_CAP.name}  ({len(cap)} Monate)")
        print(cap.to_string())


if __name__ == "__main__":
    main()
