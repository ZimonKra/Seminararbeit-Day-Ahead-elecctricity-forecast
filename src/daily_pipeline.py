#!/usr/bin/env python3
"""
daily_pipeline.py — Eigenstaendiger 11-Uhr-Lauf fuer die Live-Challenge.

Vor 12:00 Uhr CET muss die Prognose fuer D+1 eingereicht werden.
Dieses Skript zieht um ~11:00 Uhr live alle Daten die wir VOR 12:00 Uhr haben:

  Live-Fetches (immer fuer ~14 Tage zurueck plus D+1 wo verfuegbar):
    - SMARD            DA-Preis (bis D-1), Netzlast Ist, Residuallast (bis D-2)
    - ENTSO-E          Load-Forecast (bis D+1 wo publiziert), Wind/Solar (bis D-1)
    - Open-Meteo       Wetter-Forecast (bis D+1 oder weiter)
    - Yahoo Finance    TTF-Gas + EUA-CO2 Schlusskurse

  Stationaer (aus data/raw/):
    - school_holidays.csv      (Schulferien, vorab fuer 2023-2026)
    - installed_capacity.csv   (Kapazitaet PV/Wind, monatlich)

Output:
    data/processed/live/feature_row_<D+1>.csv         24 Zeilen, 123 Spalten
    data/processed/live/feature_row_<D+1>_scaled.csv  skaliert (Modell-Input)
    data/processed/availability_log.csv               Append-Eintrag

Spaltenreihenfolge:
    Kernfeatures → Lags → Commodities → Kalender → Kapazitaet → Derived
    → Wetter (12 Standorte, 72 Spalten) am ENDE → Wetter-Aggregate

Aufruf:
    python src/daily_pipeline.py                       # Ziel = morgen
    python src/daily_pipeline.py --target 2026-05-04   # explizit
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import requests
from entsoe import EntsoePandasClient

ROOT       = Path(__file__).parent.parent
RAW        = ROOT / "data" / "raw"
PROCESSED  = ROOT / "data" / "processed"
SCALERS    = PROCESSED / "scalers"
OUT_DIR    = PROCESSED / "live"
LOG_FILE   = PROCESSED / "availability_log.csv"

TZ         = "Europe/Berlin"
DE_AREA    = "DE"

LOCATIONS = [
    ("hamburg",   53.55, 10.00), ("rostock",   54.09, 12.14),
    ("hannover",  52.37,  9.73), ("magdeburg", 52.13, 11.63),
    ("berlin",    52.52, 13.41), ("dortmund",  51.51,  7.47),
    ("leipzig",   51.34, 12.37), ("kassel",    51.32,  9.50),
    ("frankfurt", 50.11,  8.68), ("stuttgart", 48.78,  9.18),
    ("munich",    48.14, 11.58), ("freiburg",  47.99,  7.84),
]
WEATHER_VARS = ["temperature_2m", "shortwave_radiation", "direct_normal_irradiance",
                "windspeed_10m", "windspeed_100m", "cloudcover"]


# ──────────────────────────────────────────────────────────────
# .env loader
# ──────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────
# 1) ENTSO-E: Load-Forecast + Wind/Solar (letzte 10 Tage + D+1)
# ──────────────────────────────────────────────────────────────

def fetch_entsoe(client: EntsoePandasClient, target: date) -> pd.DataFrame:
    """Holt 42d Historie + versucht D+1. Genug fuer drift_trend_30d."""
    start = pd.Timestamp(target - timedelta(days=42), tz=TZ)
    end   = pd.Timestamp(target + timedelta(days=1),  tz=TZ)

    # Load-Forecast (kann D+1 enthalten falls publiziert)
    try:
        load = client.query_load_forecast(country_code=DE_AREA, start=start, end=end)
        if isinstance(load, pd.DataFrame):
            load = load.iloc[:, 0]
        load.name = "da_load_forecast_mw"
    except Exception as e:
        print(f"      WARNUNG load_forecast: {e}")
        load = pd.Series(dtype=float, name="da_load_forecast_mw")

    time.sleep(2)

    # Wind/Solar-Forecast (nur bis D-1 verfuegbar — Lag48h fuer D+1)
    try:
        sw = client.query_wind_and_solar_forecast(country_code=DE_AREA, start=start,
                                                   end=end, psr_type=None)
    except Exception as e:
        print(f"      WARNUNG wind/solar: {e}")
        sw = pd.DataFrame()

    if not sw.empty and isinstance(sw.columns, pd.MultiIndex):
        sw.columns = [" - ".join(str(c) for c in col).strip(" -") for col in sw.columns]
    rename = {}
    for col in sw.columns:
        cl = col.lower()
        if "solar" in cl:      rename[col] = "da_solar_mw"
        elif "onshore" in cl:  rename[col] = "da_wind_onshore_mw"
        elif "offshore" in cl: rename[col] = "da_wind_offshore_mw"
        elif "wind" in cl:     rename[col] = "da_wind_onshore_mw"
    sw = sw.rename(columns=rename)
    wind_cols = [c for c in sw.columns if "wind" in c]
    if wind_cols:
        sw["da_wind_total_mw"] = sw[wind_cols].sum(axis=1)

    df = pd.concat([load, sw], axis=1)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(TZ)
    else:
        df.index = df.index.tz_convert(TZ)
    df = df[~df.index.duplicated(keep="first")].resample("h").mean()
    return df


# ──────────────────────────────────────────────────────────────
# 2) SMARD: DA-Preis + Netzlast + Residuallast (letzte 14 Tage)
# ──────────────────────────────────────────────────────────────

SMARD_BASE = "https://www.smard.de/app/chart_data"
SMARD_SERIES = [
    ("4169", "DE-LU", "da_price_eur_mwh"),
    ("4359", "DE",    "residual_load_mw"),
    ("410",  "DE",    "actual_load_mw"),
]


def fetch_smard(target: date) -> pd.DataFrame:
    """Holt SMARD-Daten fuer die letzten ~42 Tage (genug fuer drift_trend_30d)."""
    end_dt   = pd.Timestamp(target + timedelta(days=1), tz="UTC")
    start_dt = end_dt - pd.Timedelta(days=42)

    frames = []
    for filter_id, region, col in SMARD_SERIES:
        idx_url = f"{SMARD_BASE}/{filter_id}/{region}/index_hour.json"
        ts_list = requests.get(idx_url, timeout=30).json()["timestamps"]
        relevant = [t for t in ts_list
                    if datetime.fromtimestamp(t/1000, tz=timezone.utc)
                    >= start_dt - pd.Timedelta(days=7)]

        rows = []
        for ts_ms in relevant[-7:]:  # letzte 7 Wochen-Chunks (~49 Tage)
            url = f"{SMARD_BASE}/{filter_id}/{region}/{filter_id}_{region}_hour_{ts_ms}.json"
            try:
                series = requests.get(url, timeout=30).json().get("series", [])
                rows.extend([[t, v] for t, v in series if v is not None])
            except Exception as e:
                print(f"      WARNUNG SMARD {col}: {e}")
            time.sleep(0.8)

        s = pd.DataFrame(rows, columns=["ts_ms", col])
        s["timestamp"] = pd.to_datetime(s["ts_ms"], unit="ms", utc=True)
        s = (s.drop(columns=["ts_ms"]).set_index("timestamp")[col]
              .sort_index().pipe(lambda x: x[~x.index.duplicated(keep="first")]))
        frames.append(s)

    df = pd.concat(frames, axis=1)
    df.index = df.index.tz_convert(TZ)
    return df.resample("h").mean()


# ──────────────────────────────────────────────────────────────
# 3) Open-Meteo: 12 Standorte × 6 Variablen (letzte 10 Tage + D+1)
# ──────────────────────────────────────────────────────────────

def fetch_weather(target: date) -> pd.DataFrame:
    api = "https://api.open-meteo.com/v1/forecast"
    start_d = (target - timedelta(days=42)).isoformat()
    end_d   = (target + timedelta(days=1)).isoformat()
    frames = []
    for name, lat, lon in LOCATIONS:
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": start_d, "end_date": end_d,
            "hourly": ",".join(WEATHER_VARS),
            "timezone": TZ,
            "wind_speed_unit": "ms",
        }
        r = requests.get(api, params=params, timeout=30)
        r.raise_for_status()
        h = r.json().get("hourly", {})
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(
            TZ, ambiguous="NaT", nonexistent="NaT")
        df = df.dropna(subset=["time"]).set_index("time")
        df.columns = [f"fc_{name}_{c}" for c in df.columns]
        frames.append(df)
        time.sleep(0.4)
    return pd.concat(frames, axis=1)


# ──────────────────────────────────────────────────────────────
# 4) Commodities: TTF + CO2 (Yahoo Finance, letzte 30 Tage)
# ──────────────────────────────────────────────────────────────

def fetch_commodities() -> pd.DataFrame:
    import yfinance as yf
    out = {}
    for ticker, col in [("TTF=F", "ttf_gas_price_eur_mwh"),
                        ("CO2.L", "eua_co2_price_eur_t")]:
        df = yf.download(ticker, period="30d", progress=False, auto_adjust=True)
        if df.empty:
            out[col] = pd.Series(dtype=float)
            continue
        s = df["Close"]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        out[col] = s.dropna()
    return pd.DataFrame(out)


# ──────────────────────────────────────────────────────────────
# 5) Stationaere Daten aus data/raw/
# ──────────────────────────────────────────────────────────────

def load_stationary(idx: pd.DatetimeIndex) -> tuple[pd.Series, pd.DataFrame]:
    """Schulferien (taeglich) + installierte Kapazitaet (monatlich), beide ffill stuendlich."""
    hol = pd.read_csv(RAW / "school_holidays.csv", index_col=0, parse_dates=True)
    hol.index = pd.DatetimeIndex(hol.index).tz_localize(TZ, ambiguous="NaT",
                                                        nonexistent="NaT")
    hol = hol[~hol.index.duplicated(keep="first")]
    school = hol["school_holiday_pop_share"].reindex(idx, method="ffill")

    cap = pd.read_csv(RAW / "installed_capacity.csv", index_col=0, parse_dates=True)
    cap.index = pd.DatetimeIndex(cap.index).tz_localize(TZ, ambiguous="NaT",
                                                        nonexistent="NaT")
    cap = cap[~cap.index.duplicated(keep="first")]
    cap_h = cap.reindex(idx, method="ffill")

    return school, cap_h


# ──────────────────────────────────────────────────────────────
# Feature-Engineering — identisch zu build_training_set.py
# ──────────────────────────────────────────────────────────────
# Wir importieren die Funktionen direkt, um Code-Duplikation zu vermeiden:
sys.path.insert(0, str(ROOT / "src"))
from build_training_set import (
    add_calendar, add_discomfort_index, add_drift_features, add_load_rate,
    add_price_features, apply_scaler, NOSCALE_COLS, PRICE_KEYWORDS,
)


# ──────────────────────────────────────────────────────────────
# Spalten-Reihenfolge: Wetter ans Ende
# ──────────────────────────────────────────────────────────────

def reorder_for_inspection(cols: list[str]) -> list[str]:
    weather = [c for c in cols if c.startswith("fc_") and c != "fc_load_mw"]
    weather_agg = [c for c in cols if c.startswith("agg_")]
    weather_keys = set(weather) | set(weather_agg)
    head = [c for c in cols if c not in weather_keys]
    return head + weather + weather_agg


# ──────────────────────────────────────────────────────────────
# Build Feature-Frame
# ──────────────────────────────────────────────────────────────

def build_feature_row(target: date) -> pd.DataFrame:
    print(f"\n[1/6] Live-Fetches fuer Forecast-Ziel = {target} ...")

    env = _load_env(ROOT / ".env")
    entsoe_key = env.get("ENTSOE_API_KEY") or os.environ.get("ENTSOE_API_KEY", "")
    if not entsoe_key:
        sys.exit("FEHLER: ENTSOE_API_KEY fehlt (.env)")
    client = EntsoePandasClient(api_key=entsoe_key)

    print("  [a] ENTSO-E (Load + Wind/Solar) ...")
    entsoe = fetch_entsoe(client, target)
    print(f"      {entsoe.index[0]}  ->  {entsoe.index[-1]}  ({entsoe.shape[0]}h x {entsoe.shape[1]} Spalten)")

    print("  [b] SMARD (Preis + Lasten) ...")
    smard = fetch_smard(target)
    print(f"      {smard.index[0]}  ->  {smard.index[-1]}  ({smard.shape[0]}h x {smard.shape[1]} Spalten)")

    print("  [c] Open-Meteo (12 Standorte) ...")
    weather = fetch_weather(target)
    print(f"      {weather.index[0]}  ->  {weather.index[-1]}  ({weather.shape[0]}h x {weather.shape[1]} Spalten)")

    print("  [d] Commodities (TTF + EUA) ...")
    com = fetch_commodities()
    print(f"      {com.index[0].date() if len(com) else '?'}  ->  {com.index[-1].date() if len(com) else '?'}  ({len(com)} Tage)")

    # Stuendlicher Index ueber das ganze Fetch-Fenster
    print("\n[2/6] Gemeinsamer Stundenraster ...")
    start = max(entsoe.index.min(), smard.index.min(), weather.index.min())
    end   = max(entsoe.index.max(), smard.index.max(), weather.index.max())
    idx = pd.date_range(start=start, end=end, freq="h", tz=TZ)
    print(f"      {idx[0]}  ->  {idx[-1]}  ({len(idx)}h)")

    # Stationaere Daten + Commodities ffill auf stuendlichen Raster
    school, cap_h = load_stationary(idx)
    com_idx = (com.index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
               if com.index.tz is None else com.index.tz_convert(TZ))
    com.index = com_idx
    com_h = com.reindex(idx, method="ffill")

    # ─────────────────── Features assemblieren (gleiche Logik wie Training) ─────
    print("\n[3/6] Features zusammenfuehren (gleiche Lag-Logik wie Training) ...")
    df = pd.DataFrame(index=idx)

    # TARGET (NaN fuer D+1 — wird nicht skaliert)
    if "da_price_eur_mwh" in smard.columns:
        df["target_da_price"] = smard["da_price_eur_mwh"].reindex(idx)
    else:
        df["target_da_price"] = np.nan

    # ENTSO-E Load Forecast (direkt, D+1)
    # Fallback bei Wochenende/spaetem Lauf: Vorwochen-Profil (shift 168h)
    # bewahrt Day-of-Week-Struktur (Sonntag bekommt Sonntag-Profil).
    # Fallback 2 (falls auch das fehlt): Vortag (shift 24h).
    if "da_load_forecast_mw" in entsoe.columns:
        load_full = entsoe["da_load_forecast_mw"].reindex(idx)
        load_lag168 = load_full.shift(168)
        load_lag24  = load_full.shift(24)
        df["fc_load_mw"] = load_full.fillna(load_lag168).fillna(load_lag24)
    else:
        df["fc_load_mw"] = np.nan

    # Wetter (direkt)
    for col in weather.columns:
        df[col] = weather[col].reindex(idx)

    # ENTSO-E Wind/Solar (+48h Shift = D-2 Lag relativ zu Zielstunde)
    for col in ["da_solar_mw", "da_wind_onshore_mw", "da_wind_offshore_mw",
                "da_wind_total_mw"]:
        if col in entsoe.columns:
            df[f"lag48h_{col}"] = entsoe[col].reindex(idx).shift(48)
        else:
            df[f"lag48h_{col}"] = np.nan

    # SMARD-Lasten (+72h Shift: D-1 Nachmittag um 11:00 CET nicht sicher verfuegbar)
    # ffill nach shift: bei Feiertagen kann SMARD einzelne Stunden verzoegert liefern
    df["lag72h_actual_load"]   = (smard["actual_load_mw"].reindex(idx).ffill().shift(72)
                                   if "actual_load_mw" in smard.columns else np.nan)
    df["lag72h_residual_load"] = (smard["residual_load_mw"].reindex(idx).ffill().shift(72)
                                   if "residual_load_mw" in smard.columns else np.nan)

    # Preis-Lags
    if "da_price_eur_mwh" in smard.columns:
        price = smard["da_price_eur_mwh"].reindex(idx)
        df["lag24h_price"]  = price.shift(24)
        df["lag48h_price"]  = price.shift(48)
        df["lag168h_price"] = price.shift(168)
    else:
        price = pd.Series(np.nan, index=idx)
        df["lag24h_price"] = df["lag48h_price"] = df["lag168h_price"] = np.nan

    # Commodities (D-1 Schluss = +24h Shift, ffill auf stuendlich)
    df["lag1d_ttf_gas"] = com_h["ttf_gas_price_eur_mwh"].ffill().shift(24) \
        if "ttf_gas_price_eur_mwh" in com_h.columns else np.nan
    df["lag1d_eua_co2"] = com_h["eua_co2_price_eur_t"].ffill().shift(24) \
        if "eua_co2_price_eur_t" in com_h.columns else np.nan

    # Stationaere Features
    df["school_holiday"] = school
    for col in cap_h.columns:
        df[col] = cap_h[col]

    # Kalender + zyklisch + Discomfort + Load-Rate + Preis-Statistiken
    df = add_calendar(df)
    df = add_discomfort_index(df)
    df = add_load_rate(df)
    pf = add_price_features(price)
    for c in pf.columns:
        df[c] = pf[c]

    df = add_drift_features(df, price)

    # Wetter-Aggregate
    print("[4/6] Wetter-Aggregate ...")
    wind_cols  = [c for c in df.columns if "_windspeed_100m" in c]
    solar_cols = [c for c in df.columns if "_shortwave_radiation" in c]
    temp_cols  = [c for c in df.columns if "_temperature_2m" in c]
    cloud_cols = [c for c in df.columns if "_cloudcover" in c]
    if wind_cols:
        df["agg_wind100m_mean"] = df[wind_cols].mean(axis=1)
        df["agg_wind100m_max"]  = df[wind_cols].max(axis=1)
    if solar_cols:
        df["agg_solar_mean"] = df[solar_cols].mean(axis=1)
        df["agg_solar_max"]  = df[solar_cols].max(axis=1)
    if temp_cols:
        df["agg_temp_mean"] = df[temp_cols].mean(axis=1)
        df["agg_temp_min"]  = df[temp_cols].min(axis=1)
        df["agg_temp_max"]  = df[temp_cols].max(axis=1)
    if cloud_cols:
        df["agg_cloud_mean"] = df[cloud_cols].mean(axis=1)

    # ─────────────────── 24-Stunden-Block fuer D+1 extrahieren ─────────────────
    print(f"\n[5/6] Extrahiere D+1 ({target}, 24 Stunden) ...")
    target_start = pd.Timestamp(target, tz=TZ)
    target_end   = target_start + pd.Timedelta(hours=23)
    row = df.loc[(df.index >= target_start) & (df.index <= target_end)]
    if len(row) == 0:
        sys.exit(f"FEHLER: keine Zeilen fuer {target} im aufgebauten Frame")
    if len(row) < 24:
        print(f"      WARNUNG: nur {len(row)}/24 Stunden")

    return row


# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────

def append_availability_log(target: date, df: pd.DataFrame) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    nan_per_col = df.isna().sum().to_dict()
    row = {
        "run_at_utc":      datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forecast_target": target.isoformat(),
        "rows":            len(df),
        "n_features":      df.shape[1],
        "nan_total":       int(df.isna().sum().sum()),
        "nan_top_feature": (max(nan_per_col, key=nan_per_col.get) if nan_per_col else ""),
    }
    log_df = pd.DataFrame([row])
    if LOG_FILE.exists():
        log_df.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        log_df.to_csv(LOG_FILE, index=False)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=None,
                        help="Forecast-Ziel YYYY-MM-DD (Standard: morgen)")
    args = parser.parse_args()

    target = (date.fromisoformat(args.target) if args.target
              else date.today() + timedelta(days=1))

    print("=" * 64)
    print(f"  EW1 Daily Pipeline  |  Forecast-Ziel: {target}")
    print(f"  Lauf um: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 64)

    df = build_feature_row(target)

    # Spalten umsortieren (Wetter ans Ende)
    new_order = reorder_for_inspection(list(df.columns))
    df = df[new_order]

    # Skalieren (mit gespeichertem Scaler aus Training)
    print("[6/6] Skaliere mit gespeichertem Scaler ...")
    scaler_path = SCALERS / "feature_scaler.pkl"
    if scaler_path.exists():
        df_scaled = apply_scaler(df)
    else:
        print("      WARNUNG: Scaler fehlt — _scaled wird nicht erzeugt")
        df_scaled = None

    # Speichern
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out        = OUT_DIR / f"feature_row_{target}.csv"
    out_scaled = OUT_DIR / f"feature_row_{target}_scaled.csv"
    df.to_csv(out)
    print(f"      => {out.name}")
    if df_scaled is not None:
        df_scaled.to_csv(out_scaled)
        print(f"      => {out_scaled.name}")

    # NaN-Bericht je Feature-Gruppe
    print()
    print("  NaN-Bericht je Feature-Gruppe:")
    groups = {
        "Target":               ["target_da_price"],
        "ENTSO-E Load D+1":     ["fc_load_mw"],
        "ENTSO-E Wind/Solar (Lag48h)": [c for c in df.columns if c.startswith("lag48h_da_")],
        "SMARD Last (Lag72h)":  ["lag72h_actual_load","lag72h_residual_load"],
        "Preis-Lags":           ["lag24h_price","lag48h_price","lag168h_price"],
        "Commodities":          ["lag1d_ttf_gas","lag1d_eua_co2"],
        "Schulferien":          ["school_holiday"],
        "Kapazitaet":           [c for c in df.columns if c.startswith("installed_")],
        "Kalender/Saison":      [c for c in df.columns if c in [
                                    "is_public_holiday","is_weekend","hour","dayofweek",
                                    "month","hour_sin","hour_cos","dow_sin","dow_cos",
                                    "month_sin","month_cos"]],
        "Derived":              [c for c in df.columns if c in [
                                    "hdh","cdh","discomfort","load_rate_solar","load_rate_wind"]],
        "Preis-Statistiken":    [c for c in df.columns if "roll" in c or "prev_day" in c],
        "Wetter (12 Standorte)": [c for c in df.columns if c.startswith("fc_") and c != "fc_load_mw"],
        "Wetter-Aggregate":     [c for c in df.columns if c.startswith("agg_")],
    }
    for grp, cols in groups.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        n_nan = int(df[cols].isna().sum().sum())
        n_tot = len(cols) * len(df)
        flag  = "OK" if n_nan == 0 else f"!!! {n_nan}/{n_tot} NaN"
        print(f"    {grp:<32s}  {len(cols):3d} Spalten  {flag}")

    append_availability_log(target, df)

    print()
    print("=" * 64)
    print(f"  Shape:       {df.shape}  ({df.shape[0]} Stunden x {df.shape[1]} Features)")
    print(f"  Erste Spalten:    {new_order[:6]}")
    print(f"  Letzte Spalten:   {new_order[-4:]}  (Wetter-Aggregate)")
    print("=" * 64)


if __name__ == "__main__":
    main()
