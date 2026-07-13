#!/usr/bin/env python3
"""
build_training_set.py — Preprocessing & Trainingsdatensatz

Vereint alle Rohdaten auf ein stuendliches Europe/Berlin-Raster
und wendet die korrekten Lags gemaess DATEN_VERFUEGBARKEIT.md an.

Lag-Regeln:
  ENTSO-E Load Forecast    -> direkt (D+1 verfuegbar)
  ENTSO-E Wind/Solar       -> shift +48h  (erst nach Auktion publiziert)
  Wetter-Forecast          -> direkt
  SMARD Ist-Werte          -> shift +72h  (Vorvortagsdaten sicher verfuegbar um 11:00)
  DA-Preis Lags            -> shift +24h / +48h / +168h
  Commodities (täglich)    -> shift +24h  (Vortages-Schluss)
  Schulferien / Kapazität  -> direkt (forward-fill)

Output: data/processed/training_set.csv
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT      = Path(__file__).parent.parent
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SCALERS   = PROCESSED / "scalers"
OUT       = PROCESSED / "training_set.csv"
OUT_SCALED = PROCESSED / "training_set_scaled.csv"
TZ        = "Europe/Berlin"

# Spalten, die nie skaliert werden (binär, kategorisch, zyklisch, Ziel)
NOSCALE_COLS = {
    "target_da_price",
    "is_weekend", "is_public_holiday", "school_holiday",
    "hour", "dayofweek", "month",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "lag168h_extreme_flag",
}

# Preis-ähnliche Spalten → RobustScaler (Ausreißer-sensitiv)
PRICE_KEYWORDS = ["price", "ttf", "co2", "eua", "drift"]


# ─────────────────────────────────────────────
# Hilfsfunktionen
# ─────────────────────────────────────────────

def to_berlin(s: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Index auf Europe/Berlin normieren, egal welches Ausgangsformat."""
    idx = s.index
    if idx.tz is None:
        idx = idx.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    else:
        idx = idx.tz_convert(TZ)
    s.index = idx
    return s.loc[s.index.notna()]


def load_csv(path: Path, **kw) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True, **kw)
    return df


# ─────────────────────────────────────────────
# 1. ENTSO-E Forecasts (15-min → stündlich)
# ─────────────────────────────────────────────

def load_entsoe() -> pd.DataFrame:
    df = load_csv(RAW / "features_history.csv")
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)  # mixed offsets → UTC → Berlin
    df = df[~df.index.duplicated(keep="first")]
    df = df.resample("h").mean()
    return df


# ─────────────────────────────────────────────
# 2. SMARD (stündlich, UTC → Berlin)
# ─────────────────────────────────────────────

def load_smard() -> pd.DataFrame:
    df = load_csv(RAW / "smard.csv")
    df = to_berlin(df)
    df = df[~df.index.duplicated(keep="first")]
    df = df.resample("h").mean()
    return df


# ─────────────────────────────────────────────
# 3. Wetter (stündlich, str-tz → Berlin)
# ─────────────────────────────────────────────

def load_weather() -> pd.DataFrame:
    df = load_csv(RAW / "weather_forecast.csv")
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    df = df[~df.index.duplicated(keep="first")]
    return df


# ─────────────────────────────────────────────
# 4. Commodities (täglich → stündlich ffill)
# ─────────────────────────────────────────────

def load_commodities(hourly_idx: pd.DatetimeIndex) -> pd.DataFrame:
    df = load_csv(RAW / "commodity_prices.csv")
    df.index = pd.DatetimeIndex(df.index).tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    df = df[~df.index.duplicated(keep="first")]
    # NaN-Schlusskurse (z. B. fehlender Freitags-Close bei yfinance) mit dem letzten
    # verfuegbaren Handelsschluss fuellen, sonst schleppt reindex das NaN tagelang fort
    df = df.ffill()
    return df.reindex(hourly_idx, method="ffill")


# ─────────────────────────────────────────────
# 5. Schulferien (täglich → stündlich ffill)
# ─────────────────────────────────────────────

def load_holidays(hourly_idx: pd.DatetimeIndex) -> pd.Series:
    df = load_csv(RAW / "school_holidays.csv")
    df.index = pd.DatetimeIndex(df.index).tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    df = df[~df.index.duplicated(keep="first")]
    return df["school_holiday_pop_share"].reindex(hourly_idx, method="ffill")


# ─────────────────────────────────────────────
# 6. Installierte Kapazität (monatlich → stündlich ffill)
# ─────────────────────────────────────────────

def load_capacity(hourly_idx: pd.DatetimeIndex) -> pd.DataFrame:
    df = load_csv(RAW / "installed_capacity.csv")
    df.index = pd.DatetimeIndex(df.index).tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    df = df[~df.index.duplicated(keep="first")]
    return df.reindex(hourly_idx, method="ffill")


# ─────────────────────────────────────────────
# 7. Feature Engineering
# ─────────────────────────────────────────────

def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    try:
        import holidays as hol
        de_hol = hol.country_holidays("DE")
        df["is_public_holiday"] = df.index.map(lambda t: int(t.date() in de_hol))
    except ImportError:
        df["is_public_holiday"] = 0

    df["hour"]       = df.index.hour
    df["dayofweek"]  = df.index.dayofweek
    df["month"]      = df.index.month
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    # Zyklische Encoding
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]   = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_discomfort_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Discomfort Index nach Paper 1: kombiniert Temperatur und Wochenstunden-Muster.
    Hier: Heating Degree Hours (HDH) und Cooling Degree Hours (CDH) pro Standort,
    dann Mittelwert ueber alle Standorte.
    """
    temp_cols = [c for c in df.columns if c.endswith("_temperature_2m")]
    if not temp_cols:
        return df

    temps = df[temp_cols].mean(axis=1)
    base_heat = 15.0
    base_cool = 22.0
    df["hdh"] = (base_heat - temps).clip(lower=0)   # Heizgradstunden
    df["cdh"] = (temps - base_cool).clip(lower=0)   # Kuehlgradstunden
    df["discomfort"] = df["hdh"] + df["cdh"]
    return df


def add_load_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Load Rate = Einspeisung / Installierte Kapazitaet (normiert).
    Verwendet die D-2-gelaggten ENTSO-E Werte und die monatliche Kapazitaet.
    """
    if "lag48h_da_solar_mw" in df.columns and "installed_solar_mw" in df.columns:
        df["load_rate_solar"] = (
            df["lag48h_da_solar_mw"] / df["installed_solar_mw"].replace(0, np.nan)
        ).clip(0, 2)

    if "lag48h_da_wind_total_mw" in df.columns:
        cap_wind = df.get("installed_wind_onshore_mw", 0) + df.get("installed_wind_offshore_mw", 0)
        df["load_rate_wind"] = (
            df["lag48h_da_wind_total_mw"] / cap_wind.replace(0, np.nan)
        ).clip(0, 2)

    return df


def add_price_features(price: pd.Series) -> pd.DataFrame:
    """Aggregierte Tages-Features des Vortags-Preises."""
    feat = pd.DataFrame(index=price.index)

    # Rolling Stats auf D-2 Preise (shift 48h = kein Leakage)
    p48 = price.shift(48)
    feat["price_roll3d_mean"] = p48.rolling(24 * 3,  min_periods=24).mean()
    feat["price_roll7d_mean"] = p48.rolling(24 * 7,  min_periods=24).mean()
    feat["price_roll7d_std"]  = p48.rolling(24 * 7,  min_periods=24).std()
    feat["price_roll7d_min"]  = p48.rolling(24 * 7,  min_periods=24).min()
    feat["price_roll7d_max"]  = p48.rolling(24 * 7,  min_periods=24).max()

    # Tages-Aggregat vom D-1 (vollstaendiger Vortag bekannt)
    p24 = price.shift(24)
    daily_grp = p24.groupby(p24.index.date)
    daily_mean = daily_grp.transform("mean")
    daily_std  = daily_grp.transform("std")
    daily_min  = daily_grp.transform("min")
    daily_max  = daily_grp.transform("max")
    feat["prev_day_price_mean"]  = daily_mean.shift(24)
    feat["prev_day_price_std"]   = daily_std.shift(24)
    feat["prev_day_price_min"]   = daily_min.shift(24)
    feat["prev_day_price_max"]   = daily_max.shift(24)
    feat["prev_day_price_range"] = (daily_max - daily_min).shift(24)

    # Stunden-konditionale Volatilitaet (Nacht-Stabilitaet)
    # Rolling 7 Werte derselben Stunde, basierend auf p48 (kein Leakage)
    p48_by_hour = p48.groupby(p48.index.hour)
    feat["price_roll7d_std_hour"]  = p48_by_hour.transform(
        lambda x: x.rolling(7, min_periods=3).std()
    )
    feat["price_roll7d_mean_hour"] = p48_by_hour.transform(
        lambda x: x.rolling(7, min_periods=3).mean()
    )

    # Robuste lag168h-Transformationen (Extremwert-resistent)
    lag168 = price.shift(168)
    feat["lag168h_price_robust"] = np.sign(lag168) * np.log1p(np.abs(lag168))

    lag168_mean_30d = lag168.rolling(720, min_periods=168).mean()
    lag168_std_30d  = lag168.rolling(720, min_periods=168).std()
    feat["lag168h_zscore"] = (
        (lag168 - lag168_mean_30d) / lag168_std_30d.replace(0, np.nan)
    )

    feat["lag168h_extreme_flag"] = (np.abs(lag168) > 200).astype(float)

    return feat


def add_drift_features(df: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """
    Drift-Features wie in notebooks/03_qra_improved.ipynb definiert.
    Alle Werte werden um 24h gelaggt (gestern bekannt um 11:00 CET).
    Skalierung erfolgt spaeter durch fit_and_scale / apply_scaler (RobustScaler).
    """
    roll_7d      = price.rolling("7D",  min_periods=24 * 3).mean()
    roll_30d     = price.rolling("30D", min_periods=24 * 7).mean()
    roll_30d_std = price.rolling("30D", min_periods=24 * 7).std()

    df["drift_ratio_7d_30d"]  = (roll_7d / roll_30d.replace(0, np.nan)).shift(24)
    df["drift_zscore_30d"]    = ((price - roll_30d) / roll_30d_std.replace(0, np.nan)).shift(24)
    df["drift_volatility_7d"] = price.rolling("7D", min_periods=24 * 3).std().shift(24)
    df["drift_trend_30d"]     = (roll_7d - roll_7d.shift(24 * 30)).shift(24)
    return df


# ─────────────────────────────────────────────
# 8. Normierung
# ─────────────────────────────────────────────

def fit_and_scale(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fittet Scaler auf dem gesamten Trainingsdatensatz und speichert sie.
    Gibt einen skalierten DataFrame zurück (gleiche Spalten, gleiches Index).

    - target_da_price → eigener RobustScaler (target_scaler.pkl)
    - Preis-Features  → RobustScaler (feature_scaler.pkl, Preis-Gruppe)
    - Alle anderen kontinuierlichen Features → StandardScaler
    - NOSCALE_COLS werden unverändert übernommen
    """
    SCALERS.mkdir(parents=True, exist_ok=True)

    scaled = df.copy()

    # Ziel-Scaler
    target_scaler = RobustScaler()
    scaled["target_da_price"] = target_scaler.fit_transform(
        df[["target_da_price"]].values
    ).ravel()
    with open(SCALERS / "target_scaler.pkl", "wb") as f:
        pickle.dump(target_scaler, f)

    # Feature-Spalten aufteilen
    feature_cols = [c for c in df.columns if c not in NOSCALE_COLS]
    price_cols   = [c for c in feature_cols if any(kw in c for kw in PRICE_KEYWORDS)]
    other_cols   = [c for c in feature_cols if c not in price_cols]

    feature_scalers: dict[str, object] = {}

    if price_cols:
        rs = RobustScaler()
        scaled[price_cols] = rs.fit_transform(df[price_cols].values)
        feature_scalers["price"] = {"scaler": rs, "columns": price_cols}

    if other_cols:
        ss = StandardScaler()
        scaled[other_cols] = ss.fit_transform(df[other_cols].values)
        feature_scalers["standard"] = {"scaler": ss, "columns": other_cols}

    with open(SCALERS / "feature_scaler.pkl", "wb") as f:
        pickle.dump(feature_scalers, f)

    return scaled


def apply_scaler(df: pd.DataFrame) -> pd.DataFrame:
    """
    Wendet gespeicherte Scaler auf einen neuen DataFrame an (Inferenz).
    Erwartet, dass feature_scaler.pkl und target_scaler.pkl existieren.
    Skaliert auch target_da_price (NaN bleibt NaN).
    """
    with open(SCALERS / "feature_scaler.pkl", "rb") as f:
        feature_scalers = pickle.load(f)

    scaled = df.copy()
    for group_info in feature_scalers.values():
        scaler = group_info["scaler"]
        cols   = [c for c in group_info["columns"] if c in df.columns]
        if cols:
            scaled[cols] = scaler.transform(df[cols].values)

    # Target skalieren (falls vorhanden)
    target_path = SCALERS / "target_scaler.pkl"
    if "target_da_price" in df.columns and target_path.exists():
        with open(target_path, "rb") as f:
            target_scaler = pickle.load(f)
        # NaN durchreichen
        mask = df["target_da_price"].notna()
        if mask.any():
            scaled.loc[mask, "target_da_price"] = target_scaler.transform(
                df.loc[mask, ["target_da_price"]].values
            ).ravel()
    return scaled


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-scalers", action="store_true",
                        help="Bestehende Scaler wiederverwenden (apply_scaler) statt neu zu fitten "
                             "— noetig, wenn der Datensatz fuer bereits trainierte Modelle (v2) "
                             "erweitert wird, z. B. fuer den Live-Backtest.")
    args = parser.parse_args()

    print("=" * 60)
    print("  EW1 — Trainingsdatensatz bauen")
    print("=" * 60)

    # --- Rohdaten laden ---
    print("\n[1/7] Lade Rohdaten ...")
    entsoe  = load_entsoe()
    smard   = load_smard()
    weather = load_weather()

    print(f"  ENTSO-E  {entsoe.index[0]}  –  {entsoe.index[-1]}  ({len(entsoe)} h)")
    print(f"  SMARD    {smard.index[0]}  –  {smard.index[-1]}  ({len(smard)} h)")
    print(f"  Wetter   {weather.index[0]}  –  {weather.index[-1]}  ({len(weather)} h)")

    # --- Gemeinsamer stündlicher Index ---
    print("\n[2/7] Gemeinsamer Stundenraster ...")
    start = max(entsoe.index.min(), smard.index.min(), weather.index.min())
    end   = min(entsoe.index.max(), smard.index.max(), weather.index.max())
    idx   = pd.date_range(start=start, end=end, freq="h", tz=TZ)
    print(f"  {idx[0]}  –  {idx[-1]}  ({len(idx)} Stunden = {len(idx)/24:.0f} Tage)")

    commodity = load_commodities(idx)
    holidays  = load_holidays(idx)
    capacity  = load_capacity(idx)

    # --- Datensatz aufbauen ---
    print("\n[3/7] Features zusammenfuehren ...")
    df = pd.DataFrame(index=idx)

    # TARGET
    df["target_da_price"] = smard["da_price_eur_mwh"].reindex(idx)

    # Direkte Features — ENTSO-E Load Forecast (D+1 verfuegbar)
    df["fc_load_mw"] = entsoe["da_load_forecast_mw"].reindex(idx)

    # Direkte Features — Wetter (D+1 verfuegbar)
    for col in weather.columns:
        df[f"fc_{col}"] = weather[col].reindex(idx)

    # D-2 Lag — ENTSO-E Wind/Solar Forecast (erst nach Auktion publiziert)
    for col in ["da_solar_mw", "da_wind_onshore_mw", "da_wind_offshore_mw", "da_wind_total_mw"]:
        if col in entsoe.columns:
            df[f"lag48h_{col}"] = entsoe[col].reindex(idx).shift(48)

    # D-3 Lag — SMARD Ist-Werte (72h statt 48h: um 11:00 CET ist D-1 Nachmittag noch nicht publiziert)
    df["lag72h_actual_load"]   = smard["actual_load_mw"].reindex(idx).shift(72)
    df["lag72h_residual_load"] = smard["residual_load_mw"].reindex(idx).shift(72)

    # Preis-Lags
    price = smard["da_price_eur_mwh"].reindex(idx)
    df["lag24h_price"]  = price.shift(24)
    df["lag48h_price"]  = price.shift(48)
    df["lag168h_price"] = price.shift(168)

    # Commodities D-1 (Vortages-Schluss, bereits als hourly ffill)
    df["lag1d_ttf_gas"]   = commodity["ttf_gas_price_eur_mwh"].shift(24)
    df["lag1d_eua_co2"]   = commodity["eua_co2_price_eur_t"].shift(24)

    # Schulferien (direkt)
    df["school_holiday"] = holidays.reindex(idx)

    # Installierte Kapazitaet (direkt, fuer Load Rate)
    for col in capacity.columns:
        df[col] = capacity[col].reindex(idx)

    # --- Feature Engineering ---
    print("[4/7] Feature Engineering ...")

    df = add_calendar(df)
    df = add_discomfort_index(df)
    df = add_load_rate(df)

    price_features = add_price_features(price)
    for col in price_features.columns:
        df[col] = price_features[col]

    df = add_drift_features(df, price)

    # --- Wetter-Aggregat ueber alle Standorte ---
    print("[5/7] Wetter-Aggregate ...")
    wind_100m_cols = [c for c in df.columns if "_windspeed_100m" in c]
    solar_cols     = [c for c in df.columns if "_shortwave_radiation" in c]
    temp_cols      = [c for c in df.columns if "_temperature_2m" in c]
    cloud_cols     = [c for c in df.columns if "_cloudcover" in c]

    if wind_100m_cols:
        df["agg_wind100m_mean"] = df[wind_100m_cols].mean(axis=1)
        df["agg_wind100m_max"]  = df[wind_100m_cols].max(axis=1)
    if solar_cols:
        df["agg_solar_mean"]    = df[solar_cols].mean(axis=1)
        df["agg_solar_max"]     = df[solar_cols].max(axis=1)
    if temp_cols:
        df["agg_temp_mean"]     = df[temp_cols].mean(axis=1)
        df["agg_temp_min"]      = df[temp_cols].min(axis=1)
        df["agg_temp_max"]      = df[temp_cols].max(axis=1)
    if cloud_cols:
        df["agg_cloud_mean"]    = df[cloud_cols].mean(axis=1)

    # --- Cleanup ---
    print("[6/7] Cleanup ...")
    n_before = len(df)
    df = df.dropna(subset=["target_da_price"])
    print(f"  Zeilen ohne Target entfernt: {n_before - len(df)}")

    n_before = len(df)
    core_lag_cols = ["lag24h_price", "lag168h_price", "lag72h_actual_load"]
    df = df.dropna(subset=[c for c in core_lag_cols if c in df.columns])
    print(f"  Zeilen ohne Kern-Lags entfernt: {n_before - len(df)}")

    # --- Speichern (unormiert) ---
    print("[7/8] Speichern (unormiert) ...")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    print(f"  => {OUT.name}")

    # --- Normierung ---
    if args.keep_scalers:
        print("[8/8] Normierung mit BESTEHENDEN Scalern (apply_scaler, kein Neu-Fit) ...")
        df_scaled = apply_scaler(df)
    else:
        print("[8/8] Normierung + Scaler speichern ...")
        df_scaled = fit_and_scale(df)
    df_scaled.to_csv(OUT_SCALED)
    print(f"  => {OUT_SCALED.name}")
    print(f"  => {SCALERS}/feature_scaler.pkl")
    print(f"  => {SCALERS}/target_scaler.pkl")

    print(f"\n{'='*60}")
    print(f"  Output (roh):    {OUT}")
    print(f"  Output (scaled): {OUT_SCALED}")
    print(f"  Shape:    {df.shape}  ({len(df)/24:.0f} Tage, {df.shape[1]} Features)")
    print(f"  Zeitraum: {df.index[0].date()}  –  {df.index[-1].date()}")
    print(f"\n  NaN-Anteil pro Feature-Gruppe:")

    groups = {
        "Target":       [c for c in df.columns if c.startswith("target")],
        "FC ENTSO-E":   [c for c in df.columns if c.startswith("fc_load") or c.startswith("fc_entsoe")],
        "FC Wetter":    [c for c in df.columns if c.startswith("fc_") and any(w in c for w in ["temp","wind","solar","cloud","radiation"])],
        "Lag 48h":      [c for c in df.columns if c.startswith("lag48h")],
        "Lag 72h":      [c for c in df.columns if c.startswith("lag72h")],
        "Lag Preis":    [c for c in df.columns if "lag" in c and "price" in c],
        "Commodities":  [c for c in df.columns if c.startswith("lag1d")],
        "Kalender":     [c for c in df.columns if c in ["hour","dayofweek","month","is_weekend","is_public_holiday","school_holiday","hour_sin","hour_cos","dow_sin","dow_cos"]],
        "Kapazitaet":   [c for c in df.columns if c.startswith("installed")],
        "Load Rate":    [c for c in df.columns if c.startswith("load_rate")],
        "Preis-Stats":  [c for c in df.columns if "roll" in c or "prev_day" in c],
        "Aggregate":    [c for c in df.columns if c.startswith("agg_")],
    }
    for grp, cols in groups.items():
        if not cols:
            continue
        nan_pct = df[cols].isna().mean().mean() * 100
        print(f"    {grp:15s}  {len(cols):3d} Spalten  NaN={nan_pct:.1f}%")

    print(f"\n  Gesamt NaN: {df.isna().sum().sum():,} von {df.size:,} Zellen "
          f"({df.isna().mean().mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
