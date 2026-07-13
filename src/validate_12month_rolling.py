#!/usr/bin/env python3
"""
Walk-Forward Validation mit 12-Monat Rolling Window
Das ist die beste Methode um realistische Performance zu schätzen
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

print("=" * 70)
print("Walk-Forward Validation (12-Monat Rolling Window)")
print("=" * 70)

# Lade Daten
df = pd.read_csv(DATA / "training_set_scaled.csv", index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Berlin")
df = df.dropna()

with open(DATA / "scalers" / "target_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
CENTER = float(scaler.center_[0])
SCALE = float(scaler.scale_[0])

def to_eur(y_scaled):
    return np.asarray(y_scaled, dtype=float) * SCALE + CENTER

# Feature-Selektion
with open(MODELS / "feature_columns.json") as f:
    feature_cols = json.load(f)

with open(MODELS / "quantiles.json") as f:
    QUANTILES = json.load(f)

X = df[feature_cols]
y_scaled = df["target_da_price"]
y_eur = to_eur(y_scaled.values)

print(f"\nDaten: {len(df):,} Stunden ({df.index[0].date()} — {df.index[-1].date()})")
print(f"Features: {len(feature_cols)}")
print(f"Quantile: {QUANTILES}")

# WIS Berechnung
def compute_wis(y_true, Q, quantiles):
    y_true = np.asarray(y_true, dtype=float)
    Q = np.asarray(Q, dtype=float)
    q50_idx = sorted(quantiles).index(0.5) if 0.5 in quantiles else len(quantiles)//2
    q_median = Q[:, q50_idx]
    term1 = np.abs(q_median - y_true)
    q_lower = Q[:, 0]
    q_upper = Q[:, -1]
    term2_lower = (2.0 / 0.025) * np.maximum(0, q_lower - y_true)
    term2_upper = (2.0 / 0.025) * np.maximum(0, y_true - q_upper)
    return term1 + term2_lower + term2_upper

# Walk-Forward: 12 Monate Training, 1 Monat Test
print("\n" + "=" * 70)
print("Rolling Window: 12 Monate Training -> 1 Monat Test")
print("=" * 70)

# Starte mit Daten ab 2024 (damit 12 Monate davor für Training vorhanden sind)
start_idx = df.index.get_indexer([df.index[0] + pd.DateOffset(months=12)], method='nearest')[0]
rolling_results = []

# Für jeden Monat ab Jan 2024
for month_offset in range(0, 16):  # 16 Monate ab Jan 2024
    # Trainings-Fenster: 12 Monate
    train_end_idx = start_idx + month_offset * 720  # ~30 Tage = ~720 Stunden
    train_start_idx = train_end_idx - 12 * 720  # 12 Monate davor

    # Test-Fenster: nächster Monat
    test_start_idx = train_end_idx
    test_end_idx = min(test_start_idx + 720, len(df))  # 1 Monat oder bis Ende

    if train_start_idx < 0 or test_end_idx >= len(df):
        break

    X_train = X.iloc[train_start_idx:train_end_idx]
    y_train = y_scaled.iloc[train_start_idx:train_end_idx]
    X_test = X.iloc[test_start_idx:test_end_idx]
    y_test = y_eur[test_start_idx:test_end_idx]

    train_period = f"{df.index[train_start_idx].date()} — {df.index[train_end_idx-1].date()}"
    test_period = f"{df.index[test_start_idx].date()} — {df.index[test_end_idx-1].date()}"

    print(f"\nRound {month_offset+1}:")
    print(f"  Train: {train_period} ({len(X_train):,} h)")
    print(f"  Test:  {test_period} ({len(X_test):,} h)")

    # Trainiere neue Modelle für diesen Monat
    models_month = {}
    for q in QUANTILES:
        m = LGBMRegressor(
            objective='quantile', alpha=q,
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        # Trainiere ohne early stopping um Komplexitat zu reduzieren
        m.fit(X_train, y_train)
        models_month[q] = m

    # Vorhersagen
    Q_test_scaled = np.column_stack([models_month[q].predict(X_test) for q in sorted(QUANTILES)])
    Q_test_eur = to_eur(Q_test_scaled)
    Q_test_eur = np.sort(Q_test_eur, axis=1)

    # Metriken
    wis = compute_wis(y_test, Q_test_eur, QUANTILES)
    coverage = ((y_test >= Q_test_eur[:, 0]) & (y_test <= Q_test_eur[:, -1])).mean()
    mae = np.mean(np.abs(y_test - Q_test_eur[:, 2]))

    rolling_results.append({
        "round": month_offset + 1,
        "test_period": test_period,
        "n_hours": len(y_test),
        "wis_mean": float(np.mean(wis)),
        "wis_median": float(np.median(wis)),
        "wis_std": float(np.std(wis)),
        "coverage": float(coverage),
        "mae": float(mae),
    })

    print(f"  WIS Mean:   {np.mean(wis):7.2f}")
    print(f"  WIS Median: {np.median(wis):7.2f}")
    coverage_pct = coverage * 100
    print(f"  Coverage:   {coverage_pct:7.1f}%")
    print(f"  MAE:        {mae:7.2f}")

# Statistik
print("\n" + "=" * 70)
print("ZUSAMMENFASSUNG - WALK-FORWARD VALIDATION")
print("=" * 70)

wis_means = [r["wis_mean"] for r in rolling_results]
wis_medians = [r["wis_median"] for r in rolling_results]
coverages = [r["coverage"] for r in rolling_results]
maes = [r["mae"] for r in rolling_results]

print(f"\nWIS Mean (durchschnittlich):")
print(f"  Avg: {np.mean(wis_means):6.2f} EUR/MWh")
print(f"  Min: {np.min(wis_means):6.2f} EUR/MWh")
print(f"  Max: {np.max(wis_means):6.2f} EUR/MWh")
print(f"  Std: {np.std(wis_means):6.2f}")

print(f"\nWIS Median (durchschnittlich):")
print(f"  Avg: {np.mean(wis_medians):6.2f} EUR/MWh")

print(f"\nCoverage (Soll: 0.95):")
print(f"  Avg: {np.mean(coverages)*100:6.1f}%")

print(f"\nMAE:")
print(f"  Avg: {np.mean(maes):6.2f} EUR/MWh")

# Speichere
with open(RESULTS / "walk_forward_validation.json", "w") as f:
    json.dump({
        "method": "Walk-Forward Validation (12-month rolling)",
        "rounds": rolling_results,
        "summary": {
            "wis_mean_avg": float(np.mean(wis_means)),
            "wis_mean_std": float(np.std(wis_means)),
            "wis_median_avg": float(np.mean(wis_medians)),
            "coverage_avg": float(np.mean(coverages)),
            "mae_avg": float(np.mean(maes)),
        }
    }, f, indent=2)

print(f"\nGespeichert: results/walk_forward_validation.json")
print("\n" + "=" * 70)
print(f"REALISTISCHE ERWARTUNG FÜR LIVE:")
print(f"  WIS Mean: {np.mean(wis_means):.2f} EUR/MWh (±{np.std(wis_means):.2f})")
print("=" * 70)
