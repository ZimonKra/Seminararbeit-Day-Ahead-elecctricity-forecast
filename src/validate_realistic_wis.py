#!/usr/bin/env python3
"""
Realistische WIS-Validation via Time Series Cross-Validation
Testet das Modell auf mehreren unabhängigen Zeitfenstern
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

print("=" * 70)
print("Realistische WIS-Validation (Time Series Cross-Validation)")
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

# Lade Modelle
models = {}
for q in QUANTILES:
    with open(MODELS / f"lgbm_quantile_q{int(q*1000):04d}.pkl", "rb") as f:
        models[q] = pickle.load(f)

X = df[feature_cols]
y_scaled = df["target_da_price"]
y_eur = to_eur(y_scaled.values)

print(f"\nDaten: {len(df):,} Stunden ({df.index[0]} — {df.index[-1]})")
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

# Time Series Cross-Validation (5 Folds)
print("\n" + "=" * 70)
print("Time Series Cross-Validation (5 Folds)")
print("=" * 70)

tscv = TimeSeriesSplit(n_splits=5)
fold_results = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
    X_test_fold = X.iloc[test_idx]
    y_test_fold = y_eur[test_idx]
    test_period = f"{df.index[test_idx[0]].date()} — {df.index[test_idx[-1]].date()}"

    # Vorhersagen
    Q_fold = np.column_stack([models[q].predict(X_test_fold) for q in sorted(QUANTILES)])
    Q_fold_eur = to_eur(Q_fold)
    Q_fold_eur = np.sort(Q_fold_eur, axis=1)

    # Metriken
    wis = compute_wis(y_test_fold, Q_fold_eur, QUANTILES)
    coverage = ((y_test_fold >= Q_fold_eur[:, 0]) & (y_test_fold <= Q_fold_eur[:, -1])).mean()
    mae = np.mean(np.abs(y_test_fold - Q_fold_eur[:, 2]))

    fold_results.append({
        "fold": fold,
        "period": test_period,
        "n_hours": len(test_idx),
        "wis_mean": float(np.mean(wis)),
        "wis_median": float(np.median(wis)),
        "wis_std": float(np.std(wis)),
        "coverage": float(coverage),
        "mae": float(mae),
    })

    print(f"\nFold {fold}/5: {test_period}")
    print(f"  WIS Mean:   {np.mean(wis):7.2f} EUR/MWh")
    print(f"  WIS Median: {np.median(wis):7.2f} EUR/MWh")
    print(f"  Coverage:   {coverage:7.1%}")
    print(f"  MAE:        {mae:7.2f} EUR/MWh")

# Statistik über alle Folds
print("\n" + "=" * 70)
print("ZUSAMMENFASSUNG ÜBER ALLE FOLDS")
print("=" * 70)

wis_means = [r["wis_mean"] for r in fold_results]
wis_medians = [r["wis_median"] for r in fold_results]
coverages = [r["coverage"] for r in fold_results]
maes = [r["mae"] for r in fold_results]

print(f"\nWIS Mean (über alle Folds):")
print(f"  Durchschnitt: {np.mean(wis_means):.2f} EUR/MWh")
print(f"  Min/Max:      {np.min(wis_means):.2f} / {np.max(wis_means):.2f} EUR/MWh")
print(f"  Std Dev:      {np.std(wis_means):.2f}")

print(f"\nWIS Median (über alle Folds):")
print(f"  Durchschnitt: {np.mean(wis_medians):.2f} EUR/MWh")
print(f"  Min/Max:      {np.min(wis_medians):.2f} / {np.max(wis_medians):.2f} EUR/MWh")

print(f"\nCoverage (Soll: 0.95):")
print(f"  Durchschnitt: {np.mean(coverages):.1%}")
print(f"  Min/Max:      {np.min(coverages):.1%} / {np.max(coverages):.1%}")

print(f"\nMAE:")
print(f"  Durchschnitt: {np.mean(maes):.2f} EUR/MWh")
print(f"  Min/Max:      {np.min(maes):.2f} / {np.max(maes):.2f} EUR/MWh")

# Speichere Ergebnisse
with open(RESULTS / "cv_validation_realistic.json", "w") as f:
    json.dump({
        "method": "TimeSeriesSplit (5 folds)",
        "folds": fold_results,
        "summary": {
            "wis_mean_avg": float(np.mean(wis_means)),
            "wis_mean_min_max": [float(np.min(wis_means)), float(np.max(wis_means))],
            "wis_median_avg": float(np.mean(wis_medians)),
            "coverage_avg": float(np.mean(coverages)),
            "mae_avg": float(np.mean(maes)),
        }
    }, f, indent=2)

print("\n" + "=" * 70)
print(f"Realistische Erwartung für Live-Daten:")
print(f"  WIS Mean: {np.mean(wis_means):.2f} EUR/MWh")
print(f"  (besser als worst-case {np.max(wis_means):.2f}, schlechter als best-case {np.min(wis_means):.2f})")
print("=" * 70)
