#!/usr/bin/env python3
"""
Baseline-Modell: NUR historische SMARD Preisdaten (Lag Features)
Vergleich: Wie viel bringen die anderen 98 Features?
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from lightgbm.callback import log_evaluation

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

print("=" * 80)
print("BASELINE-MODELL: NUR SMARD PREISDATEN (LAG FEATURES)")
print("=" * 80)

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
    all_feature_cols = json.load(f)

with open(MODELS / "quantiles.json") as f:
    QUANTILES = json.load(f)

# NUR LAG-FEATURES (Price History)
lag_features = [f for f in all_feature_cols if "lag" in f.lower() and "price" in f.lower()]
print(f"\nBaseline Features (nur Preishistorie): {len(lag_features)}")
for i, f in enumerate(sorted(lag_features), 1):
    print(f"  {i:2d}. {f}")

X_baseline = df[lag_features]
y_scaled = df["target_da_price"]
y_eur = to_eur(y_scaled.values)

print(f"\nDaten: {len(df):,} Stunden")

# Split
n = len(df)
i_tr = int(n * 0.70)
i_va = int(n * 0.85)

X_tr = X_baseline.iloc[:i_tr]
X_va = X_baseline.iloc[i_tr:i_va]
X_te = X_baseline.iloc[i_va:]

y_tr = y_scaled.iloc[:i_tr]
y_va = y_scaled.iloc[i_tr:i_va]
y_te_eur = y_eur[i_va:]

print(f"Train: {len(X_tr):,} | Val: {len(X_va):,} | Test: {len(X_te):,}")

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

# Trainiere Baseline-Modelle
print("\n" + "=" * 80)
print("TRAINING BASELINE MODELS")
print("=" * 80)

baseline_models = {}
for q in QUANTILES:
    print(f"\nTraining q{int(q*100):03d}...")
    m = LGBMRegressor(
        objective='quantile', alpha=q,
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    m.fit(X_tr, y_tr)
    baseline_models[q] = m

# Test auf Validation Set
print("\n" + "=" * 80)
print("BASELINE MODEL - VALIDATION SET PERFORMANCE")
print("=" * 80)

Q_va_scaled = np.column_stack([baseline_models[q].predict(X_va) for q in sorted(QUANTILES)])
Q_va_eur = to_eur(Q_va_scaled)
Q_va_eur = np.sort(Q_va_eur, axis=1)

y_va_eur = to_eur(y_va.values)

# Metriken
wis_va = compute_wis(y_va_eur, Q_va_eur, QUANTILES)
coverage_va = ((y_va_eur >= Q_va_eur[:, 0]) & (y_va_eur <= Q_va_eur[:, -1])).mean()
mae_va = np.mean(np.abs(y_va_eur - Q_va_eur[:, 2]))

print(f"\nValidation Set ({len(X_va):,} Stunden):")
print(f"  WIS Mean:    {np.mean(wis_va):7.2f} EUR/MWh")
print(f"  WIS Median:  {np.median(wis_va):7.2f} EUR/MWh")
print(f"  Coverage:    {coverage_va*100:7.1f}%")
print(f"  MAE (q50):   {mae_va:7.2f} EUR/MWh")

# Test auf Test Set
print("\n" + "=" * 80)
print("BASELINE MODEL - TEST SET PERFORMANCE")
print("=" * 80)

Q_te_scaled = np.column_stack([baseline_models[q].predict(X_te) for q in sorted(QUANTILES)])
Q_te_eur = to_eur(Q_te_scaled)
Q_te_eur = np.sort(Q_te_eur, axis=1)

wis_te = compute_wis(y_te_eur, Q_te_eur, QUANTILES)
coverage_te = ((y_te_eur >= Q_te_eur[:, 0]) & (y_te_eur <= Q_te_eur[:, -1])).mean()
mae_te = np.mean(np.abs(y_te_eur - Q_te_eur[:, 2]))

print(f"\nTest Set ({len(X_te):,} Stunden):")
print(f"  WIS Mean:    {np.mean(wis_te):7.2f} EUR/MWh")
print(f"  WIS Median:  {np.median(wis_te):7.2f} EUR/MWh")
print(f"  Coverage:    {coverage_te*100:7.1f}%")
print(f"  MAE (q50):   {mae_te:7.2f} EUR/MWh")

# VERGLEICH MIT VOLLSTÄNDIGEM MODELL
print("\n" + "=" * 80)
print("VERGLEICH: BASELINE vs. FULL MODEL (109 Features)")
print("=" * 80)

# Lade Full Model Ergebnisse (aus notebooks/02_quantile_regression_qra.ipynb)
full_model_results = {
    "test_wis_mean": 10.42,  # Aus dem Notebook
    "test_wis_median": 9.47,
    "test_coverage": 88.5,
    "test_mae": 15.28,
}

print(f"\n{'Metric':30s} {'Baseline':>15s} {'Full Model':>15s} {'Improvement':>15s}")
print("-" * 75)

wis_mean_improvement = (np.mean(wis_te) - full_model_results["test_wis_mean"]) / np.mean(wis_te) * 100
print(f"{'WIS Mean (EUR/MWh)':30s} {np.mean(wis_te):>15.2f} {full_model_results['test_wis_mean']:>15.2f} {-wis_mean_improvement:>14.1f}%")

wis_median_improvement = (np.median(wis_te) - full_model_results["test_wis_median"]) / np.median(wis_te) * 100
print(f"{'WIS Median (EUR/MWh)':30s} {np.median(wis_te):>15.2f} {full_model_results['test_wis_median']:>15.2f} {-wis_median_improvement:>14.1f}%")

coverage_improvement = (full_model_results["test_coverage"] - coverage_te*100)
print(f"{'Coverage (%)':30s} {coverage_te*100:>15.1f} {full_model_results['test_coverage']:>15.1f} {coverage_improvement:>14.1f}pp")

mae_improvement = (mae_te - full_model_results["test_mae"]) / mae_te * 100
print(f"{'MAE q50 (EUR/MWh)':30s} {mae_te:>15.2f} {full_model_results['test_mae']:>15.2f} {-mae_improvement:>14.1f}%")

# Speichere Vergleich
comparison = {
    "baseline_features": len(lag_features),
    "full_model_features": 109,
    "baseline_test": {
        "wis_mean": float(np.mean(wis_te)),
        "wis_median": float(np.median(wis_te)),
        "coverage": float(coverage_te),
        "mae": float(mae_te),
    },
    "full_model_test": full_model_results,
    "improvement": {
        "wis_mean_pct": float(-wis_mean_improvement),
        "wis_median_pct": float(-wis_median_improvement),
        "coverage_pp": float(coverage_improvement),
        "mae_pct": float(-mae_improvement),
    }
}

with open(RESULTS / "baseline_vs_full_comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

print(f"\nGespeichert: results/baseline_vs_full_comparison.json")

print("\n" + "=" * 80)
print("FAZIT")
print("=" * 80)
print(f"\nDie 98 zusätzlichen Features bringen folgende Verbesserung:")
print(f"  - WIS Mean:  {-wis_mean_improvement:.1f}% besser")
print(f"  - WIS Median: {-wis_median_improvement:.1f}% besser")
print(f"  - Coverage:  {coverage_improvement:.1f} Prozentpunkte besser")
print(f"  - MAE:       {-mae_improvement:.1f}% besser")

if mae_improvement > 30:
    print(f"\n>>> Die zusätzlichen Features sind HOCHWERTIG!")
elif mae_improvement > 10:
    print(f"\n>>> Die zusätzlichen Features bringen moderate Verbesserung")
else:
    print(f"\n>>> Die zusätzlichen Features bringen wenig zusätzlichen Wert")

print("\n" + "=" * 80)
