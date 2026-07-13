#!/usr/bin/env python3
"""
Umfassende SHAP-Analyse für Quantile-Modelle
Zeigt welche Features Vorhersagen treiben + wo Probleme sind
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("WARNUNG: shap nicht installiert — installiere mit: pip install shap")

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

print("=" * 70)
print("SHAP Feature Importance Analyse")
print("=" * 70)

if not SHAP_AVAILABLE:
    print("\nshap wird installiert...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "shap", "-q"])
    import shap

# Lade Daten
df = pd.read_csv(DATA / "training_set_scaled.csv", index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Berlin")
df = df.dropna()

with open(DATA / "scalers" / "target_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
CENTER = float(scaler.center_[0])
SCALE = float(scaler.scale_[0])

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

# Split wie im Training
n = len(df)
i_tr = int(n * 0.70)
i_va = int(n * 0.85)

X_tr = X.iloc[:i_tr]
X_va = X.iloc[i_tr:i_va]
X_te = X.iloc[i_va:]

print(f"\nDaten: {len(df):,} Stunden")
print(f"Features: {len(feature_cols)}")
print(f"Quantile: {QUANTILES}")

# SHAP für jeden Quantil
print("\n" + "=" * 70)
print("SHAP-Analyse für q50 (Median)")
print("=" * 70)

q50_model = models[0.5]
print(f"\nModel für q50 trainiert")

# Nutze SHAP TreeExplainer
print("Berechne SHAP-Werte (auf Validation-Set Sample)...")

# Nur Sample nutzen um schneller zu sein
n_sample = min(2000, len(X_va))
X_va_sample = X_va.iloc[:n_sample]

explainer = shap.TreeExplainer(q50_model)
shap_values = explainer.shap_values(X_va_sample)

print(f"SHAP-Werte berechnet für {n_sample} Samples")

# Feature Importance
feature_importance = np.abs(shap_values).mean(axis=0)
feat_importance_sorted = sorted(zip(feature_cols, feature_importance), key=lambda x: x[1], reverse=True)

print("\n" + "=" * 70)
print("Top 25 Features nach SHAP Importance (q50)")
print("=" * 70)

for i, (feat, imp) in enumerate(feat_importance_sorted[:25], 1):
    print(f"{i:2d}. {feat:40s} {imp:8.4f}")

# Erstelle Summary Plot
print("\nErstelle SHAP Summary Plot...")
fig, ax = plt.subplots(figsize=(12, 8))

# Top 20 Features
top_n = 20
top_features = [f[0] for f in feat_importance_sorted[:top_n]]
top_indices = [feature_cols.index(f) for f in top_features]
shap_values_top = shap_values[:, top_indices]

# Bar plot
mean_abs_shap = np.abs(shap_values_top).mean(axis=0)
sorted_idx = np.argsort(mean_abs_shap)
ax.barh(range(len(sorted_idx)), mean_abs_shap[sorted_idx], color='steelblue')
ax.set_yticks(range(len(sorted_idx)))
ax.set_yticklabels([top_features[i] for i in sorted_idx])
ax.set_xlabel('Mean |SHAP value|')
ax.set_title('Top 20 Features nach SHAP Importance (q50)')
plt.tight_layout()
plt.savefig(RESULTS / 'shap_importance_q50.png', dpi=100, bbox_inches='tight')
print(f"Gespeichert: shap_importance_q50.png")
plt.close()

# Feature Value Analysis (welche Werte treiben Vorhersagen?)
print("\n" + "=" * 70)
print("Feature-Werteanalyse (Top 5 Features)")
print("=" * 70)

for feat_name in top_features[:5]:
    feat_idx = feature_cols.index(feat_name)
    X_vals = X_va_sample.iloc[:, feat_idx].values
    shap_vals = shap_values[:, feat_idx]

    print(f"\n{feat_name}:")
    print(f"  Range:  {X_vals.min():.4f} — {X_vals.max():.4f}")
    print(f"  Mean:   {X_vals.mean():.4f}")
    print(f"  SHAP Impact: {np.abs(shap_vals).mean():.4f}")

    # Korrelation zwischen Feature-Wert und SHAP
    corr = np.corrcoef(X_vals, shap_vals)[0, 1]
    print(f"  Correlation (Wert vs SHAP): {corr:.3f}")

# SHAP pro Quantil Vergleich
print("\n" + "=" * 70)
print("Feature Importance Vergleich über alle Quantile")
print("=" * 70)

all_shap_by_q = {}
for q in QUANTILES:
    model_q = models[q]
    explainer_q = shap.TreeExplainer(model_q)
    shap_vals_q = explainer_q.shap_values(X_va_sample)
    all_shap_by_q[q] = np.abs(shap_vals_q).mean(axis=0)

# Vergleich Top Features
print("\nTop 5 Features pro Quantil:")
print(f"{'Feature':40s} {'q2.5':>8s} {'q25':>8s} {'q50':>8s} {'q75':>8s} {'q97.5':>8s}")
print("-" * 80)

top_5_feat = [f[0] for f in feat_importance_sorted[:5]]
for feat in top_5_feat:
    feat_idx = feature_cols.index(feat)
    vals = [all_shap_by_q[q][feat_idx] for q in sorted(QUANTILES)]
    print(f"{feat:40s} {vals[0]:8.4f} {vals[1]:8.4f} {vals[2]:8.4f} {vals[3]:8.4f} {vals[4]:8.4f}")

# Feature Correlation Analysis (are features redundant?)
print("\n" + "=" * 70)
print("Feature-Korrelation (sind Features redundant?)")
print("=" * 70)

top_10_feat = [f[0] for f in feat_importance_sorted[:10]]
top_10_idx = [feature_cols.index(f) for f in top_10_feat]
X_top_10 = X_va_sample.iloc[:, top_10_idx]
corr_matrix = X_top_10.corr().abs()

# Finde hohe Korrelationen
print("\nHohe Korrelationen (> 0.8) zwischen Features:")
high_corr = []
for i in range(len(top_10_feat)):
    for j in range(i+1, len(top_10_feat)):
        if corr_matrix.iloc[i, j] > 0.8:
            high_corr.append((top_10_feat[i], top_10_feat[j], corr_matrix.iloc[i, j]))

if high_corr:
    for feat1, feat2, corr_val in sorted(high_corr, key=lambda x: x[2], reverse=True):
        print(f"  {feat1:35s} <-> {feat2:35s} : {corr_val:.3f}")
else:
    print("  Keine hohen Korrelationen gefunden (gut!)")

# Speichere Zusammenfassung
summary = {
    "n_features": len(feature_cols),
    "n_samples_analyzed": n_sample,
    "top_10_features": [{"rank": i+1, "name": f, "shap_importance": float(imp)}
                        for i, (f, imp) in enumerate(feat_importance_sorted[:10])],
    "feature_types": {
        "lag_features": len([f for f in feature_cols if "lag" in f.lower()]),
        "forecast_features": len([f for f in feature_cols if "fc_" in f.lower()]),
        "time_features": len([f for f in feature_cols if any(t in f.lower() for t in ["hour", "day", "week", "month"])]),
        "market_features": len([f for f in feature_cols if any(m in f.lower() for m in ["gas", "co2", "eua", "ttf"])]),
    }
}

with open(RESULTS / "shap_analysis_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("Gespeichert:")
print("  - results/shap_importance_q50.png")
print("  - results/shap_analysis_summary.json")
print("=" * 70)

# Feature Kategorisierung
print("\n" + "=" * 70)
print("Feature-Kategorisierung")
print("=" * 70)

feature_types = {
    "Lags": [f for f in feature_cols if "lag" in f.lower()],
    "Forecasts": [f for f in feature_cols if "fc_" in f.lower()],
    "Time": [f for f in feature_cols if any(t in f.lower() for t in ["hour", "day", "week", "month"])],
    "Market": [f for f in feature_cols if any(m in f.lower() for m in ["gas", "co2", "eua", "ttf"])],
    "Generation": [f for f in feature_cols if any(g in f.lower() for g in ["wind", "solar", "installed"])],
    "Load": [f for f in feature_cols if "load" in f.lower()],
}

for cat, feats in feature_types.items():
    print(f"\n{cat}: {len(feats)} Features")
    if feats:
        # Avg importance
        indices = [feature_cols.index(f) for f in feats]
        avg_imp = np.mean([feature_importance[i] for i in indices])
        print(f"  Avg SHAP Importance: {avg_imp:.4f}")
        print(f"  Top: {feats[0]}")

print("\n" + "=" * 70)
