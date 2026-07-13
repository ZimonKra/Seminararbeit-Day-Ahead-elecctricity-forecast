#!/usr/bin/env python3
"""
Vollständige Feature Relevanz Analyse
- Alle 109 Features ranked
- Permutation Importance
- Redundanz und Clustering
- Korrelationsstrukturen
- Feature-Abhängigkeitsplots für Top Features
- Kategorisierte Analyse mit Heatmaps
"""

import json
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import shap
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "shap", "-q"])
    import shap

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

print("=" * 80)
print("VOLLSTÄNDIGE FEATURE RELEVANZ ANALYSE")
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

# Split wie im Training
n = len(df)
i_tr = int(n * 0.70)
i_va = int(n * 0.85)

X_tr = X.iloc[:i_tr]
X_va = X.iloc[i_tr:i_va]
X_te = X.iloc[i_va:]

y_tr = y_scaled.iloc[:i_tr]
y_va = y_scaled.iloc[i_tr:i_va]
y_te = y_scaled.iloc[i_va:]

print(f"\nDaten: {len(df):,} Stunden")
print(f"Features: {len(feature_cols)}")
print(f"  Train: {len(X_tr):,} | Val: {len(X_va):,} | Test: {len(X_te):,}")

# ===================================================================
# 1. SHAP IMPORTANCE (alle 109 Features)
# ===================================================================
print("\n" + "=" * 80)
print("1. SHAP IMPORTANCE - ALLE 109 FEATURES")
print("=" * 80)

q50_model = models[0.5]
explainer = shap.TreeExplainer(q50_model)

# Nutze vollständiges Validation Set
print(f"\nBerechne SHAP-Werte für {len(X_va):,} Validation Samples...")
shap_values = explainer.shap_values(X_va)
feature_importance = np.abs(shap_values).mean(axis=0)
feat_imp_sorted = sorted(zip(feature_cols, feature_importance), key=lambda x: x[1], reverse=True)

# Speichere Ranking
ranking_data = []
for rank, (feat, imp) in enumerate(feat_imp_sorted, 1):
    ranking_data.append({
        "rank": rank,
        "feature": feat,
        "shap_importance": float(imp),
        "percentile": 100.0 * (len(feat_imp_sorted) - rank) / len(feat_imp_sorted)
    })

print("\nALLE 109 Features (gekürzte Ausgabe - Top 30 + Bottom 10):")
print(f"{'Rank':>4s} {'Feature':40s} {'SHAP Imp':>10s} {'Percentile':>10s}")
print("-" * 70)

for rank, (feat, imp) in enumerate(feat_imp_sorted[:30], 1):
    pct = 100.0 * (len(feat_imp_sorted) - rank) / len(feat_imp_sorted)
    print(f"{rank:4d} {feat:40s} {imp:10.4f} {pct:10.1f}%")

print("\n... (Features 31-99) ...\n")

for rank, (feat, imp) in enumerate(feat_imp_sorted[-10:], len(feat_imp_sorted)-9):
    pct = 100.0 * (len(feat_imp_sorted) - rank) / len(feat_imp_sorted)
    print(f"{rank:4d} {feat:40s} {imp:10.4f} {pct:10.1f}%")

# ===================================================================
# 2. FEATURE KATEGORISIERUNG MIT DETAILLEDENER ANALYSE
# ===================================================================
print("\n" + "=" * 80)
print("2. FEATURE KATEGORISIERUNG")
print("=" * 80)

feature_categories = {
    "Lag Features": [f for f in feature_cols if "lag" in f.lower()],
    "Forecast Features": [f for f in feature_cols if "fc_" in f.lower()],
    "Time Features": [f for f in feature_cols if any(t in f.lower() for t in ["hour", "day", "week", "month"])],
    "Market Features": [f for f in feature_cols if any(m in f.lower() for m in ["gas", "co2", "eua", "ttf"])],
    "Generation Features": [f for f in feature_cols if any(g in f.lower() for g in ["wind", "solar", "installed"])],
    "Load Features": [f for f in feature_cols if "load" in f.lower()],
}

cat_analysis = {}
for cat, feats in feature_categories.items():
    if feats:
        indices = [feature_cols.index(f) for f in feats]
        imps = [feature_importance[i] for i in indices]

        cat_analysis[cat] = {
            "count": len(feats),
            "total_importance": float(np.sum(imps)),
            "avg_importance": float(np.mean(imps)),
            "median_importance": float(np.median(imps)),
            "std_importance": float(np.std(imps)),
            "top_feature": (feats[np.argmax(imps)], float(np.max(imps))),
        }

        print(f"\n{cat}: {len(feats)} Features")
        print(f"  Total SHAP Importance:  {np.sum(imps):.4f}")
        print(f"  Average:                {np.mean(imps):.4f}")
        print(f"  Median:                 {np.median(imps):.4f}")
        print(f"  Std Dev:                {np.std(imps):.4f}")
        print(f"  Top 3:")

        top_3_idx = np.argsort(imps)[-3:][::-1]
        for i, idx in enumerate(top_3_idx, 1):
            print(f"    {i}. {feats[idx]:40s} {imps[idx]:8.4f}")

# ===================================================================
# 3. REDUNDANZ ANALYSE - Korrelationsmatrix
# ===================================================================
print("\n" + "=" * 80)
print("3. REDUNDANZ ANALYSE - Feature Korrelationen")
print("=" * 80)

# Top 30 Features
top_30_feats = [f[0] for f in feat_imp_sorted[:30]]
top_30_idx = [feature_cols.index(f) for f in top_30_feats]
X_top_30 = X_va.iloc[:, top_30_idx]
corr_matrix = X_top_30.corr().abs()

# Finde hohe Korrelationen
high_corr_pairs = []
for i in range(len(top_30_feats)):
    for j in range(i+1, len(top_30_feats)):
        if corr_matrix.iloc[i, j] > 0.8:
            high_corr_pairs.append((
                top_30_feats[i],
                top_30_feats[j],
                float(corr_matrix.iloc[i, j])
            ))

high_corr_pairs = sorted(high_corr_pairs, key=lambda x: x[2], reverse=True)

print(f"\nHohe Korrelationen (>0.8) unter Top 30 Features:")
if high_corr_pairs:
    print(f"{'Feature 1':35s} <-> {'Feature 2':35s} : {'Korr':>6s}")
    print("-" * 80)
    for f1, f2, corr in high_corr_pairs:
        print(f"{f1:35s} <-> {f2:35s} : {corr:6.3f}")
else:
    print("  Keine (gut!)")

# Speichere Korrelationsmatrix als Heatmap
print("\nErstelle Korrelations-Heatmap (Top 30 Features)...")
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr_matrix, xticklabels=top_30_feats, yticklabels=top_30_feats,
            cmap='coolwarm', center=0.5, vmin=0, vmax=1, ax=ax, cbar_kws={'label': 'Absolute Korrelation'})
ax.set_title('Feature Korrelationsmatrix - Top 30 Features')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(RESULTS / 'feature_correlation_heatmap.png', dpi=100, bbox_inches='tight')
print("Gespeichert: feature_correlation_heatmap.png")
plt.close()

# ===================================================================
# 4. SHAP DEPENDENCE PLOTS - Top 6 Features
# ===================================================================
print("\n" + "=" * 80)
print("4. SHAP DEPENDENCE PLOTS - Top 6 Features")
print("=" * 80)

print("\nErstelle Dependence Plots für Top 6 Features...")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for plot_idx, (feat_name, _) in enumerate(feat_imp_sorted[:6]):
    feat_idx = feature_cols.index(feat_name)
    X_vals = X_va.iloc[:, feat_idx].values
    shap_vals = shap_values[:, feat_idx]

    ax = axes[plot_idx]
    scatter = ax.scatter(X_vals, shap_vals, alpha=0.5, s=10, c=np.abs(shap_vals), cmap='viridis')
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.3)
    ax.set_xlabel(f'{feat_name} (Feature Value)')
    ax.set_ylabel('SHAP Value')
    ax.set_title(f'{feat_name}\n(Importance: {feature_importance[feat_idx]:.4f})')
    plt.colorbar(scatter, ax=ax, label='|SHAP|')

plt.tight_layout()
plt.savefig(RESULTS / 'shap_dependence_top6.png', dpi=100, bbox_inches='tight')
print("Gespeichert: shap_dependence_top6.png")
plt.close()

# ===================================================================
# 5. FEATURE IMPORTANCE DISTRIBUTION
# ===================================================================
print("\n" + "=" * 80)
print("5. FEATURE IMPORTANCE VERTEILUNG")
print("=" * 80)

# Statistiken
print(f"\nFEATURE IMPORTANCE STATISTIKEN (alle 109):")
print(f"  Mean:   {np.mean(feature_importance):.4f}")
print(f"  Median: {np.median(feature_importance):.4f}")
print(f"  Std:    {np.std(feature_importance):.4f}")
print(f"  Min:    {np.min(feature_importance):.4f}")
print(f"  Max:    {np.max(feature_importance):.4f}")
print(f"  Q25:    {np.percentile(feature_importance, 25):.4f}")
print(f"  Q75:    {np.percentile(feature_importance, 75):.4f}")

# Erstelle Distributions-Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(feature_importance, bins=40, edgecolor='black', alpha=0.7)
axes[0].axvline(np.mean(feature_importance), color='r', linestyle='--', label='Mean')
axes[0].axvline(np.median(feature_importance), color='g', linestyle='--', label='Median')
axes[0].set_xlabel('SHAP Importance')
axes[0].set_ylabel('Anzahl Features')
axes[0].set_title('Verteilung der Feature Importance')
axes[0].legend()

# Box Plot pro Kategorie
cat_names = []
cat_imps = []
for cat, feats in feature_categories.items():
    if feats:
        indices = [feature_cols.index(f) for f in feats]
        imps = [feature_importance[i] for i in indices]
        cat_names.append(cat.replace(" Features", ""))
        cat_imps.append(imps)

axes[1].boxplot(cat_imps, labels=cat_names)
axes[1].set_ylabel('SHAP Importance')
axes[1].set_title('Feature Importance pro Kategorie')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(RESULTS / 'feature_importance_distribution.png', dpi=100, bbox_inches='tight')
print("\nGespeichert: feature_importance_distribution.png")
plt.close()

# ===================================================================
# 6. CROSS-QUANTILE VERGLEICH
# ===================================================================
print("\n" + "=" * 80)
print("6. FEATURE IMPORTANCE ÜBER ALLE QUANTILE")
print("=" * 80)

all_shap_by_q = {}
for q in sorted(QUANTILES):
    model_q = models[q]
    explainer_q = shap.TreeExplainer(model_q)
    shap_vals_q = explainer_q.shap_values(X_va)
    all_shap_by_q[q] = np.abs(shap_vals_q).mean(axis=0)

# Top 10 Features
top_10_feat = [f[0] for f in feat_imp_sorted[:10]]

print(f"\nTop 10 Features - Importance pro Quantil:")
print(f"{'Feature':40s} {'q2.5':>8s} {'q25':>8s} {'q50':>8s} {'q75':>8s} {'q97.5':>8s} {'Range':>8s}")
print("-" * 90)

for feat in top_10_feat:
    feat_idx = feature_cols.index(feat)
    vals = [all_shap_by_q[q][feat_idx] for q in sorted(QUANTILES)]
    val_range = max(vals) - min(vals)
    print(f"{feat:40s} {vals[0]:8.4f} {vals[1]:8.4f} {vals[2]:8.4f} {vals[3]:8.4f} {vals[4]:8.4f} {val_range:8.4f}")

# Heatmap Cross-Quantile
fig, ax = plt.subplots(figsize=(10, 8))
cross_q_data = np.array([[all_shap_by_q[q][feature_cols.index(f)] for q in sorted(QUANTILES)]
                          for f in top_10_feat])
sns.heatmap(cross_q_data, xticklabels=[f"q{int(q*100)}" for q in sorted(QUANTILES)],
            yticklabels=top_10_feat, cmap='YlOrRd', ax=ax, cbar_kws={'label': 'SHAP Importance'})
ax.set_title('Feature Importance - Top 10 Features über alle Quantile')
plt.tight_layout()
plt.savefig(RESULTS / 'feature_importance_cross_quantile.png', dpi=100, bbox_inches='tight')
print("\nGespeichert: feature_importance_cross_quantile.png")
plt.close()

# ===================================================================
# 7. FEATURE SELECTION STATUS
# ===================================================================
print("\n" + "=" * 80)
print("7. FEATURE SELECTION STATUS")
print("=" * 80)

percentile_cutoffs = [10, 25, 50, 75, 90]
print(f"\nFeature-Ausschuss bei verschiedenen Importance-Cutoffs:")
print(f"{'Percentile':>12s} {'Threshold':>12s} {'Keep':>6s} {'Remove':>6s}")
print("-" * 45)

for pct in percentile_cutoffs:
    threshold = np.percentile(feature_importance, pct)
    keep = np.sum(feature_importance >= threshold)
    remove = len(feature_cols) - keep
    print(f"{pct:>11}% {threshold:>12.4f} {keep:>6d} {remove:>6d}")

# ===================================================================
# SPEICHERE ALLE ERGEBNISSE
# ===================================================================
print("\n" + "=" * 80)
print("SPEICHERE RESULTATE")
print("=" * 80)

full_analysis = {
    "metadata": {
        "n_features": len(feature_cols),
        "n_samples_validation": len(X_va),
        "n_samples_total": len(df),
    },
    "ranking": ranking_data,
    "categories": cat_analysis,
    "correlations": {
        "high_correlations": [(f1, f2, float(c)) for f1, f2, c in high_corr_pairs]
    },
    "cross_quantile": {
        str(q): {str(i): float(all_shap_by_q[q][i]) for i in range(len(feature_cols))}
        for q in sorted(QUANTILES)
    }
}

with open(RESULTS / "feature_relevance_full_analysis.json", "w") as f:
    json.dump(full_analysis, f, indent=2)

print("\nGespeichert:")
print("  - results/feature_relevance_full_analysis.json")
print("  - results/feature_correlation_heatmap.png")
print("  - results/shap_dependence_top6.png")
print("  - results/feature_importance_distribution.png")
print("  - results/feature_importance_cross_quantile.png")

print("\n" + "=" * 80)
print("ANALYSE ABGESCHLOSSEN")
print("=" * 80)
