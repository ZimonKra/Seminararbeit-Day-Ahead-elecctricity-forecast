# -*- coding: utf-8 -*-
"""
Modellvergleich zur Begründung der Architekturwahl (Folie 6 / Backup).

Vergleicht auf dem SAUBEREN 90-Tage-Holdout (identischer Split, gleiche 5
Quantile, gleiche WIS-Funktion) vier Modell-Architekturen auf den 109
EPF-KANDIDATEN-Features (Kanon nach Lago 2021, VOR der SHAP-Reduktion --
so ist die Architekturwahl nicht durch die LightGBM-basierte Merkmalsauswahl
verzerrt), gegen das finale v2-Pipeline-Modell als Referenz:

  - LightGBM (Quantil)           <- unsere Basis-Architektur
  - Gradient Boosting (Quantil)  (sklearn)
  - Quantil-Random-Forest        (quantile-forest)
  - Lineare Quantilregression    (sklearn, LEAR-nah)
  - v2 (final, volle Pipeline)   Referenz: Recency-Gewichtung, Clipping, selektive CQR

Ausgabe:
  results/model_comparison.csv
  docs/Seminararbeit/Praesentation_Abbildungen/11_modellvergleich.png
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, time, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from quantile_forest import RandomForestQuantileRegressor
import matplotlib.pyplot as plt

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V1 = ROOT / 'models'      # 109 EPF-Kandidaten-Features (Kanon, vor SHAP)
MODELS_V2 = ROOT / 'models_v2'
RESULTS   = ROOT / 'results'
PABB      = ROOT / 'docs' / 'Seminararbeit' / 'Praesentation_Abbildungen'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
Y_LO, Y_HI = -50.0, 300.0
np.random.seed(42)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 14,
    'axes.titlesize': 16, 'axes.titleweight': 'bold', 'axes.labelsize': 13,
    'xtick.labelsize': 12, 'ytick.labelsize': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.18, 'figure.dpi': 140, 'savefig.dpi': 150,
})
BLUE='#2563EB'; GREEN='#16A34A'; GRAY='#9CA3AF'; NAVY='#1E3A5F'; RED='#DC2626'

VAL_START  = pd.Timestamp('2025-12-01', tz='Europe/Berlin')
TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')

# ---- Daten / Split -----------------------------------------------------------
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER

feats = json.load(open(MODELS_V1/'feature_columns.json'))   # 109 Kandidaten
print(f'Feature-Set: {len(feats)} EPF-Kandidaten (vor SHAP-Reduktion)')
TEST_END = pd.Timestamp('2026-05-01', tz='Europe/Berlin')    # 90-Tage-Holdout fest begrenzen
mask_tr = df.index < TEST_START          # Train+Val zusammen fuer die Vergleichsmodelle
mask_te = (df.index >= TEST_START) & (df.index < TEST_END)
X_tr, X_te = df[mask_tr][feats], df[mask_te][feats]
y_tr = np.clip(to_eur(df[mask_tr]['target_da_price'].values), Y_LO, Y_HI)
y_te = to_eur(df[mask_te]['target_da_price'].values)
print(f'Train: {len(X_tr):,}  Test: {len(X_te):,} ({len(X_te)//24} Tage)')

def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    IS95 = (Q[:,4]-Q[:,0]) + (2/0.05)*(np.maximum(Q[:,0]-y,0) + np.maximum(y-Q[:,4],0))
    IS50 = (Q[:,3]-Q[:,1]) + (2/0.50)*(np.maximum(Q[:,1]-y,0) + np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2]) + 0.025*IS95 + 0.25*IS50)

def metrics(name, Q):
    Q = np.sort(Q, axis=1)
    w = wis_arr(y_te, Q)
    m = dict(WIS=float(np.mean(w)), MAE=float(np.mean(np.abs(y_te-Q[:,2]))),
             Cov95=float(np.mean((y_te>=Q[:,0])&(y_te<=Q[:,4])))*100,
             Cov50=float(np.mean((y_te>=Q[:,1])&(y_te<=Q[:,3])))*100)
    print(f'  {name:34s} WIS={m["WIS"]:6.2f}  MAE={m["MAE"]:6.2f}  Cov95={m["Cov95"]:5.1f}%')
    return m

results = {}

# ---- 1) LightGBM (Quantil) ---------------------------------------------------
t=time.time(); print('[1/5] LightGBM (Quantil)...')
Q = np.column_stack([
    lgb.LGBMRegressor(objective='quantile', alpha=q, n_estimators=800, learning_rate=0.03,
                      num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, n_jobs=-1, verbose=-1)
       .fit(X_tr, y_tr).predict(X_te) for q in QUANTILES])
results['LightGBM (Quantil)'] = metrics('LightGBM (Quantil)', Q); print(f'   {time.time()-t:.0f}s')

# ---- 2) Gradient Boosting (Quantil) -----------------------------------------
t=time.time(); print('[2/5] Gradient Boosting (Quantil)...')
Q = np.column_stack([
    GradientBoostingRegressor(loss='quantile', alpha=q, n_estimators=300, max_depth=3,
                              learning_rate=0.05, subsample=0.8, random_state=42)
       .fit(X_tr, y_tr).predict(X_te) for q in QUANTILES])
results['Gradient Boosting (Quantil)'] = metrics('Gradient Boosting (Quantil)', Q); print(f'   {time.time()-t:.0f}s')

# ---- 3) Quantil-Random-Forest -----------------------------------------------
t=time.time(); print('[3/5] Quantil-Random-Forest...')
qrf = RandomForestQuantileRegressor(n_estimators=300, min_samples_leaf=20,
                                    max_features=0.5, n_jobs=-1, random_state=42).fit(X_tr, y_tr)
Q = np.asarray(qrf.predict(X_te, quantiles=QUANTILES))
results['Quantil-Random-Forest'] = metrics('Quantil-Random-Forest', Q); print(f'   {time.time()-t:.0f}s')

# ---- 4) Lineare Quantilregression (LEAR-nah) --------------------------------
t=time.time(); print('[4/5] Lineare Quantilregression...')
Q = np.column_stack([
    QuantileRegressor(quantile=q, alpha=0.0, solver='highs').fit(X_tr, y_tr).predict(X_te)
    for q in QUANTILES])
results['Lineare Quantilregression'] = metrics('Lineare Quantilregression (LEAR-nah)', Q); print(f'   {time.time()-t:.0f}s')

# ---- 5) v2 (final, volle Pipeline) ------------------------------------------
print('[5/5] v2 (final, Pipeline)...')
cqr2 = {float(k): float(v) for k,v in json.load(open(MODELS_V2/'cqr_corrections.json')).items()}
m2 = {q: pickle.load(open(MODELS_V2/f'lgbm_quantile_q{int(q*1000):04d}.pkl','rb')) for q in QUANTILES}
feats2 = json.load(open(MODELS_V2/'feature_columns.json'))   # v2 nutzt seine eigenen 45 Features
X_te2 = df[mask_te][feats2]
Q = to_eur(np.column_stack([m2[q].predict(X_te2) for q in QUANTILES]))
for i,q in enumerate(QUANTILES): Q[:,i] += cqr2.get(q, 0.0)
results['v2 (final, volle Pipeline)'] = metrics('v2 (final, volle Pipeline)', Q)

# ---- Tabelle + Grafik --------------------------------------------------------
res = pd.DataFrame(results).T[['WIS','MAE','Cov95','Cov50']]
RESULTS.mkdir(parents=True, exist_ok=True)
res.round(2).to_csv(RESULTS/'model_comparison.csv', encoding='utf-8')
print('\n=== Modellvergleich (90-Tage-Holdout) ===')
print(res.round(2).to_string())

order = ['Lineare Quantilregression','Quantil-Random-Forest','Gradient Boosting (Quantil)',
         'LightGBM (Quantil)','v2 (final, volle Pipeline)']
order = [o for o in order if o in res.index]
short = {'Lineare Quantilregression':'Lineare\nQuantilregr.',
         'Quantil-Random-Forest':'Quantil-\nRandom-Forest',
         'Gradient Boosting (Quantil)':'Gradient\nBoosting',
         'LightGBM (Quantil)':'LightGBM\n(unsere Basis)',
         'v2 (final, volle Pipeline)':'v2 final\n(+ Pipeline)'}
xl = [short[o] for o in order]
cols = [BLUE if o.startswith('v2') else (GREEN if o.startswith('LightGBM') else GRAY) for o in order]

fig, (axW, axC) = plt.subplots(1, 2, figsize=(13, 5.3))
w = [res.loc[o,'WIS'] for o in order]
bw = axW.bar(range(len(order)), w, color=cols, width=0.64, zorder=3)
for b,v in zip(bw,w):
    axW.text(b.get_x()+b.get_width()/2, b.get_height()+0.05, f'{v:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
axW.set_xticks(range(len(order))); axW.set_xticklabels(xl, fontsize=10.5)
axW.set_ylabel('WIS (EUR/MWh)'); axW.set_ylim(0, max(w)*1.12)
axW.set_title('WIS: niedriger ist besser')

c = [res.loc[o,'Cov95'] for o in order]
bc = axC.bar(range(len(order)), c, color=cols, width=0.64, zorder=3)
axC.axhline(95, color=RED, ls='--', lw=1.5, label='Ziel 95 %')
for b,v in zip(bc,c):
    axC.text(b.get_x()+b.get_width()/2, b.get_height()+0.4, f'{v:.0f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
axC.set_xticks(range(len(order))); axC.set_xticklabels(xl, fontsize=10.5)
axC.set_ylabel('Überdeckung 95 %-PI (%)'); axC.set_ylim(70, 100)
axC.set_title('Kalibrierung: näher an 95 % ist besser')
axC.legend(loc='lower right', frameon=False)
fig.suptitle('Architekturvergleich (90-Tage-Holdout): LightGBM beste Basis, v2-Pipeline kalibriert sauber',
             fontsize=15, fontweight='bold')
fig.tight_layout()
PABB.mkdir(parents=True, exist_ok=True)
fig.savefig(PABB/'11_modellvergleich.png', bbox_inches='tight')
plt.close(fig)
print(f'\nGespeichert: results/model_comparison.csv  +  Praesentation_Abbildungen/11_modellvergleich.png')
