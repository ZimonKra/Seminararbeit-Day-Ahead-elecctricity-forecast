# -*- coding: utf-8 -*-
"""
Rechnet die BESTEHENDEN Auswertungen auf 15-min-Plattformbasis neu:
  - Holdout-Varianten v1/v2/v3/v4/Naive (Tabelle II)
  - Regime-Split Normal/Negativpreis/Spitze (Tabelle III)
  - Coverage-Verfall (Rate)
Nutzt die gespeicherten Modelle (Re-Scoring, kein Re-Fit) + eval15.

Ausgabe: results/holdout_variants_15min.csv, results/regime_15min.csv, results/decay_15min.json
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, sys, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval15 import fetch_smard_15min, score15, wis_arr, to15, QUANTILES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
CAL_END  = pd.Timestamp('2026-01-30', tz='Europe/Berlin')
TEST_END = pd.Timestamp('2026-05-01', tz='Europe/Berlin')

df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur = lambda y: np.asarray(y, float) * SCALE + CENTER

m_te = (df.index >= CAL_END) & (df.index < TEST_END)
X_te = df[m_te]
ts_te = X_te.index
s15 = fetch_smard_15min(CAL_END, TEST_END, cache='smard_price_15min_holdout.csv')
print(f'15-min-Holdout n={len(s15)}')

def load_std(folder):
    feats = json.load(open(folder / 'feature_columns.json'))
    cqr = {float(k): float(v) for k, v in json.load(open(folder / 'cqr_corrections.json')).items()}
    mdls = {q: pickle.load(open(folder / f'lgbm_quantile_q{int(q*1000):04d}.pkl', 'rb')) for q in QUANTILES}
    return feats, mdls, cqr

def predict_std(folder):
    feats, mdls, cqr = load_std(folder)
    Q = to_eur(np.column_stack([mdls[q].predict(X_te[feats]) for q in QUANTILES]))
    # v1 (models/) speichert die globale CQR in SKALIERTEN Einheiten (Median != 0),
    # v2/v3/v4 dagegen in EUR (Median = 0). Alte Konvention auf EUR umrechnen.
    scaled_conv = abs(cqr.get(0.5, 0.0)) > 1e-9
    for i, q in enumerate(QUANTILES):
        Q[:, i] += cqr.get(q, 0.0) * (SCALE if scaled_conv else 1.0)
    return np.sort(Q, axis=1)

def predict_v4():
    folder = ROOT / 'models_v4'
    feats = json.load(open(folder / 'feature_columns.json'))
    cqr = {float(k): float(v) for k, v in json.load(open(folder / 'cqr_corrections.json')).items()}
    Q = np.full((len(X_te), 5), np.nan)
    hod = ts_te.hour
    for h in range(24):
        sel = hod == h
        if not sel.any(): continue
        Xh = X_te[feats].iloc[np.where(sel)[0]]
        for i, q in enumerate(QUANTILES):
            mdl = pickle.load(open(folder / f'lgbm_q{int(q*1000):04d}_h{h:02d}.pkl', 'rb'))
            Q[np.where(sel)[0], i] = to_eur(mdl.predict(Xh))
    for i, q in enumerate(QUANTILES): Q[:, i] += cqr.get(q, 0.0)
    return np.sort(Q, axis=1)

# ---- Holdout-Varianten ----
print('\n[Holdout-Varianten, 15-min]')
variants = {}
for name, folder in [('v1', ROOT/'models'), ('v2', ROOT/'models_v2'), ('v3', ROOT/'models_v3')]:
    variants[name] = score15(predict_std(folder), ts_te, s15)
variants['v4'] = score15(predict_v4(), ts_te, s15)
# Naive D-1 auf 15-min
naive15 = s15.shift(96)
ok = naive15.notna().values
QN = np.repeat(naive15.values[ok][:, None], 5, axis=1)
yv = s15.values[ok]
variants['NaiveBenchmark'] = dict(wis=float(np.mean(wis_arr(yv, QN))), mae=float(np.mean(np.abs(yv-QN[:,2]))),
                                  cov95=float(np.mean((yv>=QN[:,0])&(yv<=QN[:,4])))*100, cov50=0.0,
                                  bias=0.0, n=int(len(yv)))
vdf = pd.DataFrame(variants).T[['wis','mae','cov95','cov50','bias']]
vdf.columns = ['WIS','MAE','Cov95','Cov50','Bias']
vdf.round(3).to_csv(RESULTS / 'holdout_variants_15min.csv')
print(vdf.round(2).to_string())
print(f"  v2 vs Naive: {100*(1-variants['v2']['wis']/variants['NaiveBenchmark']['wis']):.1f}%")

# ---- Regime-Split (v2) auf 15-min ----
print('\n[Regime-Split v2, 15-min]')
Q2 = predict_std(ROOT/'models_v2')
Q15 = to15(Q2, ts_te, s15); y15 = s15.values
ok = ~np.isnan(Q15).any(axis=1)
Q15, y15 = Q15[ok], y15[ok]
w15 = wis_arr(y15, Q15)
SPIKE = 155.8
reg = np.where(y15 < 0, 'Negativpreis', np.where(y15 > SPIKE, 'Spitze', 'Normal'))
rows = {}
for r in ['Normal', 'Negativpreis', 'Spitze']:
    sel = reg == r
    rows[r] = dict(Anteil=100*sel.mean(), WIS=float(np.mean(w15[sel])),
                   Cov95=100*float(np.mean((y15[sel]>=Q15[sel,0])&(y15[sel]<=Q15[sel,4]))), n=int(sel.sum()))
rdf = pd.DataFrame(rows).T
rdf.round(2).to_csv(RESULTS / 'regime_15min.csv')
print(rdf.round(1).to_string())

# ---- Coverage-Verfall (v2) auf 15-min ----
covser = pd.Series(((y15>=Q15[:,0])&(y15<=Q15[:,4])).astype(float), index=s15.index[ok])
daily_cov = covser.resample('D').mean()*100
days = (daily_cov.index - daily_cov.index[0]).days.values.astype(float)
slope = np.polyfit(days, daily_cov.values, 1)[0]*30
decay = dict(slope_pp_per_30d=float(slope), start_cov=float(daily_cov.iloc[:7].mean()),
             end_cov=float(daily_cov.iloc[-7:].mean()))
json.dump(decay, open(RESULTS/'decay_15min.json','w'), indent=1)
print(f"\n[Coverage-Verfall 15-min] {decay['slope_pp_per_30d']:.1f} pp/30d  "
      f"({decay['start_cov']:.1f}% -> {decay['end_cov']:.1f}%)")
print('\nGespeichert: holdout_variants_15min.csv, regime_15min.csv, decay_15min.json')
