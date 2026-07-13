# -*- coding: utf-8 -*-
"""
Konsistenter Pipeline-Wasserfall auf 15-min-Plattformbasis (EIN Protokoll).

Protokoll fuer ALLE Stufen: Train < 01.12.2025, Kalibrierung 01.12-30.01,
Test-Holdout 30.01-30.04; Clipping [-50,+300]; Recency (Halbwertszeit 365 d);
v2-Hyperparameter. CQR-delta werden auf dem STUENDLICHEN Kalibrierfenster gefittet
und die Prognose dann auf 15-min bewertet (Re-Scoring, kein Re-Fit).

(a) Familienvergleich (109 Merkmale, roh): LightGBM, LinearQR, QuantilRF, sklearn-GBM.
(b) Wasserfall (LightGBM): 109 roh -> 45 roh (SHAP+Drift) -> +symmetrische CQR
    -> +asymmetrische selektive CQR (= v2).
+ DM-Test 109 vs 45 (taegliche 15-min-WIS).

Ausgabe: results/pipeline_waterfall_15min.csv, results/family_comparison_15min.csv
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, time, warnings, sys
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from quantile_forest import RandomForestQuantileRegressor
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval15 import fetch_smard_15min, score15, wis_arr, QUANTILES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
Y_LO, Y_HI = -50.0, 300.0
np.random.seed(42)

TRAIN_END = pd.Timestamp('2025-12-01', tz='Europe/Berlin')   # Train < TRAIN_END
CAL_END   = pd.Timestamp('2026-01-30', tz='Europe/Berlin')   # Kalibrierung [TRAIN_END, CAL_END)
TEST_END  = pd.Timestamp('2026-05-01', tz='Europe/Berlin')   # Test [CAL_END, TEST_END)

# ---- Daten ----
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur = lambda y: np.asarray(y, float) * SCALE + CENTER

f109 = json.load(open(ROOT / 'models' / 'feature_columns.json'))
f45  = json.load(open(ROOT / 'models_v2' / 'feature_columns.json'))

m_tr = df.index < TRAIN_END
m_ca = (df.index >= TRAIN_END) & (df.index < CAL_END)
m_te = (df.index >= CAL_END) & (df.index < TEST_END)

y_tr = np.clip(to_eur(df[m_tr]['target_da_price'].values), Y_LO, Y_HI)
y_ca = to_eur(df[m_ca]['target_da_price'].values)
ts_te = df[m_te].index
# Recency-Gewichte
age = (df[m_tr].index.max() - df[m_tr].index).total_seconds() / 86400.0
w_tr = np.power(0.5, np.asarray(age, float) / 365.0)

# 15-min-Wahrheit (Holdout)
s15 = fetch_smard_15min(CAL_END, TEST_END, cache='smard_price_15min_holdout.csv')
print(f'15-min-Holdout: {s15.index.min()} .. {s15.index.max()} (n={len(s15)})')

LGB_PARAMS = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                  reg_alpha=0.5, reg_lambda=2.0, n_jobs=-1, verbose=-1)

def train_lgbm(feats):
    Xtr = df[m_tr][feats]
    return {q: lgb.LGBMRegressor(objective='quantile', alpha=q, **LGB_PARAMS)
                 .fit(Xtr, y_tr, sample_weight=w_tr) for q in QUANTILES}

def pred(models, mask, feats):
    # Modelle werden auf EUR-Zielwerten (y_tr) trainiert -> Vorhersage ist bereits EUR.
    X = df[mask][feats]
    return np.column_stack([models[q].predict(X) for q in QUANTILES])

# ---- CQR ----
def fit_symmetric(y, Q):
    s95 = np.maximum(Q[:, 0] - y, y - Q[:, 4])
    s50 = np.maximum(Q[:, 1] - y, y - Q[:, 3])
    return float(np.quantile(s95, 0.95)), float(np.quantile(s50, 0.50))

def apply_symmetric(Q, d95, d50):
    R = Q.copy()
    R[:, 0] -= d95; R[:, 4] += d95
    R[:, 1] -= d50; R[:, 3] += d50
    return np.sort(R, axis=1)

def fit_asymmetric(y, Q):   # = fit_cqr_outer (nb12), Median frei
    return {0: float(np.quantile(y - Q[:, 0], 0.025)),
            1: float(np.quantile(y - Q[:, 1], 0.24)),
            3: float(np.quantile(y - Q[:, 3], 0.76)),
            4: float(np.quantile(y - Q[:, 4], 0.975))}

def apply_asymmetric(Q, dd):
    R = Q.copy()
    for i, d in dd.items(): R[:, i] += d
    return np.sort(R, axis=1)

def dm_test(l1, l2, h=96):
    d = l1 - l2; n = len(d); dbar = d.mean()
    gam = [np.sum((d[:n-k]-dbar)*(d[k:]-dbar))/n for k in range(h+1)]
    var = gam[0] + 2*np.sum([(1-k/(h+1))*gam[k] for k in range(1, h+1)])
    dm = dbar/np.sqrt(var/n)
    hln = dm*np.sqrt((n+1-2*(h+1)+(h+1)*((h+1)-1)/n)/n)
    return dm, hln, 2*(1-stats.t.cdf(abs(hln), df=n-1))

# ================================================================ Familienvergleich (109)
print('\n[Familienvergleich auf 109 Merkmalen, roh, 15-min]')
Xtr109, Xte109 = df[m_tr][f109], df[m_te][f109]
fam = {}

t=time.time(); print('  LightGBM...', end=' ', flush=True)
m109 = train_lgbm(f109)
Q109_te = pred(m109, m_te, f109); Q109_ca = pred(m109, m_ca, f109)
fam['LightGBM'] = score15(Q109_te, ts_te, s15); print(f"WIS={fam['LightGBM']['wis']:.2f} ({time.time()-t:.0f}s)")

t=time.time(); print('  Gradient Boosting (sklearn)...', end=' ', flush=True)
Qg = np.column_stack([GradientBoostingRegressor(loss='quantile', alpha=q, n_estimators=300,
      max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
      .fit(Xtr109, y_tr, sample_weight=w_tr).predict(Xte109) for q in QUANTILES])
fam['Gradient Boosting (sklearn)'] = score15(Qg, ts_te, s15); print(f"WIS={fam['Gradient Boosting (sklearn)']['wis']:.2f} ({time.time()-t:.0f}s)")

t=time.time(); print('  Quantil-Random-Forest...', end=' ', flush=True)
qrf = RandomForestQuantileRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5,
      n_jobs=-1, random_state=42).fit(Xtr109, y_tr, sample_weight=w_tr)
Qr = np.asarray(qrf.predict(Xte109.values, quantiles=list(QUANTILES)))
fam['Quantil-Random-Forest'] = score15(Qr, ts_te, s15); print(f"WIS={fam['Quantil-Random-Forest']['wis']:.2f} ({time.time()-t:.0f}s)")

t=time.time(); print('  Lineare QR (LEAR-nah)...', end=' ', flush=True)
Ql = np.column_stack([QuantileRegressor(quantile=q, alpha=0.0, solver='highs')
      .fit(Xtr109, y_tr, sample_weight=w_tr).predict(Xte109) for q in QUANTILES])
fam['Lineare Quantilregression (LEAR-nah)'] = score15(Ql, ts_te, s15); print(f"WIS={fam['Lineare Quantilregression (LEAR-nah)']['wis']:.2f} ({time.time()-t:.0f}s)")

famdf = pd.DataFrame(fam).T[['wis', 'mae', 'cov95', 'cov50', 'bias']]
famdf.columns = ['WIS', 'MAE', 'Cov95', 'Cov50', 'Bias']
famdf.round(3).to_csv(RESULTS / 'family_comparison_15min.csv')
print(famdf.round(2).to_string())

# ================================================================ Wasserfall (LightGBM)
# S1 = retrainiertes 109-Modell (Familien-Sieger). S2-S4 = das DEPLOYTE v2-Modell
# (models_v2), damit der Endpunkt exakt der ueberall verwendeten v2 (12,24) entspricht;
# die Kalibrierschritte S2->S3->S4 nutzen damit dasselbe Modell (saubere Deltas).
print('\n[Pipeline-Wasserfall, 15-min]')
V2 = ROOT / 'models_v2'
mv2 = {q: pickle.load(open(V2 / f'lgbm_quantile_q{int(q*1000):04d}.pkl', 'rb')) for q in QUANTILES}
cqr_v2 = {float(k): float(v) for k, v in json.load(open(V2 / 'cqr_corrections.json')).items()}
def pred_saved(mask):
    X = df[mask][f45]
    return to_eur(np.column_stack([mv2[q].predict(X) for q in QUANTILES]))
Qv2_te = np.sort(pred_saved(m_te), axis=1)
Qv2_ca = np.sort(pred_saved(m_ca), axis=1)

d95, d50 = fit_symmetric(y_ca, Qv2_ca)
Q_sym = apply_symmetric(Qv2_te, d95, d50)
Q_asym = Qv2_te.copy()
for i, q in enumerate(QUANTILES): Q_asym[:, i] += cqr_v2.get(q, 0.0)
Q_asym = np.sort(Q_asym, axis=1)
dd = {0: cqr_v2[0.025], 1: cqr_v2[0.25], 3: cqr_v2[0.75], 4: cqr_v2[0.975]}

# retrainiertes 45-Modell nur fuer den DM-Test (109 vs 45, gleicher Trainingslauf)
m45 = train_lgbm(f45)
Q45_te = pred(m45, m_te, f45)

steps = {
    '1. LightGBM · 109 Merkmale (roh)':          score15(Q109_te, ts_te, s15),
    '2. + SHAP-Reduktion · 45 Merkmale (roh)':   score15(Qv2_te, ts_te, s15),
    '3. + symmetrische CQR':                     score15(Q_sym, ts_te, s15),
    '4. + asymmetrische CQR (= v2)':             score15(Q_asym, ts_te, s15),
}
wf = pd.DataFrame(steps).T[['wis', 'mae', 'cov95', 'cov50', 'bias']]
wf.columns = ['WIS', 'MAE', 'Cov95', 'Cov50', 'Bias']
wf['dWIS_vs_S1_%'] = (wf['WIS'] - wf['WIS'].iloc[0]) / wf['WIS'].iloc[0] * 100
wf.round(3).to_csv(RESULTS / 'pipeline_waterfall_15min.csv')
print(wf.round(2).to_string())
print(f'\n  symmetrische delta: d95={d95:.2f}  d50={d50:.2f}')
print(f'  asymmetrische delta: q2.5={dd[0]:+.2f} q25={dd[1]:+.2f} q75={dd[3]:+.2f} q97.5={dd[4]:+.2f}')

# DM-Test 109 vs 45 (taegliche 15-min-WIS)
def daily_wis15(Qh):
    from eval15 import to15
    Q = to15(Qh, ts_te, s15); y = s15.values
    ok = ~np.isnan(Q).any(axis=1)
    w = pd.Series(wis_arr(y[ok], Q[ok]), index=s15.index[ok])
    return w.resample('D').mean().dropna()
w109 = daily_wis15(Q109_te); w45 = daily_wis15(Q45_te)
j = w109.index.intersection(w45.index)
dm, hln, p = dm_test(w109[j].values, w45[j].values, h=14)
print(f'\n  DM-Test 109 vs 45 (taeglich): dWIS={w45.mean()-w109.mean():+.3f}  HLN={hln:.2f}  p={p:.3f}  '
      f'({"signifikant" if p<0.05 else "NICHT signifikant"})')
print('\nGespeichert: results/pipeline_waterfall_15min.csv, results/family_comparison_15min.csv')
