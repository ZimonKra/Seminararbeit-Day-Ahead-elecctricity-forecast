# -*- coding: utf-8 -*-
"""
Direkter Test der Merkmalsreduktion: LightGBM mit den 109 EPF-Kandidaten gegen
LightGBM mit den 45 selektierten Merkmalen -- identischer Aufbau (gleiche
Hyperparameter, gleiches Clipping, gleicher Trainings-Cutoff 30.01., keine
Recency-Gewichtung, unkalibriert), gleicher 90-Tage-Holdout.

Beantwortet: Ist der WIS-Unterschied (10,34 vs. 10,63) statistisch signifikant
(Diebold-Mariano, HAC/HLN) oder Rauschen?
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
Y_LO, Y_HI = -50.0, 300.0
np.random.seed(42)

TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')
TEST_END   = pd.Timestamp('2026-05-01', tz='Europe/Berlin')

df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
to_eur = lambda y: np.asarray(y, float) * float(sc.scale_[0]) + float(sc.center_[0])

f109 = json.load(open(ROOT / 'models' / 'feature_columns.json'))
f45  = json.load(open(ROOT / 'models_v2' / 'feature_columns.json'))

mask_tr = df.index < TEST_START
mask_te = (df.index >= TEST_START) & (df.index < TEST_END)
y_tr = np.clip(to_eur(df[mask_tr]['target_da_price'].values), Y_LO, Y_HI)
y_te = to_eur(df[mask_te]['target_da_price'].values)
ts_te = df[mask_te].index

def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    i95 = (Q[:,4]-Q[:,0]) + (2/.05)*(np.maximum(Q[:,0]-y,0)+np.maximum(y-Q[:,4],0))
    i50 = (Q[:,3]-Q[:,1]) + (2/.50)*(np.maximum(Q[:,1]-y,0)+np.maximum(y-Q[:,3],0))
    return (1/2.5)*(.5*np.abs(y-Q[:,2]) + .025*i95 + .25*i50)

def train_predict(feats, label):
    X_tr, X_te = df[mask_tr][feats], df[mask_te][feats]
    Q = np.column_stack([
        lgb.LGBMRegressor(objective='quantile', alpha=q, n_estimators=800, learning_rate=0.03,
                          num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0, n_jobs=-1, verbose=-1)
           .fit(X_tr, y_tr).predict(X_te) for q in QUANTILES])
    w = wis_arr(y_te, Q)
    print(f'  {label:28s} WIS={np.mean(w):6.3f}  Cov95='
          f'{100*np.mean((y_te>=np.sort(Q,1)[:,0])&(y_te<=np.sort(Q,1)[:,4])):5.1f}%')
    return w

def dm_test(l1, l2, h=24):
    """Diebold-Mariano mit HAC (Bartlett, Lag h) und HLN-Korrektur."""
    d = l1 - l2
    n = len(d); dbar = d.mean()
    gam = [np.sum((d[:n-k]-dbar)*(d[k:]-dbar))/n for k in range(h+1)]
    var = gam[0] + 2*np.sum([(1-k/(h+1))*gam[k] for k in range(1, h+1)])
    dm = dbar / np.sqrt(var/n)
    hln = dm * np.sqrt((n + 1 - 2*(h+1) + (h+1)*((h+1)-1)/n) / n)
    p = 2*(1 - stats.t.cdf(abs(hln), df=n-1))
    return dm, hln, p

print(f'Holdout: {ts_te[0].date()} bis {ts_te[-1].date()} ({len(ts_te)} h)')
w109 = train_predict(f109, 'LightGBM 109 Kandidaten')
w45  = train_predict(f45,  'LightGBM 45 selektiert')

dm, hln, p = dm_test(w109, w45)
print(f'\nDelta WIS (109 - 45): {np.mean(w109)-np.mean(w45):+.3f} EUR/MWh '
      f'({100*(np.mean(w109)-np.mean(w45))/np.mean(w45):+.1f} %)')
print(f'Diebold-Mariano (HAC lag=24, HLN): DM={dm:.2f}  HLN={hln:.2f}  p={p:.4f}')
print('=> ', 'SIGNIFIKANT (p<0.05)' if p < 0.05 else 'NICHT signifikant (p>=0.05)')

# Zusatz: tageweise, wer gewinnt wie oft?
day = ts_te.normalize()
g = pd.DataFrame({'d109': w109, 'd45': w45}, index=day).groupby(level=0).mean()
print(f'Tage 109 besser: {(g.d109<g.d45).sum()} / {len(g)}')
