# -*- coding: utf-8 -*-
"""
Nachzuegler der Hypothesen-Tests (Fixes fuer H1 und H4):

H1  15-min-Shape: DST-Fix (UTC-Parse statt direkter Berlin-Lokalisierung)
H4  Nachbarpreise: FR/NL via ENTSO-E-API (SMARD kennt nur AT unter Filter 4169),
    AT weiterhin via SMARD

Split und Metriken identisch zu src/test_hypotheses.py.
Output: results/hypothesis_tests_2.csv
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import requests
import lightgbm as lgb

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V2 = ROOT / 'models_v2'
RESULTS   = ROOT / 'results'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

VAL_START  = pd.Timestamp('2025-12-01', tz='Europe/Berlin')
TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')

df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur    = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER
to_scaled = lambda y: (np.asarray(y, dtype=float) - CENTER) / SCALE

mask_te = df.index >= TEST_START
X_te  = df[mask_te]
y_te  = to_eur(X_te['target_da_price'].values)
ts_te = X_te.index
Y_LO, Y_HI = -50.0, 300.0

def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    IS95 = (Q[:,4]-Q[:,0]) + (2/0.05)*(np.maximum(Q[:,0]-y,0) + np.maximum(y-Q[:,4],0))
    IS50 = (Q[:,3]-Q[:,1]) + (2/0.50)*(np.maximum(Q[:,1]-y,0) + np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2]) + 0.025*IS95 + 0.25*IS50)

def metrics(y, Q):
    Q = np.sort(Q, axis=1)
    return dict(
        wis     = float(np.mean(wis_arr(y, Q))),
        mae     = float(np.mean(np.abs(y - Q[:,2]))),
        cov95   = float(np.mean((y>=Q[:,0]) & (y<=Q[:,4]))) * 100,
        cov50   = float(np.mean((y>=Q[:,1]) & (y<=Q[:,3]))) * 100,
        width95 = float(np.mean(Q[:,4] - Q[:,0])),
        bias    = float(np.mean(y - Q[:,2])),
    )

feats2 = json.load(open(MODELS_V2/'feature_columns.json'))
cqr2   = {float(k): float(v) for k,v in json.load(open(MODELS_V2/'cqr_corrections.json')).items()}
m2 = {q: pickle.load(open(MODELS_V2/f'lgbm_quantile_q{int(q*1000):04d}.pkl','rb')) for q in QUANTILES}

def predict_v2(X):
    Qe = to_eur(np.column_stack([m2[q].predict(X[feats2]) for q in QUANTILES]))
    for i, q in enumerate(QUANTILES):
        Qe[:, i] += cqr2.get(q, 0.0)
    return np.sort(Qe, axis=1)

Q2_te = predict_v2(X_te)
BASE = metrics(y_te, Q2_te)
print('Baseline v2 (stuendlich): WIS %.3f' % BASE['wis'])

def train_qra(X_tr, y_tr, X_va, y_va, weights=None):
    models = {}
    for q in QUANTILES:
        m = lgb.LGBMRegressor(
            objective='quantile', alpha=q,
            n_estimators=1200, learning_rate=0.03,
            num_leaves=31, max_depth=-1, min_child_samples=30,
            reg_alpha=0.5, reg_lambda=2.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            random_state=42, n_jobs=-1, verbose=-1, early_stopping_rounds=60,
        )
        m.fit(X_tr, y_tr, sample_weight=weights, eval_set=[(X_va, y_va)],
              callbacks=[lgb.log_evaluation(period=0)])
        models[q] = m
    return models

def fit_cqr_outer(y_va_e, Q_va_e):
    Q_va_e = np.sort(Q_va_e, axis=1)
    return {0.5: 0.0,
            0.025: float(np.quantile(y_va_e - Q_va_e[:,0], 0.025)),
            0.975: float(np.quantile(y_va_e - Q_va_e[:,4], 0.975)),
            0.25:  float(np.quantile(y_va_e - Q_va_e[:,1], 0.24)),
            0.75:  float(np.quantile(y_va_e - Q_va_e[:,3], 0.76))}

def retrain_eval(feats, frame):
    tr = frame[frame.index < VAL_START]
    va = frame[(frame.index >= VAL_START) & (frame.index < TEST_START)]
    te = frame[frame.index >= TEST_START]
    ytr_e = to_eur(tr['target_da_price'].values)
    yva_e = to_eur(va['target_da_price'].values)
    yte_e = to_eur(te['target_da_price'].values)
    a = (tr.index[-1] - tr.index).total_seconds() / 86400.0
    w = np.power(0.5, np.asarray(a, dtype=np.float64) / 365.0)
    mdls = train_qra(tr[feats], to_scaled(np.clip(ytr_e, Y_LO, Y_HI)),
                     va[feats], to_scaled(np.clip(yva_e, Y_LO, Y_HI)), weights=w)
    Qva = to_eur(np.column_stack([mdls[q].predict(va[feats]) for q in QUANTILES]))
    cqr = fit_cqr_outer(yva_e, Qva)
    Qte = to_eur(np.column_stack([mdls[q].predict(te[feats]) for q in QUANTILES]))
    for i, q in enumerate(QUANTILES):
        Qte[:, i] += cqr.get(q, 0.0)
    return metrics(yte_e, np.sort(Qte, axis=1))

RES_TBL = {}

def ms_to_berlin(t):
    return pd.Timestamp(t, unit='ms', tz='UTC').tz_convert('Europe/Berlin')

# ================================================================ H1: 15-min Shape (DST-Fix)
print('\n[H1] 15-min-Shape gegen echte Viertelstundenpreise...')
try:
    base_url = 'https://www.smard.de/app/chart_data/4169/DE-LU'
    idx = requests.get(f'{base_url}/index_quarterhour.json', timeout=30).json()['timestamps']
    start_ms = int(pd.Timestamp('2025-09-22', tz='UTC').timestamp() * 1000)
    sess = requests.Session()
    chunks = []
    for ts in [t for t in idx if t >= start_ms]:
        d = sess.get(f'{base_url}/4169_DE-LU_quarterhour_{ts}.json', timeout=30).json()
        chunks.append(pd.Series({ms_to_berlin(t): v for t, v in d['series'] if v is not None}))
    p15 = pd.concat(chunks).sort_index()
    p15 = p15[~p15.index.duplicated()]

    tmp = p15.to_frame('p'); tmp['h'] = tmp.index.floor('h')
    var_by_month = tmp.groupby(tmp.index.to_period('M')).apply(
        lambda g: g.groupby('h')['p'].std().mean())
    print('  Within-hour Std nach Monat:')
    for k, v in var_by_month.items(): print(f'    {k}: {v:.2f}')
    live_months = var_by_month[var_by_month > 1.0].index
    shape_start = live_months.min().to_timestamp().tz_localize('Europe/Berlin')

    shape_tr = p15[(p15.index >= shape_start) & (p15.index < TEST_START)]
    p15_te   = p15[(p15.index >= TEST_START) & (p15.index <= ts_te[-1] + pd.Timedelta(minutes=45))]
    print(f'  Shape-Training: {shape_tr.index[0].date()} bis {shape_tr.index[-1].date()} ({len(shape_tr)} VS)')
    print(f'  15-min-Test:    {p15_te.index[0].date()} bis {p15_te.index[-1].date()} ({len(p15_te)} VS)')

    stf = shape_tr.to_frame('p')
    stf['h'] = stf.index.floor('h')
    stf['dev'] = stf['p'] - stf.groupby('h')['p'].transform('mean')
    stf['hod'] = stf.index.hour
    stf['qd']  = stf.index.minute // 15
    prof_mean = stf.groupby(['hod','qd'])['dev'].mean()
    prof_std  = stf.groupby(['hod','qd'])['dev'].std()

    q_hourly = pd.DataFrame(Q2_te, index=ts_te, columns=[f'q{i}' for i in range(5)])
    f15 = p15_te.to_frame('y')
    f15['h'] = f15.index.floor('h')
    f15 = f15.join(q_hourly, on='h').dropna()
    f15['hod'] = f15.index.hour
    f15['qd']  = f15.index.minute // 15
    Qrep = f15[[f'q{i}' for i in range(5)]].values
    y15  = f15['y'].values

    M_FLAT = metrics(y15, Qrep)
    dev = prof_mean.reindex(list(zip(f15['hod'], f15['qd']))).values
    Q_shape = Qrep + dev[:, None]
    M_SHAPE = metrics(y15, Q_shape)
    sd = prof_std.reindex(list(zip(f15['hod'], f15['qd']))).fillna(0).values
    Q_shape_w = Q_shape.copy()
    Q_shape_w[:, 0] -= sd
    Q_shape_w[:, 4] += sd
    M_SHAPE_W = metrics(y15, Q_shape_w)

    hm = f15.groupby('h')['y'].transform('mean').values
    mae_oracle = float(np.mean(np.abs(y15 - hm)))
    print(f'  Orakel-MAE (perfektes Stundenmittel, flach repliziert): {mae_oracle:.2f} EUR/MWh')

    RES_TBL['H1a v2 flach 4x (Live-Setup)'] = M_FLAT
    RES_TBL['H1b + 15min-Shape (Shift)']    = M_SHAPE
    RES_TBL['H1c + Shape + Weitung']        = M_SHAPE_W
except Exception as exc:
    print(f'  FEHLER H1: {exc}')

# ================================================================ H4: Nachbarpreise FR/NL (ENTSO-E) + AT (SMARD)
print('\n[H4] Nachbarpreise FR/NL via ENTSO-E, AT via SMARD...')
try:
    env = {}
    for line in (ROOT/'.env').read_text(encoding='utf-8').splitlines():
        if '=' in line and not line.strip().startswith('#'):
            k, v = line.split('=', 1)
            env[k.strip()] = v.strip()
    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=env['ENTSOE_API_KEY'])

    t0 = pd.Timestamp('2022-12-19', tz='Europe/Berlin')
    t1 = pd.Timestamp('2026-05-01', tz='Europe/Berlin')
    nb = {}
    for zone in ['FR', 'NL']:
        s = client.query_day_ahead_prices(zone, start=t0, end=t1)
        s.index = pd.to_datetime(s.index, utc=True).tz_convert('Europe/Berlin')
        s = s[~s.index.duplicated()].resample('h').mean()
        nb[zone.lower()] = s
        print(f'  {zone}: {len(s):,} Stunden (ENTSO-E)')

    url = 'https://www.smard.de/app/chart_data/4169/AT'
    idx_a = requests.get(f'{url}/index_hour.json', timeout=30).json()['timestamps']
    start_ms = int(t0.timestamp() * 1000)
    sess = requests.Session()
    parts = []
    for ts in [t for t in idx_a if t >= start_ms]:
        d = sess.get(f'{url}/4169_AT_hour_{ts}.json', timeout=30).json()
        parts.append(pd.Series({ms_to_berlin(t): v for t, v in d['series'] if v is not None}))
    s = pd.concat(parts).sort_index()
    nb['at'] = s[~s.index.duplicated()]
    print(f'  AT: {len(nb["at"]):,} Stunden (SMARD)')

    add = pd.DataFrame({f'lag24h_{z}_price': nb[z].shift(24) for z in nb})
    mu, sg = add[add.index < VAL_START].mean(), add[add.index < VAL_START].std()
    add = (add - mu) / sg
    df_h4 = df.join(add).dropna()
    print(f'  Frame: {len(df_h4):,} Zeilen (vorher {len(df):,})')
    RES_TBL['H4 + Nachbarpreise FR/NL/AT'] = retrain_eval(feats2 + list(add.columns), df_h4)
except Exception as exc:
    print(f'  FEHLER H4: {exc}')

# ================================================================ Ergebnis
res = pd.DataFrame(RES_TBL).T
res.columns = ['WIS','MAE','Cov95','Cov50','Width95','Bias']
ref = res['WIS'].get('H1a v2 flach 4x (Live-Setup)', BASE['wis'])
res.insert(0, 'Referenz-WIS', [ref if str(i).startswith('H1') else BASE['wis'] for i in res.index])
res['dWIS%'] = (res['WIS'] - res['Referenz-WIS']) / res['Referenz-WIS'] * 100

out = RESULTS / 'hypothesis_tests_2.csv'
res.to_csv(out, encoding='utf-8')
print('\n=== HYPOTHESEN-TESTS TEIL 2 (Baseline stuendlich: WIS %.3f) ===' % BASE['wis'])
print(res.round(3).to_string())
print(f'\n-> {out}')
