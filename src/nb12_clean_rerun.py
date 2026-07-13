# -*- coding: utf-8 -*-
"""
Sauberer Re-Run der Notebook-12-Ablation (Verbesserungstests v2-Erweiterungen).

Unterschied zu notebooks/12_improvement_tests.ipynb:
- Datumsbasierter Split identisch zur Produktion und zu Paper §5.1:
    Train < 2025-12-01 | Val 2025-12-01 bis 2026-01-30 | Test 2026-01-30 bis 2026-04-30
  Damit liegt das Testfenster strikt NACH Training und Kalibrierung aller
  Varianten (im Original sah die Baseline einen Teil ihres Testfensters,
  waehrend Retrain-Varianten nur bis ~70 % der Daten trainiert wurden).
- Retrain-Varianten (+Extra Lags, +Event Features) nutzen exakt dieselben
  Fenster wie die Produktions-Baseline.

Output: results/nb12_test_results_clean.csv + Konsolen-Tabelle (ASCII-safe).
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS    = ROOT / 'models'
MODELS_V2 = ROOT / 'models_v2'
MODELS_V3 = ROOT / 'models_v3'
RESULTS   = ROOT / 'results'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

VAL_START  = '2025-12-01'
TEST_START = '2026-01-30'

# ---------------------------------------------------------------- Daten
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()

with open(DATA / 'scalers' / 'target_scaler.pkl', 'rb') as f:
    sc = pickle.load(f)
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur    = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER
to_scaled = lambda y: (np.asarray(y, dtype=float) - CENTER) / SCALE

val_start  = pd.Timestamp(VAL_START,  tz='Europe/Berlin')
test_start = pd.Timestamp(TEST_START, tz='Europe/Berlin')

mask_tr = df.index < val_start
mask_va = (df.index >= val_start) & (df.index < test_start)
mask_te = df.index >= test_start

X_tr_all, X_va_all, X_te = df[mask_tr], df[mask_va], df[mask_te]
y_tr_eur = to_eur(X_tr_all['target_da_price'].values)
y_va_eur = to_eur(X_va_all['target_da_price'].values)
y_te     = to_eur(X_te['target_da_price'].values)
ts_te    = X_te.index

print(f'Train: {len(X_tr_all):,} h (bis {X_tr_all.index[-1].date()})')
print(f'Val:   {len(X_va_all):,} h ({X_va_all.index[0].date()} bis {X_va_all.index[-1].date()})')
print(f'Test:  {len(X_te):,} h ({ts_te[0].date()} bis {ts_te[-1].date()}, {len(X_te)//24} Tage)')

# Clipping + Recency-Weights wie v2
Y_LO, Y_HI = -50.0, 300.0
y_tr_s = to_scaled(np.clip(y_tr_eur, Y_LO, Y_HI))
y_va_s = to_scaled(np.clip(y_va_eur, Y_LO, Y_HI))
age = (X_tr_all.index[-1] - X_tr_all.index).total_seconds() / 86400.0
weights_tr = np.power(0.5, np.asarray(age, dtype=np.float64) / 365.0)

# ---------------------------------------------------------------- Metriken
def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    IS95 = (Q[:,4]-Q[:,0]) + (2/0.05)*(np.maximum(Q[:,0]-y,0) + np.maximum(y-Q[:,4],0))
    IS50 = (Q[:,3]-Q[:,1]) + (2/0.50)*(np.maximum(Q[:,1]-y,0) + np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2]) + 0.025*IS95 + 0.25*IS50)

def metrics(y, Q):
    Q = np.sort(Q, axis=1)
    w = wis_arr(y, Q)
    return dict(
        wis     = float(np.mean(w)),
        mae     = float(np.mean(np.abs(y - Q[:,2]))),
        cov95   = float(np.mean((y>=Q[:,0]) & (y<=Q[:,4]))) * 100,
        cov50   = float(np.mean((y>=Q[:,1]) & (y<=Q[:,3]))) * 100,
        width95 = float(np.mean(Q[:,4] - Q[:,0])),
        bias    = float(np.mean(y - Q[:,2])),
    )

def load_std(folder):
    folder = Path(folder)
    feats = json.load(open(folder/'feature_columns.json'))
    cqr   = {float(k): float(v) for k,v in json.load(open(folder/'cqr_corrections.json')).items()}
    mdls  = {}
    for q in QUANTILES:
        with open(folder/f'lgbm_quantile_q{int(q*1000):04d}.pkl', 'rb') as f:
            mdls[q] = pickle.load(f)
    return feats, mdls, cqr

def predict_std(X, feats, mdls, cqr):
    Qs = np.column_stack([mdls[q].predict(X[feats]) for q in QUANTILES])
    Qe = to_eur(Qs)
    for i, q in enumerate(QUANTILES):
        Qe[:, i] += cqr.get(q, 0.0)
    return np.sort(Qe, axis=1)

def train_qra(X_tr, y_tr_scaled, X_va, y_va_scaled, weights=None):
    models = {}
    for q in QUANTILES:
        m = lgb.LGBMRegressor(
            objective='quantile', alpha=q,
            n_estimators=1200, learning_rate=0.03,
            num_leaves=31, max_depth=-1, min_child_samples=30,
            reg_alpha=0.5, reg_lambda=2.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            random_state=42, n_jobs=-1, verbose=-1,
            early_stopping_rounds=60,
        )
        m.fit(X_tr, y_tr_scaled, sample_weight=weights,
              eval_set=[(X_va, y_va_scaled)],
              callbacks=[lgb.log_evaluation(period=0)])
        models[q] = m
    return models

def fit_cqr_outer(y_va_e, Q_va_e):
    Q_va_e = np.sort(Q_va_e, axis=1)
    return {
        0.5:   0.0,
        0.025: float(np.quantile(y_va_e - Q_va_e[:,0], 0.025)),
        0.975: float(np.quantile(y_va_e - Q_va_e[:,4], 0.975)),
        0.25:  float(np.quantile(y_va_e - Q_va_e[:,1], 0.24)),
        0.75:  float(np.quantile(y_va_e - Q_va_e[:,3], 0.76)),
    }

def predict_with_cqr(X, models, feats, cqr):
    Qs = np.column_stack([models[q].predict(X[feats]) for q in QUANTILES])
    Qe = to_eur(Qs)
    for i, q in enumerate(QUANTILES):
        Qe[:, i] += cqr.get(q, 0.0)
    return np.sort(Qe, axis=1)

# ---------------------------------------------------------------- Baseline v2 (Produktionsmodelle)
f2, m2, c2 = load_std(MODELS_V2)
Q2 = predict_std(X_te, f2, m2, c2)
BASE = metrics(y_te, Q2)
print('\n=== BASELINE v2 (clean 90d-Test) ===')
for k, v in BASE.items(): print(f'  {k:8s}: {v:8.3f}')

# ---------------------------------------------------------------- Test 1: Extra Lags
print('\n[1/6] + Extra Lags (Retrain)...')
p_eur = pd.Series(to_eur(df['target_da_price'].values), index=df.index)
extra = pd.DataFrame({
    'lag72h_price':  p_eur.shift(72),
    'lag336h_price': p_eur.shift(336),
    'lag504h_price': p_eur.shift(504),
    'lag720h_price': p_eur.shift(720),
})
for c in extra.columns:
    extra[c] = (extra[c] - CENTER) / SCALE
df_lag = df.join(extra).dropna()
FEATS_LAG = f2 + list(extra.columns)

l_tr = df_lag[df_lag.index < val_start]
l_va = df_lag[(df_lag.index >= val_start) & (df_lag.index < test_start)]
l_te = df_lag[df_lag.index >= test_start]
yl_tr_s = to_scaled(np.clip(to_eur(l_tr['target_da_price'].values), Y_LO, Y_HI))
yl_va_s = to_scaled(np.clip(to_eur(l_va['target_da_price'].values), Y_LO, Y_HI))
yl_va_e = to_eur(l_va['target_da_price'].values)
yl_te_e = to_eur(l_te['target_da_price'].values)
age_l = (l_tr.index[-1] - l_tr.index).total_seconds() / 86400.0
w_l = np.power(0.5, np.asarray(age_l, dtype=np.float64) / 365.0)

mdls_lag = train_qra(l_tr[FEATS_LAG], yl_tr_s, l_va[FEATS_LAG], yl_va_s, weights=w_l)
Qva = np.column_stack([mdls_lag[q].predict(l_va[FEATS_LAG]) for q in QUANTILES])
cqr_lag = fit_cqr_outer(yl_va_e, to_eur(Qva))
Q_LAG = predict_with_cqr(l_te[FEATS_LAG], mdls_lag, FEATS_LAG, cqr_lag)
M_LAG = metrics(yl_te_e, Q_LAG)

# ---------------------------------------------------------------- Test 2: Event-Features
print('[2/6] + Event-Features (Retrain)...')
ix = pd.DatetimeIndex(df.index)
ph = df['is_public_holiday'].astype(bool).values
we = df['is_weekend'].astype(bool).values
non_working = ph | we
is_bridge = np.zeros(len(ix), dtype=bool)
for i in range(72, len(ix) - 72):
    if not non_working[i]:
        if non_working[i-72:i-23].any() and non_working[i+24:i+73].any():
            is_bridge[i] = True
fri_evening   = ((ix.dayofweek == 4) & (ix.hour >= 16) & (ix.hour < 22))
weekend_prime = (ix.dayofweek.isin([5, 6]) & (ix.hour >= 18) & (ix.hour < 23))
sun_morning   = ((ix.dayofweek == 6) & (ix.hour >= 2)  & (ix.hour < 8))
ph24 = np.roll(ph, -24); ph24[-24:] = False
hol_eve = ph24 & ~ph

df_ev = df.copy()
df_ev['ev_bridge']        = is_bridge.astype(float)
df_ev['ev_fri_evening']   = np.asarray(fri_evening, dtype=float)
df_ev['ev_weekend_prime'] = np.asarray(weekend_prime, dtype=float)
df_ev['ev_sun_morning']   = np.asarray(sun_morning, dtype=float)
df_ev['ev_holiday_eve']   = hol_eve.astype(float)
FEATS_EV = f2 + ['ev_bridge','ev_fri_evening','ev_weekend_prime','ev_sun_morning','ev_holiday_eve']

mdls_ev = train_qra(df_ev[mask_tr][FEATS_EV], y_tr_s, df_ev[mask_va][FEATS_EV], y_va_s, weights=weights_tr)
Qva = np.column_stack([mdls_ev[q].predict(df_ev[mask_va][FEATS_EV]) for q in QUANTILES])
cqr_ev = fit_cqr_outer(y_va_eur, to_eur(Qva))
Q_EV = predict_with_cqr(df_ev[mask_te][FEATS_EV], mdls_ev, FEATS_EV, cqr_ev)
M_EV = metrics(y_te, Q_EV)

# ---------------------------------------------------------------- Test 3: Quantil-Monotonie
print('[3/6] + Monotonie (Post-Processing)...')
q_arr = np.array(QUANTILES)
Q_MONO = np.empty_like(Q2)
for i in range(Q2.shape[0]):
    Q_MONO[i, :] = IsotonicRegression(increasing=True).fit_transform(q_arr, Q2[i, :])
M_MONO = metrics(y_te, Q_MONO)

# ---------------------------------------------------------------- Test 4: EMOS (Kalibrierung auf Val)
print('[4/6] + EMOS (Kalibrierung auf Val)...')
Q_va_base = predict_std(X_va_all, f2, m2, c2)
mu_va  = Q_va_base[:, 2]
sig_va = np.maximum((Q_va_base[:, 4] - Q_va_base[:, 0]) / (2 * 1.96), 1e-3)
X_mu = np.column_stack([np.ones(len(mu_va)), mu_va])
a_mu, b_mu = np.linalg.lstsq(X_mu, y_va_eur, rcond=None)[0]
def cov_loss(k):
    lo = mu_va - 1.96 * k * sig_va
    hi = mu_va + 1.96 * k * sig_va
    return abs(np.mean((y_va_eur >= lo) & (y_va_eur <= hi)) - 0.95)
k_sig = float(minimize_scalar(cov_loss, bounds=(0.5, 3.0), method='bounded').x)
mu_te  = a_mu + b_mu * Q2[:, 2]
sig_te = k_sig * np.maximum((Q2[:, 4] - Q2[:, 0]) / (2 * 1.96), 1e-3)
Q_EMOS = np.sort(np.column_stack([norm.ppf(q, loc=mu_te, scale=sig_te) for q in QUANTILES]), axis=1)
M_EMOS = metrics(y_te, Q_EMOS)

# ---------------------------------------------------------------- Test 5: Rolling CQR (ACI)
print('[5/6] + Rolling CQR (60d)...')
df_vt = df[mask_va | mask_te]
Q_raw_vt = to_eur(np.column_stack([m2[q].predict(df_vt[f2]) for q in QUANTILES]))
y_vt = to_eur(df_vt['target_da_price'].values)
n_vt, n_test = len(df_vt), len(X_te)
start_test = n_vt - n_test
WIN_H = 60 * 24
Q_ACI = np.empty_like(Q2)
Q_raw_te = to_eur(np.column_stack([m2[q].predict(X_te[f2]) for q in QUANTILES]))
for j in range(n_test):
    t = start_test + j
    cal_lo = max(0, t - WIN_H)
    if t - cal_lo < 24*14:
        Q_ACI[j] = Q2[j]
        continue
    y_cal, Q_cal = y_vt[cal_lo:t], Q_raw_vt[cal_lo:t]
    d025 = float(np.quantile(y_cal - Q_cal[:,0], 0.025))
    d975 = float(np.quantile(y_cal - Q_cal[:,4], 0.975))
    d25  = float(np.quantile(y_cal - Q_cal[:,1], 0.24))
    d75  = float(np.quantile(y_cal - Q_cal[:,3], 0.76))
    Q_t = Q_raw_te[j].copy()
    Q_t[0] += d025; Q_t[1] += d25; Q_t[3] += d75; Q_t[4] += d975
    Q_ACI[j] = np.sort(Q_t)
M_ACI = metrics(y_te, Q_ACI)

# ---------------------------------------------------------------- Test 6: Ensembles
print('[6/6] Ensembles (v1+v2+v3)...')
f1, m1, c1 = load_std(MODELS)
f3_, m3_, c3_ = load_std(MODELS_V3)
Q1 = predict_std(X_te, f1, m1, c1)
Q3 = predict_std(X_te, f3_, m3_, c3_)
Q_E1 = np.sort((Q1 + Q2 + Q3) / 3.0, axis=1)
Q_E2 = np.sort(np.median(np.stack([Q1, Q2, Q3]), axis=0), axis=1)
Q1v = predict_std(X_va_all, f1, m1, c1)
Q2v = predict_std(X_va_all, f2, m2, c2)
Q3v = predict_std(X_va_all, f3_, m3_, c3_)
w1 = 1.0 / np.mean(wis_arr(y_va_eur, Q1v))
w2 = 1.0 / np.mean(wis_arr(y_va_eur, Q2v))
w3 = 1.0 / np.mean(wis_arr(y_va_eur, Q3v))
ws = w1 + w2 + w3
Q_E3 = np.sort((w1*Q1 + w2*Q2 + w3*Q3) / ws, axis=1)
M_E1, M_E2, M_E3 = metrics(y_te, Q_E1), metrics(y_te, Q_E2), metrics(y_te, Q_E3)
print(f'  Val-Gewichte: v1={w1/ws:.3f} v2={w2/ws:.3f} v3={w3/ws:.3f}')

# ---------------------------------------------------------------- Tabelle
all_results = {
    'Baseline v2':       BASE,
    '+ Extra Lags':      M_LAG,
    '+ Event Features':  M_EV,
    '+ Monotonie':       M_MONO,
    '+ EMOS':            M_EMOS,
    '+ Rolling CQR':     M_ACI,
    'Ens. Mean':         M_E1,
    'Ens. Median':       M_E2,
    'Ens. WIS-Weighted': M_E3,
}
df_res = pd.DataFrame(all_results).T
df_res.columns = ['WIS','MAE','Cov95','Cov50','Width95','Bias']
df_res['dWIS']  = df_res['WIS'] - BASE['wis']
df_res['dWIS%'] = df_res['dWIS'] / BASE['wis'] * 100

out = RESULTS / 'nb12_test_results_clean.csv'
df_res.to_csv(out, encoding='utf-8')
print('\n=== ERGEBNIS (sauberer Split, Test 2026-01-30 bis 2026-04-30) ===')
print(df_res.round(3).to_string())
print(f'\n-> {out}')

# ---------------------------------------------------------------- 15-min-Plattformbasis
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval15 import fetch_smard_15min, score15 as _score15
_s15 = fetch_smard_15min(test_start, X_te.index.max() + pd.Timedelta(hours=1),
                         cache='smard_price_15min_holdout.csv')
_variants15 = {
    'Baseline v2':       (Q2, X_te.index),
    '+ Extra Lags':      (Q_LAG, l_te.index),
    '+ Event Features':  (Q_EV, X_te.index),
    '+ Monotonie':       (Q_MONO, X_te.index),
    '+ EMOS':            (Q_EMOS, X_te.index),
    '+ Rolling CQR':     (Q_ACI, X_te.index),
    'Ens. Mean':         (Q_E1, X_te.index),
    'Ens. Median':       (Q_E2, X_te.index),
    'Ens. WIS-Weighted': (Q_E3, X_te.index),
}
res15 = {k: _score15(Q, idx, _s15) for k, (Q, idx) in _variants15.items()}
d15 = pd.DataFrame(res15).T[['wis', 'mae', 'cov95', 'cov50', 'bias']]
d15.columns = ['WIS', 'MAE', 'Cov95', 'Cov50', 'Bias']
base15 = d15.loc['Baseline v2', 'WIS']
d15['dWIS%'] = (d15['WIS'] - base15) / base15 * 100
out15 = RESULTS / 'nb12_test_results_clean_15min.csv'
d15.round(4).to_csv(out15, encoding='utf-8')
print('\n=== ABLATION auf 15-min-Plattformbasis ===')
print(d15.round(2).to_string())
print(f'\n-> {out15}')
