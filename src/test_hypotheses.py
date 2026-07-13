# -*- coding: utf-8 -*-
"""
Hypothesen-Tests fuer Modellverbesserungen (11.06.2026).

Alle Tests auf dem sauberen Split aus src/nb12_clean_rerun.py:
  Train < 2025-12-01 | Val 2025-12-01..2026-01-30 | Test 2026-01-30..2026-04-30

H1  15-min-Shape:   v2 stuendlich 4x repliziert vs. + Within-Hour-Profil,
                    evaluiert gegen ECHTE SMARD-Viertelstundenpreise
H2  asinh-Target:   asinh-Transformation statt Outlier-Clipping [-50,300]
H3  RES D-1:        unverschobene A69-Forecasts statt lag48h (Obergrenze)
H4  Nachbarpreise:  FR/AT DA-Preis lag24h als Features
H5  Neg-Klassifikator: P(p<0) senkt q025 selektiv ab
H6  Frische:        monatliches Retraining waehrend des Testfensters
H7  EMOS + RollingCQR kombiniert

Output: results/hypothesis_tests.csv + Konsole (ASCII-safe).
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, time, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import lightgbm as lgb

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V2 = ROOT / 'models_v2'
RESULTS   = ROOT / 'results'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

VAL_START  = pd.Timestamp('2025-12-01', tz='Europe/Berlin')
TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')

# ---------------------------------------------------------------- Setup
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()

sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur    = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER
to_scaled = lambda y: (np.asarray(y, dtype=float) - CENTER) / SCALE

mask_tr = df.index < VAL_START
mask_va = (df.index >= VAL_START) & (df.index < TEST_START)
mask_te = df.index >= TEST_START
X_tr_all, X_va_all, X_te = df[mask_tr], df[mask_va], df[mask_te]
y_tr_eur = to_eur(X_tr_all['target_da_price'].values)
y_va_eur = to_eur(X_va_all['target_da_price'].values)
y_te     = to_eur(X_te['target_da_price'].values)
ts_te    = X_te.index

Y_LO, Y_HI = -50.0, 300.0
y_tr_s = to_scaled(np.clip(y_tr_eur, Y_LO, Y_HI))
y_va_s = to_scaled(np.clip(y_va_eur, Y_LO, Y_HI))
age = (X_tr_all.index[-1] - X_tr_all.index).total_seconds() / 86400.0
W_TR = np.power(0.5, np.asarray(age, dtype=np.float64) / 365.0)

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
print('Baseline v2 (stuendlich, 90d-Test): WIS %.3f  MAE %.3f  Cov95 %.1f' % (BASE['wis'], BASE['mae'], BASE['cov95']))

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

def retrain_eval(feats, frame, y_inv=None, y_fwd=None, label=''):
    """Standard-Retrain mit v2-Schema auf gegebenem Feature-Set/Frame."""
    y_inv = y_inv or to_eur
    tr = frame[frame.index < VAL_START]
    va = frame[(frame.index >= VAL_START) & (frame.index < TEST_START)]
    te = frame[frame.index >= TEST_START]
    ytr_e = to_eur(tr['target_da_price'].values)
    yva_e = to_eur(va['target_da_price'].values)
    yte_e = to_eur(te['target_da_price'].values)
    if y_fwd is None:
        ytr = to_scaled(np.clip(ytr_e, Y_LO, Y_HI))
        yva = to_scaled(np.clip(yva_e, Y_LO, Y_HI))
    else:
        ytr, yva = y_fwd(ytr_e), y_fwd(yva_e)
    a = (tr.index[-1] - tr.index).total_seconds() / 86400.0
    w = np.power(0.5, np.asarray(a, dtype=np.float64) / 365.0)
    mdls = train_qra(tr[feats], ytr, va[feats], yva, weights=w)
    Qva = np.column_stack([mdls[q].predict(va[feats]) for q in QUANTILES])
    Qte = np.column_stack([mdls[q].predict(te[feats]) for q in QUANTILES])
    cqr = fit_cqr_outer(yva_e, y_inv(Qva))
    Qe = y_inv(Qte)
    for i, q in enumerate(QUANTILES):
        Qe[:, i] += cqr.get(q, 0.0)
    return metrics(yte_e, np.sort(Qe, axis=1))

RES_TBL = {}

# ================================================================ H1: 15-min Shape
print('\n[H1] 15-min-Shape gegen echte Viertelstundenpreise...')
try:
    base_url = 'https://www.smard.de/app/chart_data/4169/DE-LU'
    idx = requests.get(f'{base_url}/index_quarterhour.json', timeout=30).json()['timestamps']
    start_ms = int(pd.Timestamp('2025-09-22', tz='UTC').timestamp() * 1000)
    sess = requests.Session()
    chunks = []
    for ts in [t for t in idx if t >= start_ms]:
        d = sess.get(f'{base_url}/4169_DE-LU_quarterhour_{ts}.json', timeout=30).json()
        chunks.append(pd.Series({pd.Timestamp(t, unit='ms', tz='Europe/Berlin'): v
                                 for t, v in d['series'] if v is not None}))
    p15 = pd.concat(chunks).sort_index()
    p15 = p15[~p15.index.duplicated()]

    # Echte 15-min-Variation erst ab SDAC-Go-Live -> pruefen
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

    # Klimatologisches Profil: mittlere Abweichung vom Stundenmittel je (Stunde, Viertel)
    stf = shape_tr.to_frame('p')
    stf['h'] = stf.index.floor('h')
    stf['dev'] = stf['p'] - stf.groupby('h')['p'].transform('mean')
    stf['hod'] = stf.index.hour
    stf['qd']  = stf.index.minute // 15
    prof_mean = stf.groupby(['hod','qd'])['dev'].mean()
    prof_std  = stf.groupby(['hod','qd'])['dev'].std()

    # v2-Quantile auf 15-min-Raster bringen
    q_hourly = pd.DataFrame(Q2_te, index=ts_te, columns=[f'q{i}' for i in range(5)])
    f15 = p15_te.to_frame('y')
    f15['h'] = f15.index.floor('h')
    f15 = f15.join(q_hourly, on='h').dropna()
    f15['hod'] = f15.index.hour
    f15['qd']  = f15.index.minute // 15
    Qrep = f15[[f'q{i}' for i in range(5)]].values
    y15  = f15['y'].values

    M_FLAT = metrics(y15, Qrep)

    # Variante A: additive Verschiebung aller Quantile um Profil-Mittel
    dev = prof_mean.reindex(list(zip(f15['hod'], f15['qd']))).values
    Q_shape = Qrep + dev[:, None]
    M_SHAPE = metrics(y15, Q_shape)

    # Variante B: zusaetzlich aeussere Quantile um Profil-Std weiten
    sd = prof_std.reindex(list(zip(f15['hod'], f15['qd']))).fillna(0).values
    Q_shape_w = Q_shape.copy()
    Q_shape_w[:, 0] -= 1.0 * sd
    Q_shape_w[:, 4] += 1.0 * sd
    M_SHAPE_W = metrics(y15, Q_shape_w)

    # Orakel: perfektes Stundenmittel, 4x repliziert (theoretischer Boden stuendl. Modelle)
    hm = f15.groupby('h')['y'].transform('mean').values
    Q_oracle = np.column_stack([hm]*5)
    mae_oracle = float(np.mean(np.abs(y15 - hm)))

    RES_TBL['H1a v2 flach 4x (Live-Setup)'] = M_FLAT
    RES_TBL['H1b + 15min-Shape (Shift)']    = M_SHAPE
    RES_TBL['H1c + Shape + Weitung']        = M_SHAPE_W
    print(f'  Orakel-MAE (perfektes Stundenmittel, flach): {mae_oracle:.2f} EUR/MWh')
except Exception as exc:
    print(f'  FEHLER H1: {exc}')

# ================================================================ H2: asinh statt Clipping
print('\n[H2] asinh-Transformation statt Clipping...')
try:
    asinh_fwd = lambda y_e: np.arcsinh((np.asarray(y_e) - CENTER) / SCALE)
    asinh_inv = lambda z:   np.sinh(np.asarray(z, dtype=float)) * SCALE + CENTER
    RES_TBL['H2 asinh-Target (kein Clip)'] = retrain_eval(feats2, df, y_inv=asinh_inv, y_fwd=asinh_fwd)
except Exception as exc:
    print(f'  FEHLER H2: {exc}')

# ================================================================ H3: RES-Forecast D-1 (Obergrenze)
print('\n[H3] RES-Forecast unverschoben (D-1, Obergrenze)...')
try:
    fh = pd.read_csv(ROOT/'data'/'raw'/'features_history.csv', index_col=0)
    fh.index = pd.to_datetime(fh.index, utc=True).tz_convert('Europe/Berlin')
    res_cols = ['da_solar_mw', 'da_wind_total_mw', 'da_wind_onshore_mw', 'da_wind_offshore_mw']
    add = fh[res_cols].rename(columns={c: f'd1_{c}' for c in res_cols})
    mu, sg = add[add.index < VAL_START].mean(), add[add.index < VAL_START].std()
    add = (add - mu) / sg
    df_h3 = df.join(add).dropna()
    RES_TBL['H3 RES D-1 statt D-2'] = retrain_eval(feats2 + list(add.columns), df_h3)
except Exception as exc:
    print(f'  FEHLER H3: {exc}')

# ================================================================ H4: Nachbarpreise FR/AT
print('\n[H4] Nachbarpreise FR/AT (lag24h)...')
try:
    sess = requests.Session()
    start_ms = int(pd.Timestamp('2022-12-19', tz='UTC').timestamp() * 1000)
    nb = {}
    for reg in ['FR', 'AT']:
        url = f'https://www.smard.de/app/chart_data/4169/{reg}'
        idx_r = sess.get(f'{url}/index_hour.json', timeout=30).json()['timestamps']
        parts = []
        for ts in [t for t in idx_r if t >= start_ms]:
            d = sess.get(f'{url}/4169_{reg}_hour_{ts}.json', timeout=30).json()
            parts.append(pd.Series({pd.Timestamp(t, unit='ms', tz='Europe/Berlin'): v
                                    for t, v in d['series'] if v is not None}))
        s = pd.concat(parts).sort_index()
        nb[reg] = s[~s.index.duplicated()]
        print(f'  {reg}: {len(nb[reg]):,} Stunden geladen')
    add = pd.DataFrame({f'lag24h_{r.lower()}_price': nb[r].shift(24) for r in nb})
    mu, sg = add[add.index < VAL_START].mean(), add[add.index < VAL_START].std()
    add = (add - mu) / sg
    df_h4 = df.join(add).dropna()
    RES_TBL['H4 + Nachbarpreise FR/AT'] = retrain_eval(feats2 + list(add.columns), df_h4)
except Exception as exc:
    print(f'  FEHLER H4: {exc}')

# ================================================================ H5: Negativpreis-Klassifikator
print('\n[H5] Negativpreis-Klassifikator fuer q025...')
try:
    clf = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                             min_child_samples=30, subsample=0.8, colsample_bytree=0.7,
                             reg_alpha=0.5, reg_lambda=2.0, random_state=42,
                             n_jobs=-1, verbose=-1)
    clf.fit(X_tr_all[feats2], (y_tr_eur < 0).astype(int))
    p_va = clf.predict_proba(X_va_all[feats2])[:, 1]
    p_te = clf.predict_proba(X_te[feats2])[:, 1]
    Q_va = predict_v2(X_va_all)
    best, best_wis = None, np.inf
    for tau in [0.2, 0.35, 0.5]:
        for alpha in [25, 50, 100, 150]:
            Qa = Q_va.copy()
            Qa[:, 0] -= alpha * np.maximum(0, p_va - tau)
            w = float(np.mean(wis_arr(y_va_eur, Qa)))
            if w < best_wis: best, best_wis = (tau, alpha), w
    tau, alpha = best
    print(f'  bestes (tau, alpha) auf Val: ({tau}, {alpha})')
    Qa = Q2_te.copy()
    Qa[:, 0] -= alpha * np.maximum(0, p_te - tau)
    RES_TBL['H5 + Neg-Klassifikator q025'] = metrics(y_te, np.sort(Qa, axis=1))
except Exception as exc:
    print(f'  FEHLER H5: {exc}')

# ================================================================ H6: Monatliches Retraining
print('\n[H6] Monatliches Retraining (Frische)...')
try:
    cutoffs = [TEST_START,
               pd.Timestamp('2026-03-01', tz='Europe/Berlin'),
               pd.Timestamp('2026-04-01', tz='Europe/Berlin')]
    ends = cutoffs[1:] + [ts_te[-1] + pd.Timedelta(hours=1)]
    Q_parts, y_parts = [], []
    for c, e in zip(cutoffs, ends):
        va_lo = c - pd.Timedelta(days=60)
        tr_ = df[df.index < va_lo]
        va_ = df[(df.index >= va_lo) & (df.index < c)]
        te_ = df[(df.index >= c) & (df.index < e)]
        ytr_e, yva_e = to_eur(tr_['target_da_price'].values), to_eur(va_['target_da_price'].values)
        a = (tr_.index[-1] - tr_.index).total_seconds() / 86400.0
        w = np.power(0.5, np.asarray(a, dtype=np.float64) / 365.0)
        mdl = train_qra(tr_[feats2], to_scaled(np.clip(ytr_e, Y_LO, Y_HI)),
                        va_[feats2], to_scaled(np.clip(yva_e, Y_LO, Y_HI)), weights=w)
        Qva = to_eur(np.column_stack([mdl[q].predict(va_[feats2]) for q in QUANTILES]))
        cqr = fit_cqr_outer(yva_e, Qva)
        Qte = to_eur(np.column_stack([mdl[q].predict(te_[feats2]) for q in QUANTILES]))
        for i, q in enumerate(QUANTILES): Qte[:, i] += cqr.get(q, 0.0)
        Q_parts.append(np.sort(Qte, axis=1)); y_parts.append(to_eur(te_['target_da_price'].values))
        print(f'  Retrain @{c.date()}: Train bis {tr_.index[-1].date()}, Test {len(te_)} h')
    RES_TBL['H6 Monatl. Retrain'] = metrics(np.concatenate(y_parts), np.vstack(Q_parts))
except Exception as exc:
    print(f'  FEHLER H6: {exc}')

# ================================================================ H7: EMOS + Rolling CQR
print('\n[H7] EMOS + Rolling CQR kombiniert...')
try:
    # EMOS-Parameter auf Val (wie nb12-Rerun)
    Q_va_b = predict_v2(X_va_all)
    mu_va  = Q_va_b[:, 2]
    sig_va = np.maximum((Q_va_b[:, 4] - Q_va_b[:, 0]) / (2*1.96), 1e-3)
    A = np.column_stack([np.ones(len(mu_va)), mu_va])
    a_mu, b_mu = np.linalg.lstsq(A, y_va_eur, rcond=None)[0]
    def covloss(k):
        lo, hi = mu_va - 1.96*k*sig_va, mu_va + 1.96*k*sig_va
        return abs(np.mean((y_va_eur >= lo) & (y_va_eur <= hi)) - 0.95)
    k_sig = float(minimize_scalar(covloss, bounds=(0.5, 3.0), method='bounded').x)

    def emos(Q):
        mu  = a_mu + b_mu * Q[:, 2]
        sg  = k_sig * np.maximum((Q[:, 4] - Q[:, 0]) / (2*1.96), 1e-3)
        return np.sort(np.column_stack([norm.ppf(q, loc=mu, scale=sg) for q in QUANTILES]), axis=1)

    df_vt = df[mask_va | mask_te]
    Q_raw_vt = emos(np.sort(to_eur(np.column_stack(
        [m2[q].predict(df_vt[feats2]) for q in QUANTILES])), axis=1))
    y_vt = to_eur(df_vt['target_da_price'].values)
    n_te = len(X_te); start = len(df_vt) - n_te
    WIN = 60*24
    Q_c = np.empty((n_te, 5))
    for j in range(n_te):
        t = start + j
        lo = max(0, t - WIN)
        if t - lo < 24*14:
            Q_c[j] = Q_raw_vt[t]; continue
        yc, Qc = y_vt[lo:t], Q_raw_vt[lo:t]
        Qt = Q_raw_vt[t].copy()
        Qt[0] += float(np.quantile(yc - Qc[:,0], 0.025))
        Qt[1] += float(np.quantile(yc - Qc[:,1], 0.24))
        Qt[3] += float(np.quantile(yc - Qc[:,3], 0.76))
        Qt[4] += float(np.quantile(yc - Qc[:,4], 0.975))
        Q_c[j] = np.sort(Qt)
    RES_TBL['H7 EMOS + Rolling CQR'] = metrics(y_te, Q_c)
except Exception as exc:
    print(f'  FEHLER H7: {exc}')

# ================================================================ Ergebnis
res = pd.DataFrame(RES_TBL).T
res.columns = ['WIS','MAE','Cov95','Cov50','Width95','Bias']
res.insert(0, 'Referenz-WIS', np.where(res.index.str.startswith('H1'), np.nan, BASE['wis']))
res.loc[res.index.str.startswith('H1'), 'Referenz-WIS'] = res['WIS'].get('H1a v2 flach 4x (Live-Setup)', np.nan)
res['dWIS%'] = (res['WIS'] - res['Referenz-WIS']) / res['Referenz-WIS'] * 100

out = RESULTS / 'hypothesis_tests.csv'
res.to_csv(out, encoding='utf-8')
print('\n=== HYPOTHESEN-TESTS (Referenz stuendlich: WIS %.3f) ===' % BASE['wis'])
print(res.round(3).to_string())
print(f'\n-> {out}')
