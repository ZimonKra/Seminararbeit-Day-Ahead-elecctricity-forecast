# -*- coding: utf-8 -*-
"""
Testet die wirksamen Verbesserungsideen (aus der 90-Tage-Ablation) auf dem ECHTEN
LIVE-WETTBEWERBSFENSTER (Energy Arena, 06.06.-07.07.2026) und erzeugt eine
Vergleichsgrafik. Naive-Benchmark und v2 liefert auch das Leaderboard; dieses
Skript zeigt zusätzlich, ob EMOS, Rolling CQR (ACI) und das Ensemble auch live greifen.

Methodik identisch zu src/nb12_clean_rerun.py, nur das Testfenster ist das
Live-Fenster statt des 90-Tage-Holdouts:
  - Test  = [LIVE_START, LIVE_END)
  - Val   = die VAL_DAYS Tage davor (Kalibrierung: EMOS, CQR, Ensemble-Gewichte)
  - Train = alles davor

WICHTIG: Läuft erst, wenn der Datensatz (data/processed/training_set_scaled.csv)
das Live-Fenster bereits abdeckt (also nach Wettbewerbsende und Daten-Update).
Vorher bricht das Skript mit klarer Meldung ab — es liegt nur „bereit".

Erzeugt (bei vorhandenen Daten):
  results/fig_live_window_ablation.png
  docs/Seminararbeit/Abbildungen/abb_live_verbesserungen.png
  docs/Seminararbeit/Praesentation_Abbildungen/10_live_verbesserungen.png
  results/live_window_ablation.csv
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, sys, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS    = ROOT / 'models'
MODELS_V2 = ROOT / 'models_v2'
MODELS_V3 = ROOT / 'models_v3'
RESULTS   = ROOT / 'results'
ABB       = ROOT / 'docs' / 'Seminararbeit' / 'Abbildungen'
PABB      = ROOT / 'docs' / 'Seminararbeit' / 'Praesentation_Abbildungen'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

# ---- Live-Fenster (nach Wettbewerbsende ggf. anpassen) -----------------------
LIVE_START = pd.Timestamp('2026-06-06', tz='Europe/Berlin')
LIVE_END   = pd.Timestamp('2026-07-08', tz='Europe/Berlin')   # exklusiv
VAL_DAYS   = 60

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'figure.dpi': 130,
})
BLUE='#2563EB'; GREEN='#16A34A'; RED='#DC2626'; ORANGE='#EA580C'; GRAY='#6B7280'

# ---------------------------------------------------------------- Daten
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()

if df.index.max() < LIVE_END - pd.Timedelta(hours=1):
    sys.exit(
        'BEREIT, aber noch nicht ausführbar: Der Datensatz endet am '
        f'{df.index.max().date()} und deckt das Live-Fenster bis {LIVE_END.date()} '
        'noch nicht ab.\nNach Wettbewerbsende die Daten aktualisieren '
        '(June/July ergänzen) und dieses Skript erneut ausführen.'
    )

sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER

val_start = LIVE_START - pd.Timedelta(days=VAL_DAYS)
mask_tr = df.index < val_start
mask_va = (df.index >= val_start) & (df.index < LIVE_START)
mask_te = (df.index >= LIVE_START) & (df.index < LIVE_END)

X_va_all, X_te = df[mask_va], df[mask_te]
y_va_eur = to_eur(X_va_all['target_da_price'].values)
y_te     = to_eur(X_te['target_da_price'].values)
print(f'Live-Test: {X_te.index[0].date()} bis {X_te.index[-1].date()} ({len(X_te)//24} Tage)')

# ---------------------------------------------------------------- Metriken / Modelle
def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    IS95 = (Q[:,4]-Q[:,0]) + (2/0.05)*(np.maximum(Q[:,0]-y,0) + np.maximum(y-Q[:,4],0))
    IS50 = (Q[:,3]-Q[:,1]) + (2/0.50)*(np.maximum(Q[:,1]-y,0) + np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2]) + 0.025*IS95 + 0.25*IS50)

def metrics(y, Q):
    Q = np.sort(Q, axis=1)
    return dict(wis=float(np.mean(wis_arr(y,Q))), mae=float(np.mean(np.abs(y-Q[:,2]))),
                cov95=float(np.mean((y>=Q[:,0])&(y<=Q[:,4])))*100,
                cov50=float(np.mean((y>=Q[:,1])&(y<=Q[:,3])))*100,
                bias=float(np.mean(y-Q[:,2])))

def load_std(folder):
    folder = Path(folder)
    feats = json.load(open(folder/'feature_columns.json'))
    cqr   = {float(k): float(v) for k,v in json.load(open(folder/'cqr_corrections.json')).items()}
    mdls  = {q: pickle.load(open(folder/f'lgbm_quantile_q{int(q*1000):04d}.pkl','rb')) for q in QUANTILES}
    return feats, mdls, cqr

def predict_std(X, feats, mdls, cqr):
    Qe = to_eur(np.column_stack([mdls[q].predict(X[feats]) for q in QUANTILES]))
    for i, q in enumerate(QUANTILES):
        Qe[:, i] += cqr.get(q, 0.0)
    return np.sort(Qe, axis=1)

# ---------------------------------------------------------------- Varianten auf dem Live-Fenster
f2, m2, c2 = load_std(MODELS_V2)
Q2   = predict_std(X_te, f2, m2, c2)
BASE = metrics(y_te, Q2)

# NaiveBenchmark = realisierte Preise von D-1 (entartete Quantile)
p_full   = pd.Series(to_eur(df['target_da_price'].values), index=df.index)
naive_pt = p_full.shift(24).reindex(X_te.index).values
QN       = np.repeat(naive_pt[:, None], len(QUANTILES), axis=1)
M_NAIVE  = metrics(y_te, QN)

# + EMOS (auf Val kalibriert)
Q_va_base = predict_std(X_va_all, f2, m2, c2)
mu_va  = Q_va_base[:, 2]
sig_va = np.maximum((Q_va_base[:,4]-Q_va_base[:,0])/(2*1.96), 1e-3)
a_mu, b_mu = np.linalg.lstsq(np.column_stack([np.ones(len(mu_va)), mu_va]), y_va_eur, rcond=None)[0]
k_sig = float(minimize_scalar(
    lambda k: abs(np.mean((y_va_eur >= mu_va-1.96*k*sig_va) & (y_va_eur <= mu_va+1.96*k*sig_va))-0.95),
    bounds=(0.5, 3.0), method='bounded').x)
mu_te  = a_mu + b_mu * Q2[:, 2]
sig_te = k_sig * np.maximum((Q2[:,4]-Q2[:,0])/(2*1.96), 1e-3)
Q_EMOS = np.sort(np.column_stack([norm.ppf(q, loc=mu_te, scale=sig_te) for q in QUANTILES]), axis=1)
M_EMOS = metrics(y_te, Q_EMOS)

# + Rolling CQR (ACI, 60d-Fenster) auf rohen v2-Quantilen
df_vt    = df[mask_va | mask_te]
Q_raw_vt = to_eur(np.column_stack([m2[q].predict(df_vt[f2]) for q in QUANTILES]))
y_vt     = to_eur(df_vt['target_da_price'].values)
Q_raw_te = to_eur(np.column_stack([m2[q].predict(X_te[f2]) for q in QUANTILES]))
n_vt, n_test = len(df_vt), len(X_te)
start_test = n_vt - n_test
WIN_H = 60*24
Q_ACI = np.empty_like(Q2)
for j in range(n_test):
    t = start_test + j
    cal_lo = max(0, t - WIN_H)
    if t - cal_lo < 24*14:
        Q_ACI[j] = Q2[j]; continue
    y_cal, Q_cal = y_vt[cal_lo:t], Q_raw_vt[cal_lo:t]
    Q_t = Q_raw_te[j].copy()
    Q_t[0] += float(np.quantile(y_cal - Q_cal[:,0], 0.025))
    Q_t[1] += float(np.quantile(y_cal - Q_cal[:,1], 0.24))
    Q_t[3] += float(np.quantile(y_cal - Q_cal[:,3], 0.76))
    Q_t[4] += float(np.quantile(y_cal - Q_cal[:,4], 0.975))
    Q_ACI[j] = np.sort(Q_t)
M_ACI = metrics(y_te, Q_ACI)

# + Ensemble Mean (v1+v2+v3) -- nur wenn beide Zusatzmodelle vorhanden
variants = {'NaiveBenchmark (D-1)': M_NAIVE, 'Baseline v2': BASE,
            '+ EMOS': M_EMOS, '+ Rolling CQR (ACI)': M_ACI}
try:
    f1, m1, c1 = load_std(MODELS)
    f3, m3, c3 = load_std(MODELS_V3)
    Q_ENS = np.sort((predict_std(X_te,f1,m1,c1) + Q2 + predict_std(X_te,f3,m3,c3))/3.0, axis=1)
    variants['+ Ensemble Mean'] = metrics(y_te, Q_ENS)
except FileNotFoundError:
    print('Hinweis: models/ oder models_v3/ fehlen -> Ensemble übersprungen.')

# ---------------------------------------------------------------- Tabelle + Grafik
res = pd.DataFrame(variants).T[['wis','mae','cov95','cov50','bias']]
res.columns = ['WIS','MAE','Cov95','Cov50','Bias']
res['dWIS%'] = (res['WIS'] - BASE['wis']) / BASE['wis'] * 100
RESULTS.mkdir(parents=True, exist_ok=True)
res.round(3).to_csv(RESULTS / 'live_window_ablation.csv', encoding='utf-8')
print('\n=== Verbesserungsideen auf dem Live-Fenster ===')
print(res.round(2).to_string())

order = list(variants.keys())
short = {'NaiveBenchmark (D-1)':'Naive\n(D-1)', 'Baseline v2':'Baseline v2\n(statische CQR)',
         '+ EMOS':'+ EMOS', '+ Rolling CQR (ACI)':'+ Rolling CQR\n(ACI)',
         '+ Ensemble Mean':'+ Ensemble\nMean'}
xl = [short.get(k, k) for k in order]
def _col(k):
    if k == 'Baseline v2':                 return BLUE
    if 'Naive' in k:                       return ORANGE
    return GREEN if variants[k]['wis'] < BASE['wis'] else RED
cols = [_col(k) for k in order]

fig, (axW, axC) = plt.subplots(1, 2, figsize=(13, 5.0))
w = [variants[k]['wis'] for k in order]
bw = axW.bar(range(len(order)), w, color=cols, width=0.64, zorder=3)
axW.axhline(BASE['wis'], color=BLUE, ls=':', lw=1.2)
for b, k in zip(bw, order):
    v = variants[k]['wis']; d = (v-BASE['wis'])/BASE['wis']*100
    lab = f'{v:.1f}' + ('' if k in ('Baseline v2','NaiveBenchmark (D-1)') else f'\n{d:+.1f}%')
    axW.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, lab, ha='center', va='bottom', fontsize=10, fontweight='bold')
axW.set_xticks(range(len(order))); axW.set_xticklabels(xl, fontsize=9.5)
axW.set_ylabel('WIS (EUR/MWh)'); axW.set_ylim(0, max(w)*1.16); axW.set_title('WIS: niedriger ist besser')

c = [variants[k]['cov95'] for k in order]
bc = axC.bar(range(len(order)), c, color=cols, width=0.64, zorder=3)
axC.axhline(95, color=RED, ls='--', lw=1.4, label='Ziel 95 %')
for b, k in zip(bc, order):
    axC.text(b.get_x()+b.get_width()/2, b.get_height()+0.6, f"{variants[k]['cov95']:.0f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')
axC.set_xticks(range(len(order))); axC.set_xticklabels(xl, fontsize=9.5)
axC.set_ylabel('Überdeckung 95 %-PI (%)'); axC.set_ylim(0, 101); axC.set_title('Kalibrierung: näher an 95 % ist besser')
axC.legend(loc='lower right', frameon=False)
fig.suptitle('Kalibrierungs-Backtest auf dem Live-Wettbewerbsfenster (~30 Tage)',
             fontsize=15, fontweight='bold')
fig.tight_layout()

ABB.mkdir(parents=True, exist_ok=True); PABB.mkdir(parents=True, exist_ok=True)
for p in (RESULTS/'fig_live_window_ablation.png', ABB/'abb_live_verbesserungen.png',
          PABB/'10_live_verbesserungen.png'):
    fig.savefig(p, bbox_inches='tight')
print(f'\nGespeichert: results/fig_live_window_ablation.png (+ Kopien in Abbildungen/ und Praesentation_Abbildungen/)')
