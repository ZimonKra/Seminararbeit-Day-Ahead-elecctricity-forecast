# -*- coding: utf-8 -*-
"""
TROCKEN-BACKTEST der Kalibrierungen auf den LETZTEN 30 TAGEN der vorhandenen Daten
(Daten enden 30.04.2026 -> Testfenster ~01.04.-30.04.2026). Zweck: pruefen, ob EMOS
und die konforme Rekalibrierung (Rolling CQR / ACI) sowie das Ensemble in einem
juengsten 30-Tage-Fenster den WIS gegenueber der statischen v2 senken -- als Probe
fuer den spaeteren echten Challenge-Zeitraum (dann via fig_live_window_ablation.py).

Methodik identisch zu fig_live_window_ablation.py, nur das Testfenster = letzte 30 Tage.
v2 wird NICHT neu trainiert; die Kalibrierungen werden auf dem Val-Fenster davor gefittet.

Erzeugt:
  results/backtest_calibration_last30.csv
  results/backtest_calibration_last30.png
  docs/Seminararbeit/Praesentation_Abbildungen/14_backtest_kalibrierung_30d.png
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS    = ROOT / 'models'
MODELS_V2 = ROOT / 'models_v2'
MODELS_V3 = ROOT / 'models_v3'
RESULTS   = ROOT / 'results'
PABB      = ROOT / 'docs' / 'Seminararbeit' / 'Praesentation_Abbildungen'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

TEST_DAYS = 30            # Fallback, wenn das Challenge-Fenster noch nicht abgedeckt ist
VAL_DAYS  = 60
# Bewertete Liefertage 07.06.-07.07. (erste Prognose wird am 06.06. abgegeben)
CHALLENGE_START = pd.Timestamp('2026-06-07', tz='Europe/Berlin')
CHALLENGE_END   = pd.Timestamp('2026-07-08', tz='Europe/Berlin')   # exklusiv (letzter Tag 07.07.)
NAIVE_OFFICIAL  = 24.27   # offizieller NaiveBenchmark-Score laut Energy-Arena-Leaderboard

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'figure.dpi': 130, 'savefig.dpi': 150,
})
BLUE='#2563EB'; GREEN='#16A34A'; RED='#DC2626'; ORANGE='#EA580C'; GRAY='#6B7280'
PURPLE='#7C3AED'; NAVY='#1E3A5F'

# ---------------------------------------------------------------- Daten
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()

if df.index.max() >= CHALLENGE_START:
    # echtes Wettbewerbsfenster (soweit Daten reichen)
    TEST_START = CHALLENGE_START
    TEST_END   = min(CHALLENGE_END, df.index.max() + pd.Timedelta(hours=1))
    print('Modus: CHALLENGE-Fenster')
else:
    TEST_START = (df.index.max() - pd.Timedelta(days=TEST_DAYS)).normalize()
    TEST_END   = df.index.max() + pd.Timedelta(hours=1)
    print('Modus: letzte 30 Tage (Fallback)')
val_start = TEST_START - pd.Timedelta(days=VAL_DAYS)

sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER

mask_va = (df.index >= val_start) & (df.index < TEST_START)
mask_te = (df.index >= TEST_START) & (df.index < TEST_END)
X_va_all, X_te = df[mask_va], df[mask_te]
y_va_eur = to_eur(X_va_all['target_da_price'].values)
y_te     = to_eur(X_te['target_da_price'].values)
ts_te    = X_te.index
print(f'Testfenster: {ts_te[0].date()} bis {ts_te[-1].date()} ({len(X_te)/24:.0f} Tage, {len(X_te)} h)')
print(f'Kalibrierfenster (Val): {X_va_all.index[0].date()} bis {X_va_all.index[-1].date()}')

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

# ---------------------------------------------------------------- Varianten
f2, m2, c2 = load_std(MODELS_V2)
Q2   = predict_std(X_te, f2, m2, c2)
BASE = metrics(y_te, Q2)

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

# + Ensemble Mean (v1/alt + v2 + v3)
Q_ENS = None
variants = {'Baseline v2 (statisch)': (BASE, Q2),
            '+ EMOS': (M_EMOS, Q_EMOS),
            '+ Rolling CQR (ACI)': (M_ACI, Q_ACI)}
try:
    f1, m1, c1 = load_std(MODELS)
    f3, m3, c3 = load_std(MODELS_V3)
    Q_ENS = np.sort((predict_std(X_te,f1,m1,c1) + Q2 + predict_std(X_te,f3,m3,c3))/3.0, axis=1)
    variants['+ Ensemble Mean'] = (metrics(y_te, Q_ENS), Q_ENS)
except FileNotFoundError:
    print('Hinweis: models/ oder models_v3/ fehlen -> Ensemble uebersprungen.')

# ---------------------------------------------------------------- 15-min-Wahrheit (Plattform-Basis)
import urllib.request, json as _json
P15 = ROOT / 'data' / 'raw' / 'smard_price_15min_challenge.csv'

def fetch_15min(a, b):
    BASE = 'https://www.smard.de/app/chart_data/4169/DE-LU'
    idx = _json.load(urllib.request.urlopen(f'{BASE}/index_quarterhour.json', timeout=30))['timestamps']
    a_ms = int(a.tz_convert('UTC').value // 10**6) - 7*86400*1000
    b_ms = int(b.tz_convert('UTC').value // 10**6)
    rows = []
    for ts in [t for t in idx if a_ms <= t <= b_ms]:
        rows += _json.load(urllib.request.urlopen(
            f'{BASE}/4169_DE-LU_quarterhour_{ts}.json', timeout=30))['series']
    s = pd.Series({pd.Timestamp(t, unit='ms', tz='UTC'): v for t, v in rows if v is not None})
    return s.sort_index().tz_convert('Europe/Berlin')

try:
    s15 = fetch_15min(TEST_START, TEST_END)
    s15.to_csv(P15)
    print(f'15-min-Wahrheit: {s15.index.min()} -> {s15.index.max()} (n={len(s15)})')
except Exception as e:
    print('15-min-Fetch fehlgeschlagen, nutze Cache:', e)
    s15 = pd.read_csv(P15, index_col=0).iloc[:, 0]
    s15.index = pd.to_datetime(s15.index, utc=True).tz_convert('Europe/Berlin')

y15s   = s15[(s15.index >= TEST_START) & (s15.index < TEST_END)]
hkey   = y15s.index.floor('h')
n15    = pd.Series(s15.shift(96).reindex(y15s.index).values, index=y15s.index)  # Naive D-1 auf 15-min

def to15(Qh):
    """Stuendliche Quantile auf das 15-min-Raster heben."""
    Qdf = pd.DataFrame(np.sort(Qh, axis=1), index=ts_te)
    return Qdf.reindex(hkey).values

def m15(Qh):
    Q = to15(Qh); y = y15s.values
    ok = ~np.isnan(Q).any(axis=1)
    Q, y = Q[ok], y[ok]
    return dict(wis15=float(np.mean(wis_arr(y, Q))),
                cov95_15=float(np.mean((y >= Q[:, 0]) & (y <= Q[:, 4]))) * 100,
                bias15=float(np.mean(y - Q[:, 2])))

ok_n = n15.notna().values
QN15 = np.repeat(n15.values[ok_n][:, None], 5, axis=1)
naive15_wis = float(np.mean(wis_arr(y15s.values[ok_n], QN15)))

# ---------------------------------------------------------------- Tabelle (beide Basen)
rows = {}
for k, (Mk, Qk) in variants.items():
    r = dict(WIS_h=Mk['wis'], Cov95_h=Mk['cov95'], Bias_h=Mk['bias'])
    r.update({'WIS_15': m15(Qk)['wis15'], 'Cov95_15': m15(Qk)['cov95_15'], 'Bias_15': m15(Qk)['bias15']})
    rows[k] = r
res = pd.DataFrame(rows).T
res['dWIS15%'] = (res['WIS_15'] - res.loc['Baseline v2 (statisch)', 'WIS_15']) / res.loc['Baseline v2 (statisch)', 'WIS_15'] * 100
res.loc['NaiveBenchmark (D-1)', 'WIS_15'] = naive15_wis
RESULTS.mkdir(parents=True, exist_ok=True)
res.round(3).to_csv(RESULTS / 'backtest_calibration_last30.csv', encoding='utf-8')
print('\n=== Backtest auf dem Challenge-Fenster (h = Stundenbasis, 15 = Plattform-Basis) ===')
print(res.round(2).to_string())

# ---------------------------------------------------------------- Grafiken (15-min-Basis)
V2_15 = to15(Q2)
win_lbl = f"{ts_te[0].strftime('%d.%m.')}–{ts_te[-1].strftime('%d.%m.%Y')}"
EXCERPT_DAYS = 14
exc_start = y15s.index[-1].normalize() - pd.Timedelta(days=EXCERPT_DAYS - 1)
exc  = y15s.index >= exc_start
t15  = y15s.index[exc].tz_localize(None)
yE   = y15s.values[exc]
QE   = V2_15[exc]
nE   = n15.values[exc]
exc_lbl = f"{t15[0].strftime('%d.%m.')}–{t15[-1].strftime('%d.%m.%Y')}"

order_b = [k for k in ['Baseline v2 (statisch)', '+ EMOS', '+ Rolling CQR (ACI)', '+ Ensemble Mean'] if k in variants]
blabels = ['v2', '+EMOS', '+R-CQR', '+Ens.', 'Naive\n(Arena)']
bvals   = [rows[k]['WIS_15'] for k in order_b] + [NAIVE_OFFICIAL]
base15  = rows['Baseline v2 (statisch)']['WIS_15']
bcols   = [BLUE] + [GREEN if rows[k]['WIS_15'] < base15 else RED for k in order_b[1:]] + [GRAY]
# Prozent-Labels: v2 relativ zur offiziellen Naive, Varianten relativ zu v2
bpcts = [f'{100*(bvals[0]/NAIVE_OFFICIAL-1):+.0f} % vs. Naive'.replace('.', ',')]
bpcts += [f'{100*(rows[k]["WIS_15"]/base15-1):+.1f} %'.replace('.', ',') for k in order_b[1:]]
bpcts += ['Referenz']
NAVY2='#1E3A5F'; LBLUE='#BFDBFE'; MBLUE='#60A5FA'

def draw(figsize, fs_title, fs_lab, fs_leg, lw_scale):
    fig, (axA, axB) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={'width_ratios': [1.9, 1.0]})
    # (a) Faecher, aufgeraeumt
    axA.fill_between(t15, QE[:, 0], QE[:, 4], color=LBLUE, alpha=0.55, lw=0, label='95 %-Intervall')
    axA.fill_between(t15, QE[:, 1], QE[:, 3], color=MBLUE, alpha=0.50, lw=0, label='50 %-Intervall')
    axA.plot(t15, QE[:, 2], color='#1D4ED8', lw=1.1 * lw_scale, label='v2 Median')
    axA.plot(t15, yE, color='black', lw=0.9 * lw_scale, label='Realisierter Preis')
    axA.set_ylabel('Preis (EUR/MWh)', fontsize=fs_lab)
    axA.set_xlabel(f'Ausschnitt {exc_lbl}', fontsize=fs_lab)
    axA.set_title('(a) v2-Quantilprognose vs. realisierter Preis', fontsize=fs_title)
    axA.legend(loc='upper left', frameon=False, ncol=2, fontsize=fs_leg, handlelength=1.4,
               columnspacing=1.0)
    axA.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.'))
    axA.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    axA.tick_params(labelsize=fs_leg + 1)
    axA.margins(x=0.005)
    axA.grid(axis='x', alpha=0.10)
    axA.grid(axis='y', alpha=0.20)
    # (b) Balken mit Wert + Prozent
    bars = axB.bar(range(len(bvals)), bvals, color=bcols, width=0.68, zorder=3)
    for b, v, pct in zip(bars, bvals, bpcts):
        axB.text(b.get_x() + b.get_width() / 2, v + 0.4, f'{v:.1f}'.replace('.', ','),
                 ha='center', va='bottom', fontsize=fs_leg + 1.5, fontweight='bold')
        axB.text(b.get_x() + b.get_width() / 2, v / 2, pct, ha='center', va='center',
                 fontsize=fs_leg, color='white', fontweight='bold', rotation=90 if len(pct) >= 8 else 0)
    axB.axhline(base15, color=BLUE, ls=':', lw=0.9)
    axB.set_xticks(range(len(bvals))); axB.set_xticklabels(blabels, fontsize=fs_leg + 1)
    axB.set_ylabel('Ø WIS (EUR/MWh)', fontsize=fs_lab)
    axB.set_ylim(0, max(bvals) * 1.14)
    axB.set_title('(b) Mittlerer WIS je Variante', fontsize=fs_title)
    axB.tick_params(labelsize=fs_leg + 1)
    axB.grid(axis='x', alpha=0)
    return fig

# Praesentations-Version
fig = draw((13, 4.8), 14, 12, 9, 1.6)
fig.suptitle(f'Live-Backtest auf dem Challenge-Fenster ({win_lbl})',
             fontsize=15, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.94])
PABB.mkdir(parents=True, exist_ok=True)
for p_ in (RESULTS / 'backtest_calibration_last30.png', PABB / '14_backtest_kalibrierung_30d.png'):
    fig.savefig(p_, bbox_inches='tight')
plt.close(fig)
print('\nGespeichert: results/backtest_calibration_last30.png (+ Praesentation_Abbildungen/14_...)')

# Paper-Version (Serif, klein)
ABB = ROOT / 'docs' / 'Seminararbeit' / 'Abbildungen'; ABB.mkdir(parents=True, exist_ok=True)
with plt.rc_context({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'axes.linewidth': 0.7,
                     'grid.alpha': 0.22, 'savefig.dpi': 600}):
    figp = draw((7.2, 2.9), 8, 8.5, 6, 1.0)
    figp.tight_layout(w_pad=1.2)
    figp.savefig(ABB / 'abb_live_backtest.png', bbox_inches='tight', pad_inches=0.02)
    plt.close(figp)
print('Gespeichert: docs/Seminararbeit/Abbildungen/abb_live_backtest.png')
