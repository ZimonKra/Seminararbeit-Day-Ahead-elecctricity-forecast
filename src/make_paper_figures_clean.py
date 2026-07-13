# -*- coding: utf-8 -*-
"""
Erzeugt die im IEEE-Paper genutzten Abbildungen in EINHEITLICHEM Dokument-Stil:
Serifenschrift (Times-nah), kleine Schriftgroessen, KEINE eingebrannten Titel
(die LaTeX-Caption uebernimmt das), fuer Spaltenbreite optimierte Proportionen.

Schreibt nach docs/Seminararbeit/Abbildungen/:
  abb_shap_q50.png        Top-20 SHAP-Bedeutung (v2-Median, neu berechnet)
  abb3_ablation_dwis.png  dWIS je v2-Erweiterung
  abb_selektive_cqr.png   Schema der selektiven CQR-Korrektur
  abb_stundenprofil.png   NEU: Bias und WIS je Tagesstunde (Holdout)
  abb_naive_wis_daily.png taeglicher WIS v2 vs. NaiveBenchmark (full-width)
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V2 = ROOT / 'models_v2'
RESULTS   = ROOT / 'results'
ABB       = ROOT / 'docs' / 'Seminararbeit' / 'Abbildungen'
ABB.mkdir(parents=True, exist_ok=True)
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

# ----- einheitlicher Dokument-Stil (Times-nah, klein, ohne Titel) --------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.titleweight': 'normal',
    'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5, 'axes.linewidth': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'grid.linewidth': 0.5,
    'figure.dpi': 150, 'savefig.dpi': 300,
})
BLUE='#2563EB'; ORANGE='#EA580C'; RED='#DC2626'; GREEN='#16A34A'
GRAY='#6B7280'; NAVY='#1E3A5F'
COL = 3.42     # IEEE-Spaltenbreite (inch)

TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')

def save(fig, name):
    fig.savefig(ABB / name, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f'  -> {name}')

# ----- Daten + v2-Predictions --------------------------------------------------
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER

feats2 = json.load(open(MODELS_V2/'feature_columns.json'))
cqr2   = {float(k): float(v) for k,v in json.load(open(MODELS_V2/'cqr_corrections.json')).items()}
m2 = {q: pickle.load(open(MODELS_V2/f'lgbm_quantile_q{int(q*1000):04d}.pkl','rb')) for q in QUANTILES}

price = pd.Series(to_eur(df['target_da_price'].values), index=df.index)

X_te  = df[df.index >= TEST_START]
ts_te = X_te.index
y_te  = to_eur(X_te['target_da_price'].values)
Qe = to_eur(np.column_stack([m2[q].predict(X_te[feats2]) for q in QUANTILES]))
for i, q in enumerate(QUANTILES): Qe[:, i] += cqr2.get(q, 0.0)
Q2 = np.sort(Qe, axis=1)

def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    IS95 = (Q[:,4]-Q[:,0]) + (2/0.05)*(np.maximum(Q[:,0]-y,0) + np.maximum(y-Q[:,4],0))
    IS50 = (Q[:,3]-Q[:,1]) + (2/0.50)*(np.maximum(Q[:,1]-y,0) + np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2]) + 0.025*IS95 + 0.25*IS50)

# Lesbare Feature-Namen
NICE = {
    'lag24h_price':'Preis Lag 24h', 'lag48h_price':'Preis Lag 48h',
    'lag168h_price':'Preis Lag 168h', 'fc_load_mw':'Lastprognose',
    'dayofweek':'Wochentag', 'hour_sin':'Stunde (sin)', 'hour_cos':'Stunde (cos)',
    'agg_wind100m_mean':'Wind 100m (Mittel)', 'agg_wind100m_max':'Wind 100m (Max)',
    'agg_solar_mean':'Solar (Mittel)', 'agg_solar_max':'Solar (Max)',
    'fc_da_solar_mw':'Solarprognose', 'da_solar_mw':'Solar (DA)',
    'installed_solar_mw':'Solar installiert',
    'lag48h_da_solar_mw':'Solar Lag 48h',
    'lag1d_ttf_gas':'Gas (TTF) Lag 24h', 'lag1d_eua_co2':'CO₂ (EUA) Lag 24h',
    'fc_munich_shortwave_radiation':'München Strahlung', 'agg_cloud_mean':'Bewölkung (Mittel)',
    'load_rate_solar':'Last/Solar-Quote', 'load_rate_wind':'Last/Wind-Quote',
    'drift_ratio_7d_30d':'Drift 7d/30d', 'drift_zscore_30d':'Drift z-Score 30d',
    'drift_volatility_7d':'Drift Volatilität 7d', 'drift_trend_30d':'Drift Trend 30d',
}
def nice(n):
    if n in NICE: return NICE[n]
    return (n.replace('fc_','').replace('_windspeed_100m',' Wind 100m')
             .replace('_',' ').replace('agg ','').strip())

# ================================================================ SHAP (Beeswarm)
print('[1/5] SHAP Beeswarm (v2-Median)...')
import shap
Xs = X_te[feats2]
if len(Xs) > 1500:
    Xs = Xs.sample(1500, random_state=42)
expl = shap.TreeExplainer(m2[0.5])
sv = expl.shap_values(Xs)
nice_names = [nice(f) for f in feats2]
fig = plt.figure(figsize=(COL, 4.15))
shap.summary_plot(sv, features=Xs.values, feature_names=nice_names,
                  max_display=14, show=False, plot_size=None,
                  color_bar_label='Merkmalswert', sort=True)
fig = plt.gcf()
ax = plt.gca()
ax.set_xlabel('SHAP-Wert (Einfluss auf Median)', fontsize=8)
for t in ax.get_yticklabels(): t.set_fontsize(7.5)
for t in ax.get_xticklabels(): t.set_fontsize(7.5)
# Farbleiste (letzte Achse) verkleinern
for cax in fig.axes[1:]:
    cax.tick_params(labelsize=7)
    cax.set_ylabel(cax.get_ylabel(), fontsize=7.5)
fig.set_size_inches(COL, 4.15)
save(fig, 'abb_shap_q50.png')

# ================================================================ Ablation dWIS
print('[2/5] Ablation (dWIS, 15-min)...')
ab = pd.read_csv(RESULTS/'nb12_test_results_clean_15min.csv', index_col=0)
keep = ['+ EMOS','Ens. Mean','Ens. WIS-Weighted','+ Rolling CQR','Ens. Median',
        '+ Monotonie','+ Event Features','+ Extra Lags']
ab = ab.loc[[o for o in keep if o in ab.index]].sort_values('dWIS%')
d = ab['dWIS%'].values; names = ab.index.tolist()
cols = [GREEN if x < 0 else (RED if x > 0 else GRAY) for x in d]
fig, ax = plt.subplots(figsize=(COL, 2.7))
ypos = list(range(len(names)))
bars = ax.barh(ypos, d, color=cols, height=0.66, zorder=3)
ax.axvline(0, color='black', lw=0.8)
for b, x in zip(bars, d):
    ax.text(x + (0.10 if x >= 0 else -0.10), b.get_y()+b.get_height()/2, f'{x:+.1f}',
            va='center', ha='left' if x >= 0 else 'right', fontsize=7, fontweight='bold')
ax.set_yticks(ypos); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_xlabel(r'$\Delta$WIS gegenüber Baseline v2 (%)   —   links = besser')
ax.set_xlim(d.min()-1.6, d.max()+1.6); ax.grid(axis='y', alpha=0)
fig.tight_layout()
save(fig, 'abb3_ablation_dwis.png')

# ================================================================ Selektive CQR
print('[3/5] Selektive CQR (Schema)...')
cqr = json.load(open(MODELS_V2/'cqr_corrections.json'))
keys = ['0.025', '0.25', '0.5', '0.75', '0.975']
labels = ['q2,5', 'q25', 'q50\n(Median)', 'q75', 'q97,5']
dv = [cqr[k] for k in keys]
cols = [GRAY if k == '0.5' else (BLUE if v < 0 else RED) for k, v in zip(keys, dv)]
fig, ax = plt.subplots(figsize=(COL, 2.7))
bars = ax.bar(range(5), dv, color=cols, width=0.62, zorder=3)
ax.axhline(0, color='black', lw=0.8)
for i, (b, v) in enumerate(zip(bars, dv)):
    txt = 'Median\nbleibt frei' if i == 2 else f'{v:+.2f}'
    ax.text(b.get_x()+b.get_width()/2, v + (0.30 if v >= 0 else -0.30), txt,
            ha='center', va='bottom' if v >= 0 else 'top', fontsize=7.5, fontweight='bold')
ax.set_xticks(range(5)); ax.set_xticklabels(labels)
ax.set_ylabel(r'$\delta$-Korrektur (EUR/MWh)')
ax.set_ylim(min(dv)-2.6, max(dv)+3.4); ax.grid(axis='x', alpha=0)
from matplotlib.patches import Patch
legend = [Patch(facecolor=BLUE, label='untere Quantile gesenkt'),
          Patch(facecolor=RED,  label='obere Quantile angehoben'),
          Patch(facecolor=GRAY, label='Median unverändert')]
ax.legend(handles=legend, loc='upper left', frameon=False, fontsize=7, handlelength=1.2)
fig.tight_layout()
save(fig, 'abb_selektive_cqr.png')

# ================================================================ NEU: Stundenprofil (15-min)
print('[4/5] Stundenprofil (Bias + WIS je Stunde, 15-min)...')
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval15 import fetch_smard_15min, to15
s15 = fetch_smard_15min(TEST_START, ts_te.max() + pd.Timedelta(hours=1), cache='smard_price_15min_holdout.csv')
Q15 = to15(Q2, ts_te, s15); y15 = s15.values
ok15 = ~np.isnan(Q15).any(axis=1)
Q15, y15, idx15 = Q15[ok15], y15[ok15], s15.index[ok15]
hod = idx15.hour
resid = y15 - Q15[:, 2]
w_all = wis_arr(y15, Q15)
bias_h = pd.Series(resid, index=hod).groupby(level=0).mean()
wis_h  = pd.Series(w_all, index=hod).groupby(level=0).mean()
fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 3.1), sharex=True)
cb = [ORANGE if v >= 0 else BLUE for v in bias_h.values]
a1.bar(bias_h.index, bias_h.values, color=cb, width=0.82, zorder=3)
a1.axhline(0, color='black', lw=0.7)
a1.set_ylabel('Bias (EUR/MWh)')
a1.set_title('(a) Mittlerer Bias je Stunde (positiv = Unterschätzung)', fontsize=8)
a2.bar(wis_h.index, wis_h.values, color=NAVY, width=0.82, zorder=3)
a2.set_ylabel('WIS (EUR/MWh)'); a2.set_xlabel('Tagesstunde')
a2.set_title('(b) WIS je Stunde', fontsize=8)
a2.set_xticks(range(0,24,3))
fig.tight_layout(h_pad=0.6)
save(fig, 'abb_stundenprofil.png')

# ================================================================ Naive (full-width)
print('[5/5] Naive WIS taeglich...')
naive_pt = price.shift(24).reindex(ts_te).values
QN = np.repeat(naive_pt[:, None], 5, axis=1)
w_naive = wis_arr(y_te, QN); w_v2 = wis_arr(y_te, Q2)
g = pd.DataFrame({'d': ts_te.normalize(), 'n': w_naive, 'v': w_v2}).groupby('d').mean()
g.index = g.index.tz_localize(None)
fig, ax = plt.subplots(figsize=(7.0, 2.7))
ax.plot(g.index, g['n'], color=GRAY, lw=1.4, label=f'NaiveBenchmark (D-1)   Ø {np.mean(w_naive):.1f}')
ax.plot(g.index, g['v'], color=BLUE, lw=1.8, label=f'v2 (final)   Ø {np.mean(w_v2):.1f}')
ax.fill_between(g.index, g['v'], g['n'], where=(g['n']>=g['v']), color=BLUE, alpha=0.08)
ax.axhline(np.mean(w_naive), color=GRAY, ls=':', lw=1.0)
ax.axhline(np.mean(w_v2), color=BLUE, ls=':', lw=1.0)
ax.set_ylim(bottom=0); ax.set_ylabel('Täglicher WIS (EUR/MWh)'); ax.set_xlabel('Testtag (90-Tage-Holdout)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.'))
ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=9))
ax.legend(loc='upper right', frameon=False)
fig.tight_layout()
save(fig, 'abb_naive_wis_daily.png')

print('\nFertig. Paper-Abbildungen in', ABB)
