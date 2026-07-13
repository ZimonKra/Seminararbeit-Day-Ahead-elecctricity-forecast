# -*- coding: utf-8 -*-
"""
Zusaetzliche/aktualisierte PRAESENTATIONS-Abbildungen (projektor-tauglich, grosse
Schrift), abgestimmt auf die Konsistenzpruefung Paper<->Praesi. Schreibt nach
docs/Seminararbeit/Praesentation_Abbildungen/:

  08_shap_beeswarm.png        SHAP-Beeswarm (ersetzt den alten Balken auf Folie 8)
  06_architektur_vergleich.png Architekturvergleich ueber Modellfamilien (fehlte bisher)
  13b_selektive_cqr_legende.png selektive CQR, farbig mit Legende (Folie 9/Backup B3)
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

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V2 = ROOT / 'models_v2'
PABB      = ROOT / 'docs' / 'Seminararbeit' / 'Praesentation_Abbildungen'
PABB.mkdir(parents=True, exist_ok=True)
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 14,
    'axes.titlesize': 16, 'axes.titleweight': 'bold', 'axes.labelsize': 13,
    'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.18, 'figure.dpi': 140, 'savefig.dpi': 150,
})
BLUE='#2563EB'; ORANGE='#EA580C'; RED='#DC2626'; GREEN='#16A34A'; GRAY='#6B7280'; NAVY='#1E3A5F'

def save(fig, name):
    fig.savefig(PABB / name, bbox_inches='tight'); plt.close(fig); print('  ->', name)

NICE = {
    'lag24h_price':'Preis Lag 24h', 'lag48h_price':'Preis Lag 48h', 'lag168h_price':'Preis Lag 168h',
    'fc_load_mw':'Lastprognose', 'dayofweek':'Wochentag', 'hour_sin':'Stunde (sin)', 'hour_cos':'Stunde (cos)',
    'agg_wind100m_mean':'Wind 100m (Mittel)', 'agg_wind100m_max':'Wind 100m (Max)',
    'agg_solar_mean':'Solar (Mittel)', 'agg_solar_max':'Solar (Max)', 'fc_da_solar_mw':'Solarprognose',
    'lag48h_da_solar_mw':'Solar Lag 48h', 'lag1d_ttf_gas':'Gas (TTF) Lag 24h', 'lag1d_eua_co2':'CO2 (EUA) Lag 24h',
    'fc_munich_shortwave_radiation':'München Strahlung', 'agg_cloud_mean':'Bewölkung', 'installed_solar_mw':'Solar installiert',
    'drift_ratio_7d_30d':'Drift 7d/30d',
}
def nice(n):
    return NICE.get(n, n.replace('fc_','').replace('_windspeed_100m',' Wind 100m').replace('_',' ').strip())

# ----- Daten + v2-Predictions --------------------------------------------------
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin'); df = df.dropna()
feats2 = json.load(open(MODELS_V2/'feature_columns.json'))
m2med  = pickle.load(open(MODELS_V2/'lgbm_quantile_q0500.pkl','rb'))
X_te = df[df.index >= pd.Timestamp('2026-01-30', tz='Europe/Berlin')][feats2]
if len(X_te) > 1500: X_te = X_te.sample(1500, random_state=42)

# ================================================================ 08 SHAP Beeswarm
print('[1/3] SHAP Beeswarm...')
import shap
sv = shap.TreeExplainer(m2med).shap_values(X_te)
nice_names = [nice(f) for f in feats2]
fig = plt.figure(figsize=(11, 6.2))
shap.summary_plot(sv, features=X_te.values, feature_names=nice_names, max_display=14,
                  show=False, plot_size=None, color_bar_label='Merkmalswert', sort=True)
fig = plt.gcf(); ax = plt.gca()
ax.set_xlabel('SHAP-Wert  (Einfluss auf die Median-Prognose)')
ax.set_title('Top-Merkmale nach SHAP: Betrag und Wirkrichtung', fontsize=15, fontweight='bold', pad=12)
fig.set_size_inches(11, 6.2)
save(fig, '08_shap_beeswarm.png')

# ================================================================ 06 Architekturvergleich (15-min)
print('[2/3] Architekturvergleich (15-min)...')
fam = pd.read_csv(ROOT/'results'/'family_comparison_15min.csv', index_col=0)
hv  = pd.read_csv(ROOT/'results'/'holdout_variants_15min.csv', index_col=0)
short = {'LightGBM': 'LightGBM\n(roh)', 'Lineare Quantilregression (LEAR-nah)': 'Lineare QR\n(LEAR-nah)',
         'Quantil-Random-Forest': 'Quantil-RF', 'Gradient Boosting (sklearn)': 'Grad. Boost\n(sklearn)'}
mods, wis, cov, hl = [], [], [], []
for k in ['LightGBM', 'Lineare Quantilregression (LEAR-nah)', 'Quantil-Random-Forest', 'Gradient Boosting (sklearn)']:
    mods.append(short[k]); wis.append(float(fam.loc[k, 'WIS'])); cov.append(float(fam.loc[k, 'Cov95'])); hl.append(False)
mods.insert(1, 'v2 (final,\n+Pipeline)'); wis.insert(1, float(hv.loc['v2', 'WIS'])); cov.insert(1, float(hv.loc['v2', 'Cov95'])); hl.insert(1, True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
cols = [NAVY if h else BLUE for h in hl]
b1 = a1.bar(range(len(mods)), wis, color=cols, width=0.66, zorder=3)
for b, v in zip(b1, wis):
    a1.text(b.get_x()+b.get_width()/2, v+0.03, f'{v:.2f}'.replace('.', ','), ha='center', va='bottom', fontsize=11, fontweight='bold')
a1.set_xticks(range(len(mods))); a1.set_xticklabels(mods, fontsize=10)
a1.set_ylabel('WIS (EUR/MWh, 15-min)'); a1.set_ylim(min(wis)*0.96, max(wis)*1.03)
a1.set_title('WIS: alle Familien nah beieinander', fontsize=14)
cc = [GREEN if abs(c-95) <= 3 else (ORANGE if c >= 84 else RED) for c in cov]
b2 = a2.bar(range(len(mods)), cov, color=cc, width=0.66, zorder=3)
a2.axhline(95, color=RED, ls='--', lw=1.5, label='Ziel 95 %')
for b, v in zip(b2, cov):
    a2.text(b.get_x()+b.get_width()/2, v+0.4, f'{v:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
a2.set_xticks(range(len(mods))); a2.set_xticklabels(mods, fontsize=10)
a2.set_ylabel('Überdeckung 95 %-PI (%)'); a2.set_ylim(min(cov)-4, 100)
a2.set_title('Überdeckung: erst die Pipeline kalibriert', fontsize=14)
a2.legend(loc='lower right', frameon=False)
fig.suptitle('Architekturvergleich auf 109 EPF-Kandidaten (Holdout, 15-min): erst die Kalibrierung (v2) gewinnt',
             fontsize=15, fontweight='bold')
fig.text(0.01, -0.02,
         'Alle Modelle identisch trainiert (109 Merkmale, Clipping, Recency); WIS auf 15-min-Plattformbasis. '
         'Roh liegen alle Familien nah beieinander; LightGBM ist am schärfsten, aber unterdeckt — erst die '
         'selektive Kalibrierung (v2) verbindet niedrigen WIS und gute Überdeckung.',
         fontsize=9, color='#6B7280', ha='left')
fig.tight_layout(rect=[0, 0, 1, 0.95])
save(fig, '06_architektur_vergleich.png')

# ================================================================ 13b CQR farbig + Legende
print('[3/3] selektive CQR (Legende)...')
cqr = json.load(open(MODELS_V2/'cqr_corrections.json'))
keys = ['0.025', '0.25', '0.5', '0.75', '0.975']; labels = ['q2,5','q25','q50\n(Median)','q75','q97,5']
dv = [cqr[k] for k in keys]
cols = [GRAY if k == '0.5' else (BLUE if v < 0 else RED) for k, v in zip(keys, dv)]
fig, ax = plt.subplots(figsize=(10.5, 5.4))
bars = ax.bar(range(5), dv, color=cols, width=0.6, zorder=3)
ax.axhline(0, color='black', lw=1.0)
for i, (b, v) in enumerate(zip(bars, dv)):
    txt = 'Median\nbleibt frei' if i == 2 else f'{v:+.2f}'
    ax.text(b.get_x()+b.get_width()/2, v + (0.3 if v >= 0 else -0.3), txt,
            ha='center', va='bottom' if v >= 0 else 'top', fontsize=12, fontweight='bold')
ax.set_xticks(range(5)); ax.set_xticklabels(labels)
ax.set_ylabel('δ-Korrektur (EUR/MWh)'); ax.set_ylim(min(dv)-2.4, max(dv)+3.2)
ax.set_title('Selektive Kalibrierung: nur die äußeren Quantile werden verschoben', fontsize=15)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=BLUE, label='untere Quantile gesenkt'),
                   Patch(facecolor=RED,  label='obere Quantile angehoben'),
                   Patch(facecolor=GRAY, label='Median unverändert')],
          loc='upper left', frameon=False)
fig.tight_layout()
save(fig, '13b_selektive_cqr_legende.png')

print('\nFertig. Praesentations-Figuren in', PABB)
