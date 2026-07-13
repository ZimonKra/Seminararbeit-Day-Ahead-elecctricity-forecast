# -*- coding: utf-8 -*-
"""
Vergleich v2 (final) gegen die Energy-Arena-NaiveBenchmark auf dem SAUBEREN
90-Tage-Holdout (Train < 2025-12-01 | Val .. 2026-01-30 | Test 90 Tage).

NaiveBenchmark = realisierte Preise von Tag D-1 (Persistenz, Punktforecast).
Wie auf der Plattform wird der Punkt als entartete Quantile gewertet
(alle 5 Quantile identisch, Intervallbreite 0) und mit derselben WIS-Pipeline
bewertet wie v2.

Erzeugt:
  results/fig_naive_wis_daily.png                 (taegliche WIS-Kurve, 90 Tage)
  docs/Seminararbeit/Abbildungen/abb_naive_wis_daily.png  (Kopie fuers Paper)
Gibt die Holdout-Kennzahlen (Naive vs. v2) ASCII-sicher auf der Konsole aus.
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V2 = ROOT / 'models_v2'
RESULTS   = ROOT / 'results'
ABB       = ROOT / 'docs' / 'Seminararbeit' / 'Abbildungen'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'figure.dpi': 130,
})
BLUE='#2563EB'; GRAY='#6B7280'; RED='#DC2626'

TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')

# ---------------------------------------------------------------- Daten + v2
df = pd.read_csv(DATA / 'training_set_scaled.csv', index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert('Europe/Berlin')
df = df.dropna()
sc = pickle.load(open(DATA / 'scalers' / 'target_scaler.pkl', 'rb'))
CENTER, SCALE = float(sc.center_[0]), float(sc.scale_[0])
to_eur = lambda y: np.asarray(y, dtype=float) * SCALE + CENTER

feats2 = json.load(open(MODELS_V2/'feature_columns.json'))
cqr2   = {float(k): float(v) for k,v in json.load(open(MODELS_V2/'cqr_corrections.json')).items()}
m2 = {q: pickle.load(open(MODELS_V2/f'lgbm_quantile_q{int(q*1000):04d}.pkl','rb')) for q in QUANTILES}

X_te  = df[df.index >= TEST_START]
ts_te = X_te.index
y_te  = to_eur(X_te['target_da_price'].values)

# v2-Quantile (EUR) + selektive CQR-Korrektur
Q2 = np.column_stack([m2[q].predict(X_te[feats2]) for q in QUANTILES])
Q2 = to_eur(Q2)
for i, q in enumerate(QUANTILES):
    Q2[:, i] += cqr2.get(q, 0.0)
Q2 = np.sort(Q2, axis=1)

# NaiveBenchmark: Ist-Preis von D-1 als entartete Quantile (alle gleich)
p_eur_full = pd.Series(to_eur(df['target_da_price'].values), index=df.index)
naive_pt   = p_eur_full.shift(24).reindex(ts_te).values
QN = np.repeat(naive_pt[:, None], len(QUANTILES), axis=1)   # Breite 0

# ---------------------------------------------------------------- WIS
def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    IS95 = (Q[:,4]-Q[:,0]) + (2/0.05)*(np.maximum(Q[:,0]-y,0) + np.maximum(y-Q[:,4],0))
    IS50 = (Q[:,3]-Q[:,1]) + (2/0.50)*(np.maximum(Q[:,1]-y,0) + np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2]) + 0.025*IS95 + 0.25*IS50)

def summary(name, y, Q):
    Q = np.sort(Q, axis=1)
    w = wis_arr(y, Q)
    print(f'  {name:16s}  WIS={np.mean(w):7.3f}  MAE={np.mean(np.abs(y-Q[:,2])):7.3f}  '
          f'Cov95={np.mean((y>=Q[:,0])&(y<=Q[:,4]))*100:5.1f}%')
    return w

print(f'\nHoldout: {ts_te[0].date()} bis {ts_te[-1].date()} ({len(ts_te)//24} Tage)\n')
w_naive = summary('NaiveBenchmark', y_te, QN)
w_v2    = summary('v2 (final)',     y_te, Q2)
print(f'\n  v2 senkt den WIS um {(1-np.mean(w_v2)/np.mean(w_naive))*100:.1f} % ggü. Naive.')

# ---------------------------------------------------------------- Tagesmittel
daily = pd.DataFrame({'date': ts_te.normalize(), 'naive': w_naive, 'v2': w_v2})
g = daily.groupby('date').mean()
g.index = g.index.tz_localize(None)

# ---------------------------------------------------------------- Plot
fig, ax = plt.subplots(figsize=(9.2, 4.4))
ax.plot(g.index, g['naive'], color=GRAY, lw=1.4, label=f'NaiveBenchmark (D-1)  Ø {np.mean(w_naive):.1f}')
ax.plot(g.index, g['v2'],    color=BLUE, lw=1.8, label=f'v2 (final)  Ø {np.mean(w_v2):.1f}')
ax.axhline(np.mean(w_naive), color=GRAY, ls=':', lw=1.0, alpha=0.8)
ax.axhline(np.mean(w_v2),    color=BLUE, ls=':', lw=1.0, alpha=0.8)
ax.fill_between(g.index, g['v2'], g['naive'], where=(g['naive']>=g['v2']),
                color=BLUE, alpha=0.07)

ax.set_ylabel('Täglicher WIS (EUR/MWh)')
ax.set_xlabel('Testtag (90-Tage-Holdout)')
ax.set_ylim(bottom=0)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.'))
ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
ax.legend(loc='upper right', frameon=False)
fig.tight_layout()

out1 = RESULTS / 'fig_naive_wis_daily.png'
out2 = ABB / 'abb_naive_wis_daily.png'
fig.savefig(out1, bbox_inches='tight')
ABB.mkdir(parents=True, exist_ok=True)
fig.savefig(out2, bbox_inches='tight')
print(f'\nGespeichert:\n  {out1}\n  {out2}')
