# -*- coding: utf-8 -*-
"""
Erzeugt die aktualisierten Paper-Grafiken (Stand 16.06.2026) auf Basis des
SAUBEREN Splits (Train < 2025-12-01 | Val .. 2026-01-30 | Test 90 Tage).

Ersetzt die veralteten fig12_*-Grafiken (geleakter 177-Tage-Split) und ergaenzt
zwei neue Befund-Grafiken:

  figP1_ablation_clean.png    - Ablation v2-Erweiterungen (korrigiert)   -> Paper 5.4
  figP2_roadmap.png           - Verbesserungspotenzial (Hypothesen H2-H7)-> Paper 6.2
  figP3_intraday_15min.png    - 15-min-Varianz + Replikations-Untergrenze-> Paper 5.6/6
  figP4_coverage_decay.png    - Coverage-Verfall + Regime-Miss-Analyse   -> Paper 5.5

Alle anderen guten Bestandsgrafiken (fig1, fig5, fig6, fig_price_regime) bleiben.
"""
from __future__ import annotations
from pathlib import Path
import json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import lightgbm as lgb

ROOT      = Path(__file__).resolve().parents[1]
DATA      = ROOT / 'data' / 'processed'
MODELS_V2 = ROOT / 'models_v2'
RESULTS   = ROOT / 'results'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'figure.dpi': 130,
})
BLUE='#2563EB'; ORANGE='#EA580C'; RED='#DC2626'; PURPLE='#7C3AED'
GRAY='#6B7280'; GREEN='#16A34A'; TEAL='#0D9488'; PINK='#DB2777'
NAVY='#1E3A5F'

TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')
VAL_START  = pd.Timestamp('2025-12-01', tz='Europe/Berlin')

# ---------------------------------------------------------------- Setup / v2-Predictions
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
Qe = to_eur(np.column_stack([m2[q].predict(X_te[feats2]) for q in QUANTILES]))
for i, q in enumerate(QUANTILES): Qe[:, i] += cqr2.get(q, 0.0)
Q2_te = np.sort(Qe, axis=1)

def wis_arr(y, Q):
    Q = np.sort(Q, axis=1)
    IS95 = (Q[:,4]-Q[:,0]) + (2/0.05)*(np.maximum(Q[:,0]-y,0) + np.maximum(y-Q[:,4],0))
    IS50 = (Q[:,3]-Q[:,1]) + (2/0.50)*(np.maximum(Q[:,1]-y,0) + np.maximum(y-Q[:,3],0))
    return (1/2.5)*(0.5*np.abs(y-Q[:,2]) + 0.025*IS95 + 0.25*IS50)

# ================================================================ FIG P1: Ablation clean
print('[P1] Ablation (clean)...')
ab = pd.read_csv(RESULTS/'nb12_test_results_clean.csv', index_col=0)
order = ['Baseline v2', '+ Extra Lags', '+ Event Features', '+ Monotonie',
         '+ EMOS', '+ Rolling CQR', 'Ens. Mean', 'Ens. Median', 'Ens. WIS-Weighted']
ab = ab.loc[order]
base_wis = ab.loc['Baseline v2', 'WIS']
names = ab.index.tolist()
wis = ab['WIS'].values
delta = ab['dWIS%'].values

fig, ax = plt.subplots(figsize=(11, 5.2))
cols = []
for i, d in enumerate(delta):
    if i == 0: cols.append(BLUE)
    elif d < -0.3: cols.append(GREEN)
    elif d > 0.3:  cols.append(RED)
    else: cols.append(GRAY)
bars = ax.bar(range(len(names)), wis, color=cols, width=0.62, zorder=3)
ax.axhline(base_wis, color=BLUE, ls=':', lw=1.4, alpha=0.7,
           label=f'Baseline v2 ({base_wis:.2f})')
for i, (b, d) in enumerate(zip(bars, delta)):
    lab = f'{b.get_height():.2f}' + (f'\n({d:+.1f}%)' if i > 0 else '')
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.06, lab,
            ha='center', va='bottom', fontsize=9)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=20, ha='right')
ax.set_ylabel('WIS mean (EUR/MWh)')
ax.set_title('Ablation der v2-Erweiterungen — 90-Tage-Holdout (30.01.–30.04.2026)\n'
             'gruen = WIS-Reduktion, rot = Verschlechterung, grau = neutral',
             fontweight='bold', fontsize=11.5)
ax.set_ylim(0, max(wis)*1.16)
ax.legend(loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig(RESULTS/'figP1_ablation_clean.png', dpi=150, bbox_inches='tight')
plt.close()

# ================================================================ FIG P2: Roadmap (Hypothesen)
print('[P2] Roadmap (Hypothesen)...')
h1 = pd.read_csv(RESULTS/'hypothesis_tests.csv', index_col=0)
h2 = pd.read_csv(RESULTS/'hypothesis_tests_2.csv', index_col=0)
hyp = pd.concat([h1, h2])

label_map = {
    'H3 RES D-1 statt D-2':        'RES-Forecast D-1 statt D-2\n(unverschoben, Obergrenze)',
    'H7 EMOS + Rolling CQR':       'EMOS + Rolling CQR\n(kombinierte Rekalibrierung)',
    'H5 + Neg-Klassifikator q025': 'Negativpreis-Klassifikator\n(senkt q2.5 selektiv)',
    'H6 Monatl. Retrain':          'Monatliches Retraining',
    'H4 + Nachbarpreise FR/NL/AT': 'Nachbarpreise FR/NL/AT (lag24h)',
    'H2 asinh-Target (kein Clip)': 'asinh-Target statt Clipping',
}
hyp = hyp.loc[[k for k in label_map if k in hyp.index]]
hyp = hyp.sort_values('dWIS%')
labels = [label_map[i] for i in hyp.index]
d = hyp['dWIS%'].values

fig, ax = plt.subplots(figsize=(10.5, 5.4))
cols = [GREEN if x < 0 else RED for x in d]
ypos = np.arange(len(labels))
bars = ax.barh(ypos, d, color=cols, zorder=3, height=0.62)
ax.axvline(0, color='black', lw=1.0)
for b, x in zip(bars, d):
    ax.text(x + (0.25 if x >= 0 else -0.25), b.get_y()+b.get_height()/2,
            f'{x:+.1f}%', va='center', ha='left' if x >= 0 else 'right',
            fontsize=10, fontweight='bold')
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlabel('ΔWIS gegenüber Baseline v2 (%)  —  links = besser')
ax.set_title('Verbesserungspotenzial: getestete Hypothesen (90-Tage-Holdout)',
             fontweight='bold', fontsize=12)
xpad = max(abs(d.min()), abs(d.max())) * 0.30
ax.set_xlim(d.min()-xpad-1.5, d.max()+xpad+1.5)
ax.grid(axis='y', alpha=0)
plt.tight_layout()
plt.savefig(RESULTS/'figP2_roadmap.png', dpi=150, bbox_inches='tight')
plt.close()

# ================================================================ FIG P3: 15-min Intraday
print('[P3] 15-min-Varianz + Replikations-Untergrenze...')
base_url = 'https://www.smard.de/app/chart_data/4169/DE-LU'
idx = requests.get(f'{base_url}/index_quarterhour.json', timeout=30).json()['timestamps']
start_ms = int(pd.Timestamp('2025-09-22', tz='UTC').timestamp()*1000)
sess = requests.Session()
chunks = []
for ts in [t for t in idx if t >= start_ms]:
    dd = sess.get(f'{base_url}/4169_DE-LU_quarterhour_{ts}.json', timeout=30).json()
    chunks.append(pd.Series({pd.Timestamp(t, unit='ms', tz='UTC'): v
                             for t, v in dd['series'] if v is not None}))
p15 = pd.concat(chunks).sort_index()
p15 = p15[~p15.index.duplicated()]                       # UTC-Index -> DST-sicher
berlin = p15.index.tz_convert('Europe/Berlin')

f = pd.DataFrame({'p': p15.values}, index=p15.index)
f['hour_utc'] = p15.index.floor('h')                      # Gruppierung in UTC
f['hod'] = berlin.hour.values                             # Tagesstunde lokal
f['qd']  = (berlin.minute.values // 15)
f['date'] = berlin.normalize().values

# Within-hour-Statistik gesamt
within = f.groupby('hour_utc')['p'].agg(['mean','std','min','max'])
within['range'] = within['max'] - within['min']
within['hod'] = f.groupby('hour_utc')['hod'].first()
range_by_hod = within.groupby('hod')['range'].mean()
std_by_hod   = within.groupby('hod')['std'].mean()

# Profil aus Trainingsfenster (vor Test), Anwendung im Testfenster
tst = pd.Timestamp('2026-01-30', tz='UTC')
mask_tr = p15.index < tst
prof = f[mask_tr].copy()
prof['dev'] = prof['p'] - prof.groupby('hour_utc')['p'].transform('mean')
prof_mean = prof.groupby(['hod','qd'])['dev'].mean()

te = f[p15.index >= tst].copy()
q_h = pd.DataFrame(Q2_te, index=ts_te.tz_convert('UTC').floor('h'),
                   columns=['q0','q1','q2','q3','q4'])
q_h = q_h[~q_h.index.duplicated()]
te = te.join(q_h, on='hour_utc').dropna()
y15 = te['p'].values
q50_flat = te['q2'].values
hourly_mean = te.groupby('hour_utc')['p'].transform('mean').values
dev_pred = prof_mean.reindex(list(zip(te['hod'], te['qd']))).values
q50_shape = q50_flat + dev_pred

mae_flat   = float(np.mean(np.abs(y15 - q50_flat)))       # v2-Median flach repliziert
mae_oracle = float(np.mean(np.abs(y15 - hourly_mean)))    # perfektes Stundenmittel, flach
mae_shape  = float(np.mean(np.abs(y15 - q50_shape)))      # v2-Median + Profil

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.bar(range_by_hod.index, range_by_hod.values, color=BLUE, zorder=3, width=0.8,
       label='mittlere Spanne (max−min)')
ax.plot(std_by_hod.index, std_by_hod.values, 'o-', color=ORANGE, lw=2, ms=4,
        label='mittlere Std', zorder=4)
ax.set_xlabel('Tagesstunde'); ax.set_ylabel('EUR/MWh')
ax.set_title('Preisvariation INNERHALB der Stunde\n(15-min-Auflösung, DE-LU, seit Okt. 2025)',
             fontweight='bold', fontsize=11)
ax.set_xticks(range(0, 24, 3))
ax.legend(fontsize=9, loc='upper left')

ax = axes[1]
labels = ['v2-Median\nflach 4×\n(Live-Setup)',
          'perfektes\nStundenmittel\nflach 4×',
          'v2-Median\n+ 15-min-Profil']
vals = [mae_flat, mae_oracle, mae_shape]
cols = [GRAY, RED, GREEN]
bars = ax.bar(range(3), vals, color=cols, width=0.6, zorder=3)
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, f'{v:.2f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.axhline(mae_oracle, color=RED, ls=':', lw=1.3, alpha=0.7)
ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel('MAE gegen echte 15-min-Preise (EUR/MWh)')
ax.set_title('Auflösungsverlust der Stunden→96-Slot-Replikation\n'
             f'(Test 90 Tage; rote Linie = irreduzibler Boden {mae_oracle:.1f})',
             fontweight='bold', fontsize=11)
ax.set_ylim(0, max(vals)*1.22)
plt.tight_layout()
plt.savefig(RESULTS/'figP3_intraday_15min.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'  MAE flach={mae_flat:.2f}  Orakel-Boden={mae_oracle:.2f}  +Profil={mae_shape:.2f}')

# ================================================================ FIG P4: Coverage-Verfall
print('[P4] Coverage-Verfall + Regime-Miss...')
hi = y_te > Q2_te[:, 4]
lo = y_te < Q2_te[:, 0]
res = pd.DataFrame({'hi': hi, 'lo': lo, 'inside': ~(hi | lo)}, index=ts_te)
res['month'] = res.index.to_period('M')
mon = res.groupby('month').agg(cov=('inside','mean'), hi=('hi','sum'), lo=('lo','sum'),
                               n=('inside','size'))
mon = mon[mon['n'] >= 480]          # nur volle Monate (>= 20 Tage)
mon['cov'] *= 100
mlabels = [str(p) for p in mon.index]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
xpos = np.arange(len(mlabels))
covcols = [GREEN if c >= 93 else (ORANGE if c >= 88 else RED) for c in mon['cov']]
bars = ax.bar(xpos, mon['cov'], color=covcols, width=0.6, zorder=3)
ax.axhline(95, color=RED, ls='--', lw=1.4, alpha=0.8, label='Ziel 95 %')
for b, c in zip(bars, mon['cov']):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.4, f'{c:.1f}%',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xticks(xpos); ax.set_xticklabels(mlabels)
ax.set_ylabel('Empirische Coverage 95 %-PI (%)')
ax.set_ylim(78, 100)
ax.set_title('Alterung der statischen CQR-Kalibrierung\n'
             '(Kalibrierfenster endet 30.01.2026)', fontweight='bold', fontsize=11)
ax.annotate('näher am\nKalibrierfenster', xy=(0, mon['cov'].iloc[0]),
            xytext=(0.35, 96.5), fontsize=8.5, color=GREEN,
            arrowprops=dict(arrowstyle='->', color=GREEN))
ax.legend(loc='lower left', fontsize=9.5)

ax = axes[1]
tot_hi, tot_lo = int(hi.sum()), int(lo.sum())
w = [tot_hi/(tot_hi+tot_lo)*100, tot_lo/(tot_hi+tot_lo)*100]
bars = ax.bar(['HI-Miss\n(y > q97.5)', 'LO-Miss\n(y < q2.5)'], w,
              color=[RED, BLUE], width=0.55, zorder=3)
for b, v, n in zip(bars, w, [tot_hi, tot_lo]):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, f'{v:.0f}%\n(n={n})',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_ylabel('Anteil aller Misses (%)')
ax.set_ylim(0, max(w)*1.25)
ax.set_title('Regime-Asymmetrie der Misses\n'
             '(Solar-Negativpreise dominieren im Frühjahr)',
             fontweight='bold', fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS/'figP4_coverage_decay.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'  Coverage: ' + '  '.join(f'{m}={c:.1f}%' for m, c in zip(mlabels, mon["cov"])))
print(f'  HI={tot_hi} ({w[0]:.0f}%)  LO={tot_lo} ({w[1]:.0f}%)')

print('\nFertig: figP1_ablation_clean, figP2_roadmap, figP3_intraday_15min, figP4_coverage_decay')
