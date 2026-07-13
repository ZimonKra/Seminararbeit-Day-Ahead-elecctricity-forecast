# -*- coding: utf-8 -*-
"""
Erzeugt die STATISCHEN Praesentations-Abbildungen in einem einheitlichen,
projektor-tauglichen Stil (grosse Schrift, Deck-Palette, deutsche Labels, wenig
Chartjunk) direkt nach docs/Seminararbeit/Praesentation_Abbildungen/.

Anders als make_paper_figures.py (Dokument-Stil) sind diese Grafiken fuer die
Projektion in der 15-min-Abschlusspraesentation optimiert.

Erzeugt:
  01_preisregime.png        Niveau + Volatilitaet + Negativpreise (Markt)
  02_naive_vergleich.png    taeglicher WIS v2 vs. NaiveBenchmark (Holdout)
  03_ablation.png           WIS je v2-Erweiterung (nur Rekalibrierung hilft)
  04_roadmap_hypothesen.png ΔWIS je Hypothese (RES D-1 als groesster Hebel)
  06_coverage_verfall.png   Coverage-Verfall + Miss-Asymmetrie
  08_preishistorie_split.png Preishistorie mit Train/Val/Test-Markern
  05_beispielwoche.png      Quantilfaecher vs. Realitaet (Backup)
  09_residuen_backup.png    Bias + WIS je Tagesstunde (Backup)

Live-Figuren (07_live_leaderboard, 10_live_verbesserungen) kommen separat aus
fig_live_results.py / fig_live_window_ablation.py (erst nach Wettbewerbsende).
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
PABB      = ROOT / 'docs' / 'Seminararbeit' / 'Praesentation_Abbildungen'
PABB.mkdir(parents=True, exist_ok=True)
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
np.random.seed(42)

# ----- einheitlicher, projektor-tauglicher Stil --------------------------------
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 14,
    'axes.titlesize': 16, 'axes.titleweight': 'bold', 'axes.labelsize': 13,
    'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.18, 'figure.dpi': 140, 'savefig.dpi': 150,
})
BLUE='#2563EB'; ORANGE='#EA580C'; RED='#DC2626'; GREEN='#16A34A'
GRAY='#6B7280'; NAVY='#1E3A5F'

TEST_START = pd.Timestamp('2026-01-30', tz='Europe/Berlin')
VAL_START  = pd.Timestamp('2025-12-01', tz='Europe/Berlin')

def save(fig, name):
    fig.savefig(PABB / name, bbox_inches='tight')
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

price = pd.Series(to_eur(df['target_da_price'].values), index=df.index)   # EUR, ganze Periode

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

# ================================================================ 01 Preisregime
print('[01] Preisregime...')
daily = price.resample('D').mean()
daily.index = daily.index.tz_localize(None)
ma30 = daily.rolling(30, min_periods=10).mean()
ma90 = daily.rolling(90, min_periods=30).mean()
neg_month = (price < 0).resample('MS').sum()
std_month = price.resample('MS').std()
neg_month.index = neg_month.index.tz_localize(None)
std_month.index = std_month.index.tz_localize(None)

fig, (axA, axB) = plt.subplots(2, 1, figsize=(12.5, 6.6), sharex=True,
                               gridspec_kw={'height_ratios':[2,1]})
axA.plot(daily.index, daily.values, color='#C7CBD1', lw=0.8, label='Tagesmittel')
axA.plot(ma30.index, ma30.values, color=BLUE, lw=2.4, label='30-Tage-Mittel')
axA.plot(ma90.index, ma90.values, color=NAVY, lw=2.4, label='90-Tage-Mittel')
axA.axhline(float(price.mean()), color=GRAY, ls=':', lw=1.3)
axA.set_ylabel('Preis (EUR/MWh)')
axA.set_title('DE-LU Day-Ahead: Niveau, Volatilität und Negativpreise (2023–2026)')
axA.legend(loc='upper right', ncol=3, frameon=False)

axB.bar(neg_month.index, neg_month.values, width=20, color=ORANGE, alpha=0.85,
        label='Negativpreis-Stunden / Monat')
axB2 = axB.twinx()
axB2.plot(std_month.index, std_month.values, color=BLUE, lw=2.2, marker='o', ms=4,
          label='Volatilität (Std/Monat)')
axB2.spines['top'].set_visible(False)
axB.set_ylabel('Neg.-Stunden', color=ORANGE)
axB2.set_ylabel('Std (EUR/MWh)', color=BLUE)
axB.tick_params(axis='y', colors=ORANGE); axB2.tick_params(axis='y', colors=BLUE)
axB.xaxis.set_major_locator(mdates.YearLocator())
axB.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
axB.set_xlabel('Jahr')
h1,l1 = axB.get_legend_handles_labels(); h2,l2 = axB2.get_legend_handles_labels()
axB.legend(h1+h2, l1+l2, loc='upper left', frameon=False, fontsize=11)
fig.tight_layout()
save(fig, '01_preisregime.png')

# ================================================================ 08 Preishistorie + Split
print('[08] Preishistorie mit Split...')
d2 = price.resample('D').mean(); d2.index = d2.index.tz_localize(None)
vs = VAL_START.tz_localize(None); tsr = TEST_START.tz_localize(None)
fig, ax = plt.subplots(figsize=(12.5, 5.2))
ax.plot(d2.index, d2.values, color=NAVY, lw=1.3)
ax.axvspan(d2.index.min(), vs, color=BLUE,  alpha=0.06)
ax.axvspan(vs, tsr,            color=ORANGE, alpha=0.12)
ax.axvspan(tsr, d2.index.max(), color=GREEN, alpha=0.12)
ax.axhline(0, color=GRAY, lw=0.8)
ymid = d2.max()*0.80
ax.text(d2.index.min()+(vs-d2.index.min())/2, ymid, 'TRAINING  (ab Feb 2023)',
        ha='center', va='center', color=BLUE, fontsize=13, fontweight='bold')
ax.text(vs+(tsr-vs)/2, d2.max()*0.55, 'KALIBRIERUNG · 60 T.', rotation=90,
        ha='center', va='center', color=ORANGE, fontsize=10.5, fontweight='bold')
ax.text(tsr+(d2.index.max()-tsr)/2, d2.max()*0.55, 'HOLDOUT · 90 T.', rotation=90,
        ha='center', va='center', color=GREEN, fontsize=10.5, fontweight='bold')
ax.annotate('Daten vor 2023 ausgeschlossen:\nKrisenregime 2022 strukturell unvergleichbar',
            xy=(d2.index.min(), d2.min()), xytext=(0.02, 0.08), textcoords='axes fraction',
            fontsize=11, color=RED)
ax.set_ylabel('Preis (EUR/MWh)'); ax.set_xlabel('Jahr')
ax.set_title('Datenbasis und chronologischer Split (kein EXAA, nur freie Quellen)')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
fig.autofmt_xdate(rotation=0, ha='center')
fig.tight_layout()
save(fig, '08_preishistorie_split.png')

# ================================================================ 02 Naive-Vergleich (15-min)
print('[02] Naive-Vergleich (15-min)...')
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval15 import fetch_smard_15min, to15
s15 = fetch_smard_15min(ts_te.min(), ts_te.max() + pd.Timedelta(hours=1), cache='smard_price_15min_holdout.csv')
Q2_15 = to15(Q2, ts_te, s15); y15 = s15.values
naive15 = s15.shift(96).values
QN15 = np.repeat(naive15[:, None], 5, axis=1)
ok = ~np.isnan(Q2_15).any(axis=1) & ~np.isnan(naive15)
w_v2 = wis_arr(y15[ok], Q2_15[ok]); w_naive = wis_arr(y15[ok], QN15[ok])
idx = s15.index[ok]
g = pd.DataFrame({'d': idx.normalize(), 'n': w_naive, 'v': w_v2}).groupby('d').mean()
g.index = g.index.tz_localize(None)
fig, ax = plt.subplots(figsize=(12.5, 5.2))
ax.plot(g.index, g['n'], color=GRAY, lw=1.8, label=f'NaiveBenchmark (D-1)   Ø {np.mean(w_naive):.1f}')
ax.plot(g.index, g['v'], color=BLUE, lw=2.6, label=f'v2 (final)   Ø {np.mean(w_v2):.1f}')
ax.fill_between(g.index, g['v'], g['n'], where=(g['n']>=g['v']), color=BLUE, alpha=0.08)
ax.axhline(np.mean(w_naive), color=GRAY, ls=':', lw=1.2)
ax.axhline(np.mean(w_v2), color=BLUE, ls=':', lw=1.2)
ax.set_ylim(bottom=0); ax.set_ylabel('Täglicher WIS (EUR/MWh, 15-min)'); ax.set_xlabel('Testtag')
ax.set_title('Holdout (15-min): v2 schlägt die NaiveBenchmark um 60 %  (12,24 vs. 30,77)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.'))
ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
ax.legend(loc='upper right', frameon=False)
fig.tight_layout()
save(fig, '02_naive_vergleich.png')

# ================================================================ 03 Ablation
print('[03] Ablation (dWIS, 15-min)...')
ab = pd.read_csv(RESULTS/'nb12_test_results_clean_15min.csv', index_col=0)
keep = ['+ EMOS','Ens. Mean','Ens. WIS-Weighted','+ Rolling CQR','Ens. Median','+ Monotonie',
        '+ Event Features','+ Extra Lags']
ab = ab.loc[[o for o in keep if o in ab.index]].sort_values('dWIS%')
d = ab['dWIS%'].values; names = ab.index.tolist()
cols = [GREEN if x < 0 else (RED if x > 0 else GRAY) for x in d]
fig, ax = plt.subplots(figsize=(11, 5.0))
ypos = list(range(len(names)))
bars = ax.barh(ypos, d, color=cols, height=0.66, zorder=3)
ax.axvline(0, color='black', lw=1.0)
for b, x in zip(bars, d):
    ax.text(x + (0.08 if x >= 0 else -0.08), b.get_y()+b.get_height()/2, f'{x:+.1f} %',
            va='center', ha='left' if x >= 0 else 'right', fontsize=12, fontweight='bold')
ax.set_yticks(ypos); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_xlabel('ΔWIS gegenüber Baseline v2 (%)   —   links = besser')
ax.set_xlim(d.min()-1.4, d.max()+1.4); ax.grid(axis='y', alpha=0)
ax.set_title('Nur Rekalibrierung senkt den WIS, mehr Merkmale schaden')
fig.tight_layout()
save(fig, '03_ablation.png')

# ================================================================ 04 Roadmap Hypothesen
print('[04] Roadmap...')
hyp = pd.concat([pd.read_csv(RESULTS/'hypothesis_tests.csv', index_col=0),
                 pd.read_csv(RESULTS/'hypothesis_tests_2.csv', index_col=0)])
lab = {'H3 RES D-1 statt D-2':'RES-Forecast D-1 statt D-2',
       'H7 EMOS + Rolling CQR':'EMOS + Rolling CQR',
       'H5 + Neg-Klassifikator q025':'Negativpreis-Klassifikator',
       'H6 Monatl. Retrain':'Monatliches Retraining',
       'H4 + Nachbarpreise FR/NL/AT':'Nachbarpreise FR/NL/AT',
       'H2 asinh-Target (kein Clip)':'asinh-Target'}
hyp = hyp.loc[[k for k in lab if k in hyp.index]].sort_values('dWIS%')
d = hyp['dWIS%'].values; labels = [lab[i] for i in hyp.index]
cols = [GREEN if x<0 else RED for x in d]
fig, ax = plt.subplots(figsize=(12, 5.6))
bars = ax.barh(range(len(labels)), d, color=cols, height=0.64, zorder=3)
ax.axvline(0, color='black', lw=1.0)
for b,x in zip(bars,d):
    ax.text(x+(0.3 if x>=0 else -0.3), b.get_y()+b.get_height()/2, f'{x:+.1f}%',
            va='center', ha='left' if x>=0 else 'right', fontsize=12, fontweight='bold')
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
ax.set_xlabel('ΔWIS gegenüber v2 (%)   —   links = besser')
ax.set_xlim(d.min()-4, d.max()+4); ax.grid(axis='y', alpha=0)
ax.set_title('Was als Nächstes? Größter Hebel: aktuellere Einspeiseprognosen (RES D-1)')
fig.tight_layout()
save(fig, '04_roadmap_hypothesen.png')

# ================================================================ 06 Coverage-Verfall
print('[06] Coverage-Verfall...')
hi = y_te > Q2[:,4]; lo = y_te < Q2[:,0]
res = pd.DataFrame({'hi':hi,'lo':lo,'in':~(hi|lo)}, index=ts_te)
res['m'] = res.index.to_period('M')
mon = res.groupby('m').agg(cov=('in','mean'), n=('in','size'))
mon = mon[mon['n']>=480]; mon['cov']*=100
ml = [str(p) for p in mon.index]
fig, (a1,a2) = plt.subplots(1, 2, figsize=(13, 5.2))
cc = [GREEN if c>=93 else (ORANGE if c>=88 else RED) for c in mon['cov']]
b1 = a1.bar(range(len(ml)), mon['cov'], color=cc, width=0.6, zorder=3)
a1.axhline(95, color=RED, ls='--', lw=1.5, label='Ziel 95 %')
for b,c in zip(b1, mon['cov']):
    a1.text(b.get_x()+b.get_width()/2, b.get_height()+0.4, f'{c:.1f}%', ha='center',
            va='bottom', fontsize=12, fontweight='bold')
a1.set_xticks(range(len(ml))); a1.set_xticklabels(ml); a1.set_ylim(78,100)
a1.set_ylabel('Empirische Coverage 95 %-PI (%)')
a1.set_title('Statische Kalibrierung altert')
a1.legend(loc='lower left', frameon=False)
tot_hi, tot_lo = int(hi.sum()), int(lo.sum())
w = [tot_hi/(tot_hi+tot_lo)*100, tot_lo/(tot_hi+tot_lo)*100]
b2 = a2.bar(['HI-Miss\n(y > q97,5)','LO-Miss\n(y < q2,5)'], w, color=[RED,BLUE], width=0.55, zorder=3)
for b,v,n in zip(b2,w,[tot_hi,tot_lo]):
    a2.text(b.get_x()+b.get_width()/2, b.get_height()+1, f'{v:.0f}%\n(n={n})', ha='center',
            va='bottom', fontsize=12, fontweight='bold')
a2.set_ylabel('Anteil aller Misses (%)'); a2.set_ylim(0, max(w)*1.25)
a2.set_title('Misses asymmetrisch: Solar-Negativpreise unten')
fig.tight_layout()
save(fig, '06_coverage_verfall.png')

# ================================================================ 05 Beispielwoche (Backup)
print('[05] Beispielwoche...')
wk0 = pd.Timestamp('2026-03-09', tz='Europe/Berlin')
sel = (ts_te >= wk0) & (ts_te < wk0 + pd.Timedelta(days=7))
t = ts_te[sel].tz_localize(None)
fig, ax = plt.subplots(figsize=(12.5, 5.2))
ax.fill_between(t, Q2[sel,0], Q2[sel,4], color=BLUE, alpha=0.14, label='95 %-Intervall')
ax.fill_between(t, Q2[sel,1], Q2[sel,3], color=BLUE, alpha=0.26, label='50 %-Intervall')
ax.plot(t, Q2[sel,2], color=NAVY, lw=2.2, label='Median (q50)')
ax.plot(t, y_te[sel], color=ORANGE, lw=1.8, label='Realisierter Preis')
ax.set_ylabel('Preis (EUR/MWh)'); ax.set_xlabel('Beispielwoche (März 2026)')
ax.set_title('Median trifft Niveau und Tagesform, Band weitet sich bei Unsicherheit')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%a %d.%m.'))
ax.legend(loc='upper right', ncol=2, frameon=False, fontsize=11)
fig.tight_layout()
save(fig, '05_beispielwoche.png')

# ================================================================ 09 Residuen (Backup)
print('[09] Residuen...')
hod = ts_te.hour
resid = y_te - Q2[:,2]
w_all = wis_arr(y_te, Q2)
bias_h = pd.Series(resid, index=hod).groupby(level=0).mean()
wis_h  = pd.Series(w_all, index=hod).groupby(level=0).mean()
fig, (a1,a2) = plt.subplots(1, 2, figsize=(13, 5.0))
cb = [GREEN if v>=0 else BLUE for v in bias_h.values]
a1.bar(bias_h.index, bias_h.values, color=cb, width=0.8, zorder=3)
a1.axhline(0, color='black', lw=0.8)
a1.set_xlabel('Tagesstunde'); a1.set_ylabel('Mittleres Residual (EUR/MWh)')
a1.set_title('Bias je Tagesstunde (positiv = Unterschätzung)')
a1.set_xticks(range(0,24,3))
a2.bar(wis_h.index, wis_h.values, color=BLUE, width=0.8, zorder=3)
a2.set_xlabel('Tagesstunde'); a2.set_ylabel('WIS (EUR/MWh)')
a2.set_title('Prognosegüte (WIS) je Tagesstunde')
a2.set_xticks(range(0,24,3))
fig.tight_layout()
save(fig, '09_residuen_backup.png')

# ================================================================ 12 Drift-Feature
print('[12] Drift-Feature...')
pdaily = price.resample('D').mean()
ma7  = pdaily.rolling(7,  min_periods=3).mean()
ma30 = pdaily.rolling(30, min_periods=10).mean()
ratio = ma7 / ma30
for s in (pdaily, ma30, ratio):
    s.index = s.index.tz_localize(None)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True,
                             gridspec_kw={'height_ratios': [1.4, 1]})
a1.plot(pdaily.index, pdaily.values, color='#C7CBD1', lw=0.8, label='Tagesmittel')
a1.plot(ma30.index, ma30.values, color=NAVY, lw=2.2, label='30-Tage-Mittel')
a1.set_ylabel('Preis (EUR/MWh)')
a1.set_title('Drift-Feature: das 7-zu-30-Tage-Mittel macht Niveau-Verschiebungen messbar')
a1.legend(loc='upper right', frameon=False, ncol=2)
a2.axhline(1.0, color=GRAY, lw=1.0, ls=':')
a2.fill_between(ratio.index, 1.0, ratio.values, where=ratio.values >= 1.0, color=RED,  alpha=0.22, label='Niveau steigt (>1)')
a2.fill_between(ratio.index, 1.0, ratio.values, where=ratio.values <  1.0, color=BLUE, alpha=0.22, label='Niveau fällt (<1)')
a2.plot(ratio.index, ratio.values, color='#7C3AED', lw=1.6)
a2.set_ylabel('drift_ratio_7d_30d'); a2.set_xlabel('Jahr')
a2.legend(loc='upper right', frameon=False, fontsize=10, ncol=2)
a2.xaxis.set_major_locator(mdates.YearLocator())
a2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
fig.tight_layout()
save(fig, '12_drift_feature.png')

# ================================================================ 13 Selektive CQR (Schema)
print('[13] Selektive CQR (Schema)...')
cqr = json.load(open(MODELS_V2/'cqr_corrections.json'))
keys = ['0.025', '0.25', '0.5', '0.75', '0.975']
labels = ['q2,5', 'q25', 'q50\n(Median)', 'q75', 'q97,5']
dv = [cqr[k] for k in keys]
cols = [GRAY if k == '0.5' else (BLUE if v < 0 else RED) for k, v in zip(keys, dv)]
fig, ax = plt.subplots(figsize=(10.5, 5.2))
bars = ax.bar(range(5), dv, color=cols, width=0.6, zorder=3)
ax.axhline(0, color='black', lw=1.0)
for i, (b, v) in enumerate(zip(bars, dv)):
    txt = 'Median\nbleibt frei' if i == 2 else f'{v:+.2f}'
    ax.text(b.get_x()+b.get_width()/2, v + (0.25 if v >= 0 else -0.25), txt,
            ha='center', va='bottom' if v >= 0 else 'top', fontsize=12, fontweight='bold')
ax.set_xticks(range(5)); ax.set_xticklabels(labels)
ax.set_ylabel('δ-Korrektur (EUR/MWh)')
ax.set_ylim(min(dv)-2.2, max(dv)+2.2)
ax.set_title('Selektive Kalibrierung: nur die äußeren Quantile werden per δ verschoben')
fig.tight_layout()
save(fig, '13_selektive_cqr.png')

print('\nFertig. Statische Praesentations-Figuren in', PABB)
