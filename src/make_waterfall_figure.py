# -*- coding: utf-8 -*-
"""
Erzeugt die Pipeline-Wasserfall-Grafik (WIS-Balken + Ueberdeckung-Linie je Schritt)
aus results/pipeline_waterfall_15min.csv, in Paper- und Praesentations-Stil.

  Paper:        docs/Seminararbeit/Abbildungen/abb_pipeline_waterfall.png
  Praesentation:docs/Seminararbeit/Praesentation_Abbildungen/15_pipeline_waterfall.png
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES  = ROOT / 'results'
ABB  = ROOT / 'docs' / 'Seminararbeit' / 'Abbildungen'
PABB = ROOT / 'docs' / 'Seminararbeit' / 'Praesentation_Abbildungen'
BLUE='#2563EB'; NAVY='#1E3A5F'; GREEN='#16A34A'; ORANGE='#EA580C'; GRAY='#6B7280'

wf = pd.read_csv(RES / 'pipeline_waterfall_15min.csv', index_col=0)
labels = ['LightGBM\n109 (roh)', '+ SHAP\n45 Merkm.', '+ symm.\nCQR', '+ asym.\nCQR (v2)']
wis  = wf['WIS'].values
cov95 = wf['Cov95'].values
cov50 = wf['Cov50'].values


def draw(figsize, fs, serif=False, legend=True):
    if serif:
        plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                             'mathtext.fontset': 'stix'})
    else:
        plt.rcParams.update({'font.family': 'sans-serif'})
    fig, axL = plt.subplots(figsize=figsize)
    x = np.arange(4)
    cols = [BLUE, BLUE, GREEN, NAVY]
    bars = axL.bar(x, wis, width=0.6, color=cols, zorder=3, alpha=0.9)
    for b, v in zip(bars, wis):
        axL.text(b.get_x()+b.get_width()/2, v+0.05, f'{v:.2f}'.replace('.', ','),
                 ha='center', va='bottom', fontsize=fs, fontweight='bold')
    axL.set_ylabel('WIS (EUR/MWh, 15-min)', fontsize=fs+0.5)
    axL.set_ylim(min(wis)*0.90, max(wis)*1.06)
    axL.set_xticks(x); axL.set_xticklabels(labels, fontsize=fs)
    axL.spines['top'].set_visible(False)
    axL.grid(axis='y', alpha=0.18)

    axR = axL.twinx()
    axR.plot(x, cov95, 'o-', color=ORANGE, lw=1.8, ms=6, zorder=5, label='Überdeckung 95 %')
    axR.plot(x, cov50, 's--', color=GRAY, lw=1.4, ms=5, zorder=5, label='Überdeckung 50 %')
    for xi, c in zip(x, cov95):
        axR.text(xi, c+0.7, f'{c:.0f}%', ha='center', va='bottom', color=ORANGE, fontsize=fs-0.5, fontweight='bold')
    axR.axhline(95, color=ORANGE, ls=':', lw=0.9, alpha=0.6)
    axR.set_ylabel('Überdeckung (%)', fontsize=fs+0.5)
    axR.set_ylim(25, 100)
    axR.spines['top'].set_visible(False)
    if legend:
        axR.legend(loc='center right', frameon=False, fontsize=fs-0.5)
    fig.tight_layout()
    return fig


# Paper (Spaltenbreite, serif)
f1 = draw((3.42, 2.35), 8.0, serif=True, legend=False)
ABB.mkdir(parents=True, exist_ok=True)
f1.savefig(ABB / 'abb_pipeline_waterfall.png', bbox_inches='tight', dpi=300, pad_inches=0.02)
plt.close(f1)
print('-> Abbildungen/abb_pipeline_waterfall.png')

# Praesentation (projektor, gross)
plt.rcParams.update({'axes.titlesize': 15})
f2 = draw((11, 5.2), 12.5, serif=False)
f2.suptitle('Pipeline auf 15-min-Plattformbasis: Kalibrierung senkt WIS und hebt die Überdeckung',
            fontsize=15, fontweight='bold')
f2.tight_layout(rect=[0, 0, 1, 0.95])
PABB.mkdir(parents=True, exist_ok=True)
f2.savefig(PABB / '15_pipeline_waterfall.png', bbox_inches='tight', dpi=150)
plt.close(f2)
print('-> Praesentation_Abbildungen/15_pipeline_waterfall.png')
