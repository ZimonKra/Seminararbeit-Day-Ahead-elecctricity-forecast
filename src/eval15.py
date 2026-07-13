# -*- coding: utf-8 -*-
"""
Gemeinsames 15-Minuten-Bewertungsmodul (Energy-Arena-Plattformbasis).

Alle WIS-Werte in Paper und Praesentation werden auf der 15-min-Aufloesung berechnet,
weil Energy Arena gegen die 15-min-Wahrheit bewertet. Das Modell prognostiziert
stuendlich; die stuendlichen Quantile werden als Treppenfunktion auf das 15-min-Raster
gehoben und gegen die realisierten Viertelstundenpreise gescort.

Funktionen:
  wis_arr(y, Q)                 -> Plattform-WIS je Beobachtung (identische Formel)
  fetch_smard_15min(a, b)       -> realisierte 15-min-DA-Preise (SMARD 4169, mit Cache)
  to15(Q_hourly, ts_hourly, s15)-> stuendliche Quantile aufs 15-min-Raster gehoben
  score15(Q_hourly, ts_hourly, s15) -> dict(wis, mae, cov95, cov50, bias, n)
"""
from __future__ import annotations
from pathlib import Path
import urllib.request, json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW  = ROOT / 'data' / 'raw'
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]


def wis_arr(y, Q):
    """Weighted Interval Score je Beobachtung (identisch zur Plattform-Formel)."""
    Q = np.sort(np.asarray(Q, float), axis=1)
    y = np.asarray(y, float)
    IS95 = (Q[:, 4] - Q[:, 0]) + (2 / 0.05) * (np.maximum(Q[:, 0] - y, 0) + np.maximum(y - Q[:, 4], 0))
    IS50 = (Q[:, 3] - Q[:, 1]) + (2 / 0.50) * (np.maximum(Q[:, 1] - y, 0) + np.maximum(y - Q[:, 3], 0))
    return (1 / 2.5) * (0.5 * np.abs(y - Q[:, 2]) + 0.025 * IS95 + 0.25 * IS50)


def fetch_smard_15min(a: pd.Timestamp, b: pd.Timestamp, cache: str | None = None) -> pd.Series:
    """Realisierte 15-min-DA-Preise DE-LU [a, b) aus SMARD (Filter 4169). Cache optional."""
    a = pd.Timestamp(a); b = pd.Timestamp(b)
    if a.tz is None: a = a.tz_localize('Europe/Berlin')
    if b.tz is None: b = b.tz_localize('Europe/Berlin')
    if cache:
        p = RAW / cache
        if p.exists():
            s = pd.read_csv(p, index_col=0).iloc[:, 0]
            s.index = pd.to_datetime(s.index, utc=True).tz_convert('Europe/Berlin')
            s = s[(s.index >= a) & (s.index < b)]
            if len(s) > 0:
                return s
    BASE = 'https://www.smard.de/app/chart_data/4169/DE-LU'
    idx = json.load(urllib.request.urlopen(f'{BASE}/index_quarterhour.json', timeout=30))['timestamps']
    a_ms = int(a.tz_convert('UTC').value // 10**6) - 7 * 86400 * 1000
    b_ms = int(b.tz_convert('UTC').value // 10**6)
    rows = []
    for ts in [t for t in idx if a_ms <= t <= b_ms]:
        rows += json.load(urllib.request.urlopen(
            f'{BASE}/4169_DE-LU_quarterhour_{ts}.json', timeout=30))['series']
    s = pd.Series({pd.Timestamp(t, unit='ms', tz='UTC'): v for t, v in rows if v is not None})
    s = s.sort_index().tz_convert('Europe/Berlin')
    s = s[(s.index >= a) & (s.index < b)]
    if cache:
        s.to_csv(RAW / cache)
    return s


def to15(Q_hourly, ts_hourly, s15) -> np.ndarray:
    """Stuendliche Quantile (Q_hourly, index ts_hourly) auf das 15-min-Raster von s15 heben."""
    Qdf = pd.DataFrame(np.sort(np.asarray(Q_hourly, float), axis=1), index=pd.DatetimeIndex(ts_hourly))
    return Qdf.reindex(s15.index.floor('h')).values


def score15(Q_hourly, ts_hourly, s15) -> dict:
    """WIS/MAE/Cov/Bias einer stuendlichen Quantilprognose gegen die 15-min-Wahrheit."""
    Q = to15(Q_hourly, ts_hourly, s15)
    y = s15.values
    ok = ~np.isnan(Q).any(axis=1) & ~np.isnan(y)
    Q, y = Q[ok], y[ok]
    Qs = np.sort(Q, axis=1)
    return dict(
        wis=float(np.mean(wis_arr(y, Q))),
        mae=float(np.mean(np.abs(y - Qs[:, 2]))),
        cov95=float(np.mean((y >= Qs[:, 0]) & (y <= Qs[:, 4]))) * 100,
        cov50=float(np.mean((y >= Qs[:, 1]) & (y <= Qs[:, 3]))) * 100,
        bias=float(np.mean(y - Qs[:, 2])),
        n=int(len(y)),
    )
