# -*- coding: utf-8 -*-
"""
Endperioden-Grafik der Live-Evaluation (Energy Arena, Challenge 8, DE-LU).

Ruft das Live-Leaderboard ab und plottet das Ranking (WIS je Teilnehmer), das
eigene Modell und die NaiveBenchmark hervorgehoben. Gedacht zum Neu-Erzeugen am
bzw. nach dem Wettbewerbsende (07.07.2026); davor liefert es den Zwischenstand
oder bricht mit klarer Meldung ab.

Auth/Endpoint wie im Starter-Code (energy-arena-participate/_challenge_catalog.py):
  GET https://api.energy-arena.org/api/v1/leaderboard?challenge_id=8&area=DE_LU
  Header: X-API-Key  (ARENA_API_KEY aus energy-arena-participate/.env)

Erzeugt (bei Erfolg):
  results/fig_live_results.png
  docs/Seminararbeit/Abbildungen/abb_live_results.png
"""
from __future__ import annotations
from pathlib import Path
import sys
import requests
import matplotlib.pyplot as plt

ROOT     = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / 'energy-arena-participate' / '.env'
RESULTS  = ROOT / 'results'
ABB      = ROOT / 'docs' / 'Seminararbeit' / 'Abbildungen'

API_BASE      = 'https://api.energy-arena.org'
CHALLENGE_ID  = 8
AREA          = 'DE_LU'
OWN_NAME      = 'Simon_Electricity'   # eigenes Teilnehmerkürzel
NAIVE_HINT    = 'naive'               # Teilstring zur Erkennung der Benchmark

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.22, 'figure.dpi': 130,
})
BLUE='#2563EB'; GRAY='#9CA3AF'; ORANGE='#EA580C'


def load_api_key() -> str:
    if not ENV_FILE.exists():
        sys.exit(f'ABBRUCH: {ENV_FILE} nicht gefunden.')
    for line in ENV_FILE.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line.startswith('ARENA_API_KEY') and '=' in line:
            return line.split('=', 1)[1].strip()
    sys.exit('ABBRUCH: ARENA_API_KEY nicht in .env gefunden.')


def fetch_leaderboard(api_key: str) -> list[dict]:
    url = f'{API_BASE}/api/v1/leaderboard'
    params = {'challenge_id': CHALLENGE_ID, 'area': AREA}
    try:
        resp = requests.get(url, headers={'X-API-Key': api_key}, params=params, timeout=30)
    except requests.RequestException as exc:
        sys.exit(f'ABBRUCH: Leaderboard-Request fehlgeschlagen: {exc}')
    if not resp.ok:
        sys.exit(f'ABBRUCH: HTTP {resp.status_code} - {resp.text.strip()[:200]}')
    data = resp.json()
    # Defensive: das eigentliche Ranking kann je nach Schema unter verschiedenen
    # Schlüsseln liegen. Erste Liste von Dicts gewinnt.
    if isinstance(data, list):
        return data
    for key in ('leaderboard', 'entries', 'rankings', 'results', 'data'):
        val = data.get(key) if isinstance(data, dict) else None
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val
    sys.exit(f'ABBRUCH: Unerwartetes Schema. Top-Level-Keys: '
             f'{list(data)[:10] if isinstance(data, dict) else type(data)}')


def main() -> None:
    rows = fetch_leaderboard(load_api_key())

    parsed = []   # (name, wis, is_benchmark)
    for e in rows:
        name    = e.get('participant') or e.get('name')
        metrics = e.get('metrics') or {}
        wis     = metrics.get('WIS', e.get('WIS'))
        if name is None or wis is None:
            continue
        try:
            parsed.append((str(name), float(wis), bool(e.get('is_benchmark'))))
        except (TypeError, ValueError):
            continue
    if not parsed:
        sys.exit('ABBRUCH: Keine (Name, WIS)-Paare im Leaderboard gefunden '
                 '(Schema pruefen — evtl. liegen noch keine Endwerte vor).')

    parsed.sort(key=lambda t: t[1])            # bester (niedrigster WIS) zuerst
    names  = [n for n, _, _ in parsed]
    scores = [w for _, w, _ in parsed]

    colors = []
    for n, _, is_bm in parsed:
        if n == OWN_NAME:                          colors.append(BLUE)
        elif is_bm or NAIVE_HINT in n.lower():     colors.append(ORANGE)
        else:                                      colors.append(GRAY)

    fig, ax = plt.subplots(figsize=(8.6, max(3.2, 0.5 * len(names))))
    ypos = range(len(names))
    ax.barh(list(ypos), scores, color=colors)
    ax.set_yticks(list(ypos)); ax.set_yticklabels(names)
    ax.invert_yaxis()                          # Platz 1 oben
    ax.set_xlabel('WIS (EUR/MWh) — niedriger ist besser')
    for y, w in zip(ypos, scores):
        ax.text(w, y, f' {w:.1f}', va='center', ha='left', fontsize=9)
    ax.set_title(f'Energy Arena Challenge {CHALLENGE_ID} ({AREA}) — Endstand')
    fig.tight_layout()

    RESULTS.mkdir(parents=True, exist_ok=True)
    ABB.mkdir(parents=True, exist_ok=True)
    out1 = RESULTS / 'fig_live_results.png'
    out2 = ABB / 'abb_live_results.png'
    fig.savefig(out1, bbox_inches='tight'); fig.savefig(out2, bbox_inches='tight')
    print(f'{len(names)} Teilnehmer geplottet.')
    if OWN_NAME in names:
        i = names.index(OWN_NAME)
        print(f'  {OWN_NAME}: Rang {i+1}/{len(names)}, WIS {scores[i]:.2f}')
    print(f'Gespeichert:\n  {out1}\n  {out2}')


if __name__ == '__main__':
    main()
