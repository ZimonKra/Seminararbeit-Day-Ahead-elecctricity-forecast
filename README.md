# Probabilistische Day-Ahead-Strompreisprognose DE-LU

**Simon Krakowski · Matrikelnr. 2523313** · B.Sc. Wirtschaftsingenieurwesen, KIT · Seminar
Energiewirtschaft (Modul EW1), SS 2026. Die zugehörige Seminararbeit wird separat abgegeben.

Vollständige ML-Pipeline für die probabilistische Day-Ahead-Preisprognose (DE-LU): LightGBM-
Quantilregression (5 Quantile, q0,025–q0,975) mit selektiver, asymmetrischer konformer Kalibrierung.
Live betrieben in der Energy Arena Challenge (07.06.–07.07.2026, Platz 4). Ausschließlich offene
Datenquellen: SMARD, ENTSO-E, Open-Meteo, Yahoo Finance. Alle WIS-Auswertungen laufen auf der
15-Minuten-Plattformbasis der Energy Arena (`src/eval15.py`).

## Projektstruktur

```
EW1 Modular/
├── README.md
├── run_qra.bat / submit_qra.bat   Täglicher Live-Lauf: Daten-Fetch + Forecast + Submission
├── data/
│   ├── raw/                   Rohdaten aller Quellen (inkl. 15-min-Preise SMARD)
│   └── processed/             Trainingsdatensatz (30 646 h × 132 Features), Scaler, Live-Frames
├── models/                    v1: 109 EPF-Kandidaten-Features + globale CQR
├── models_v2/                 v2 (FINAL, live): 45 Features + selektive asymmetrische CQR
├── models_v3/                 v3: v2 + 3 Volatilitätsmerkmale (verworfen)
├── models_v4/                 v4: 24 stundenspezifische Modelle (verworfen, Underfitting)
├── src/                       Pipeline- und Auswertungs-Skripte (siehe unten)
├── results/                   Kennzahlen als CSV/JSON + Grafiken
├── notebooks/                 Explorative Analysen (Entwicklungshistorie)
├── logs/                      Logs des Live-Betriebs während der Challenge
├── deploy/                    VM-Deployment (systemd-Timer, Setup-Skripte)
└── energy-arena-participate/  Teilnahme-Kit der Energy-Arena-Plattform
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas numpy scikit-learn lightgbm shap quantile-forest scipy matplotlib `
            requests entsoe-py yfinance holidays
```

API-Keys in einer Datei `.env` im Projekt-Root hinterlegen (nur für Daten-Fetch und Submission
nötig — alle historischen Rohdaten liegen bereits in `data/`):

```
ENTSOE_API_KEY=...   # kostenlos: transparency.entsoe.eu -> Web API Security Token
ARENA_API_KEY=...    # Energy Arena (nur für Submissions)
```

## Mit dem Projekt arbeiten

### Daten aktualisieren und Trainingsdatensatz bauen

```powershell
python src\fetch_smard.py        # DA-Preis, Last, Residuallast (SMARD)
python src\fetch_history.py      # ENTSO-E Last-/Wind-/Solar-Prognosen (braucht ENTSOE_API_KEY)
python src\fetch_openmeteo.py    # Wetter, 12 Stationen
python src\fetch_gas_price.py    # TTF-Gas + EUA-CO2 (Yahoo Finance)
python src\build_training_set.py --keep-scalers
```

**Wichtig:** `--keep-scalers` verwenden, sonst werden die Scaler neu gefittet und die
gespeicherten v2-Modelle passen nicht mehr zu den skalierten Eingängen.

### Täglicher Live-Forecast (wie im Wettbewerb)

```powershell
python src\daily_pipeline.py     # baut den Feature-Frame für D+1 und erzeugt den Forecast
run_qra.bat                      # kompletter Tageslauf inkl. Submission (Wrapper um submit_qra.bat)
```

Auf der VM lief derselbe Ablauf per systemd-Timer (`deploy/ew1-submission.timer`, 11:10 CET);
Einrichtung siehe `deploy/setup_vm.sh`.

### Auswertungen reproduzieren (alle auf 15-min-Plattformbasis)

| Skript | Erzeugt |
|---|---|
| `src\pipeline_waterfall.py` | Architekturvergleich (109 Features, 4 Familien) + Pipeline-Wasserfall (roh → SHAP → symm. CQR → asymm. CQR) + DM-Test 109 vs. 45 |
| `src\recompute_15min_tables.py` | Holdout-Kennzahlen v1–v4 + Naive, Regime-Split, Coverage-Verfall |
| `src\nb12_clean_rerun.py` | Ablation der 8 Erweiterungen (EMOS, Rolling CQR, Ensembles, …) |
| `src\backtest_calibration_last30.py` | Live-Backtest auf dem Challenge-Fenster inkl. Rekalibrierungs-Varianten |
| `src\extra_findings.py` | Diebold-Mariano-Tests, Drift-Ablation |
| `src\make_paper_figures_clean.py`, `src\make_waterfall_figure.py`, `src\make_presentation_*.py` | Abbildungen (Ausgabe nach `docs/`, wird bei Bedarf neu angelegt) |

Ergebnisse landen in `results/` (CSV/JSON/PNG). Kernstück ist `src\eval15.py`: gemeinsames
15-min-Scoring mit der identischen WIS-Formel der Plattform (stündliche Quantile werden als
Treppenfunktion gegen die realisierten Viertelstundenpreise bewertet); 15-min-Preise werden bei
Bedarf automatisch von SMARD geladen und in `data/raw/` gecacht.

## Kernergebnisse (15-min-Plattformbasis)

- Holdout (30.01.–30.04.2026): v2 **WIS 12,24** (Cov95 85,7 %), −60 % ggü. D-1-Naive (30,77)
- Challenge-Fenster (07.06.–07.07.2026): Backtest 16,2; offizieller Score **17,5** (16,5 ohne
  3 Ausfalltage); Plattform-Naive 24,3 → **28 % darunter**; **Platz 4**
- Pipeline: SHAP-Reduktion 109→45 hält den WIS (DM p > 0,8); Kalibrierung senkt ihn 12,54→12,24
  und hebt Cov95 78→86 %

## Hinweise zum abgegebenen Archiv

Aus Platzgründen (< 20 MB) enthält das Archiv keine Artefakte, die sich vollständig aus dem
Enthaltenen regenerieren lassen:

| Nicht enthalten | Regenerieren mit |
|---|---|
| `data/processed/training_set*.csv` (106 MB) | `python src\build_training_set.py --keep-scalers` (Rohdaten + Scaler liegen bei) |
| `models_v4/` (81 MB, verworfene stundenweise Variante) | Trainingscode in `notebooks/06_qra_hourly.ipynb`; Kennzahlen dokumentiert in `results/holdout_variants_15min.csv` |
| PNG-Grafiken in `results/` | jeweiliges Auswertungs-Skript (Tabelle oben); CSV/JSON-Kennzahlen liegen bei |
| Notebook-Outputs | Notebooks neu ausführen (Code vollständig enthalten) |

Keine `.env` mit echten API-Keys weitergeben; `.venv/`, `.git/` und `.env` sind über `.gitignore`
ausgeschlossen.
