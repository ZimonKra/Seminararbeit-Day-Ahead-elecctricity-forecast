"""
QRA Model Integration fuer Energy Arena Challenge 8 (DE-LU).

Modell v2: reduzierte Features, Drift-Features, Recency-Weighting,
CQR nur fuer aeussere Quantile (q025/q975).

Nutzt transform_payload() — Starter-System setzt Timestamps, wir ersetzen nur values.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from datetime import date, datetime

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PROJECT_ROOT = HERE.parent

# Modellversion umschalten: "v2" oder "v3".
# v3 muss zuvor via notebooks/04_qra_v3.ipynb trainiert worden sein.
MODEL_VERSION = "v2"
MODELS_DIR = PROJECT_ROOT / f"models_{MODEL_VERSION}"
LIVE_DIR = PROJECT_ROOT / "data" / "processed" / "live"


def _load_quantile_models():
    with open(MODELS_DIR / "quantiles.json") as f:
        quantiles = json.load(f)
    models = {}
    for q in quantiles:
        path = MODELS_DIR / f"lgbm_quantile_q{int(q*1000):04d}.pkl"
        with open(path, "rb") as f:
            models[q] = pickle.load(f)
    return models, quantiles


def _load_feature_columns():
    with open(MODELS_DIR / "feature_columns.json") as f:
        return json.load(f)


def _load_cqr_corrections():
    path = MODELS_DIR / "cqr_corrections.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return {float(k): float(v) for k, v in json.load(f).items()}


def _load_scaler():
    with open(PROJECT_ROOT / "data" / "processed" / "scalers" / "target_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return float(scaler.center_[0]), float(scaler.scale_[0])


def _to_eur(y_scaled, center, scale):
    return np.asarray(y_scaled) * scale + center


def _load_live_features(target_date_str: str) -> pd.DataFrame:
    """Lade live-geholte Features aus daily_pipeline.py Output."""
    feature_file = LIVE_DIR / f"feature_row_{target_date_str}_scaled.csv"
    if not feature_file.exists():
        raise FileNotFoundError(f"Live features not found: {feature_file}")
    df = pd.read_csv(feature_file, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Berlin")
    return df.drop(columns=["target_da_price"], errors="ignore")


def transform_payload(
    payload: dict,
    *,
    target_date: date,
    target_start: datetime,
    challenge_id: str,
    area: str,
    entsoe_api_key: str,
    api_base: str,
    data_source: str,
    challenge_context,
    challenge_detail: dict,
    forecast_objective: str,
    tz_name: str,
) -> dict:
    """
    Ersetzt die forecast values im Payload mit QRA-Vorhersagen.
    Timestamps und Struktur kommen unveraendert vom Starter-System.
    """
    # Zieldatum bestimmen
    if target_start and hasattr(target_start, "strftime"):
        date_str = target_start.strftime("%Y-%m-%d")
    elif target_date:
        date_str = str(target_date)
    else:
        date_str = pd.Timestamp.now().strftime("%Y-%m-%d")

    print(f"[QRA] Generiere Vorhersage fuer {date_str}")

    try:
        models, quantiles = _load_quantile_models()
        feature_cols = _load_feature_columns()
        center, scale = _load_scaler()
        daily_features = _load_live_features(date_str)

        # Nur trainierte Features
        available = [c for c in feature_cols if c in daily_features.columns]
        missing = [c for c in feature_cols if c not in daily_features.columns]
        if missing:
            print(f"[QRA] WARNUNG: {len(missing)} Features fehlen, werden mit 0 gefuellt")
            for c in missing:
                daily_features[c] = 0.0
        daily_features = daily_features[feature_cols]

        # Vorhersagen fuer alle Quantile
        cqr = _load_cqr_corrections()
        Q_scaled = np.column_stack([models[q].predict(daily_features) for q in sorted(quantiles)])
        Q_eur = _to_eur(Q_scaled, center, scale)
        # CQR-Korrekturen in EUR anwenden (v2: nur q025/q975)
        for i, q in enumerate(sorted(quantiles)):
            Q_eur[:, i] += cqr.get(q, 0.0)
        Q_eur = np.sort(Q_eur, axis=1)

        print(f"[QRA] Modell-Output: {len(Q_eur)} Stunden x {len(quantiles)} Quantile")
        print(f"[QRA] Stunde 0: {[round(v, 2) for v in Q_eur[0]]}")

        # Auf Payload-Aufloesung bringen: 24h -> 96 (15-min) durch 4x Wiederholung
        n_slots = len(payload["values"])
        n_hours = len(Q_eur)
        if n_slots == n_hours:
            Q_payload = Q_eur
        elif n_slots % n_hours == 0:
            factor = n_slots // n_hours
            Q_payload = np.repeat(Q_eur, factor, axis=0)
            print(f"[QRA] Aufloesung: {n_hours}h -> {n_slots} Slots (jede Stunde {factor}x wiederholt)")
        else:
            raise ValueError(
                f"Payload-Slots ({n_slots}) sind kein Vielfaches der Modell-Stunden ({n_hours})"
            )

        # Ersetze NUR die values — Timestamps bleiben unveraendert vom Starter
        for i in range(len(Q_payload)):
            payload["values"][i] = [float(v) for v in Q_payload[i]]

    except Exception as e:
        print(f"[QRA] FEHLER: {e} — behalte Baseline-Werte", file=sys.stderr)

    return payload
