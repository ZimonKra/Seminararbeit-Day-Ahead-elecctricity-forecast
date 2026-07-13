"""
Plottet die echten SMARD-DA-Preise nachts (00-06) fuer alle Maitage 2026
um zu zeigen ob die Realitaet stabil ist (Vergleich zu unseren Vorhersagen).
"""
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# SMARD direkt fetchen (DA-Preis DE-LU)
SMARD_BASE = "https://www.smard.de/app/chart_data/4169/DE-LU"
idx_url = f"{SMARD_BASE}/index_hour.json"
ts_list = requests.get(idx_url, timeout=30).json()["timestamps"]

# Letzte 8 Wochen-Chunks (~56 Tage = April + Mai)
rows = []
for ts_ms in ts_list[-8:]:
    url = f"{SMARD_BASE}/4169_DE-LU_hour_{ts_ms}.json"
    series = requests.get(url, timeout=30).json().get("series", [])
    rows.extend([[t, v] for t, v in series if v is not None])

df = pd.DataFrame(rows, columns=["ts_ms", "price"])
df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.tz_convert("Europe/Berlin")
df = df.set_index("timestamp")[["price"]].sort_index()
df = df[~df.index.duplicated(keep="first")]

# Nur Mai 2026
mai = df[(df.index.year == 2026) & (df.index.month == 5)]
print(f"Mai-2026 Preise: {len(mai)} Stunden, {mai.index[0].date()} -- {mai.index[-1].date()}")

# Pro Tag Nachtwerte (00-06)
mai["date"] = mai.index.date
mai["hour"] = mai.index.hour

night = mai[mai["hour"] <= 6].copy()
day_pivot = night.pivot_table(index="hour", columns="date", values="price")

# Plot 1: Alle Tage als duenne Linien + Median
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

ax = axes[0]
for col in day_pivot.columns:
    ax.plot(day_pivot.index, day_pivot[col], alpha=0.4, lw=1, label=str(col))
median_line = day_pivot.median(axis=1)
ax.plot(day_pivot.index, median_line, "k-", lw=2.5, label="Median")
ax.fill_between(day_pivot.index,
                day_pivot.quantile(0.25, axis=1),
                day_pivot.quantile(0.75, axis=1),
                alpha=0.2, color="black", label="IQR")
ax.set_xlabel("Stunde (Nacht)")
ax.set_ylabel("DA-Preis [EUR/MWh]")
ax.set_title(f"Nachtpreise pro Tag im Mai 2026  (n={len(day_pivot.columns)} Tage)")
ax.set_xticks(range(0, 7))
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=8, ncol=2)

# Plot 2: Std-Dev pro Stunde (zeigt: ist Stunde X stabil oder volatil?)
ax = axes[1]
hour_std_night = mai.groupby("hour")["price"].std()
colors = ["steelblue" if h <= 6 else "lightgray" for h in range(24)]
ax.bar(range(24), hour_std_night.values, color=colors)
ax.set_xlabel("Stunde des Tages")
ax.set_ylabel("Std-Abweichung Mai 2026 [EUR/MWh]")
ax.set_title("Volatilitaet pro Stunde (blau=Nacht, grau=Tag)")
ax.set_xticks(range(0, 24, 2))
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
out = RESULTS / "night_prices_may2026.png"
plt.savefig(out, dpi=110)
print(f"\nPlot gespeichert: {out}")
plt.show()

# Zahlen ausgeben
print("\n=== Std-Abweichung pro Stunde (alle Mai-Tage) ===")
for h in range(24):
    print(f"  {h:02d}:00  std={hour_std_night[h]:>6.2f} EUR/MWh   "
          f"mean={mai[mai.hour==h]['price'].mean():>6.2f}")

print("\n=== Stunde-zu-Stunde-Aenderung (innerhalb derselben Nacht) ===")
# Mediane Aenderung von Stunde h zu Stunde h+1 in den Nachtstunden
diffs = []
for date, day_df in mai.groupby("date"):
    night_d = day_df[day_df.hour <= 6].sort_values("hour")
    if len(night_d) == 7:
        diff = night_d["price"].diff().abs().mean()
        diffs.append(diff)
print(f"  Mediane absolute Stunde-zu-Stunde-Aenderung: {np.median(diffs):.2f} EUR/MWh")
print(f"  Mittlere absolute Stunde-zu-Stunde-Aenderung: {np.mean(diffs):.2f} EUR/MWh")
