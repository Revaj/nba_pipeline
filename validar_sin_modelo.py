import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow

from pipeline_nba import GENERACIONES, JEFE_FINAL, OUT_DIR, cargar_datos

# 1. Cargar datos (mismo muestreo que el pipeline)
datasets = {gen: cargar_datos(years, sample_frac=0.10) for gen, years in GENERACIONES.items()}
datasets["jefe_final_2025"] = cargar_datos(JEFE_FINAL, sample_frac=0.20)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# --- Panel 1: FG% por distancia (bins de 2 pies, 0 a 30 pies) ---
bins = np.arange(0, 32, 2)
centros = bins[:-1] + 1

for nombre, df in datasets.items():
    sub = df[df["SHOT_DISTANCE"] <= 30].copy()
    sub["DIST_BIN"] = pd.cut(sub["SHOT_DISTANCE"], bins=bins, right=False)
    stats = sub.groupby("DIST_BIN", observed=False)["SHOT_MADE"].agg(["mean", "count"])
    # Ocultar bins con muy pocos tiros para evitar ruido
    vals = stats["mean"].where(stats["count"] >= 30)
    axes[0].plot(centros, vals.values, marker="o", linewidth=2, label=nombre)

axes[0].set_title("Validación sin modelo: FG% por distancia (bins de 2 pies)")
axes[0].set_xlabel("Distancia al aro (pies)")
axes[0].set_ylabel("Tasa real de acierto (FG%)")
axes[0].set_ylim(0.25, 0.75)
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend()

# --- Panel 2: FG% por familia de tiro ---
orden_familias = ["Dunk", "Layup", "Tip", "Hook", "Jump", "Other"]
fg_familia = pd.DataFrame({
    nombre: df.groupby("ACTION_FAMILY")["SHOT_MADE"].mean()
    for nombre, df in datasets.items()
}).reindex(orden_familias)

fg_familia.plot(kind="bar", ax=axes[1])
axes[1].set_title("Validación sin modelo: FG% por familia de tiro")
axes[1].set_xlabel("ACTION_FAMILY")
axes[1].set_ylabel("Tasa real de acierto (FG%)")
axes[1].set_ylim(0.25, 0.95)
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
ruta = OUT_DIR / "validacion_empirica_fg.png"
plt.savefig(ruta, dpi=150)
plt.close()

with mlflow.start_run(run_name="validacion_empirica_sin_modelo"):
    mlflow.log_artifact(str(ruta))

print(f"Gráfica guardada en: {ruta}")