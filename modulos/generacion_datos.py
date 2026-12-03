import time
import numpy as np
import pandas as pd

from modulos.config import (
    RUTA_CSV_DATOS,
    SEMILLA,
    TOTAL_ENVIOS_DEFAULT,
    VARIABLES,
    asegurar_directorios,
    inicializar_semillas,
)


def calcular_puntuacion_riesgo(distancia_km, peso_kg, trafico, preparacion_horas, paquetes):
    puntuacion = (
        -3.8
        + 0.85 * (distancia_km / 100.0)
        + 0.32 * (trafico - 5.0)
        + 0.55 * (preparacion_horas - 2.0)
        + 0.08 * ((peso_kg - 20.0) / 5.0)
        + 0.18 * (paquetes - 2.0)
    )
    probabilidad = 1.0 / (1.0 + np.exp(-puntuacion))
    return puntuacion, probabilidad


def generar_datos(total_envios=TOTAL_ENVIOS_DEFAULT, guardar_csv=True, log_fn=None):
    inicio = time.time()
    asegurar_directorios()
    inicializar_semillas(SEMILLA)

    if log_fn:
        log_fn(f"[Act. 1] Generando {total_envios:,} registros sintéticos de envíos...")

    distancia_km = np.random.uniform(1, 1500, total_envios)
    peso_kg = np.random.uniform(0.1, 40, total_envios)
    trafico = np.random.randint(1, 11, total_envios)
    preparacion_horas = np.random.uniform(0.1, 12, total_envios)
    paquetes = np.random.randint(1, 21, total_envios)

    _, probabilidad = calcular_puntuacion_riesgo(
        distancia_km, peso_kg, trafico, preparacion_horas, paquetes
    )

    retraso = (np.random.random(total_envios) < probabilidad).astype(int)

    datos = pd.DataFrame({
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
        "retraso": retraso,
    })

    if guardar_csv:
        if log_fn:
            log_fn(f"[Act. 1] Guardando dataset en datos/envios_logistica.csv...")
        datos.to_csv(RUTA_CSV_DATOS, index=False)

    resumen = construir_resumen_datos(datos, probabilidad, time.time() - inicio)

    if log_fn:
        log_fn(
            f"[Act. 1] Completada en {resumen['tiempo_seg']}s — "
            f"Retrasados: {resumen['porcentaje_retraso']}% | A tiempo: {resumen['porcentaje_a_tiempo']}%"
        )

    return datos, resumen


def construir_resumen_datos(datos, probabilidad=None, tiempo_seg=0.0):
    total = int(len(datos))
    conteo = datos["retraso"].value_counts().to_dict()
    a_tiempo = int(conteo.get(0, 0))
    retrasados = int(conteo.get(1, 0))

    desc = datos.describe().round(3)
    estadisticas = {}
    for col in VARIABLES + ["retraso"]:
        estadisticas[col] = {
            "count": int(desc.loc["count", col]),
            "mean": float(desc.loc["mean", col]),
            "std": float(desc.loc["std", col]),
            "min": float(desc.loc["min", col]),
            "q25": float(desc.loc["25%", col]),
            "q50": float(desc.loc["50%", col]),
            "q75": float(desc.loc["75%", col]),
            "max": float(desc.loc["max", col]),
        }

    histogramas = {}
    bins_cfg = {
        "distancia_km": 15,
        "peso_kg": 15,
        "trafico": 10,
        "preparacion_horas": 12,
        "paquetes": 10,
    }
    for col, n_bins in bins_cfg.items():
        if col == "trafico":
            vc = datos[col].value_counts().sort_index()
            vc_ret = datos.groupby(col)["retraso"].mean().sort_index() * 100
            histogramas[col] = {
                "labels": [str(int(k)) for k in vc.index],
                "counts": [int(v) for v in vc.values],
                "delay_rate": [round(float(v), 2) for v in vc_ret.values],
            }
        else:
            counts, edges = np.histogram(datos[col].values, bins=n_bins)
            bin_idx = np.clip(np.digitize(datos[col].values, edges) - 1, 0, n_bins - 1)
            delay_rates = []
            retraso_arr = datos["retraso"].values
            for b in range(n_bins):
                mask = bin_idx == b
                delay_rates.append(round(float(retraso_arr[mask].mean() * 100), 2) if mask.any() else 0.0)
            labels = [f"{edges[i]:.0f}-{edges[i+1]:.0f}" for i in range(n_bins)]
            histogramas[col] = {
                "labels": labels,
                "counts": [int(c) for c in counts],
                "delay_rate": delay_rates,
            }

    corr = datos[VARIABLES + ["retraso"]].corr().round(3)
    correlacion = {
        "columns": list(corr.columns),
        "matrix": corr.values.tolist(),
    }

    sigmoide_z = np.linspace(-8, 12, 41)
    sigmoide_p = 1.0 / (1.0 + np.exp(-sigmoide_z))

    muestra_tabla = datos.head(12).copy()
    for col in ["distancia_km", "peso_kg", "preparacion_horas"]:
        muestra_tabla[col] = muestra_tabla[col].round(2)

    return {
        "total_registros": total,
        "a_tiempo": a_tiempo,
        "retrasados": retrasados,
        "porcentaje_a_tiempo": round(a_tiempo / total * 100, 2) if total else 0.0,
        "porcentaje_retraso": round(retrasados / total * 100, 2) if total else 0.0,
        "valores_nulos": int(datos.isnull().sum().sum()),
        "columnas": list(datos.columns),
        "estadisticas": estadisticas,
        "histogramas": histogramas,
        "correlacion": correlacion,
        "curva_sigmoide": {
            "z": [round(float(v), 2) for v in sigmoide_z],
            "prob": [round(float(v), 4) for v in sigmoide_p],
        },
        "muestra": muestra_tabla.to_dict(orient="records"),
        "tiempo_seg": round(tiempo_seg, 2),
    }
