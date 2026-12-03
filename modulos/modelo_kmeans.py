import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from modulos.config import (
    RUTA_CSV_PERFIL,
    RUTA_CSV_SEGMENTADOS,
    RUTA_ESCALADOR,
    RUTA_IMG_KMEANS,
    RUTA_KMEANS_MODELO,
    SEMILLA,
    VARIABLES,
    asegurar_directorios,
)


def etiquetar_clusters(perfil_df):
    """Genera nombres de negocio descriptivos segun el perfil promedio de cada cluster."""
    orden_riesgo = perfil_df["porcentaje_retrasos"].sort_values().index.tolist()
    nombres_base = [
        ("Riesgo Bajo / Operación Fluida", "#10b981"),
        ("Riesgo Moderado / Ruta Estándar", "#f59e0b"),
        ("Riesgo Alto / Zona Crítica", "#ef4444"),
    ]
    etiquetas = {}
    for pos, cluster_id in enumerate(orden_riesgo):
        nombre, color = nombres_base[min(pos, len(nombres_base) - 1)]
        etiquetas[int(cluster_id)] = {"nombre": nombre, "color": color}
    return etiquetas


def entrenar_kmeans(datos, guardar_csv=True, log_fn=None):
    inicio = time.time()
    asegurar_directorios()

    if log_fn:
        log_fn("[Act. 3] Estandarizando variables con StandardScaler...")

    X_kmeans = datos[VARIABLES]
    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(X_kmeans)

    if log_fn:
        log_fn("[Act. 3] Entrenando modelo K-Means (k=3, n_init=10)...")

    modelo_kmeans = KMeans(n_clusters=3, random_state=SEMILLA, n_init=10)
    clusters = modelo_kmeans.fit_predict(X_escalado)
    datos["cluster"] = clusters

    conteo = datos["cluster"].value_counts().sort_index()
    perfil = datos.groupby("cluster")[VARIABLES + ["retraso"]].mean()
    perfil["porcentaje_retrasos"] = datos.groupby("cluster")["retraso"].mean() * 100
    perfil.to_csv(RUTA_CSV_PERFIL)

    etiquetas = etiquetar_clusters(perfil)

    # Grafica oficial de dispersion
    n_muestra_png = min(15000, len(datos))
    muestra_png = datos.sample(n_muestra_png, random_state=SEMILLA)

    plt.figure(figsize=(9, 6))
    colores_png = [etiquetas[int(c)]["color"] for c in muestra_png["cluster"]]
    plt.scatter(
        muestra_png["distancia_km"],
        muestra_png["peso_kg"],
        c=colores_png,
        alpha=0.45,
        s=12,
    )
    plt.xlabel("Distancia (km)")
    plt.ylabel("Peso (kg)")
    plt.title("Segmentación de envíos - K-Means (k=3)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RUTA_IMG_KMEANS, dpi=120)
    plt.close()

    # Proyeccion PCA 2D sobre muestra de 1500 puntos para grafica interactiva
    if log_fn:
        log_fn("[Act. 3] Calculando proyección PCA 2D y curva del Método del Codo...")

    rng = np.random.default_rng(SEMILLA)
    n_muestra_web = min(1500, len(datos))
    idx_web = rng.choice(len(datos), size=n_muestra_web, replace=False)

    pca = PCA(n_components=2, random_state=SEMILLA)
    coords_pca = pca.fit_transform(X_escalado[idx_web])
    centroides_pca = pca.transform(modelo_kmeans.cluster_centers_)

    muestra_web_df = datos.iloc[idx_web]
    puntos_web = []
    for pos, (_, row) in enumerate(muestra_web_df.iterrows()):
        puntos_web.append({
            "distancia_km": round(float(row["distancia_km"]), 1),
            "peso_kg": round(float(row["peso_kg"]), 2),
            "trafico": int(row["trafico"]),
            "preparacion_horas": round(float(row["preparacion_horas"]), 2),
            "paquetes": int(row["paquetes"]),
            "retraso": int(row["retraso"]),
            "cluster": int(row["cluster"]),
            "pc1": round(float(coords_pca[pos, 0]), 3),
            "pc2": round(float(coords_pca[pos, 1]), 3),
        })

    # Metodo del Codo (muestra de hasta 25,000 para rapidez)
    n_codo = min(25000, len(datos))
    idx_codo = rng.choice(len(datos), size=n_codo, replace=False)
    X_codo = X_escalado[idx_codo]
    codo_k = []
    codo_inercia = []
    for k in range(1, 7):
        km_tmp = KMeans(n_clusters=k, random_state=SEMILLA, n_init=5)
        km_tmp.fit(X_codo)
        codo_k.append(k)
        codo_inercia.append(round(float(km_tmp.inertia_), 1))

    # Guardar modelos y CSV segmentado
    joblib.dump(modelo_kmeans, RUTA_KMEANS_MODELO)
    joblib.dump(escalador, RUTA_ESCALADOR)

    if guardar_csv:
        if log_fn:
            log_fn("[Act. 3] Guardando envíos segmentados en resultados/envios_segmentados.csv...")
        datos.to_csv(RUTA_CSV_SEGMENTADOS, index=False)

    # Construir perfiles normalizados (0-100) para grafico Radar
    centroides_orig = escalador.inverse_transform(modelo_kmeans.cluster_centers_)
    rangos = {
        "distancia_km": (1.0, 1500.0),
        "peso_kg": (0.1, 40.0),
        "trafico": (1.0, 10.0),
        "preparacion_horas": (0.1, 12.0),
        "paquetes": (1.0, 20.0),
    }

    perfiles_lista = []
    for cid in sorted(perfil.index.tolist()):
        cid_int = int(cid)
        row = perfil.loc[cid]
        radar_vals = []
        for col in VARIABLES:
            vmin, vmax = rangos[col]
            norm = (float(row[col]) - vmin) / (vmax - vmin) * 100.0
            radar_vals.append(round(max(0.0, min(100.0, norm)), 1))

        perfiles_lista.append({
            "cluster": cid_int,
            "nombre": etiquetas[cid_int]["nombre"],
            "color": etiquetas[cid_int]["color"],
            "cantidad": int(conteo.get(cid, 0)),
            "porcentaje_total": round(int(conteo.get(cid, 0)) / len(datos) * 100.0, 2),
            "distancia_km": round(float(row["distancia_km"]), 2),
            "peso_kg": round(float(row["peso_kg"]), 2),
            "trafico": round(float(row["trafico"]), 2),
            "preparacion_horas": round(float(row["preparacion_horas"]), 2),
            "paquetes": round(float(row["paquetes"]), 2),
            "porcentaje_retrasos": round(float(row["porcentaje_retrasos"]), 2),
            "radar": radar_vals,
            "centroide_orig": {
                VARIABLES[i]: round(float(centroides_orig[cid_int, i]), 2)
                for i in range(len(VARIABLES))
            },
            "centroide_pca": {
                "pc1": round(float(centroides_pca[cid_int, 0]), 3),
                "pc2": round(float(centroides_pca[cid_int, 1]), 3),
            },
        })

    tiempo_seg = round(time.time() - inicio, 2)
    if log_fn:
        log_fn(
            f"[Act. 3] K-Means completado en {tiempo_seg}s — "
            f"Inercia: {modelo_kmeans.inertia_:,.1f} | Varianza PCA 2D: {sum(pca.explained_variance_ratio_)*100:.1f}%"
        )

    resumen = {
        "n_clusters": 3,
        "inercia": round(float(modelo_kmeans.inertia_), 2),
        "pca_varianza": [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_],
        "perfiles": perfiles_lista,
        "codo": {"k": codo_k, "inercia": codo_inercia},
        "muestra_puntos": puntos_web,
        "tiempo_seg": tiempo_seg,
    }

    return modelo_kmeans, escalador, resumen
