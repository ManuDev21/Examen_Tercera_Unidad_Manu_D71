import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from modulos.config import (
    DIR_RESULTADOS,
    EJECUTAR_CNN_DEFAULT,
    EPOCAS_CNN_DEFAULT,
    RUTA_ESCALADOR,
    RUTA_KMEANS_MODELO,
    RUTA_RF_MODELO,
    TOTAL_ENVIOS_DEFAULT,
    VARIABLES,
    asegurar_directorios,
)
from modulos.generacion_datos import calcular_puntuacion_riesgo
from modulos.modelo_cnn import cargar_modelo_cnn, predecir_digito_con_mapas
from modulos.pipeline import GestorPipeline

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
asegurar_directorios()

gestor = GestorPipeline()

_cache_modelos = {
    "rf": None,
    "kmeans": None,
    "escalador": None,
    "cnn": None,
    "ultima_carga": None,
}


def _refrescar_cache_modelos():
    marca = gestor.estado.get("meta", {}).get("ultima_ejecucion")
    if _cache_modelos["ultima_carga"] == marca and _cache_modelos["rf"] is not None:
        return

    _cache_modelos["rf"] = joblib.load(RUTA_RF_MODELO) if os.path.exists(RUTA_RF_MODELO) else None
    _cache_modelos["kmeans"] = joblib.load(RUTA_KMEANS_MODELO) if os.path.exists(RUTA_KMEANS_MODELO) else None
    _cache_modelos["escalador"] = joblib.load(RUTA_ESCALADOR) if os.path.exists(RUTA_ESCALADOR) else None
    _cache_modelos["cnn"] = cargar_modelo_cnn()
    _cache_modelos["ultima_carga"] = marca


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/estado")
def api_estado():
    return jsonify({
        "estado": gestor.estado,
        "progreso": gestor.obtener_progreso(),
    })


@app.route("/api/progreso")
def api_progreso():
    return jsonify(gestor.obtener_progreso())


@app.route("/api/ejecutar", methods=["POST"])
def api_ejecutar():
    payload = request.get_json(silent=True) or {}
    total_envios = int(payload.get("total_envios", TOTAL_ENVIOS_DEFAULT))
    total_envios = max(10_000, min(1_000_000, total_envios))
    ejecutar_cnn = bool(payload.get("ejecutar_cnn", EJECUTAR_CNN_DEFAULT))
    epocas_cnn = int(payload.get("epocas_cnn", EPOCAS_CNN_DEFAULT))
    epocas_cnn = max(1, min(10, epocas_cnn))

    iniciado = gestor.lanzar_en_segundo_plano(
        total_envios=total_envios,
        ejecutar_cnn=ejecutar_cnn,
        epocas_cnn=epocas_cnn,
    )
    if not iniciado:
        return jsonify({"ok": False, "mensaje": "Ya existe una ejecución en curso."}), 409

    return jsonify({
        "ok": True,
        "mensaje": "Pipeline iniciado en segundo plano.",
        "parametros": {
            "total_envios": total_envios,
            "ejecutar_cnn": ejecutar_cnn,
            "epocas_cnn": epocas_cnn,
        },
    })


@app.route("/api/predecir_envio", methods=["POST"])
def api_predecir_envio():
    _refrescar_cache_modelos()
    if _cache_modelos["rf"] is None or _cache_modelos["kmeans"] is None:
        return jsonify({"ok": False, "error": "Los modelos aún no han sido entrenados."}), 400

    data = request.get_json(silent=True) or {}
    distancia_km = float(data.get("distancia_km", 500))
    peso_kg = float(data.get("peso_kg", 15))
    trafico = int(data.get("trafico", 5))
    preparacion_horas = float(data.get("preparacion_horas", 4))
    paquetes = int(data.get("paquetes", 6))

    df_entrada = pd.DataFrame([{
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
    }])[VARIABLES]

    rf = _cache_modelos["rf"]
    km = _cache_modelos["kmeans"]
    esc = _cache_modelos["escalador"]

    pred_rf = int(rf.predict(df_entrada)[0])
    prob_rf = float(rf.predict_proba(df_entrada)[0][1])

    # Votos individuales de los 100 arboles del bosque
    x_np = df_entrada.values
    votos_retraso = int(sum(int(est.predict(x_np)[0]) for est in rf.estimators_))
    votos_a_tiempo = int(len(rf.estimators_) - votos_retraso)

    # Cluster K-Means
    x_esc = esc.transform(df_entrada)
    cluster_id = int(km.predict(x_esc)[0])

    perfil_cluster = None
    for p in gestor.estado.get("kmeans", {}).get("perfiles", []):
        if p["cluster"] == cluster_id:
            perfil_cluster = p
            break

    # Formula teorica de riesgo y desglose de contribuciones
    puntuacion, prob_teorica = calcular_puntuacion_riesgo(
        distancia_km, peso_kg, trafico, preparacion_horas, paquetes
    )
    contribuciones = [
        {"variable": "Intercepto base", "valor": -3.8},
        {"variable": "Distancia (km)", "valor": round(0.85 * (distancia_km / 100.0), 3)},
        {"variable": "Tráfico (1-10)", "valor": round(0.32 * (trafico - 5.0), 3)},
        {"variable": "Preparación (hrs)", "valor": round(0.55 * (preparacion_horas - 2.0), 3)},
        {"variable": "Peso (kg)", "valor": round(0.08 * ((peso_kg - 20.0) / 5.0), 3)},
        {"variable": "Paquetes", "valor": round(0.18 * (paquetes - 2.0), 3)},
    ]

    return jsonify({
        "ok": True,
        "prediccion_rf": pred_rf,
        "etiqueta_rf": "Retrasado" if pred_rf == 1 else "A tiempo",
        "probabilidad_rf": round(prob_rf * 100, 2),
        "votos_arboles": {
            "total": len(rf.estimators_),
            "retraso": votos_retraso,
            "a_tiempo": votos_a_tiempo,
        },
        "puntuacion_teorica": round(float(puntuacion), 3),
        "probabilidad_teorica": round(float(prob_teorica) * 100, 2),
        "contribuciones": contribuciones,
        "cluster": {
            "id": cluster_id,
            "nombre": perfil_cluster["nombre"] if perfil_cluster else f"Cluster {cluster_id}",
            "color": perfil_cluster["color"] if perfil_cluster else "#6366f1",
            "porcentaje_retrasos": perfil_cluster["porcentaje_retrasos"] if perfil_cluster else 0,
        },
    })


@app.route("/api/predecir_digito", methods=["POST"])
def api_predecir_digito():
    _refrescar_cache_modelos()
    cnn = _cache_modelos["cnn"]
    if cnn is None:
        return jsonify({"ok": False, "error": "La red CNN aún no está entrenada."}), 400

    data = request.get_json(silent=True) or {}
    pixeles = data.get("pixeles")
    if not pixeles or len(pixeles) != 28:
        return jsonify({"ok": False, "error": "Se requiere una matriz 28x28 de píxeles."}), 400

    resultado = predecir_digito_con_mapas(cnn, pixeles)
    return jsonify({"ok": True, **resultado})


@app.route("/resultados/<path:filename>")
def servir_resultados(filename):
    resp = send_from_directory(DIR_RESULTADOS, filename)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
