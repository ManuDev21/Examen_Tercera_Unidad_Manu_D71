import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_DATOS = os.path.join(BASE_DIR, "datos")
DIR_MODELOS = os.path.join(BASE_DIR, "modelos")
DIR_RESULTADOS = os.path.join(BASE_DIR, "resultados")

SEMILLA = 42
TOTAL_ENVIOS_DEFAULT = 1_000_000
EPOCAS_CNN_DEFAULT = 5
EJECUTAR_CNN_DEFAULT = True

VARIABLES = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes",
]

ETIQUETAS_VARIABLES = {
    "distancia_km": "Distancia (km)",
    "peso_kg": "Peso (kg)",
    "trafico": "Nivel de Tráfico (1-10)",
    "preparacion_horas": "Preparación (horas)",
    "paquetes": "Cantidad de Paquetes",
}

RUTA_CSV_DATOS = os.path.join(DIR_DATOS, "envios_logistica.csv")
RUTA_RF_MODELO = os.path.join(DIR_MODELOS, "random_forest.joblib")
RUTA_KMEANS_MODELO = os.path.join(DIR_MODELOS, "kmeans.joblib")
RUTA_ESCALADOR = os.path.join(DIR_MODELOS, "escalador.joblib")
RUTA_CNN_MODELO = os.path.join(DIR_MODELOS, "cnn_logistica.pth")

RUTA_IMG_CONFUSION = os.path.join(DIR_RESULTADOS, "matriz_confusion.png")
RUTA_CSV_IMPORTANCIA = os.path.join(DIR_RESULTADOS, "importancia_variables.csv")
RUTA_CSV_PERFIL = os.path.join(DIR_RESULTADOS, "perfil_clusters.csv")
RUTA_IMG_KMEANS = os.path.join(DIR_RESULTADOS, "segmentacion_kmeans.png")
RUTA_CSV_SEGMENTADOS = os.path.join(DIR_RESULTADOS, "envios_segmentados.csv")
RUTA_IMG_CNN = os.path.join(DIR_RESULTADOS, "prediccion_cnn.png")
RUTA_ESTADO_JSON = os.path.join(DIR_RESULTADOS, "estado_dashboard.json")


def asegurar_directorios():
    os.makedirs(DIR_DATOS, exist_ok=True)
    os.makedirs(DIR_MODELOS, exist_ok=True)
    os.makedirs(DIR_RESULTADOS, exist_ok=True)


def inicializar_semillas(semilla=SEMILLA):
    np.random.seed(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
    except ImportError:
        pass
