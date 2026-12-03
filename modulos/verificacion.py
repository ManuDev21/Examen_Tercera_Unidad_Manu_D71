import os
from datetime import datetime

from modulos.config import (
    RUTA_CNN_MODELO,
    RUTA_CSV_DATOS,
    RUTA_CSV_IMPORTANCIA,
    RUTA_CSV_PERFIL,
    RUTA_CSV_SEGMENTADOS,
    RUTA_ESCALADOR,
    RUTA_IMG_CNN,
    RUTA_IMG_CONFUSION,
    RUTA_IMG_KMEANS,
    RUTA_KMEANS_MODELO,
    RUTA_RF_MODELO,
)


def _info_archivo(ruta, descripcion, categoria):
    existe = os.path.exists(ruta)
    tamano_kb = round(os.path.getsize(ruta) / 1024.0, 2) if existe else 0.0
    modificado = (
        datetime.fromtimestamp(os.path.getmtime(ruta)).strftime("%Y-%m-%d %H:%M:%S")
        if existe
        else None
    )
    return {
        "nombre": os.path.basename(ruta),
        "ruta_relativa": f"{categoria}/{os.path.basename(ruta)}",
        "categoria": categoria,
        "descripcion": descripcion,
        "existe": existe,
        "tamano_kb": tamano_kb,
        "modificado": modificado,
    }


def verificar_sistema(datos, total_esperado, cnn_ejecutada=True, log_fn=None):
    if log_fn:
        log_fn("[Act. 5] Ejecutando verificaciones e integridad del sistema...")

    total_registros = int(len(datos))
    nulos = int(datos.isnull().sum().sum())
    n_clusters = int(datos["cluster"].nunique()) if "cluster" in datos.columns else 0
    retraso_valido = bool(datos["retraso"].isin([0, 1]).all())

    pruebas = [
        {
            "id": "assert_total",
            "nombre": "Cantidad exacta de registros",
            "expresion": f"len(datos) == {total_esperado:,}",
            "valor_obtenido": f"{total_registros:,} registros",
            "ok": total_registros == total_esperado,
        },
        {
            "id": "assert_nulos",
            "nombre": "Ausencia de valores nulos",
            "expresion": "datos.isnull().sum().sum() == 0",
            "valor_obtenido": f"{nulos} nulos",
            "ok": nulos == 0,
        },
        {
            "id": "assert_clusters",
            "nombre": "Segmentación en 3 clusters",
            "expresion": 'datos["cluster"].nunique() == 3',
            "valor_obtenido": f"{n_clusters} clusters",
            "ok": n_clusters == 3,
        },
        {
            "id": "assert_retraso",
            "nombre": "Variable objetivo binaria {0, 1}",
            "expresion": 'datos["retraso"].isin([0, 1]).all()',
            "valor_obtenido": "Solo 0 y 1" if retraso_valido else "Valores inválidos",
            "ok": retraso_valido,
        },
    ]

    # Ejecutar asserts reales tal como solicita p28examenunidad3.py
    assert total_registros == total_esperado
    assert nulos == 0
    assert n_clusters == 3
    assert retraso_valido

    artefactos = [
        _info_archivo(RUTA_CSV_DATOS, "Dataset sintético de envíos (Actividad 1)", "datos"),
        _info_archivo(RUTA_RF_MODELO, "Modelo Random Forest serializado (Actividad 2)", "modelos"),
        _info_archivo(RUTA_KMEANS_MODELO, "Modelo K-Means serializado (Actividad 3)", "modelos"),
        _info_archivo(RUTA_ESCALADOR, "Escalador StandardScaler (Actividad 3)", "modelos"),
        _info_archivo(RUTA_CNN_MODELO, "Pesos PyTorch RedCNN (Actividad 4)", "modelos"),
        _info_archivo(RUTA_IMG_CONFUSION, "Gráfica Matriz de Confusión (Matplotlib)", "resultados"),
        _info_archivo(RUTA_CSV_IMPORTANCIA, "Tabla Importancia de Variables", "resultados"),
        _info_archivo(RUTA_CSV_PERFIL, "Tabla Perfiles de Clusters", "resultados"),
        _info_archivo(RUTA_IMG_KMEANS, "Gráfica Dispersión K-Means (Matplotlib)", "resultados"),
        _info_archivo(RUTA_CSV_SEGMENTADOS, "Envíos completos con etiqueta de cluster", "resultados"),
        _info_archivo(RUTA_IMG_CNN, "Predicción individual CNN sobre MNIST", "resultados"),
    ]

    todas_ok = all(p["ok"] for p in pruebas)
    if log_fn:
        log_fn("[Act. 5] TODAS LAS VALIDACIONES FUERON CORRECTAS. PROYECTO FINALIZADO.")

    return {
        "todas_ok": todas_ok,
        "total_registros": total_registros,
        "columnas": list(datos.columns),
        "valores_nulos": nulos,
        "cantidad_clusters": n_clusters,
        "cnn_ejecutada": cnn_ejecutada,
        "pruebas": pruebas,
        "artefactos": artefactos,
        "verificado_en": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
