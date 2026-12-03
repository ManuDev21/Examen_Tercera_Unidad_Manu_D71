import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from modulos.config import (
    RUTA_CSV_IMPORTANCIA,
    RUTA_IMG_CONFUSION,
    RUTA_RF_MODELO,
    SEMILLA,
    VARIABLES,
    asegurar_directorios,
)


def extraer_arbol_muestra(modelo_rf, max_depth=3):
    """Extrae la estructura de los primeros niveles del arbol 0 para visualizacion."""
    tree = modelo_rf.estimators_[0].tree_

    def construir_nodo(node_id, depth):
        value = tree.value[node_id][0]
        total = float(value.sum())
        prob_retraso = round(float(value[1] / total) * 100, 1) if total > 0 else 0.0
        pred_clase = int(np.argmax(value))
        es_hoja = tree.children_left[node_id] == tree.children_right[node_id] or depth >= max_depth

        nodo = {
            "id": int(node_id),
            "samples": int(tree.n_node_samples[node_id]),
            "prob_retraso": prob_retraso,
            "pred": "Retrasado" if pred_clase == 1 else "A tiempo",
            "es_hoja": bool(es_hoja),
        }
        if not es_hoja:
            feat_idx = int(tree.feature[node_id])
            nodo["feature"] = VARIABLES[feat_idx]
            nodo["threshold"] = round(float(tree.threshold[node_id]), 2)
            nodo["left"] = construir_nodo(int(tree.children_left[node_id]), depth + 1)
            nodo["right"] = construir_nodo(int(tree.children_right[node_id]), depth + 1)
        return nodo

    return construir_nodo(0, 0)


def entrenar_random_forest(datos, log_fn=None):
    inicio = time.time()
    asegurar_directorios()

    if log_fn:
        log_fn("[Act. 2] Dividiendo datos (80% entrenamiento / 20% prueba estratificado)...")

    X = datos[VARIABLES]
    y = datos["retraso"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEMILLA, stratify=y
    )

    if log_fn:
        log_fn(
            f"[Act. 2] Entrenando RandomForestClassifier (100 árboles, max_depth=18) "
            f"con {len(X_train):,} registros..."
        )

    modelo_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEMILLA,
        n_jobs=-1,
    )
    modelo_rf.fit(X_train, y_train)

    if log_fn:
        log_fn("[Act. 2] Evaluando predicciones y métricas en conjunto de prueba...")

    predicciones = modelo_rf.predict(X_test)
    probabilidades = modelo_rf.predict_proba(X_test)[:, 1]

    accuracy = float(accuracy_score(y_test, predicciones))
    precision = float(precision_score(y_test, predicciones, zero_division=0))
    recall = float(recall_score(y_test, predicciones, zero_division=0))
    f1 = float(f1_score(y_test, predicciones, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, probabilidades))

    reporte_dict = classification_report(
        y_test, predicciones, output_dict=True, zero_division=0
    )
    reporte_texto = classification_report(y_test, predicciones, zero_division=0)

    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])

    # Guardar grafica oficial de matriz de confusion
    plt.figure(figsize=(7, 5))
    plt.imshow(matriz, cmap="Blues")
    plt.title("Matriz de confusión - Random Forest")
    plt.xlabel("Predicción")
    plt.ylabel("Valor real")
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])
    umbral = matriz.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if matriz[i, j] > umbral else "#0f172a"
            plt.text(j, i, f"{matriz[i, j]:,}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RUTA_IMG_CONFUSION, dpi=120)
    plt.close()

    # Importancia de variables
    importancias_df = pd.DataFrame({
        "variable": VARIABLES,
        "importancia": modelo_rf.feature_importances_,
    }).sort_values("importancia", ascending=False)
    importancias_df.to_csv(RUTA_CSV_IMPORTANCIA, index=False)

    # Curva ROC muestreada (60 puntos para fluidez web)
    fpr, tpr, _ = roc_curve(y_test, probabilidades)
    idx_roc = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
    curva_roc = {
        "fpr": [round(float(fpr[i]), 4) for i in idx_roc],
        "tpr": [round(float(tpr[i]), 4) for i in idx_roc],
    }

    # Distribucion de probabilidades predichas separadas por clase real
    bins = np.linspace(0, 1, 21)
    hist_0, _ = np.histogram(probabilidades[y_test.values == 0], bins=bins)
    hist_1, _ = np.histogram(probabilidades[y_test.values == 1], bins=bins)
    prob_labels = [f"{int(bins[i]*100)}-{int(bins[i+1]*100)}%" for i in range(len(bins) - 1)]

    # Arbol de muestra para representacion visual
    arbol_muestra = extraer_arbol_muestra(modelo_rf, max_depth=3)

    # Guardar modelo
    joblib.dump(modelo_rf, RUTA_RF_MODELO)

    tiempo_seg = round(time.time() - inicio, 2)
    if log_fn:
        log_fn(
            f"[Act. 2] Random Forest completado en {tiempo_seg}s — "
            f"Accuracy: {accuracy*100:.2f}% | F1: {f1*100:.2f}% | ROC-AUC: {roc_auc:.4f}"
        )

    resumen = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "hiperparametros": {
            "n_estimators": 100,
            "max_depth": 18,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "random_state": SEMILLA,
        },
        "metricas": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
        },
        "matriz_confusion": {
            "tn": int(matriz[0, 0]),
            "fp": int(matriz[0, 1]),
            "fn": int(matriz[1, 0]),
            "tp": int(matriz[1, 1]),
            "matrix": matriz.tolist(),
        },
        "importancias": [
            {"variable": row["variable"], "importancia": round(float(row["importancia"]), 5)}
            for _, row in importancias_df.iterrows()
        ],
        "curva_roc": curva_roc,
        "distribucion_probabilidades": {
            "labels": prob_labels,
            "a_tiempo": [int(v) for v in hist_0],
            "retrasado": [int(v) for v in hist_1],
        },
        "reporte_clasificacion": reporte_dict,
        "reporte_texto": reporte_texto,
        "arbol_muestra": arbol_muestra,
        "tiempo_seg": tiempo_seg,
    }

    return modelo_rf, resumen
