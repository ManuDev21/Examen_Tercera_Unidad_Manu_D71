
# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# VERSION 1: PROGRAMA MONOLITICO
#
# ACTIVIDADES:
# 1. Generacion de datos
# 2. Random Forest
# 3. K-Means
# 4. CNN
# 5. Verificacion
#
# INSTRUCCION:
# El alumno debera modificar este archivo y posteriormente
# dividirlo en modulos independientes.
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# BLOQUE 1. CONFIGURACION GENERAL
# ============================================================

print("=" * 65)
print("SISTEMA INTELIGENTE DE LOGISTICA")
print("LOGISTICA MEXICANA S.A. DE C.V.")
print("=" * 65)

np.random.seed(42)
torch.manual_seed(42)

TOTAL_ENVIOS = 1_000_000

os.makedirs("datos", exist_ok=True)
os.makedirs("modelos", exist_ok=True)
os.makedirs("resultados", exist_ok=True)

# El alumno puede cambiar este valor.
# False permite trabajar primero con las actividades 1, 2 y 3.

EJECUTAR_CNN = True


# ============================================================
# BLOQUE 2. GENERACION DE DATOS
# ============================================================

print("\nGENERANDO DATOS DE ENVIOS...")

distancia_km = np.random.uniform(
    1, 1500, TOTAL_ENVIOS
)

peso_kg = np.random.uniform(
    0.1, 40, TOTAL_ENVIOS
)

trafico = np.random.randint(
    1, 11, TOTAL_ENVIOS
)

preparacion_horas = np.random.uniform(
    0.1, 12, TOTAL_ENVIOS
)

paquetes = np.random.randint(
    1, 21, TOTAL_ENVIOS
)

# Creamos la puntuacion de riesgo.

puntuacion = (
    -3.8
    + 0.85 * (distancia_km / 100)
    + 0.32 * (trafico - 5)
    + 0.55 * (preparacion_horas - 2)
    + 0.08 * ((peso_kg - 20) / 5)
    + 0.18 * (paquetes - 2)
)

# Convertimos puntuacion en probabilidad.

probabilidad = 1 / (1 + np.exp(-puntuacion))

# Generamos la variable objetivo.

retraso = (
    np.random.random(TOTAL_ENVIOS) < probabilidad
).astype(int)

# Construimos DataFrame.

datos = pd.DataFrame({
    "distancia_km": distancia_km,
    "peso_kg": peso_kg,
    "trafico": trafico,
    "preparacion_horas": preparacion_horas,
    "paquetes": paquetes,
    "retraso": retraso
})

print("\nPRIMEROS REGISTROS:")
print(datos.head())

print("\nINFORMACION:")
print(datos.info())

print("\nRESUMEN:")
print(datos.describe())

print("\nDISTRIBUCION DE RETRASOS:")
print(datos["retraso"].value_counts())

# Guardamos los datos.

datos.to_csv(
    "datos/envios_logistica.csv",
    index=False
)

print("\nDATOS GENERADOS:", len(datos))


# ============================================================
# BLOQUE 3. APRENDIZAJE SUPERVISADO
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 65)
print("ACTIVIDAD 2: RANDOM FOREST")
print("=" * 65)

# Seleccionamos las variables independientes.

variables = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes"
]

X = datos[variables]

# Seleccionamos la variable objetivo.

y = datos["retraso"]

# Dividimos los datos.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Entrenamiento:", len(X_train))
print("Prueba:", len(X_test))

# Creamos el modelo.

modelo_rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=18,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Entrenamos.

print("\nENTRENANDO MODELO...")

modelo_rf.fit(X_train, y_train)

# Realizamos predicciones.

predicciones = modelo_rf.predict(X_test)

# Calculamos probabilidades.

probabilidades = modelo_rf.predict_proba(X_test)[:, 1]

# Calculamos metricas.

accuracy = accuracy_score(y_test, predicciones)

precision = precision_score(
    y_test, predicciones, zero_division=0
)

recall = recall_score(
    y_test, predicciones, zero_division=0
)

f1 = f1_score(
    y_test, predicciones, zero_division=0
)

print("\nRESULTADOS RANDOM FOREST")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

print("\nREPORTE:")
print(
    classification_report(
        y_test,
        predicciones,
        zero_division=0
    )
)

# Matriz de confusion.

matriz = confusion_matrix(
    y_test,
    predicciones,
    labels=[0, 1]
)

print("\nMATRIZ DE CONFUSION:")
print(matriz)

plt.figure(figsize=(7, 5))

plt.imshow(matriz, cmap="Blues")

plt.title("Matriz de confusion")

plt.xlabel("Prediccion")
plt.ylabel("Valor real")

plt.xticks([0, 1], ["A tiempo", "Retrasado"])
plt.yticks([0, 1], ["A tiempo", "Retrasado"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, matriz[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "resultados/matriz_confusion.png"
)

plt.close()

# Importancia de variables.

importancias = pd.DataFrame({
    "variable": variables,
    "importancia": modelo_rf.feature_importances_
}).sort_values(
    "importancia",
    ascending=False
)

print("\nIMPORTANCIA DE VARIABLES:")
print(importancias)

importancias.to_csv(
    "resultados/importancia_variables.csv",
    index=False
)

joblib.dump(
    modelo_rf,
    "modelos/random_forest.joblib"
)


# ============================================================
# BLOQUE 4. APRENDIZAJE NO SUPERVISADO
# K-MEANS
# ============================================================

print("\n" + "=" * 65)
print("ACTIVIDAD 3: K-MEANS")
print("=" * 65)

# Seleccionamos las variables.

X_kmeans = datos[variables]

# Estandarizamos.

escalador = StandardScaler()

X_escalado = escalador.fit_transform(X_kmeans)

# Creamos el modelo.

modelo_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Entrenamos y obtenemos grupos.

datos["cluster"] = modelo_kmeans.fit_predict(
    X_escalado
)

# Contamos los registros por grupo.

print("\nCANTIDAD POR CLUSTER:")

print(
    datos["cluster"].value_counts().sort_index()
)

# Analizamos los perfiles.

perfil = datos.groupby("cluster")[
    variables + ["retraso"]
].mean()

perfil["porcentaje_retrasos"] = (
    datos.groupby("cluster")["retraso"].mean() * 100
)

print("\nPERFILES DE CLUSTERS:")
print(perfil)

perfil.to_csv(
    "resultados/perfil_clusters.csv"
)

# Grafica de dispersion.

muestra = datos.sample(
    15000,
    random_state=42
)

plt.figure(figsize=(9, 6))

plt.scatter(
    muestra["distancia_km"],
    muestra["peso_kg"],
    c=muestra["cluster"],
    alpha=0.5
)

plt.xlabel("Distancia km")
plt.ylabel("Peso kg")

plt.title("Segmentacion de envios")

plt.savefig(
    "resultados/segmentacion_kmeans.png"
)

plt.close()

# Guardamos modelo y escalador.

joblib.dump(
    modelo_kmeans,
    "modelos/kmeans.joblib"
)

joblib.dump(
    escalador,
    "modelos/escalador.joblib"
)

# Guardamos envios segmentados.

datos.to_csv(
    "resultados/envios_segmentados.csv",
    index=False
)


# ============================================================
# BLOQUE 5. APRENDIZAJE PROFUNDO
# RED NEURONAL CONVOLUCIONAL
# ============================================================

if EJECUTAR_CNN:

    print("\n" + "=" * 65)
    print("ACTIVIDAD 4: CNN")
    print("=" * 65)

    # Configuramos CPU o GPU.

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    if dispositivo.type == "cuda":
        print(torch.cuda.get_device_name(0))

    # Transformacion de imagenes.

    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.1307,),
            (0.3081,)
        )
    ])

    # Descargamos MNIST.

    entrenamiento = datasets.MNIST(
        "datos/MNIST",
        train=True,
        download=True,
        transform=transformacion
    )

    prueba = datasets.MNIST(
        "datos/MNIST",
        train=False,
        download=True,
        transform=transformacion
    )

    cargador_entrenamiento = DataLoader(
        entrenamiento,
        batch_size=128,
        shuffle=True
    )

    cargador_prueba = DataLoader(
        prueba,
        batch_size=256,
        shuffle=False
    )

    # --------------------------------------------------------
    # ARQUITECTURA CNN
    # --------------------------------------------------------

    class RedCNN(nn.Module):

        def __init__(self):

            super().__init__()

            self.conv1 = nn.Conv2d(
                1, 32, 3, padding=1
            )

            self.conv2 = nn.Conv2d(
                32, 64, 3, padding=1
            )

            self.pool = nn.MaxPool2d(2)

            self.relu = nn.ReLU()

            self.fc1 = nn.Linear(
                64 * 7 * 7, 128
            )

            self.fc2 = nn.Linear(
                128, 10
            )

        def forward(self, x):

            x = self.pool(
                self.relu(self.conv1(x))
            )

            x = self.pool(
                self.relu(self.conv2(x))
            )

            x = x.view(x.size(0), -1)

            x = self.relu(self.fc1(x))

            return self.fc2(x)

    # Creamos la red.

    modelo_cnn = RedCNN().to(dispositivo)

    perdida = nn.CrossEntropyLoss()

    optimizador = optim.Adam(
        modelo_cnn.parameters(),
        lr=0.001
    )

    # --------------------------------------------------------
    # ENTRENAMIENTO
    # --------------------------------------------------------

    EPOCAS = 5

    for epoca in range(EPOCAS):

        modelo_cnn.train()

        perdida_total = 0

        for imagenes, etiquetas in cargador_entrenamiento:

            imagenes = imagenes.to(dispositivo)

            etiquetas = etiquetas.to(dispositivo)

            optimizador.zero_grad()

            salidas = modelo_cnn(imagenes)

            error = perdida(salidas, etiquetas)

            error.backward()

            optimizador.step()

            perdida_total += error.item()

        print(
            f"Epoca {epoca + 1}: "
            f"Perdida {perdida_total / len(cargador_entrenamiento):.4f}"
        )

    # --------------------------------------------------------
    # EVALUACION
    # --------------------------------------------------------

    modelo_cnn.eval()

    correctos = 0

    total = 0

    with torch.no_grad():

        for imagenes, etiquetas in cargador_prueba:

            imagenes = imagenes.to(dispositivo)

            etiquetas = etiquetas.to(dispositivo)

            salidas = modelo_cnn(imagenes)

            predicciones_cnn = salidas.argmax(dim=1)

            correctos += (
                predicciones_cnn == etiquetas
            ).sum().item()

            total += etiquetas.size(0)

    accuracy_cnn = correctos / total

    print(
        "\nACCURACY CNN:",
        round(accuracy_cnn * 100, 2),
        "%"
    )

    # --------------------------------------------------------
    # PREDICCION INDIVIDUAL
    # --------------------------------------------------------

    imagen, etiqueta_real = prueba[0]

    with torch.no_grad():

        entrada = imagen.unsqueeze(0).to(dispositivo)

        salida = modelo_cnn(entrada)

        prediccion = salida.argmax(dim=1).item()

    print("\nPREDICCION CNN")

    print("Numero real:", etiqueta_real)

    print("Numero reconocido:", prediccion)

    plt.figure(figsize=(5, 5))

    plt.imshow(
        imagen.squeeze().numpy() * 0.3081 + 0.1307,
        cmap="gray"
    )

    plt.title(
        f"Real: {etiqueta_real} | Predicho: {prediccion}"
    )

    plt.axis("off")

    plt.savefig(
        "resultados/prediccion_cnn.png"
    )

    plt.close()

    # Guardamos los pesos.

    torch.save(
        modelo_cnn.state_dict(),
        "modelos/cnn_logistica.pth"
    )


# ============================================================
# BLOQUE 6. VERIFICACION GENERAL
# ============================================================

print("\n" + "=" * 65)
print("VERIFICACION GENERAL")
print("=" * 65)

print("Total de registros:", len(datos))

print("Columnas:", list(datos.columns))

print(
    "Valores nulos:",
    datos.isnull().sum().sum()
)

print(
    "Cantidad de clusters:",
    datos["cluster"].nunique()
)

assert len(datos) == TOTAL_ENVIOS

assert datos.isnull().sum().sum() == 0

assert datos["cluster"].nunique() == 3

assert datos["retraso"].isin([0, 1]).all()

print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")

print("\nPROYECTO FINALIZADO.")
