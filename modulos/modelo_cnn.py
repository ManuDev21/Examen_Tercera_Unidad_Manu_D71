import gzip
import os
import struct
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from modulos.config import (
    DIR_DATOS,
    EPOCAS_CNN_DEFAULT,
    RUTA_CNN_MODELO,
    RUTA_IMG_CNN,
    SEMILLA,
    asegurar_directorios,
    inicializar_semillas,
)

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

MNIST_URLS = {
    "train_images": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
}


class RedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

    def forward_con_mapas(self, x):
        c1 = self.pool(self.relu(self.conv1(x)))
        c2 = self.pool(self.relu(self.conv2(c1)))
        flat = c2.view(c2.size(0), -1)
        h1 = self.relu(self.fc1(flat))
        logits = self.fc2(h1)
        return logits, c1, c2


def _leer_idx_imagenes(ruta_gz):
    with gzip.open(ruta_gz, "rb") as f:
        _, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 1, rows, cols)
    return data


def _leer_idx_etiquetas(ruta_gz):
    with gzip.open(ruta_gz, "rb") as f:
        _, num = struct.unpack(">II", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


def cargar_mnist(log_fn=None):
    """Carga MNIST usando torchvision si existe, o descarga directa nativa a datos/MNIST/raw."""
    mnist_dir = os.path.join(DIR_DATOS, "MNIST")
    try:
        from torchvision import datasets, transforms

        transformacion = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ])
        entrenamiento = datasets.MNIST(mnist_dir, train=True, download=True, transform=transformacion)
        prueba = datasets.MNIST(mnist_dir, train=False, download=True, transform=transformacion)
        return entrenamiento, prueba
    except ImportError:
        raw_dir = os.path.join(mnist_dir, "raw")
        os.makedirs(raw_dir, exist_ok=True)

        archivos = {}
        for clave, url in MNIST_URLS.items():
            nombre = os.path.basename(url)
            destino = os.path.join(raw_dir, nombre)
            if not os.path.exists(destino):
                if log_fn:
                    log_fn(f"[Act. 4] Descargando {nombre} de MNIST...")
                urllib.request.urlretrieve(url, destino)
            archivos[clave] = destino

        X_tr = _leer_idx_imagenes(archivos["train_images"]).astype(np.float32) / 255.0
        X_tr = (X_tr - MNIST_MEAN) / MNIST_STD
        y_tr = _leer_idx_etiquetas(archivos["train_labels"]).astype(np.int64)

        X_te = _leer_idx_imagenes(archivos["test_images"]).astype(np.float32) / 255.0
        X_te = (X_te - MNIST_MEAN) / MNIST_STD
        y_te = _leer_idx_etiquetas(archivos["test_labels"]).astype(np.int64)

        entrenamiento = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        prueba = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))
        return entrenamiento, prueba


def entrenar_cnn(epocas=EPOCAS_CNN_DEFAULT, log_fn=None, progreso_cb=None):
    inicio = time.time()
    asegurar_directorios()
    inicializar_semillas(SEMILLA)

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombre_disp = torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else "CPU"

    if log_fn:
        log_fn(f"[Act. 4] Preparando MNIST y RedCNN en dispositivo: {nombre_disp}...")

    entrenamiento, prueba = cargar_mnist(log_fn=log_fn)

    cargador_entrenamiento = DataLoader(entrenamiento, batch_size=128, shuffle=True)
    cargador_prueba = DataLoader(prueba, batch_size=256, shuffle=False)

    modelo_cnn = RedCNN().to(dispositivo)
    perdida_fn = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo_cnn.parameters(), lr=0.001)

    total_parametros = sum(p.numel() for p in modelo_cnn.parameters())
    historial = []

    for epoca in range(epocas):
        t_ep = time.time()
        modelo_cnn.train()
        perdida_total = 0.0
        correctos_tr = 0
        total_tr = 0

        for imagenes, etiquetas in cargador_entrenamiento:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            optimizador.zero_grad()
            salidas = modelo_cnn(imagenes)
            error = perdida_fn(salidas, etiquetas)
            error.backward()
            optimizador.step()

            perdida_total += error.item()
            correctos_tr += (salidas.argmax(dim=1) == etiquetas).sum().item()
            total_tr += etiquetas.size(0)

        loss_prom = perdida_total / len(cargador_entrenamiento)
        acc_tr = correctos_tr / total_tr

        # Evaluacion rapida en prueba al final de cada epoca
        modelo_cnn.eval()
        corr_te = 0
        tot_te = 0
        loss_te_total = 0.0
        with torch.no_grad():
            for imagenes, etiquetas in cargador_prueba:
                imagenes = imagenes.to(dispositivo)
                etiquetas = etiquetas.to(dispositivo)
                salidas = modelo_cnn(imagenes)
                loss_te_total += perdida_fn(salidas, etiquetas).item()
                corr_te += (salidas.argmax(dim=1) == etiquetas).sum().item()
                tot_te += etiquetas.size(0)

        acc_te = corr_te / tot_te
        loss_te = loss_te_total / len(cargador_prueba)

        historial.append({
            "epoca": epoca + 1,
            "train_loss": round(loss_prom, 4),
            "val_loss": round(loss_te, 4),
            "train_acc": round(acc_tr * 100, 2),
            "val_acc": round(acc_te * 100, 2),
            "tiempo_seg": round(time.time() - t_ep, 2),
        })

        if log_fn:
            log_fn(
                f"[Act. 4] Época {epoca + 1}/{epocas} — "
                f"Loss: {loss_prom:.4f} | Acc Prueba: {acc_te*100:.2f}% ({round(time.time() - t_ep, 1)}s)"
            )
        if progreso_cb:
            progreso_cb(epoca + 1, epocas)

    # Evaluacion completa y matriz de confusion 10x10
    modelo_cnn.eval()
    matriz_10 = np.zeros((10, 10), dtype=int)
    correctos = 0
    total = 0

    with torch.no_grad():
        for imagenes, etiquetas in cargador_prueba:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            salidas = modelo_cnn(imagenes)
            preds = salidas.argmax(dim=1)
            correctos += (preds == etiquetas).sum().item()
            total += etiquetas.size(0)
            for real, pred in zip(etiquetas.cpu().numpy(), preds.cpu().numpy()):
                matriz_10[int(real), int(pred)] += 1

    accuracy_cnn = correctos / total
    acc_por_digito = [
        round(float(matriz_10[d, d] / matriz_10[d].sum() * 100), 2)
        if matriz_10[d].sum() > 0 else 0.0
        for d in range(10)
    ]

    # Prediccion individual (prueba[0]) y guardado PNG oficial
    imagen0, etiqueta_real0 = prueba[0]
    etiqueta_real0 = int(etiqueta_real0)
    with torch.no_grad():
        entrada0 = imagen0.unsqueeze(0).to(dispositivo)
        salida0 = modelo_cnn(entrada0)
        probs0 = torch.softmax(salida0, dim=1).cpu().numpy()[0]
        pred0 = int(salida0.argmax(dim=1).item())

    img_vis0 = np.clip(imagen0.squeeze().numpy() * MNIST_STD + MNIST_MEAN, 0, 1)
    plt.figure(figsize=(5, 5))
    plt.imshow(img_vis0, cmap="gray")
    plt.title(f"Real: {etiqueta_real0} | Predicho: {pred0} ({probs0[pred0]*100:.1f}%)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(RUTA_IMG_CNN, dpi=120)
    plt.close()

    # Galeria de 12 digitos de prueba para inspeccion interactiva
    galeria = []
    for idx in range(12):
        img_t, lab_t = prueba[idx]
        lab_t = int(lab_t)
        with torch.no_grad():
            out = modelo_cnn(img_t.unsqueeze(0).to(dispositivo))
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
            pred = int(out.argmax(dim=1).item())
        pix = np.clip(img_t.squeeze().numpy() * MNIST_STD + MNIST_MEAN, 0, 1)
        galeria.append({
            "indice": idx,
            "real": lab_t,
            "predicho": pred,
            "confianza": round(float(probs[pred] * 100), 2),
            "probabilidades": [round(float(p * 100), 2) for p in probs],
            "pixeles": np.round(pix * 255).astype(int).tolist(),
        })

    # Guardar pesos del modelo
    torch.save(modelo_cnn.state_dict(), RUTA_CNN_MODELO)

    tiempo_seg = round(time.time() - inicio, 2)
    if log_fn:
        log_fn(
            f"[Act. 4] CNN finalizada en {tiempo_seg}s — "
            f"Accuracy global: {accuracy_cnn*100:.2f}% | Predicción prueba[0]: Real={etiqueta_real0}, Pred={pred0}"
        )

    resumen = {
        "ejecutado": True,
        "dispositivo": str(dispositivo),
        "dispositivo_nombre": nombre_disp,
        "epocas": epocas,
        "total_parametros": int(total_parametros),
        "n_train": int(len(entrenamiento)),
        "n_test": int(len(prueba)),
        "accuracy": round(accuracy_cnn * 100, 2),
        "historial": historial,
        "matriz_confusion_10": matriz_10.tolist(),
        "accuracy_por_digito": acc_por_digito,
        "prediccion_individual": {
            "real": etiqueta_real0,
            "predicho": pred0,
            "confianza": round(float(probs0[pred0] * 100), 2),
        },
        "galeria": galeria,
        "arquitectura": [
            {"capa": "Input", "forma": "1 × 28 × 28", "detalle": "Imagen en escala de grises normalizada"},
            {"capa": "Conv2d + ReLU", "forma": "32 × 28 × 28", "detalle": "32 filtros 3×3 (padding=1), detecta bordes"},
            {"capa": "MaxPool2d (2×2)", "forma": "32 × 14 × 14", "detalle": "Reduce resolución espacial a la mitad"},
            {"capa": "Conv2d + ReLU", "forma": "64 × 14 × 14", "detalle": "64 filtros 3×3, detecta trazos y curvas"},
            {"capa": "MaxPool2d (2×2)", "forma": "64 × 7 × 7", "detalle": "Compacta mapas de características"},
            {"capa": "Flatten", "forma": "3,136", "detalle": "Aplana tensor 64×7×7 a vector 1D"},
            {"capa": "Linear + ReLU", "forma": "128", "detalle": "Capa densa totalmente conectada"},
            {"capa": "Linear (Salida)", "forma": "10", "detalle": "Logits para los dígitos 0 al 9"},
        ],
        "tiempo_seg": tiempo_seg,
    }

    return modelo_cnn, resumen


def cargar_modelo_cnn():
    if not os.path.exists(RUTA_CNN_MODELO):
        return None
    modelo = RedCNN()
    estado = torch.load(RUTA_CNN_MODELO, map_location="cpu", weights_only=True)
    modelo.load_state_dict(estado)
    modelo.eval()
    return modelo


def predecir_digito_con_mapas(modelo_cnn, matriz_28x28):
    """Recibe matriz 28x28 en rango [0, 255] y devuelve prediccion, probabilidades y mapas Conv1/Conv2."""
    arr = np.asarray(matriz_28x28, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr_norm = (arr - MNIST_MEAN) / MNIST_STD
    tensor = torch.from_numpy(arr_norm).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits, c1, c2 = modelo_cnn.forward_con_mapas(tensor)
        probs = torch.softmax(logits, dim=1).numpy()[0]
        pred = int(np.argmax(probs))

    def normalizar_mapas(tensor_map, n_canales=8):
        mapas = tensor_map.squeeze(0).numpy()[:n_canales]
        resultado = []
        for m in mapas:
            m_min, m_max = float(m.min()), float(m.max())
            if m_max > m_min:
                m_norm = (m - m_min) / (m_max - m_min)
            else:
                m_norm = np.zeros_like(m)
            resultado.append(np.round(m_norm * 255).astype(int).tolist())
        return resultado

    return {
        "predicho": pred,
        "confianza": round(float(probs[pred] * 100), 2),
        "probabilidades": [round(float(p * 100), 2) for p in probs],
        "conv1_maps": normalizar_mapas(c1, 8),
        "conv2_maps": normalizar_mapas(c2, 8),
    }
