# Sistema Inteligente de Distribución

Dashboard web para la Práctica 28 del examen de Unidad 3, desarrollado con Python, Flask, scikit-learn y PyTorch.

## Requisitos

- Python 3.10 o superior.
- Las dependencias de `requirements.txt`.
- Conexión a Internet durante la primera ejecución para descargar MNIST.

## Instalación y ejecución

Desde la carpeta raíz del proyecto:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Abre `http://127.0.0.1:5000`. Desde el panel lateral se puede ejecutar el pipeline completo, escoger el tamaño de la muestra y habilitar el entrenamiento CNN.

## Módulos principales

- `modulos/generacion_datos.py`: crea envíos sintéticos y el objetivo de retraso con una función logística.
- `modulos/modelo_random_forest.py`: entrena y evalúa el clasificador supervisado.
- `modulos/modelo_kmeans.py`: estandariza y segmenta los envíos en tres grupos.
- `modulos/modelo_cnn.py`: define y entrena una CNN para los dígitos MNIST.
- `modulos/verificacion.py`: ejecuta las validaciones de integridad.
- `modulos/pipeline.py`: coordina actividades, progreso y persistencia.
- `app.py`: servidor Flask, API REST e inferencia en línea.

Los datasets, modelos serializados, descargas MNIST y resultados generados se mantienen localmente y están excluidos de Git mediante `.gitignore`. Al ejecutar el pipeline se vuelven a crear bajo `datos/`, `modelos/` y `resultados/`.

## Evidencia del proyecto

El informe Word y las capturas del dashboard se conservan en el repositorio. Las dependencias de visualización del navegador (Chart.js y Plotly.js) se cargan desde CDN.
