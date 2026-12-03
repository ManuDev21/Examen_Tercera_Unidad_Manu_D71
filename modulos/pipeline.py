import json
import os
import threading
import time
from datetime import datetime

from modulos.config import (
    EJECUTAR_CNN_DEFAULT,
    EPOCAS_CNN_DEFAULT,
    RUTA_ESTADO_JSON,
    TOTAL_ENVIOS_DEFAULT,
    asegurar_directorios,
)
from modulos.generacion_datos import generar_datos
from modulos.modelo_cnn import entrenar_cnn
from modulos.modelo_kmeans import entrenar_kmeans
from modulos.modelo_random_forest import entrenar_random_forest
from modulos.verificacion import verificar_sistema


class GestorPipeline:
    def __init__(self):
        self._lock = threading.Lock()
        self.en_ejecucion = False
        self.progreso = 0
        self.etapa_actual = "Listo"
        self.logs = []
        self.error = None
        self.estado = self._cargar_estado_disco()

    def _cargar_estado_disco(self):
        if os.path.exists(RUTA_ESTADO_JSON):
            try:
                with open(RUTA_ESTADO_JSON, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _guardar_estado_disco(self):
        asegurar_directorios()
        with open(RUTA_ESTADO_JSON, "w", encoding="utf-8") as f:
            json.dump(self.estado, f, ensure_ascii=False, indent=2)

    def _log(self, mensaje):
        hora = datetime.now().strftime("%H:%M:%S")
        entrada = f"[{hora}] {mensaje}"
        print(entrada, flush=True)
        with self._lock:
            self.logs.append(entrada)
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def obtener_progreso(self):
        with self._lock:
            return {
                "en_ejecucion": self.en_ejecucion,
                "progreso": self.progreso,
                "etapa_actual": self.etapa_actual,
                "logs": list(self.logs),
                "error": self.error,
                "tiene_datos": bool(self.estado.get("datos")),
            }

    def ejecutar_completo_sync(
        self,
        total_envios=TOTAL_ENVIOS_DEFAULT,
        ejecutar_cnn=EJECUTAR_CNN_DEFAULT,
        epocas_cnn=EPOCAS_CNN_DEFAULT,
        guardar_csv_grandes=True,
    ):
        inicio_total = time.time()
        with self._lock:
            self.en_ejecucion = True
            self.progreso = 2
            self.etapa_actual = "Iniciando pipeline..."
            self.logs = []
            self.error = None

        try:
            self._log(
                f"Iniciando Sistema Inteligente de Logística "
                f"(envíos={total_envios:,}, CNN={'Sí' if ejecutar_cnn else 'No'}, épocas={epocas_cnn})"
            )

            # Actividad 1: Generacion de datos
            with self._lock:
                self.etapa_actual = "Actividad 1: Generando datos de envíos"
                self.progreso = 8
            datos, res_datos = generar_datos(
                total_envios=total_envios,
                guardar_csv=guardar_csv_grandes,
                log_fn=self._log,
            )
            self.estado["datos"] = res_datos

            # Actividad 2: Random Forest
            with self._lock:
                self.etapa_actual = "Actividad 2: Entrenando Random Forest"
                self.progreso = 25
            _, res_rf = entrenar_random_forest(datos, log_fn=self._log)
            self.estado["random_forest"] = res_rf

            # Actividad 3: K-Means
            with self._lock:
                self.etapa_actual = "Actividad 3: Segmentación K-Means + PCA"
                self.progreso = 50
            _, _, res_km = entrenar_kmeans(
                datos, guardar_csv=guardar_csv_grandes, log_fn=self._log
            )
            self.estado["kmeans"] = res_km

            # Actividad 4: CNN
            if ejecutar_cnn:
                with self._lock:
                    self.etapa_actual = "Actividad 4: Entrenando Red CNN (MNIST)"
                    self.progreso = 65

                def _cb_epoca(ep, tot):
                    with self._lock:
                        self.progreso = 65 + int((ep / tot) * 27)
                        self.etapa_actual = f"Actividad 4: CNN Época {ep}/{tot}"

                _, res_cnn = entrenar_cnn(
                    epocas=epocas_cnn, log_fn=self._log, progreso_cb=_cb_epoca
                )
                self.estado["cnn"] = res_cnn
            else:
                self._log("[Act. 4] Omitida (EJECUTAR_CNN = False).")
                if "cnn" not in self.estado:
                    self.estado["cnn"] = {"ejecutado": False}

            # Actividad 5: Verificacion
            with self._lock:
                self.etapa_actual = "Actividad 5: Verificación e integridad"
                self.progreso = 95
            res_verif = verificar_sistema(
                datos,
                total_esperado=total_envios,
                cnn_ejecutada=ejecutar_cnn,
                log_fn=self._log,
            )
            self.estado["verificacion"] = res_verif
            self.estado["meta"] = {
                "total_envios": total_envios,
                "ejecutar_cnn": ejecutar_cnn,
                "epocas_cnn": epocas_cnn,
                "tiempo_total_seg": round(time.time() - inicio_total, 2),
                "ultima_ejecucion": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

            self._guardar_estado_disco()

            with self._lock:
                self.progreso = 100
                self.etapa_actual = "Pipeline completado exitosamente"
                self.en_ejecucion = False
            self._log(
                f"Pipeline completo finalizado en {self.estado['meta']['tiempo_total_seg']}s."
            )
            return self.estado

        except Exception as exc:
            self._log(f"ERROR: {exc}")
            with self._lock:
                self.error = str(exc)
                self.etapa_actual = f"Error: {exc}"
                self.en_ejecucion = False
            raise

    def lanzar_en_segundo_plano(
        self,
        total_envios=TOTAL_ENVIOS_DEFAULT,
        ejecutar_cnn=EJECUTAR_CNN_DEFAULT,
        epocas_cnn=EPOCAS_CNN_DEFAULT,
    ):
        with self._lock:
            if self.en_ejecucion:
                return False
            self.en_ejecucion = True

        hilo = threading.Thread(
            target=self._wrapper_hilo,
            args=(total_envios, ejecutar_cnn, epocas_cnn),
            daemon=True,
        )
        hilo.start()
        return True

    def _wrapper_hilo(self, total_envios, ejecutar_cnn, epocas_cnn):
        try:
            self.ejecutar_completo_sync(
                total_envios=total_envios,
                ejecutar_cnn=ejecutar_cnn,
                epocas_cnn=epocas_cnn,
            )
        except Exception:
            pass
