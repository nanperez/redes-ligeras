"""Etapas del experimento: validación cruzada, evaluación en prueba y guardado de resultados."""
import json
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from . import graficas
from .configuracion import CARPETA_RESULTADOS
from .datos import crear_cargador, crear_particiones
from .entrenamiento import entrenar
from .evaluacion import METRICAS, calcular_metricas, predecir, reporte_por_clase
from .medicion import Medidor, medir_inferencia, medir_latencia
from .modelos import crear_modelo, descargar_pesos, describir_modelo, nombre_visible


def elegir_dispositivo():
    """Usa la GPU si está disponible."""
    if torch.cuda.is_available():
        print("Equipo:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("AVISO: no hay GPU activa. El experimento funciona, pero será mucho más lento.")
    return torch.device("cpu")


# ------------------------------------------------------------
# Etapa 1. Validación cruzada (solo con los datos de entrenamiento)
# ------------------------------------------------------------
@dataclass
class ResultadoValidacion:
    tabla: pd.DataFrame       # métricas por modelo y partición
    historiales: dict         # {(modelo, partición): tabla por época}
    costo: pd.DataFrame       # tiempo, energía y emisiones por modelo

    def resumen(self):
        """Media ± desviación estándar de cada métrica."""
        grupos = self.tabla.groupby("Modelo", sort=False)[METRICAS]
        return grupos.mean().map("{:.3f}".format) + " ± " + grupos.std().map("{:.3f}".format)


def validar(datos, cfg, dispositivo):
    """Validación cruzada de cada modelo, con las mismas particiones para todos."""
    particiones = crear_particiones(datos, cfg)
    n_clases = len(datos.clases)

    # Calentamiento: se descargan los pesos y se inicializa el equipo antes de medir
    for nombre in cfg.modelos:
        if cfg.preentrenado:
            descargar_pesos(nombre)
        medir_latencia(crear_modelo(nombre, n_clases, cfg, dispositivo), cfg, repeticiones=1, calentamiento=2)

    filas, historiales, costos = [], {}, []
    for nombre in cfg.modelos:
        print(f"\n{nombre_visible(nombre)}")
        with Medidor(cfg.pais) as m:
            for k, (i_train, i_val) in enumerate(particiones, 1):
                _, metricas, historial = entrenar(nombre, n_clases, cfg, dispositivo,
                                                  datos.train.iloc[i_train], datos.train.iloc[i_val])
                filas.append({"Modelo": nombre_visible(nombre), "Partición": k, **metricas})
                historiales[nombre, k] = historial
                print(f"  Partición {k}: F1 = {metricas['F1']:.3f}")
        costos.append({"Modelo": nombre_visible(nombre),
                       "Tiempo de validación cruzada (s)": m.segundos,
                       "Energía de validación cruzada (kWh)": m.kwh,
                       "Emisiones de validación cruzada (gCO2eq)": m.gramos})
        print(f"  Costo total: {m.segundos / 60:.1f} min, {m.kwh:.5f} kWh, {m.gramos:.3f} gCO2eq")
    return ResultadoValidacion(pd.DataFrame(filas), historiales, pd.DataFrame(costos).set_index("Modelo"))


# ------------------------------------------------------------
# Etapa 2. Entrenamiento final y evaluación en prueba
# ------------------------------------------------------------
@dataclass
class ResultadoPrueba:
    tabla: pd.DataFrame       # desempeño y costo por modelo
    predicciones: dict        # {modelo: (reales, probabilidades)}
    modelos: dict             # modelos entrenados

    def reporte(self, clases):
        return "\n".join(f"{nombre_visible(n)}\n{reporte_por_clase(*p, clases)}"
                         for n, p in self.predicciones.items())


def evaluar(datos, cfg, dispositivo):
    """Entrena con todo el conjunto de entrenamiento y evalúa una sola vez en prueba."""
    cargador = crear_cargador(datos.test, cfg, entrenamiento=False)
    con_gpu = dispositivo.type == "cuda"
    filas, predicciones, modelos = [], {}, {}
    for nombre in cfg.modelos:
        print(f"{nombre_visible(nombre)}: entrenamiento final y evaluación")
        if con_gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with Medidor(cfg.pais) as m:
            modelo, _, _ = entrenar(nombre, len(datos.clases), cfg, dispositivo, datos.train)
        memoria = torch.cuda.max_memory_allocated() / 1e6 if con_gpu else np.nan

        predicciones[nombre] = predecir(modelo, cargador, dispositivo)
        costo = {"Memoria GPU en entrenamiento (MB)": memoria,
                 "Latencia en GPU (ms)": medir_latencia(modelo, cfg) if con_gpu else np.nan,
                 **medir_inferencia(modelo, datos.test, cfg, dispositivo)}
        modelos[nombre] = modelo.cpu()      # se libera la GPU para el siguiente modelo
        filas.append({"Modelo": nombre_visible(nombre),
                      **calcular_metricas(*predicciones[nombre]),
                      **describir_modelo(modelo),
                      **costo,
                      "Latencia en CPU (ms)": medir_latencia(modelo, cfg),
                      "Tiempo de entrenamiento (s)": m.segundos,
                      "Energía de entrenamiento (kWh)": m.kwh,
                      "Emisiones de entrenamiento (gCO2eq)": m.gramos})
    return ResultadoPrueba(pd.DataFrame(filas).set_index("Modelo"), predicciones, modelos)


# ------------------------------------------------------------
# Etapa 3. Guardado
# ------------------------------------------------------------
def guardar(datos, cfg, dispositivo, validacion, prueba):
    """Guarda todo en resultados/<fecha_hora>, sin reemplazar ejecuciones anteriores."""
    sufijo = "_demo" if cfg.origen == "demo" else ""
    carpeta = CARPETA_RESULTADOS / (datetime.now().strftime("%Y-%m-%d_%H%M%S") + sufijo)
    carpeta.mkdir(parents=True)

    tablas = {"validacion_cruzada": validacion.tabla.set_index("Modelo"),
              "validacion_cruzada_resumen": validacion.resumen(),
              "validacion_cruzada_costo": validacion.costo,
              "prueba": prueba.tabla,
              "separacion_datos": pd.concat([datos.train.assign(conjunto="train"),
                                             datos.test.assign(conjunto="test")]).set_index("ruta")}
    for nombre, tabla in tablas.items():
        tabla.to_csv(carpeta / f"{nombre}.csv", encoding="utf-8-sig")
    (carpeta / "prueba_por_clase.txt").write_text(prueba.reporte(datos.clases), encoding="utf-8")

    figuras = {"ejemplos": graficas.graficar_ejemplos(datos, cfg.semilla),
               "curvas_validacion": graficas.graficar_validacion(validacion.historiales, cfg.modelos),
               "matrices_confusion": graficas.graficar_confusion(prueba.predicciones, datos.clases),
               "comparacion": graficas.graficar_comparacion(prueba.tabla)}
    for nombre, figura in figuras.items():
        figura.savefig(carpeta / f"{nombre}.png", dpi=200, bbox_inches="tight")
        graficas.plt.close(figura)

    if cfg.guardar_modelos:
        for nombre, modelo in prueba.modelos.items():
            torch.save(modelo.state_dict(), carpeta / f"{nombre}.pt")

    equipo = torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else "CPU"
    contenido = {**cfg.a_diccionario(), "clases": datos.clases, "equipo": equipo, "pytorch": torch.__version__}
    (carpeta / "configuracion.json").write_text(json.dumps(contenido, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    return carpeta
