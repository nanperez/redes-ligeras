"""Ejecuta el experimento completo con la configuración de config/configuracion.yaml.

Uso:
    python main.py
    python main.py --config config/otra_configuracion.yaml
"""
import argparse

import matplotlib

matplotlib.use("Agg")      # las gráficas se guardan, no se muestran en ventanas

from redes_ligeras.configuracion import RAIZ, cargar_configuracion
from redes_ligeras.datos import cargar_datos
from redes_ligeras.experimento import elegir_dispositivo, evaluar, guardar, validar


def main():
    argumentos = argparse.ArgumentParser(description="Comparación de redes neuronales ligeras")
    argumentos.add_argument("--config", default=RAIZ / "config" / "configuracion.yaml")
    cfg = cargar_configuracion(argumentos.parse_args().config)
    dispositivo = elegir_dispositivo()

    print("\n=== 1. Datos ===")
    datos = cargar_datos(cfg)
    print("Ya estaban separados en train y test." if datos.ya_separados
          else "No estaban separados: se reservó una parte para prueba.")
    print(datos.resumen())

    print("\n=== 2. Validación cruzada ===")
    validacion = validar(datos, cfg, dispositivo)
    print("\n", validacion.resumen().T, sep="")

    print("\n=== 3. Evaluación en prueba ===")
    prueba = evaluar(datos, cfg, dispositivo)
    print("\n", prueba.tabla.T.map("{:.4g}".format), sep="")

    print("\nResultados guardados en:", guardar(datos, cfg, dispositivo, validacion, prueba))
    if cfg.origen == "demo":
        print("AVISO: se usaron imágenes sintéticas. Estos resultados no deben reportarse.")


if __name__ == "__main__":
    main()
