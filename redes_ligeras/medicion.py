"""Medición de energía, emisiones de carbono y latencia."""
import time
import warnings

import numpy as np
import torch
from codecarbon import OfflineEmissionsTracker

from .datos import crear_cargador

warnings.filterwarnings("ignore", message=".*save_to_.*")     # aviso de CodeCarbon sin efecto aquí


class Medidor:
    """Mide tiempo, energía (kWh) y emisiones (gCO2eq) del bloque de código que contiene.

    CodeCarbon mide la GPU; el consumo del procesador y de la memoria suele ser una estimación.
    """

    def __init__(self, pais):
        self.pais = pais

    def __enter__(self):
        self._rastreador = OfflineEmissionsTracker(country_iso_code=self.pais, measure_power_secs=5,
                                                   save_to_file=False, log_level="error",
                                                   allow_multiple_runs=True)
        self._rastreador.start()
        self._inicio = time.perf_counter()
        return self

    def __exit__(self, *error):
        self.segundos = time.perf_counter() - self._inicio
        self.gramos = (self._rastreador.stop() or 0.0) * 1000
        self.kwh = self._rastreador.final_emissions_data.energy_consumed


def _sincronizar(dispositivo):
    """Espera a que la GPU termine, para que los tiempos sean correctos."""
    if dispositivo.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def medir_latencia(modelo, cfg, repeticiones=100, calentamiento=20):
    """Mediana del tiempo de inferencia de una sola imagen (ms), sin contar su lectura.
    Se mide en el dispositivo donde se encuentra el modelo."""
    modelo.eval()
    dispositivo = next(modelo.parameters()).device
    x = torch.randn(1, 3, cfg.tamano_imagen, cfg.tamano_imagen, device=dispositivo)
    tiempos = []
    for i in range(calentamiento + repeticiones):
        _sincronizar(dispositivo)
        inicio = time.perf_counter()
        modelo(x)
        _sincronizar(dispositivo)
        if i >= calentamiento:
            tiempos.append((time.perf_counter() - inicio) * 1000)
    return float(np.median(tiempos))


@torch.inference_mode()
def medir_inferencia(modelo, tabla, cfg, dispositivo):
    """Energía y emisiones por imagen. La inferencia se repite durante cfg.segundos_medicion,
    porque una sola pasada es demasiado corta para medirse."""
    modelo.eval()
    x, _ = next(iter(crear_cargador(tabla, cfg, entrenamiento=False)))
    x = x.to(dispositivo)
    for _ in range(5):
        modelo(x)
    _sincronizar(dispositivo)
    imagenes = 0
    with Medidor(cfg.pais) as m:
        fin = time.perf_counter() + cfg.segundos_medicion
        while time.perf_counter() < fin:
            modelo(x)
            _sincronizar(dispositivo)
            imagenes += len(x)
    return {"Energía por imagen (mJ)": m.kwh * 3.6e9 / imagenes,        # 1 kWh = 3.6e9 mJ
            "Emisiones por imagen (mgCO2eq)": m.gramos * 1000 / imagenes}
