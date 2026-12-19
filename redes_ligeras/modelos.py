"""Arquitecturas disponibles.

Para agregar otra red de torchvision basta con añadirla a REGISTRO, indicando el nombre con el que
se muestra y la ubicación de su última capa.
"""
import time

from torch import nn
from torchvision import models

# nombre en torchvision: (nombre para mostrar, ubicación de la última capa)
REGISTRO = {
    "mobilenet_v2": ("MobileNetV2", "classifier.1"),
    "shufflenet_v2_x1_0": ("ShuffleNetV2", "fc"),
    "resnet18": ("ResNet18", "fc"),
}


def nombre_visible(nombre):
    return REGISTRO[nombre][0]


def descargar_pesos(nombre, intentos=15, espera=5):
    """Descarga una sola vez los pesos de ImageNet y reintenta si la conexión se interrumpe."""
    for intento in range(1, intentos + 1):
        try:
            models.get_model_weights(nombre).DEFAULT.get_state_dict(progress=False, check_hash=True)
            return
        except (OSError, RuntimeError) as error:      # conexión interrumpida o archivo incompleto
            print(f"  {nombre_visible(nombre)}: intento {intento} de {intentos} sin éxito ({error})")
            time.sleep(espera)
    raise ConnectionError("No se pudieron descargar los pesos. Intenta de nuevo más tarde o con otra red.")


def crear_modelo(nombre, n_clases, cfg, dispositivo):
    """Carga la arquitectura y reemplaza la última capa por una con el número de clases."""
    modelo = models.get_model(nombre, weights="DEFAULT" if cfg.preentrenado else None)
    if cfg.congelar_base:
        for parametro in modelo.parameters():
            parametro.requires_grad = False
    ubicacion = REGISTRO[nombre][1]
    ultima = modelo.get_submodule(ubicacion)
    padre, _, hijo = ubicacion.rpartition(".")
    setattr(modelo.get_submodule(padre), hijo, nn.Linear(ultima.in_features, n_clases))
    return modelo.to(dispositivo)


def describir_modelo(modelo):
    tensores = list(modelo.parameters()) + list(modelo.buffers())
    return {"Parámetros (M)": sum(p.numel() for p in modelo.parameters()) / 1e6,
            "Tamaño (MB)": sum(t.numel() * t.element_size() for t in tensores) / 1e6}
