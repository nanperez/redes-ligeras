"""Entrenamiento de un modelo."""
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from .datos import crear_cargador
from .evaluacion import calcular_metricas, predecir
from .modelos import crear_modelo


def fijar_semilla(valor):
    random.seed(valor)
    np.random.seed(valor)
    torch.manual_seed(valor)      # también fija la semilla de la GPU


def _crear_perdida(tabla, n_clases, cfg, dispositivo):
    if not cfg.pesos_por_clase:
        return nn.CrossEntropyLoss()
    conteo = np.bincount(tabla["etiqueta"], minlength=n_clases)
    pesos = torch.tensor(len(tabla) / (n_clases * conteo), dtype=torch.float32, device=dispositivo)
    return nn.CrossEntropyLoss(weight=pesos)


def _modo_entrenamiento(modelo, cfg):
    """Si la base está congelada, sus capas de normalización tampoco se actualizan."""
    modelo.train()
    if cfg.congelar_base:
        for modulo in modelo.modules():
            if isinstance(modulo, nn.BatchNorm2d):
                modulo.eval()


def _entrenar_epoca(modelo, cargador, perdida, optimizador, escalador, cfg, dispositivo):
    _modo_entrenamiento(modelo, cfg)
    total, n = 0.0, 0
    for x, y in cargador:
        x, y = x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
        optimizador.zero_grad(set_to_none=True)
        with torch.autocast(dispositivo.type, enabled=dispositivo.type == "cuda"):
            valor = perdida(modelo(x), y)
        escalador.scale(valor).backward()
        escalador.step(optimizador)
        escalador.update()
        total, n = total + valor.item() * len(y), n + len(y)
    return total / n


def entrenar(nombre, n_clases, cfg, dispositivo, tabla_train, tabla_val=None):
    """Entrena un modelo durante cfg.epocas y devuelve (modelo, métricas, historial).

    Con datos de validación, las métricas son las de la última época. No se elige la mejor época,
    para no favorecer el resultado, y todos los modelos entrenan el mismo número de épocas.
    """
    fijar_semilla(cfg.semilla)
    modelo = crear_modelo(nombre, n_clases, cfg, dispositivo)
    cargador = crear_cargador(tabla_train, cfg, entrenamiento=True)
    cargador_val = crear_cargador(tabla_val, cfg, entrenamiento=False) if tabla_val is not None else None
    perdida = _crear_perdida(tabla_train, n_clases, cfg, dispositivo)
    optimizador = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad],
                                    lr=cfg.tasa_aprendizaje, weight_decay=cfg.decaimiento_pesos)
    decaimiento = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=cfg.epocas)
    escalador = torch.amp.GradScaler(dispositivo.type, enabled=dispositivo.type == "cuda")

    historial, metricas = [], {}
    for epoca in range(1, cfg.epocas + 1):
        registro = {"época": epoca, "pérdida": _entrenar_epoca(modelo, cargador, perdida, optimizador,
                                                               escalador, cfg, dispositivo)}
        decaimiento.step()
        if cargador_val is not None:
            metricas = calcular_metricas(*predecir(modelo, cargador_val, dispositivo))
            registro["F1 validación"] = metricas["F1"]
        historial.append(registro)
    return modelo, metricas, pd.DataFrame(historial)
