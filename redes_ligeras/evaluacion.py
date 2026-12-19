"""Predicción y métricas de desempeño."""
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)

METRICAS = ["Exactitud", "Exactitud balanceada", "Precisión", "Sensibilidad", "F1", "AUC"]


@torch.inference_mode()
def predecir(modelo, cargador, dispositivo):
    """Devuelve las etiquetas reales y las probabilidades de cada clase."""
    modelo.eval()
    reales, salidas = [], []
    for x, y in cargador:
        salidas.append(modelo(x.to(dispositivo, non_blocking=True)).float().cpu())
        reales.append(y)
    return torch.cat(reales).numpy(), torch.cat(salidas).softmax(1).numpy()


def calcular_metricas(reales, probabilidades):
    """Precisión, sensibilidad y F1 se promedian entre clases, con el mismo peso para cada una."""
    predichas = probabilidades.argmax(1)
    promedio = {"average": "macro", "zero_division": 0}
    auc = (roc_auc_score(reales, probabilidades[:, 1]) if probabilidades.shape[1] == 2
           else roc_auc_score(reales, probabilidades, multi_class="ovr", average="macro"))
    return {"Exactitud": accuracy_score(reales, predichas),
            "Exactitud balanceada": balanced_accuracy_score(reales, predichas),
            "Precisión": precision_score(reales, predichas, **promedio),
            "Sensibilidad": recall_score(reales, predichas, **promedio),
            "F1": f1_score(reales, predichas, **promedio),
            "AUC": auc}


def reporte_por_clase(reales, probabilidades, clases):
    return classification_report(reales, probabilidades.argmax(1), labels=list(range(len(clases))),
                                 target_names=clases, digits=3, zero_division=0)
