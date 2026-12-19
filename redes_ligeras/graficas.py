"""Gráficas del experimento. Cada función devuelve la figura, para mostrarla o guardarla."""
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay

from .modelos import nombre_visible


def graficar_ejemplos(datos, semilla, columnas=6):
    """Muestra imágenes de entrenamiento de cada clase."""
    fig, ejes = plt.subplots(len(datos.clases), columnas, squeeze=False,
                             figsize=(2 * columnas, 2.2 * len(datos.clases)))
    for fila, clase in zip(ejes, datos.clases):
        rutas = datos.train.loc[datos.train["clase"] == clase, "ruta"]
        rutas = rutas.sample(min(columnas, len(rutas)), random_state=semilla)
        for eje in fila:
            eje.axis("off")
        for eje, ruta in zip(fila, rutas):
            with Image.open(ruta) as imagen:
                eje.imshow(imagen.convert("RGB"))
            eje.set_title(clase, fontsize=9)
    fig.tight_layout()
    return fig


def graficar_validacion(historiales, modelos):
    """F1 de validación por época. historiales: {(modelo, partición): tabla}."""
    fig, ejes = plt.subplots(1, len(modelos), figsize=(4.5 * len(modelos), 3.5), sharey=True, squeeze=False)
    for eje, nombre in zip(ejes[0], modelos):
        for (modelo, k), h in historiales.items():
            if modelo == nombre:
                eje.plot(h["época"], h["F1 validación"], marker="o", markersize=3, label=f"Partición {k}")
        eje.set(title=nombre_visible(nombre), xlabel="Época")
        eje.grid(alpha=0.3)
    ejes[0][0].set_ylabel("F1 de validación")
    ejes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def graficar_confusion(predicciones, clases):
    """Matrices de confusión en prueba. predicciones: {modelo: (reales, probabilidades)}."""
    fig, ejes = plt.subplots(1, len(predicciones), figsize=(4.2 * len(predicciones), 3.8), squeeze=False)
    for eje, (nombre, (reales, probabilidades)) in zip(ejes[0], predicciones.items()):
        ConfusionMatrixDisplay.from_predictions(reales, probabilidades.argmax(1), ax=eje, colorbar=False,
                                                labels=list(range(len(clases))), display_labels=clases,
                                                cmap="Greens")
        eje.set(title=nombre_visible(nombre), xlabel="Clase predicha", ylabel="Clase real")
    fig.tight_layout()
    return fig


def graficar_comparacion(tabla):
    """Desempeño en prueba contra costo. Arriba a la izquierda es mejor."""
    columnas = ["Energía por imagen (mJ)", "Emisiones de entrenamiento (gCO2eq)", "Latencia en CPU (ms)"]
    fig, ejes = plt.subplots(1, len(columnas), figsize=(14, 4))
    for eje, columna in zip(ejes, columnas):
        for nombre, fila in tabla.iterrows():
            eje.scatter(fila[columna], fila["F1"], s=90, label=nombre)
        eje.set(xlabel=columna, ylabel="F1 en prueba")
        eje.grid(alpha=0.3)
    ejes[-1].legend()
    fig.suptitle("Arriba a la izquierda es mejor: mayor desempeño con menor costo")
    fig.tight_layout()
    return fig
