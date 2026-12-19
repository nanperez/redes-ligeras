"""Carga de imágenes, separación en entrenamiento y prueba, y particiones de validación cruzada."""
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .configuracion import CARPETA_DATOS, RAIZ

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NOMBRES_TRAIN = {"train", "training", "entrenamiento"}
NOMBRES_VAL = {"val", "valid", "validation", "validacion", "validación"}
NOMBRES_TEST = {"test", "testing", "prueba"}
MEDIA, DESVIACION = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # valores de ImageNet


@dataclass
class Datos:
    """Tablas de entrenamiento y prueba, con las columnas ruta, clase, grupo y etiqueta."""
    train: pd.DataFrame
    test: pd.DataFrame
    clases: list
    ya_separados: bool

    def resumen(self):
        return pd.DataFrame({"Entrenamiento": self.train["clase"].value_counts(),
                             "Prueba": self.test["clase"].value_counts()}).loc[self.clases]


# ------------------------------------------------------------
# Origen de las imágenes
# ------------------------------------------------------------
def generar_demo(destino, semilla, por_clase=200):
    """Dibuja semillas sintéticas. No representan semillas reales: las no viables tienden a ser
    más oscuras y con más manchas, con traslape entre clases."""
    azar = np.random.default_rng(semilla)
    fondo = (235, 235, 230)
    for clase, tono_medio, manchas_medias in (("viable", 150, 2), ("no_viable", 130, 5)):
        carpeta = destino / clase
        carpeta.mkdir(parents=True, exist_ok=True)
        for i in range(por_clase):
            tono = int(np.clip(azar.normal(tono_medio, 18), 70, 210))
            imagen = Image.new("RGB", (128, 128), fondo)
            dibujo = ImageDraw.Draw(imagen)
            ancho, alto = int(azar.integers(32, 48)), int(azar.integers(20, 32))
            dibujo.ellipse([64 - ancho, 64 - alto, 64 + ancho, 64 + alto],
                           fill=(tono, int(tono * 0.7), int(tono * 0.45)))
            for _ in range(azar.poisson(manchas_medias)):
                x, y = 64 + int(azar.integers(-22, 22)), 64 + int(azar.integers(-12, 12))
                radio = int(azar.integers(2, 5))
                dibujo.ellipse([x - radio, y - radio, x + radio, y + radio], fill=(60, 40, 30))
            imagen = imagen.rotate(float(azar.uniform(0, 360)), fillcolor=fondo)
            imagen.filter(ImageFilter.GaussianBlur(1)).save(carpeta / f"{clase}_{i:04d}.png")


def localizar_imagenes(cfg):
    """Devuelve la carpeta de las imágenes. Los archivos originales nunca se modifican."""
    if cfg.origen == "demo":
        destino = CARPETA_DATOS / "demo"
        generar_demo(destino, cfg.semilla)
        return destino

    ruta = Path(cfg.ruta)
    ruta = ruta if ruta.is_absolute() else RAIZ / ruta
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró {ruta}. Revisa el parámetro ruta.")
    es_zip = ruta.suffix.lower() == ".zip"
    en_drive = ruta.as_posix().startswith("/content/drive")
    if not es_zip and not en_drive:
        return ruta

    # Un .zip se extrae, y una carpeta de Google Drive se copia, en una carpeta temporal.
    # Así, la lectura desde Drive no altera las mediciones.
    destino = Path(tempfile.mkdtemp(prefix="redes_ligeras_"))
    if es_zip:
        with zipfile.ZipFile(ruta) as z:
            z.extractall(destino)
    else:
        shutil.copytree(ruta, destino, dirs_exist_ok=True)
    return destino


# ------------------------------------------------------------
# Lectura y separación
# ------------------------------------------------------------
def _subcarpetas(carpeta):
    return sorted(p for p in carpeta.iterdir() if p.is_dir() and not p.name.startswith((".", "__")))


def _buscar_raiz(carpeta):
    """Si hay una sola carpeta contenedora (común en los .zip), se entra en ella."""
    while len(_subcarpetas(carpeta)) == 1:
        carpeta = _subcarpetas(carpeta)[0]
    return carpeta


def _leer_clases(carpeta):
    filas = [(str(archivo), clase.name)
             for clase in _subcarpetas(carpeta)
             for archivo in sorted(clase.rglob("*"))
             if archivo.suffix.lower() in EXTENSIONES and not archivo.name.startswith(".")]
    return pd.DataFrame(filas, columns=["ruta", "clase"])


def _asignar_grupos(tabla, patron):
    """Grupo (semilla o lote) de cada imagen. Sin patrón, cada imagen es su propio grupo."""
    if patron is None:
        return tabla["ruta"]
    hallados = [re.search(patron, Path(ruta).name) for ruta in tabla["ruta"]]
    if None in hallados:
        ejemplo = Path(tabla["ruta"].iloc[hallados.index(None)]).name
        raise ValueError(f"patron_grupo no coincide con {hallados.count(None)} archivos, p. ej. {ejemplo}")
    return [m.group(1) if m.groups() else m.group(0) for m in hallados]


def _separar(tabla, cfg):
    """Separación estratificada en entrenamiento y prueba, sin dividir los grupos."""
    if cfg.patron_grupo is None:
        i_train, i_test = train_test_split(np.arange(len(tabla)), test_size=cfg.proporcion_test,
                                           stratify=tabla["clase"], random_state=cfg.semilla)
    else:
        partes = StratifiedGroupKFold(n_splits=max(2, round(1 / cfg.proporcion_test)), shuffle=True,
                                      random_state=cfg.semilla)
        i_train, i_test = next(partes.split(tabla, tabla["clase"], tabla["grupo"]))
    return tabla.iloc[i_train].reset_index(drop=True), tabla.iloc[i_test].reset_index(drop=True)


def cargar_datos(cfg):
    """Detecta si los datos ya están separados en train y test. Si no lo están, los separa."""
    raiz = _buscar_raiz(localizar_imagenes(cfg))
    carpetas = {p.name.lower(): p for p in _subcarpetas(raiz)}
    c_train, c_val, c_test = ([p for n, p in carpetas.items() if n in nombres]
                              for nombres in (NOMBRES_TRAIN, NOMBRES_VAL, NOMBRES_TEST))

    ya_separados = bool(c_train and c_test)
    if ya_separados:
        # La carpeta val se une a train, ya que se usa validación cruzada
        train = pd.concat([_leer_clases(p) for p in c_train + c_val], ignore_index=True)
        test = pd.concat([_leer_clases(p) for p in c_test], ignore_index=True)
        train["grupo"] = _asignar_grupos(train, cfg.patron_grupo)
        test["grupo"] = _asignar_grupos(test, cfg.patron_grupo)
    elif c_train or c_val or c_test:
        raise ValueError("La separación está incompleta: se necesitan las carpetas train y test, "
                         "o bien solo las carpetas de las clases.")
    else:
        tabla = _leer_clases(raiz)
        if tabla["clase"].nunique() < 2:
            raise ValueError(f"Se necesitan al menos dos carpetas de clase con imágenes en {raiz}.")
        tabla["grupo"] = _asignar_grupos(tabla, cfg.patron_grupo)
        train, test = _separar(tabla, cfg)

    clases = sorted(train["clase"].unique())
    if len(clases) < 2:
        raise ValueError("Se necesitan al menos dos clases en entrenamiento.")
    if set(test["clase"]) != set(clases):
        raise ValueError(f"Las clases no coinciden. Train: {clases}. Test: {sorted(test['clase'].unique())}")
    if set(train["grupo"]) & set(test["grupo"]):
        raise ValueError("Hay imágenes de un mismo grupo en entrenamiento y en prueba.")
    for tabla in (train, test):
        tabla["etiqueta"] = tabla["clase"].map(clases.index)
    return Datos(train, test, clases, ya_separados)


def crear_particiones(datos, cfg):
    """Particiones estratificadas de validación cruzada. Son las mismas para todos los modelos."""
    minimo = datos.train.groupby("clase")["grupo"].nunique().min()
    if cfg.k_particiones > minimo:
        raise ValueError(f"k_particiones debe ser como máximo {minimo}, de acuerdo con los datos disponibles.")
    con_grupos = cfg.patron_grupo is not None
    separador = (StratifiedGroupKFold if con_grupos else StratifiedKFold)(
        n_splits=cfg.k_particiones, shuffle=True, random_state=cfg.semilla)
    return list(separador.split(datos.train, datos.train["etiqueta"],
                                datos.train["grupo"] if con_grupos else None))


# ------------------------------------------------------------
# Conversión de las imágenes para PyTorch
# ------------------------------------------------------------
def crear_transformacion(cfg, entrenamiento):
    pasos = [transforms.Resize((cfg.tamano_imagen, cfg.tamano_imagen))]
    if entrenamiento and cfg.aumento_datos:
        pasos += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                  transforms.RandomRotation(20), transforms.ColorJitter(brightness=0.1, contrast=0.1)]
    return transforms.Compose(pasos + [transforms.ToTensor(), transforms.Normalize(MEDIA, DESVIACION)])


class ConjuntoImagenes(Dataset):
    """Lee las imágenes indicadas en una tabla con las columnas ruta y etiqueta."""

    def __init__(self, tabla, transformacion):
        self.rutas = tabla["ruta"].tolist()
        self.etiquetas = tabla["etiqueta"].tolist()
        self.transformacion = transformacion

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as imagen:
            return self.transformacion(imagen.convert("RGB")), self.etiquetas[i]


def crear_cargador(tabla, cfg, entrenamiento):
    lote = cfg.tamano_lote
    return DataLoader(ConjuntoImagenes(tabla, crear_transformacion(cfg, entrenamiento)),
                      batch_size=lote, shuffle=entrenamiento,
                      num_workers=cfg.procesos_lectura, persistent_workers=cfg.procesos_lectura > 0,
                      pin_memory=torch.cuda.is_available(),
                      # Un último lote de una sola imagen provoca un error en la normalización por lotes
                      drop_last=entrenamiento and len(tabla) > lote and len(tabla) % lote == 1)
