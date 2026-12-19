"""Pruebas rápidas del proyecto, con imágenes generadas en una carpeta temporal.

Uso, desde la carpeta del proyecto:
    python -m unittest discover pruebas
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redes_ligeras.configuracion import Configuracion, cargar_configuracion
from redes_ligeras.datos import cargar_datos, crear_particiones
from redes_ligeras.entrenamiento import entrenar
from redes_ligeras.modelos import REGISTRO


class PruebasProyecto(unittest.TestCase):
    def setUp(self):
        self.carpeta = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.carpeta, ignore_errors=True)
        self.azar = np.random.default_rng(0)

    def crear(self, ruta, n, formato="img{:03d}.png"):
        destino = self.carpeta / ruta
        destino.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            pixeles = self.azar.integers(0, 255, (20, 24, 3), dtype=np.uint8)
            Image.fromarray(pixeles).save(destino / formato.format(i))

    def cfg(self, ruta, **cambios):
        return Configuracion(origen="carpeta", ruta=str(self.carpeta / ruta), **cambios)

    def test_configuracion_del_proyecto(self):
        self.assertIsInstance(cargar_configuracion(), Configuracion)

    def test_configuracion_invalida(self):
        with self.assertRaises(ValueError):
            Configuracion(modelos=["inexistente"])

    def test_datos_sin_separar(self):
        self.crear("A/viable", 40)
        self.crear("A/no_viable", 20)
        datos = cargar_datos(self.cfg("A"))
        self.assertFalse(datos.ya_separados)
        self.assertEqual((len(datos.train), len(datos.test)), (48, 12))
        self.assertEqual(datos.test["clase"].value_counts().to_dict(), {"viable": 8, "no_viable": 4})
        self.assertFalse(set(datos.train["ruta"]) & set(datos.test["ruta"]))

    def test_datos_en_zip(self):
        self.crear("A/viable", 10)
        self.crear("A/no_viable", 10)
        shutil.make_archive(str(self.carpeta / "A"), "zip", self.carpeta, "A")
        datos = cargar_datos(self.cfg("A.zip"))
        self.assertEqual((len(datos.train), len(datos.test)), (16, 4))

    def test_datos_ya_separados(self):
        for clase in ("viable", "no_viable"):
            self.crear(f"B/train/{clase}", 20)
            self.crear(f"B/val/{clase}", 5)
            self.crear(f"B/test/{clase}", 8)
        datos = cargar_datos(self.cfg("B"))
        self.assertTrue(datos.ya_separados)
        self.assertEqual((len(datos.train), len(datos.test)), (50, 16))

    def test_separacion_incompleta(self):
        for conjunto in ("train", "val"):
            self.crear(f"C/{conjunto}/viable", 5)
            self.crear(f"C/{conjunto}/no_viable", 5)
        with self.assertRaises(ValueError):
            cargar_datos(self.cfg("C"))

    def test_los_grupos_no_se_dividen(self):
        for lado in "ab":      # dos imágenes de cada semilla
            self.crear("D/viable", 20, "v_semilla{:03d}_" + lado + ".png")
            self.crear("D/no_viable", 20, "n_semilla{:03d}_" + lado + ".png")
        cfg = self.cfg("D", patron_grupo=r"(\w_semilla\d+)")
        datos = cargar_datos(cfg)
        self.assertFalse(set(datos.train["grupo"]) & set(datos.test["grupo"]))
        grupos = datos.train["grupo"]
        for i_train, i_val in crear_particiones(datos, cfg):
            self.assertFalse(set(grupos.iloc[i_train]) & set(grupos.iloc[i_val]))

    def test_entrenamiento_de_cada_modelo(self):
        self.crear("E/viable", 10)
        self.crear("E/no_viable", 10)
        self.crear("E/vacia", 10)      # tres clases
        for congelar in (False, True):
            cfg = self.cfg("E", preentrenado=False, congelar_base=congelar, epocas=1, tamano_lote=8,
                           tamano_imagen=64)
            datos = cargar_datos(cfg)
            for nombre in REGISTRO:
                with self.subTest(modelo=nombre, congelar=congelar):
                    _, metricas, historial = entrenar(nombre, 3, cfg, torch.device("cpu"), datos.train, datos.test)
                    self.assertTrue(0 <= metricas["F1"] <= 1)
                    self.assertEqual(len(historial), 1)


if __name__ == "__main__":
    unittest.main()
