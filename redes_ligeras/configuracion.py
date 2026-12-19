"""Lectura y comprobación de la configuración del experimento."""
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent          # carpeta del proyecto
CARPETA_DATOS = RAIZ / "datos"
CARPETA_RESULTADOS = RAIZ / "resultados"


@dataclass(frozen=True)
class Configuracion:
    """Parámetros del experimento. Su descripción está en config/configuracion.yaml."""
    origen: str = "demo"
    ruta: str = "datos/semillas"
    proporcion_test: float = 0.20
    patron_grupo: str | None = None

    modelos: tuple = ("mobilenet_v2", "shufflenet_v2_x1_0", "resnet18")
    preentrenado: bool = True
    congelar_base: bool = False

    k_particiones: int = 5
    epocas: int = 15
    tamano_lote: int = 32
    tasa_aprendizaje: float = 3e-4
    decaimiento_pesos: float = 1e-4
    tamano_imagen: int = 224
    pesos_por_clase: bool = True
    aumento_datos: bool = True

    pais: str = "MEX"
    segundos_medicion: float = 30

    semilla: int = 42
    procesos_lectura: int = 0
    guardar_modelos: bool = True

    def __post_init__(self):
        from .modelos import REGISTRO

        object.__setattr__(self, "modelos", tuple(self.modelos))
        # YAML lee valores como 3e-4 como texto, por lo que se convierten a número
        for nombre in ("proporcion_test", "tasa_aprendizaje", "decaimiento_pesos"):
            object.__setattr__(self, nombre, float(getattr(self, nombre)))

        if self.origen not in ("demo", "carpeta"):
            raise ValueError('origen debe ser "demo" o "carpeta".')
        if not 0 < self.proporcion_test < 1:
            raise ValueError("proporcion_test debe estar entre 0 y 1.")
        desconocidos = set(self.modelos) - set(REGISTRO)
        if desconocidos or not self.modelos:
            raise ValueError(f"Modelos no disponibles: {sorted(desconocidos)}. Opciones: {list(REGISTRO)}")
        if self.k_particiones < 2 or self.epocas < 1 or self.tamano_lote < 2:
            raise ValueError("Se requiere k_particiones >= 2, epocas >= 1 y tamano_lote >= 2.")

    def cambiar(self, **cambios):
        """Devuelve una copia con los valores indicados."""
        return replace(self, **cambios)

    def a_diccionario(self):
        return {**asdict(self), "modelos": list(self.modelos)}


def cargar_configuracion(ruta=RAIZ / "config" / "configuracion.yaml"):
    """Lee el archivo YAML. Las secciones solo sirven para organizarlo."""
    with open(ruta, encoding="utf-8") as archivo:
        secciones = yaml.safe_load(archivo)
    valores = {clave: valor for seccion in secciones.values() for clave, valor in seccion.items()}
    desconocidos = set(valores) - {campo.name for campo in fields(Configuracion)}
    if desconocidos:
        raise ValueError(f"Parámetros desconocidos en {ruta}: {sorted(desconocidos)}")
    return Configuracion(**valores)
