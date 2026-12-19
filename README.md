# Redes ligeras para predecir la viabilidad de semillas

Código del Entregable 8.1. Se comparan MobileNetV2 y ShuffleNetV2, con ResNet18 como modelo de referencia, considerando el desempeño, la memoria, la latencia, el consumo de energía y la emisión de carbono.

## Estructura

```
Redes Ligeras/
├── config/
│   └── configuracion.yaml    Datos a usar e hiperparámetros
├── datos/
│   └── semillas/             AQUÍ van las imágenes
├── redes_ligeras/            Funciones del proyecto
│   ├── configuracion.py      Lee y comprueba la configuración
│   ├── datos.py              Carga, separación en train/test y particiones
│   ├── modelos.py            Arquitecturas disponibles
│   ├── entrenamiento.py      Entrenamiento de un modelo
│   ├── evaluacion.py         Predicción y métricas
│   ├── medicion.py           Energía, emisiones y latencia
│   ├── graficas.py           Figuras
│   └── experimento.py        Une las etapas y guarda los resultados
├── cuadernos/
│   └── experimento.ipynb     Experimento paso a paso (computadora o Colab)
├── pruebas/
│   └── test_proyecto.py      Comprobaciones automáticas del código
├── resultados/               Una carpeta por ejecución, con fecha y hora
├── main.py                   Ejecuta todo el experimento
└── requirements.txt          Versiones de las bibliotecas
```

## Uso

### 1. Colocar las imágenes

Sin separar (se reserva 20 % para prueba):

```
datos/semillas/viable/
datos/semillas/no_viable/
```

Ya separadas (se respeta la separación):

```
datos/semillas/train/viable/    datos/semillas/train/no_viable/
datos/semillas/test/viable/     datos/semillas/test/no_viable/
```

El nombre de cada carpeta es el nombre de la clase. Si hay varias imágenes de una misma semilla, configura `patron_grupo` para que no queden repartidas entre entrenamiento y prueba.

### 2. Ejecutar

**Opción A. Cuaderno:** abre `cuadernos/experimento.ipynb` en VS Code con el kernel `redes_ligeras`, o en Jupyter:

```powershell
cd "C:\Users\nancy\OneDrive\Documentos\Redes Ligeras"
& "C:\Users\nancy\miniconda3\envs\redes_ligeras\python.exe" -m jupyter lab cuadernos/experimento.ipynb
```

Los datos se indican en la celda 2.1 y los hiperparámetros en la 3.1. Los valores de esas celdas tienen prioridad sobre el archivo YAML.

**Opción B. Terminal:** edita `config/configuracion.yaml` (por ejemplo, `origen: carpeta`) y ejecuta:

```powershell
cd "C:\Users\nancy\OneDrive\Documentos\Redes Ligeras"
& "C:\Users\nancy\miniconda3\envs\redes_ligeras\python.exe" main.py
```

**Opción C. Google Colab:** sube la carpeta completa del proyecto a Google Drive, abre el cuaderno con Colab y selecciona una GPU.

### 3. Revisar los resultados

En `resultados/<fecha_hora>/`:

| Archivo | Contenido |
|---|---|
| `validacion_cruzada*.csv` | Métricas por partición, resumen y costo |
| `prueba.csv` | Desempeño final, tamaño, latencia, energía y emisiones |
| `prueba_por_clase.txt` | Precisión, sensibilidad y F1 por clase |
| `separacion_datos.csv` | Imágenes usadas en entrenamiento y en prueba |
| `configuracion.json` | Parámetros y equipo utilizados |
| `*.png`, `*.pt` | Gráficas y modelos entrenados |

## Metodología

1. Los datos se separan en entrenamiento y prueba, de manera estratificada.
2. Con los datos de entrenamiento se realiza la validación cruzada, con las mismas particiones, épocas e hiperparámetros para todos los modelos.
3. Cada modelo se entrena con todo el conjunto de entrenamiento y se evalúa una sola vez en prueba.
4. La energía y las emisiones se registran con CodeCarbon, con la intensidad de carbono de México. El consumo del procesador y de la memoria suele ser una estimación, por lo que los valores sirven para comparar modelos en el mismo equipo.

Con `origen: demo` se generan dibujos sintéticos para comprobar el código. Sus carpetas de resultados terminan en `_demo` y no deben reportarse.

## Agregar otro modelo

Añade una línea a `REGISTRO` en `redes_ligeras/modelos.py` con el nombre de la red en torchvision y la ubicación de su última capa. Después inclúyelo en `modelos`, en la configuración.

## Mantenimiento

Comprobar el código después de modificarlo:

```powershell
& "C:\Users\nancy\miniconda3\envs\redes_ligeras\python.exe" -m unittest discover pruebas
```

Volver a crear el entorno en otro equipo con GPU NVIDIA:

```powershell
conda create -n redes_ligeras --override-channels -c conda-forge python=3.11 pip
conda activate redes_ligeras
pip install -r requirements.txt
```
