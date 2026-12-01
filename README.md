# Clasificación de mosquitos por género

## Problema y usuario

Proyecto académico de visión por computadora para clasificar fotografías de mosquitos en los géneros **Aedes**, **Anopheles** y **Culex**. Está dirigido a evaluación educativa y exploración preliminar de imágenes; no sustituye la identificación de una persona experta ni es una herramienta de diagnóstico o vigilancia de salud pública.

## Integrantes

| Nombre completo | Código |
|---|---|
| José Roberto Torres López | 221455113 |

## Conjunto de datos

La fuente indicada es [Mosquitos Classification Images en Kaggle](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), versión 1. La licencia oficial del dataset verificada por el proyecto es [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode); su atribución está en [data/LICENSE](data/LICENSE). La ficha de Kaggle muestra MIT en sus metadatos; los términos de las plataformas originales citadas deben revisarse antes de redistribuir imágenes o derivados. La auditoría local encontró 3.000 archivos válidos (1.000 por clase), cero corruptos y 1.919 copias exactas adicionales. Hay solo 402/639/40 archivos byte-únicos por clase AEDES/ANOPHELES/CULEX, una limitación importante para la generalización. Consulta el [datasheet](docs/datasheet.md) y [data/README.md](data/README.md). Los datos y las credenciales de Kaggle no se guardan en este repositorio.

La partición actual está guardada en `data/splits/manifest.csv` y el resumen de auditoría en `outputs/data_audit.json` (salida local ignorada por Git). Para repetir la auditoría sin particionar primero:

```powershell
python -m src.data_pipeline --data-dir data/Mosquito_dataset --audit-only
```

Tras revisar conteos, corrupción y duplicados en el informe, omite `--audit-only` para crear el manifiesto. La auditoría detecta duplicados exactos y posibles coincidencias perceptuales. Si se dispone de identificadores de ejemplar, escena o sesión, se pueden proporcionar mediante `--groups-csv`; el formato está descrito en [data/README.md](data/README.md). Sin esos metadatos no se puede garantizar la agrupación de fotografías distintas del mismo ejemplar.

## Arquitectura y justificación

Se compararon `vit_tiny_patch16_224` y `mobilenetv3_small_100` (MobileNetV3-Small) con los perfiles de aumento ligera y completa. Se seleccionó `vit_tiny_patch16_224` con aumento ligero usando validación y se evaluó el test una sola vez. En test obtuvo exactitud y F1 macro de 1,00 sobre 110 imágenes; CULEX aporta solo cuatro imágenes byte-únicas, así que estas cifras no prueban generalización. No se afirma que el modelo sea adecuado para teléfonos sin pruebas de dispositivo.

```text
Foto o flujo de cámara
        │
        ▼
Preprocesamiento ImageNet (224 × 224)
        ├──► ViT-Tiny ajustado
        │
        └──► MobileNetV3-Small ajustado
                    │
        ▼
Probabilidades de la arquitectura seleccionada ──► clase / confianza baja
```

La PWA implementa captura de una foto y clasificación continua desde la cámara, con inferencia ONNX en el navegador; requiere que el modelo exportado esté disponible. La latencia y el funcionamiento sin conexión deben comprobarse en teléfonos reales.

## Resultados principales

El ajuste fino y la evaluación reservada ya se ejecutaron. Los pesos y resultados están en `outputs/comparacion_colab/`, excluidos de Git.

| Métrica en prueba | Resultado |
|---|---:|
| Exactitud | 1,00 |
| F1 macro | 1,00 |
| Precisión / recall / F1 por clase | 1,00 por clase |
| Matriz de confusión | [[41, 0, 0], [0, 65, 0], [0, 0, 4]] |
| Error de calibración (ECE) | 0,064 |

La prueba se evaluó una sola vez (110 imágenes); CULEX representa solo cuatro imágenes byte-únicas. Estas cifras no demuestran generalización externa. Los detalles están en `outputs/comparacion_colab/test_metrics.json`.

## Instalación y reproducción

El ajuste fino se ejecutó en Google Colab con GPU T4; la ejecución registrada está en [entrenamiento_colab_terminado.ipynb](notebooks/entrenamiento_colab_terminado.ipynb) y sus artefactos en `outputs/comparacion_colab/`. El notebook reproducible [entrenamiento_colab.ipynb](notebooks/entrenamiento_colab.ipynb) concentra las rutas editables en una celda.

1. Copia el proyecto y `data/Mosquito_dataset/` a Google Drive, conservando el manifiesto.
2. En Colab, selecciona **Runtime > Change runtime type > T4 GPU**.
3. Abre y ejecuta `notebooks/entrenamiento_colab.ipynb` desde la carpeta del proyecto.
4. Revisa la comparacion por validacion antes de ejecutar la celda final de test.

El notebook instala `timm` y PyYAML solo si no están disponibles; no reemplaza PyTorch de Colab. Las semillas, hiperparámetros y perfiles de aumento se centralizan en `configs/config.yaml`. No se subirán imágenes, credenciales ni pesos grandes.

## Demo

La PWA y los pasos para exportar y ejecutar el modelo están en [app/README.md](app/README.md). El acceso a cámara exige HTTPS, salvo `localhost`. La latencia y el funcionamiento en dispositivos reales siguen pendientes de medir.

## Video de respaldo

Pendiente: no se ha grabado ni proporcionado un video de la demo.

## Limitaciones

- La prueba disponible contiene solo cuatro imágenes byte-únicas de CULEX; hace falta una validación externa mayor.
- La clase CULEX tiene solo 40 hashes de imagen byte-únicos entre 1.000 archivos; sus métricas tendrán incertidumbre alta y el entrenamiento no crea nuevas capturas.
- La prueba con al menos 20 fotos de teléfono requiere fotografías reales y etiquetas verificadas; aún no se ha realizado.
- No se conocen metadatos para auditoría por subgrupos.
- No se ha medido latencia en un teléfono ni validado aún el uso sin conexión en un dispositivo real.
- La clasificación de una foto no confirma especie, presencia de patógenos ni riesgo sanitario.

## Uso de IA generativa y créditos

Se usó un asistente de IA para estructurar este repositorio y redactar el esqueleto inicial. Se declarará el uso concreto de herramientas y código de terceros conforme se incorporen. La arquitectura, el modelo, los datos y los resultados deberán verificarse y reproducirse por el equipo.
