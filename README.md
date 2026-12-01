# Clasificación de mosquitos por género

## Problema y usuario

Proyecto académico de visión por computadora para clasificar fotografías de mosquitos en los géneros **Aedes**, **Anopheles** y **Culex**. Está dirigido a evaluación educativa y exploración preliminar de imágenes; no sustituye la identificación de una persona experta ni es una herramienta de diagnóstico o vigilancia de salud pública.

## Integrantes

| Nombre completo | Código |
|---|---|
| Pendiente de completar | Pendiente |

## Conjunto de datos

La fuente indicada es [Mosquitos Classification Images en Kaggle](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), versión 1, con licencia MIT declarada en la ficha. La auditoría local encontró 3.000 archivos válidos (1.000 por clase), cero corruptos y 1.919 copias exactas adicionales. Hay solo 402/639/40 archivos byte-únicos por clase AEDES/ANOPHELES/CULEX, una limitación importante para la generalización. Consulta el [datasheet](docs/datasheet.md) y [data/README.md](data/README.md). Los datos y las credenciales de Kaggle no se guardan en este repositorio.

La partición actual está guardada en `data/splits/manifest.csv` y el resumen de auditoría en `outputs/data_audit.json` (salida local ignorada por Git). Para repetir la auditoría sin particionar primero:

```powershell
python -m src.data_pipeline --data-dir data/Mosquito_dataset --audit-only
```

Tras revisar conteos, corrupción y duplicados en el informe, omite `--audit-only` para crear el manifiesto. La auditoría detecta duplicados exactos y posibles coincidencias perceptuales. Si se dispone de identificadores de ejemplar, escena o sesión, se pueden proporcionar mediante `--groups-csv`; el formato está descrito en [data/README.md](data/README.md). Sin esos metadatos no se puede garantizar la agrupación de fotografías distintas del mismo ejemplar.

## Arquitectura y justificación

Se compararán `vit_tiny_patch16_224` y `mobilenetv3_small_100` (MobileNetV3-Small) con pesos ImageNet. Para cada modelo se ejecutan los perfiles de aumento ligera y completa; ambas etapas de fine-tuning usan la misma partición y semilla. La selección se basa en F1 macro de validación, pérdida de validación y número de parámetros. Test queda reservado para evaluar una sola vez la configuración seleccionada. No se afirmará que un modelo es mejor para teléfono hasta medirlo también en dispositivos reales.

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

La aplicación prevista ofrecerá captura de una foto y clasificación continua desde la cámara, de modo que cubra tanto el uso móvil solicitado como el criterio de demo en flujo. Ambos modos requieren que el modelo entrenado y exportado esté disponible.

## Resultados principales

El dataset ya fue auditado y particionado, pero aún no se ha ejecutado entrenamiento ni evaluación. No se deben interpretar los valores vacíos como cero.

| Métrica en prueba | Resultado |
|---|---:|
| Exactitud | Pendiente |
| F1 macro | Pendiente |
| Precisión / recall / F1 por clase | Pendiente |
| Matriz de confusión | Pendiente |
| Error de calibración | Pendiente |

La prueba se evaluará una sola vez al final. No se usarán sus resultados para elegir hiperparámetros.

## Instalación y reproducción

El ajuste fino está preparado para ejecutarse en Google Colab con GPU T4 desde el notebook [entrenamiento_colab.ipynb](notebooks/entrenamiento_colab.ipynb). El notebook monta Google Drive solo cuando detecta Colab y concentra las rutas editables en una celda.

1. Copia el proyecto y `data/Mosquito_dataset/` a Google Drive, conservando el manifiesto.
2. En Colab, selecciona **Runtime > Change runtime type > T4 GPU**.
3. Abre y ejecuta `notebooks/entrenamiento_colab.ipynb` desde la carpeta del proyecto.
4. Revisa la comparacion por validacion antes de ejecutar la celda final de test.

El notebook instala `timm` y PyYAML solo si no están disponibles; no reemplaza PyTorch de Colab. La ejecución no se ha probado aún en Colab. Las semillas, hiperparámetros y perfiles de aumento se centralizan en `configs/config.yaml`. No se subirán imágenes, credenciales ni pesos grandes.

## Demo

Comando de ejecución pendiente de definir al implementar y probar la PWA. La demo incluirá captura fotográfica y modo de cámara continuo, predicción de las tres probabilidades y aviso cuando la confianza máxima sea inferior a 0,6. El acceso a cámara exige HTTPS, salvo `localhost`.

## Video de respaldo

Pendiente: no se ha grabado ni proporcionado un video de la demo.

## Limitaciones

- No hay entrenamiento, métricas de modelo ni prueba externa todavía.
- La clase CULEX tiene solo 40 hashes de imagen byte-únicos entre 1.000 archivos; sus métricas tendrán incertidumbre alta y el entrenamiento no crea nuevas capturas.
- La prueba con al menos 20 fotos de teléfono requiere fotografías reales y etiquetas verificadas; aún no se ha realizado.
- No se conocen metadatos para auditoría por subgrupos.
- No se ha medido latencia en un teléfono ni comprobado el funcionamiento sin conexión.
- La clasificación de una foto no confirma especie, presencia de patógenos ni riesgo sanitario.

## Uso de IA generativa y créditos

Se usó un asistente de IA para estructurar este repositorio y redactar el esqueleto inicial. Se declarará el uso concreto de herramientas y código de terceros conforme se incorporen. La arquitectura, el modelo, los datos y los resultados deberán verificarse y reproducirse por el equipo.
