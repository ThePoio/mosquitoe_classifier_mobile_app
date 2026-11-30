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

La arquitectura objetivo es `vit_tiny_patch16_224`, ajustada con fine-tuning en dos etapas. Se comparará con al menos una alternativa mediante un experimento reproducible antes de afirmar ventajas de exactitud, latencia o tamaño.

```text
Foto o flujo de cámara
        │
        ▼
Preprocesamiento ImageNet (224 × 224)
        │
        ▼
ViT-Tiny ajustado (3 clases)
        │
        ▼
Probabilidades ──► clase / confianza baja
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

La instalación de dependencias y el entrenamiento se realizarán en fases posteriores, tras confirmar el origen y acceso a los datos.

1. Clona el repositorio y entra a su directorio.
2. Crea y activa un entorno virtual con Python 3.11.
3. Instala `requirements.txt` en el entorno de entrenamiento aprobado.
4. Configura acceso local a Kaggle y descarga los datos siguiendo `data/README.md`.
5. Ejecuta los comandos de preparación, entrenamiento y evaluación que se documentarán al completar esas fases.

Las semillas, rutas y parámetros se centralizarán en `configs/config.yaml`. No se subirán imágenes, credenciales ni pesos grandes.

## Demo

Comando de ejecución pendiente de definir al implementar y probar la PWA. La demo incluirá captura fotográfica y modo de cámara continuo, predicción de las tres probabilidades y aviso cuando la confianza máxima sea inferior a 0,6. El acceso a cámara exige HTTPS, salvo `localhost`.

## Video de respaldo

Pendiente: no se ha grabado ni proporcionado un video de la demo.

## Limitaciones

- No hay dataset local verificado, evaluación, prueba externa ni métricas.
- La prueba con al menos 20 fotos de teléfono requiere fotografías reales y etiquetas verificadas; aún no se ha realizado.
- No se conocen metadatos para auditoría por subgrupos.
- No se ha medido latencia en un teléfono ni comprobado el funcionamiento sin conexión.
- La clasificación de una foto no confirma especie, presencia de patógenos ni riesgo sanitario.

## Uso de IA generativa y créditos

Se usó un asistente de IA para estructurar este repositorio y redactar el esqueleto inicial. Se declarará el uso concreto de herramientas y código de terceros conforme se incorporen. La arquitectura, el modelo, los datos y los resultados deberán verificarse y reproducirse por el equipo.
