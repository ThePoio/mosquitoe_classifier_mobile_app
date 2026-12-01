# Clasificación de mosquitos por género para brigadas de control de vectores

## Problema y usuario

La idea principal de la aplicación es que las brigadas contra enfermedades transmitidas por vectores tengan a mano una herramienta accesible para identificar el género del vector. Con esa información pueden detectar si existe una invasión anormal de especies en la zona. En ese caso habría que rotar los insecticidas hacia los que sean efectivos contra esas especies, o preparar los servicios de salud para la llegada de enfermedades poco habituales que transmiten esos géneros de vectores.

El sistema clasifica fotografías de mosquitos adultos en **Aedes** (dengue, zika, chikungunya), **Anopheles** (paludismo) y **Culex** (virus del Nilo Occidental, filariasis). Es una aplicación web instalable (PWA) que funciona sin conexión en el teléfono.

- **Usuario:** integrante de brigada de campo, con un teléfono.
- **Uso:** priorizar especímenes para confirmación de laboratorio.
- **No es una herramienta de diagnóstico** ni sustituye la identificación entomológica. Ver [caso sectorial](docs/caso_sector.md).

## Integrantes

| Nombre completo | Código |
|---|---|
| José Roberto Torres López | 221455113 |

## Conjunto de datos

[MosqVision-3K](https://doi.org/10.5281/zenodo.14238701), distribuido en Kaggle como [Mosquitos Classification Images](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), con licencia CC BY 4.0 ([atribución](data/LICENSE)).

- Tiene 3.000 imágenes de 224 × 224 px, 1.000 por clase, y ninguna corrupta.
- **Solo 1.081 son únicas** (402 / 639 / 40), y muchas de esas son rotaciones o espejos de la misma foto.
- Cada clase tiene un fondo característico.

Partición estratificada 2.430 / 270 / 300 con semilla 42 en [`data/splits/manifest_completo.csv`](data/splits/manifest_completo.csv). Hay también una partición filtrada sin duplicados ([`manifest.csv`](data/splits/manifest.csv)) como comparación.

Detalles: [datasheet](docs/datasheet.md) y [análisis de resultados](docs/analisis_resultados.md). Las imágenes no se suben al repositorio; ver [data/README.md](data/README.md).

## Arquitectura y justificación

```text
 Foto o cuadro de cámara (teléfono)
              │
              ▼
 Preprocesado: lado corto → 256, recorte central 224×224, RGB, normalización ImageNet
              │
              ▼
 ViT-Tiny/16 (5,5 M parámetros, preentrenado en ImageNet)
   parches 16×16 → 12 bloques transformer (3 cabezas) → token [CLS]
              │
              ▼
 Cabeza lineal (192 → 3) → softmax → {Aedes, Anopheles, Culex}
              │
              ▼
 App: clase + probabilidades; aviso si la confianza máxima es < 0,6
 (ONNX Runtime Web en el navegador, sin servidor)
```

**Entrenamiento:**
- **Fase 1:** backbone congelado, se entrena solo la cabeza durante 5 épocas.
- **Fase 2:** fine-tuning completo con AdamW (LR 1e-4 para el backbone y 1e-3 para la cabeza), warmup más coseno, label smoothing 0,1, drop path 0,1, precisión mixta y early stopping sobre la pérdida de validación.

**Por qué ViT-Tiny:** se comparó con **MobileNetV3-Small**, cada uno con aumento ligero y completo, en experimento propio y seleccionando solo con validación.
- ViT-Tiny con aumento ligero obtuvo la menor pérdida de validación (0,2915 frente a 0,2982 de MobileNetV3).
- Su cabeza congelada ya era mucho mejor (pérdida 0,377 frente a 0,620): sus *features* se transfieren mejor con pocos datos.
- MobileNetV3 es 3,6 veces más pequeño y queda como alternativa si la latencia en el teléfono no alcanza.

**Por qué la partición sin filtrar:** usa más fotos únicas (978 frente a 874, con las 40 de CULEX frente a 32) y sigue la partición planificada. En las imágenes nunca vistas, su evaluación honesta es igual a la de la versión filtrada. Los pros y contras están en el [análisis](docs/analisis_resultados.md#5-versión-filtrada-frente-a-versión-sin-filtrar).

## Resultados principales

Modelo `vit_tiny_patch16_224` con aumento ligero. La prueba se evaluó una sola vez.

| Evaluación | n | Exactitud | F1 macro | Precisión / recall por clase | ECE |
|---|---:|---:|---:|---|---:|
| Validación | 270 | 1,000 | 1,000 | 1,00 | 0,064 |
| Prueba completa | 300 | 1,000 | 1,000 | 1,00 | 0,064 |
| **Prueba limpia** (sin copia exacta en train/val) | 58 | 1,000 | 1,000 (AEDES, ANOPHELES) | 1,00 | 0,063 |
| Solo fondo visible (centro en gris) | 300 | 0,833 | — | AEDES 0,50; ANOPHELES 1,00; CULEX 1,00 | — |

Matriz de confusión de la prueba completa: `[[100, 0, 0], [0, 100, 0], [0, 0, 100]]`.

![Curvas](docs/figuras/entrenamiento_completo/curvas_entrenamiento.png)

> **Cómo leer estas cifras.** El 79 % de la prueba tiene una copia exacta en entrenamiento (CULEX 100 %), y muchas imágenes restantes son rotaciones de imágenes de entrenamiento. Además, el fondo basta para reconocer ANOPHELES y CULEX. **El 100 % no demuestra generalización a fotos de campo.** La prueba fuera de distribución está pendiente.

**Latencia** (CPU de escritorio, 1 hilo, lote 1): PyTorch 28,3 ms, ONNX fp32 24,6 ms, ONNX int8 14,1 ms (6,3 MB). Ver [robustez y despliegue](docs/robustez_y_despliegue.md).

## Instalación y reproducción

Requiere Python 3.12 y una GPU (Colab T4) para entrenar. Las semillas y los hiperparámetros están en [`configs/config.yaml`](configs/config.yaml).

```powershell
git clone https://github.com/ThePoio/mosquitoe_classifier_mobile_app.git; cd mosquitoe_classifier_mobile_app
pip install -r requirements.txt
# Descarga el dataset de Kaggle y descomprímelo en data/Mosquito_dataset/{AEDES,ANOPHELES,CULEX} (ver data/README.md)
jupyter nbconvert --to notebook --execute notebooks/entrenamiento_completo_colab.ipynb --output entrenamiento_completo_ejecutado.ipynb
python -m src.analisis_resultados
```

En Colab, sube el proyecto y el dataset a Drive y ejecuta [`entrenamiento_completo_colab.ipynb`](notebooks/entrenamiento_completo_colab.ipynb). La única celda de configuración detecta Colab y monta Drive. La ejecución registrada está en [`entrenamiento_completo_ejecutado_colab.ipynb`](notebooks/entrenamiento_completo_ejecutado_colab.ipynb).

## Cómo correr la demo

Primero exporta el modelo seleccionado (una sola vez):

```powershell
python -m src.export_onnx --checkpoint outputs/entrenamiento_completo/vit_tiny_patch16_224_ligera/best_model.pt
```

Después levanta la app:

```powershell
cd app; npm install; npm run dev -- --host 0.0.0.0
```

- Requiere Node.js LTS.
- En el teléfono, la cámara exige HTTPS; la carga de foto funciona también por HTTP en la red local.
- Instalación como PWA, HTTPS y caché sin conexión: [app/README.md](app/README.md).

## Video de respaldo

Pendiente de grabar (1–2 minutos de la demo funcionando).

## Limitaciones

- **Fuga entre particiones** por duplicados y rotaciones: las métricas internas son un techo optimista.
- **Atajo de fondo:** el modelo reconoce ANOPHELES y CULEX solo con el fondo.
- **CULEX** tiene solo 40 fotos únicas y ninguna imagen de prueba independiente.
- **Sin prueba fuera de distribución** con fotos de teléfono ni medición de latencia en teléfono (pendientes).
- **Sin metadatos** de región, especie, dispositivo o captura: no hay auditoría por subgrupos posible.
- Siempre responde uno de tres géneros, aunque la foto no sea un mosquito.
- No identifica especie, infección ni resistencia a insecticidas. Las decisiones requieren confirmación de laboratorio.

## Uso de IA generativa y créditos

- **IA generativa:**
  - Claude Code (Anthropic) se usó para estructurar el repositorio y escribir partes del código: pipeline de datos, entrenamiento, notebooks, exportación ONNX, PWA y script de análisis.
  - También se usó para depurar la carga del modelo en la app y para redactar la base de la documentación.
  - El integrante revisó, ejecutó el entrenamiento en Colab y validó los resultados.
- **Dataset:** MosqVision-3K de Md. Akmol Masud (CC BY 4.0), vía Kaggle.
- **Software:** PyTorch, [timm](https://github.com/huggingface/pytorch-image-models) (pesos de ViT-Tiny y MobileNetV3), ONNX y ONNX Runtime Web, Vite.
- **Método:** *attention rollout* de Abnar y Zuidema (2020), "Quantifying Attention Flow in Transformers".
