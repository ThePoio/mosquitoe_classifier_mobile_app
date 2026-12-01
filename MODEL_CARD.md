# Model card: clasificación de mosquitos por género

## Estado

**En preparación.** No se ha entrenado ni evaluado un modelo en este repositorio. No hay métricas que reportar.

## Uso previsto

Demostración académica de clasificación de imágenes en las clases Aedes, Anopheles y Culex. El resultado es una sugerencia visual para aprendizaje y experimentación, no una identificación taxonómica confirmada.

## Usos no previstos

- Diagnóstico clínico o decisiones de salud pública.
- Determinar si un mosquito transmite una enfermedad.
- Identificación de especie, sexo, resistencia a insecticidas o nivel de riesgo.
- Decisiones que afecten a personas o comunidades sin revisión experta.

## Datos

La fuente es [Mosquitos Classification Images en Kaggle](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), versión 1, con licencia MIT declarada en la ficha; los términos de las fuentes originales aún requieren revisión. La auditoría local encontró 1.000 archivos válidos por clase y ninguno corrupto, pero solo 402/639/40 hashes SHA-256 únicos para AEDES/ANOPHELES/CULEX. Se detectaron 1.919 copias exactas adicionales. Estos datos y sus limitaciones se detallan en [docs/datasheet.md](docs/datasheet.md).

## Modelo y entrenamiento

Se comparan `timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=3)` y `mobilenetv3_small_100` con dos fases (cabeza congelada y fine-tuning completo) y aumentos ligera/completa. La selección se realiza solo por validación y test se evalúa una vez para la opción elegida. El notebook [notebooks/entrenamiento_colab.ipynb](notebooks/entrenamiento_colab.ipynb) está preparado para Colab T4; todavía no se ha ejecutado. La configuración está en `configs/config.yaml`.

## Rendimiento

Exactitud, F1 macro, métricas por clase, matriz de confusión, calibración, robustez y latencia: **pendientes**. No usar la ausencia de cifras como evidencia de buen rendimiento.

## Sesgos y limitaciones

La cobertura de fuentes, dispositivos, fondos, iluminación, regiones, etapas de vida y variación dentro de cada género aún no se conoce. La fuerte repetición de archivos, especialmente en Culex, limita la diversidad efectiva y puede inflar métricas si se ignora. Las particiones actuales agrupan duplicados exactos y candidatos perceptuales; no se dispone de metadatos para agrupar fotos distintas del mismo ejemplar. Un umbral de confianza no garantiza que la predicción sea correcta.

## Mitigaciones previstas

Verificar licencias y etiquetas; inspeccionar calidad y duplicados; particionar de forma estratificada y agrupada cuando los datos lo permitan; evaluar subgrupos solo con metadatos reales; publicar errores y limitaciones; avisar en la interfaz ante confianza baja; y restringir el uso a fines educativos hasta contar con validación externa.
