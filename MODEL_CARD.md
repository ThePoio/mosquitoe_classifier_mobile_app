# Model card: clasificación de mosquitos por género

## Estado

**Entrenado y evaluado; validación externa pendiente.** Se ejecutó el ajuste fino y la evaluación reservada descrita abajo. No se ha probado aún con fotos nuevas ni medido en teléfonos reales.

## Uso previsto

Demostración académica de clasificación de imágenes en las clases Aedes, Anopheles y Culex. El resultado es una sugerencia visual para aprendizaje y experimentación, no una identificación taxonómica confirmada.

## Usos no previstos

- Diagnóstico clínico o decisiones de salud pública.
- Determinar si un mosquito transmite una enfermedad.
- Identificación de especie, sexo, resistencia a insecticidas o nivel de riesgo.
- Decisiones que afecten a personas o comunidades sin revisión experta.

## Datos

La fuente es [Mosquitos Classification Images en Kaggle](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), versión 1. La licencia oficial del dataset verificada por el proyecto es [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode); la atribución está en [data/LICENSE](data/LICENSE). La ficha de Kaggle muestra MIT en sus metadatos; los términos de las plataformas de origen citadas aún deben revisarse antes de redistribuir imágenes o derivados. La auditoría local encontró 1.000 archivos válidos por clase y ninguno corrupto, pero solo 402/639/40 hashes SHA-256 únicos para AEDES/ANOPHELES/CULEX. Se detectaron 1.919 copias exactas adicionales. Estos datos y sus limitaciones se detallan en [docs/datasheet.md](docs/datasheet.md).

## Modelo y entrenamiento

Se compararon `vit_tiny_patch16_224` y `mobilenetv3_small_100` con dos fases (cabeza congelada y fine-tuning completo) y aumentos ligera/completa. Se seleccionó `vit_tiny_patch16_224` con aumento ligero por validación y se evaluó el test reservado una sola vez. Los pesos y métricas de esta ejecución están en `outputs/comparacion_colab/`; la configuración está en `configs/config.yaml`.

## Rendimiento

En test se midieron exactitud 1,00 y F1 macro 1,00 (110 imágenes; ECE 0,064). La muestra de test incluye solo 41 AEDES, 65 ANOPHELES y 4 CULEX byte-únicos; por ello, estos valores no demuestran generalización, en especial para CULEX. Robustez, calibración externa y latencia en teléfonos siguen pendientes. Ver [outputs/comparacion_colab/test_metrics.json](outputs/comparacion_colab/test_metrics.json) para métricas completas.

## Sesgos y limitaciones

La cobertura de fuentes, dispositivos, fondos, iluminación, regiones, etapas de vida y variación dentro de cada género aún no se conoce. La fuerte repetición de archivos, especialmente en Culex, limita la diversidad efectiva y puede inflar métricas si se ignora. Las particiones actuales agrupan duplicados exactos y candidatos perceptuales; no se dispone de metadatos para agrupar fotos distintas del mismo ejemplar. Un umbral de confianza no garantiza que la predicción sea correcta.

## Mitigaciones previstas

Documentar las licencias y revisar los términos de las fuentes originales; inspeccionar calidad y duplicados; particionar de forma estratificada y agrupada cuando los datos lo permitan; evaluar subgrupos solo con metadatos reales; publicar errores y limitaciones; avisar en la interfaz ante confianza baja; y restringir el uso a fines educativos hasta contar con validación externa.
