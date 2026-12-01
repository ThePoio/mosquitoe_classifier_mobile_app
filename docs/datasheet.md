# Datasheet del conjunto de datos

## 1. Motivación y selección (criterio B1)

- **Por qué este dataset:** es un conjunto público, con licencia abierta, de fotografías de mosquitos adultos etiquetadas en los tres géneros de mayor importancia sanitaria: *Aedes* (dengue, zika, chikungunya), *Anopheles* (paludismo) y *Culex* (virus del Nilo Occidental, filariasis). Esos son justamente los géneros que una brigada de control de vectores necesita distinguir para detectar una invasión anormal (ver `caso_sector.md`).
- **Representatividad para el usuario real:** parcial. Las imágenes muestran especímenes completos fotografiados de cerca sobre una superficie, que es el escenario de uso de la app (mosquito inmóvil, fondo uniforme). Pero cada género aparece sobre un fondo característico y no hay fotos de campo tomadas con teléfono, así que el dataset **no** cubre la variabilidad real de las brigadas.
- El evaluador del curso autorizó usar un dataset de Kaggle.

## 2. Origen, versión y licencia

- **Distribución usada:** [Kaggle, Mosquitos Classification Images](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), versión 1.
- **Fuente original:** Masud, M. A. (2024), [MosqVision-3K en Zenodo](https://doi.org/10.5281/zenodo.14238701), publicado el 28 de noviembre de 2024. Zenodo menciona como fuentes MosquitoAlert.com, Mendeley Data, IEEE DataPort y Dryad Digital Repository.
- **Licencia:** [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode); atribución en [data/LICENSE](../data/LICENSE). Los metadatos de Kaggle indican MIT; se documenta la discrepancia y se usa la licencia de la fuente original. No se verificó la licencia de cada plataforma de origen.
- **Discrepancia conocida:** Zenodo declara 3.000 imágenes, pero sus cantidades por fuente (1.234 + 876 + 748 + 600) suman 3.458. No se puede saber si hay solapamientos; prevalece el conteo del archivo descargado.
- **Acceso:** las imágenes no se redistribuyen en este repositorio. Se descargan desde Kaggle a `data/Mosquito_dataset/` (ver [data/README.md](../data/README.md)).

## 3. Composición (criterio B2)

| Clase | Archivos | Imágenes únicas (SHA-256) | Copias redundantes |
|---|---:|---:|---:|
| AEDES | 1.000 | 402 | 598 |
| ANOPHELES | 1.000 | 639 | 361 |
| CULEX | 1.000 | **40** | 960 |
| **Total** | **3.000** | **1.081** | **1.919** |

![Distribución](figuras/datos/distribucion_clases.png)

- Formato: JPEG de 224 × 224 px, RGB. Ningún archivo corrupto; no hay imágenes idénticas con etiquetas distintas.
- Los archivos se llaman `transformed_XXXX.jpg`. Además de las copias exactas, muchas imágenes "distintas" son **rotaciones o espejos de la misma foto**: el 69 % de la prueba filtrada tiene una variante rotada o espejada en entrenamiento (ver `analisis_resultados.md`, sección 4). El dataset publicado parece estar ya aumentado a partir de un número menor de fotos originales.
- **Desbalance real:** con 1.000 archivos por clase el conjunto parece equilibrado, pero en fotos únicas la relación ANOPHELES : AEDES : CULEX es 16 : 10 : 1.

## 4. Proceso de captura y etiquetado

- **Captura:** imágenes multi-fuente según Zenodo. No hay metadatos por imagen de dispositivo, país, fecha, especie, sexo ni estado del espécimen; no se infieren ni se inventan.
- **Etiquetado:** las etiquetas de género vienen de la carpeta de cada imagen, definidas por el autor del dataset y por las plataformas de origen. No se documenta quién etiquetó ni con qué protocolo (por ejemplo, claves taxonómicas o verificación por expertos).

## 5. Representación por subgrupo

No hay metadatos de subgrupo (fuente, dispositivo, región, iluminación), así que **no se puede hacer una auditoría por subgrupos con variables reales**. `eval/auditoria_subgrupos.ipynb` lo indicará así en lugar de inventar categorías.

Observación visual, no un metadato: el **fondo** varía de forma sistemática con la clase. CULEX aparece casi siempre sobre la misma tela o papel blanco texturizado, AEDES sobre superficies lisas claras y ANOPHELES sobre superficies grises o beige más variadas. Con solo el fondo visible, el modelo acierta el 100 % de ANOPHELES y CULEX. El fondo funciona, en la práctica, como un subgrupo confundido con la clase.

## 6. Revisión manual de etiquetas (criterio B5) — pendiente de completar por el equipo

Se preparó una muestra aleatoria de 24 imágenes (8 por clase, semilla 42) en `figuras/datos/muestras_revision_etiquetas.png`. Las rutas están en `outputs/analisis/resumen.json` (`muestras_revision_etiquetas`).

![Muestras](figuras/datos/muestras_revision_etiquetas.png)

**Protocolo:** para cada imagen, un integrante (idealmente con apoyo de una clave taxonómica o de personal entomológico) verifica el género con rasgos visibles:
- *Aedes*: escamas blancas sobre fondo negro en tórax y patas; abdomen puntiagudo.
- *Anopheles*: palpos tan largos como la proboscis; alas con manchas; postura inclinada en reposo.
- *Culex*: coloración parda uniforme; abdomen romo; palpos cortos en hembras.

Para cada imagen se registra: correcta, incorrecta o indeterminable.

| Clase | Revisadas | Correctas | Incorrectas | Indeterminables | % error |
|---|---:|---:|---:|---:|---:|
| AEDES | 8 | — | — | — | — |
| ANOPHELES | 8 | — | — | — | — |
| CULEX | 8 | — | — | — | — |

Corrección aplicada: — (pendiente). Si se encuentran errores, se moverá el archivo a su carpeta correcta y se regenerará el manifiesto. Esto no debe hacerse después de ver los resultados de prueba con el fin de mejorarlos.

## 7. Particiones y prevención de fuga (criterio B3)

Se versionan dos particiones, ambas estratificadas por clase con semilla 42:

| | `manifest.csv` (filtrada) | `manifest_completo.csv` (sin filtrar, **usada por el modelo desplegado**) |
|---|---|---|
| Método | `src/data_pipeline.py`: agrupa copias exactas y casi-duplicados perceptuales (dHash, distancia ≤ 4); ningún grupo cruza particiones; se usa una imagen por hash dentro de cada partición | `notebooks/entrenamiento_completo_colab.ipynb`: 10 % prueba, luego 90/10 entrenamiento/validación, por archivo |
| Entrenamiento / validación / prueba | 874 / 97 / 110 imágenes únicas | 2.430 / 270 / 300 archivos (810 / 90 / 100 por clase) |
| Fuga por copia exacta | Ninguna | 79 % de la prueba (CULEX 100 %) |
| Fuga por rotación/espejo | 69 % de la prueba | 53 % de la prueba sin copia exacta |

- No hay metadatos de ejemplar, escena ni fecha. Por eso no se puede agrupar por espécimen más allá de los hashes. Si en el futuro hubiera identificadores, `src/data_pipeline.py --groups-csv` los admite.
- **La prueba no se usa para elegir hiperparámetros.** La selección se hace con F1 macro de validación, y la prueba se evalúa una sola vez; el código se niega a sobrescribir `test_metrics.json`.
- La justificación de usar la partición sin filtrar, con sus pros y contras, está en `analisis_resultados.md`, sección 5.

## 8. Limitaciones

- La diversidad efectiva es mucho menor que 3.000, sobre todo en CULEX (40 fotos).
- Hay un sesgo de fondo correlacionado con la clase.
- No hay fotos de teléfono en campo, ni especímenes dañados, ni otros insectos.
- La procedencia geográfica y de especie es desconocida, así que la validez para especies locales no está comprobada.
