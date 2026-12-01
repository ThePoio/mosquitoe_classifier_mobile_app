# Datasheet del conjunto de datos

## Estado de verificación

La auditoría local de `data/Mosquito_dataset/` encontró 3.000 archivos válidos (1.000 por clase) y cero archivos corruptos. La ficha de Kaggle declara el mismo total. No obstante, las imágenes no son independientes: se detectaron 1.919 copias exactas adicionales y solo 402/639/40 archivos byte-únicos para AEDES/ANOPHELES/CULEX.

## Origen, versión y licencia

- Plataforma: [Kaggle, Mosquitos Classification Images](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), versión 1.
- Fuente original citada por Kaggle: Masud, M. A. (2024), [MosqVision-3K en Zenodo](https://doi.org/10.5281/zenodo.14238701), publicado el 28 de noviembre de 2024.
- Licencia declarada en la ficha de Kaggle: MIT. Los términos de las plataformas de origen que contribuyeron imágenes deben confirmarse antes de redistribuir imágenes o derivados.
- La ficha de Zenodo menciona MosquitoAlert.com, Mendeley Data, IEEE DataPort y Dryad Digital Repository como fuentes; no se ha verificado la licencia de cada fuente.
- La misma ficha de Zenodo declara 3.000 imágenes, pero sus cantidades listadas por fuente (1.234 + 876 + 748 + 600) suman 3.458. No se puede determinar desde esa ficha si hay solapamientos; prevalecerá el conteo del archivo descargado y esta discrepancia no se resolverá inventando una cifra.
- Redistribución: no autorizada ni prevista dentro de este repositorio.

## Contenido y selección

Clases objetivo: AEDES, ANOPHELES y CULEX. La ficha de Kaggle declara 3.000 imágenes, con 1.000 por clase, organizadas por género. La auditoría local confirmó las carpetas y cantidades, encontró cero corruptos y detectó 1.919 copias exactas adicionales. El número de hashes SHA-256 únicos por clase es AEDES 402, ANOPHELES 639 y CULEX 40. Por tanto, aunque los archivos están equilibrados, las imágenes byte-únicas están fuertemente desequilibradas.

## Captura y contexto

La ficha de Zenodo describe imágenes multi-fuente y cita cuatro plataformas. Dispositivos, condiciones de captura, fondos, localizaciones y fechas por imagen no están verificados en el contenido local; no se inferirán ni inventarán.

## Etiquetado y control de calidad

Proceso de etiquetado, identidad de etiquetadores y definición de género: pendientes de verificar. Se documentará una revisión manual de al menos 20 muestras, porcentaje de errores encontrados y correcciones efectivamente realizadas.

## Particiones y prevención de fuga

La partición creada separa 10 % para prueba y, del 90 % restante, 10 % para validación: 2.430/270/300, con 810/90/100 archivos por clase. La semilla fue 42. El manifiesto está en `data/splits/manifest.csv`; la auditoría y candidatos a duplicado están en `outputs/data_audit.json`. Se agruparon duplicados exactos y hashes perceptuales con distancia Hamming ≤ 4, sin grupos compartidos entre particiones. Tras eliminar hashes exactos repetidos, train contiene 323/519/32, validation 38/55/4 y test 41/65/4 imágenes únicas por AEDES/ANOPHELES/CULEX. En consecuencia, test evalúa solo cuatro imágenes byte-únicas de CULEX. El hash perceptual es heurístico y no identifica por sí mismo fotografías distintas del mismo ejemplar. No se proporcionaron metadatos de ejemplar/escena/sesión, así que no se puede garantizar el agrupamiento de capturas diferentes del mismo mosquito.

## Subgrupos y datos ausentes

Metadatos de fuente, dispositivo, iluminación, fondo, fecha y condiciones: no disponibles en este momento. La auditoría por subgrupos no inventará categorías.

## Limitaciones

La representatividad frente a fotos de teléfonos, usuarios y condiciones de campo está pendiente de evaluarse. Las etiquetas de género pueden contener errores o ambigüedad. La licencia debe verificarse antes de usar o publicar derivados.
