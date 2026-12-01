# Datos

Los archivos de imagen locales en `data/Mosquito_dataset/` están excluidos de Git; no se guardan credenciales. La fuente y los resultados de la auditoría se registran a continuación.

## Fuente y acceso

Fuente indicada por el proyecto: [Mosquitos Classification Images en Kaggle](https://www.kaggle.com/datasets/ahsanatiq/mosquitos-classification-images), versión 1. La ficha de Kaggle describe 3.000 imágenes, organizadas en carpetas `AEDES/`, `ANOPHELES/` y `CULEX/`, y declara licencia MIT en sus metadatos. La licencia oficial del dataset que se verificó es [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode); sus términos de atribución se resumen en [LICENSE](LICENSE). Se atribuye la recopilación original a Md. Akmol Masud y se cita [MosqVision-3K en Zenodo](https://doi.org/10.5281/zenodo.14238701). La licencia del código de este repositorio no sustituye la licencia del dataset, y no se redistribuyen aquí las imágenes.

El conjunto local se encuentra en `data/Mosquito_dataset/`, con una subcarpeta por clase.

La auditoría local encontró 3.000 archivos válidos (1.000 por clase) y cero archivos corruptos. Sin embargo, solo hay 402, 639 y 40 archivos byte-únicos para AEDES, ANOPHELES y CULEX, respectivamente; hay 1.919 copias exactas adicionales. Los hashes perceptuales detectaron 401, 636 y 40 grupos candidatos, sin coincidencias entre clases. Estos grupos son una heurística para prevenir fuga, no una verificación de identidad de ejemplar.

Primero puede ejecutar solo la auditoría y revisar `outputs/data_audit.json`, sin crear particiones:

```powershell
python -m src.data_pipeline --data-dir data/Mosquito_dataset --audit-only
```

Después de confirmar conteos y errores, ejecute sin `--audit-only` para generar `data/splits/manifest.csv`. El proceso detecta duplicados exactos y posibles duplicados perceptuales. Los hashes próximos se agrupan para evitar cruces; si una posible coincidencia aparece entre clases, se detiene para revisar etiquetas. Si se dispone de identificadores de ejemplar, escena o sesión, se pueden proporcionar mediante un CSV UTF-8 con columnas `path,group_id`:

```powershell
python -m src.data_pipeline --data-dir data/Mosquito_dataset --groups-csv data/groups.csv
```

Las rutas del CSV son relativas a `data/Mosquito_dataset/`. Los grupos explícitos se combinan con la detección de duplicados para evitar cruces entre particiones. Sin metadatos de grupo no se puede garantizar que imágenes distintas del mismo ejemplar queden juntas. La detección perceptual es heurística; revise las coincidencias reportadas antes de usar el manifiesto.

Se generó una partición estratificada sin grupos compartidos: 2.430 entrenamiento, 270 validación y 300 prueba (810/90/100 por clase). La cifra de archivos por clase es equilibrada, pero la diferencia de imágenes byte-únicas implica que las 1.000 entradas por clase no representan 1.000 capturas independientes.

## Particiones versionadas

- `splits/manifest.csv`: partición **filtrada** de `src/data_pipeline.py`. Agrupa duplicados exactos y perceptuales, y el entrenamiento usa una imagen por hash.
- `splits/manifest_completo.csv`: partición **sin filtrar** del notebook `entrenamiento_completo_colab.ipynb`. Es estratificada por archivo, 2.430 / 270 / 300 con semilla 42, y la usa el modelo desplegado. Su fuga se mide y se reporta en `docs/analisis_resultados.md`.
