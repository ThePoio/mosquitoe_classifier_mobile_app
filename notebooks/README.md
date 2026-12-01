# Notebooks

El notebook [entrenamiento_colab.ipynb](entrenamiento_colab.ipynb) compara ViT-Tiny y MobileNetV3-Small en Google Colab con T4, ambos bajo aumentos ligera y completa. No se ha ejecutado todavía en Colab; no hay resultados ni métricas generadas.

Para lanzarlo, copia el proyecto y el dataset local a Google Drive, selecciona una T4 en Colab y ajusta las rutas en la única celda de configuración. El notebook evalúa test una sola vez después de seleccionar por validación. Revisa la limitación de solo 40 hashes de imagen únicos de CULEX antes de interpretar métricas.

## Entrenamiento con el dataset completo

[entrenamiento_completo_colab.ipynb](entrenamiento_completo_colab.ipynb) repite el fine-tuning de ViT-Tiny y MobileNetV3-Small (perfiles ligera y completa) **sin deduplicar**, con las 3.000 imágenes y la partición estratificada 2.430 / 270 / 300 (semilla 42) guardada en `data/splits/manifest_completo.csv`. Como el dataset contiene muchos archivos idénticos, el notebook mide la fuga entre particiones y reporta, además de la prueba completa, las métricas sobre la "prueba limpia" (imágenes de prueba sin copia en entrenamiento ni validación). Salidas en `outputs/entrenamiento_completo/` y figuras en `docs/figuras/entrenamiento_completo/`.
