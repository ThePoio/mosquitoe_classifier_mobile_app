# Notebooks

El notebook [entrenamiento_colab.ipynb](entrenamiento_colab.ipynb) compara ViT-Tiny y MobileNetV3-Small en Google Colab con T4, ambos bajo aumentos ligera y completa. No se ha ejecutado todavía en Colab; no hay resultados ni métricas generadas.

Para lanzarlo, copia el proyecto y el dataset local a Google Drive, selecciona una T4 en Colab y ajusta las rutas en la única celda de configuración. El notebook evalúa test una sola vez después de seleccionar por validación. Revisa la limitación de solo 40 hashes de imagen únicos de CULEX antes de interpretar métricas.
