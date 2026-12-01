# Notebooks

| Notebook | Partición | Estado |
|---|---|---|
| [entrenamiento_colab.ipynb](entrenamiento_colab.ipynb) | Filtrada (`manifest.csv`, duplicados eliminados) | Plantilla sin salidas |
| [entrenamiento_colab_terminado.ipynb](entrenamiento_colab_terminado.ipynb) | Filtrada | Ejecutado en Colab T4; resultados en `outputs/comparacion_colab/` |
| [entrenamiento_completo_colab.ipynb](entrenamiento_completo_colab.ipynb) | Sin filtrar (`manifest_completo.csv`, 2.430 / 270 / 300) | Plantilla sin salidas |
| [entrenamiento_completo_ejecutado_colab.ipynb](entrenamiento_completo_ejecutado_colab.ipynb) | Sin filtrar | Ejecutado en Colab T4 sin errores; **modelo desplegado**; resultados en `outputs/entrenamiento_completo/` |

Los dos flujos comparan ViT-Tiny y MobileNetV3-Small, cada uno con aumento ligero y completo. Seleccionan por F1 macro de validación y evalúan la prueba una sola vez.

El flujo sin filtrar además:
- Audita el dataset.
- Genera la partición estratificada con semilla 42.
- Mide la fuga por copias exactas entre particiones.
- Reporta la "prueba limpia".

La comparación entre ambos flujos y la justificación de la elección están en [docs/analisis_resultados.md](../docs/analisis_resultados.md).

Para ejecutarlos, copia el proyecto y `data/Mosquito_dataset/` a Google Drive, selecciona una T4 y ajusta las rutas en la única celda de configuración.

**Pendiente (criterio B4):** un notebook de exploración con la gráfica de distribución de clases y la estrategia frente al desbalance. La gráfica ya se genera en `docs/figuras/datos/distribucion_clases.png` con `python -m src.analisis_resultados`.
