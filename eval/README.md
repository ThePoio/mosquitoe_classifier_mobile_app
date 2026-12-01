# Evaluación

## Disponible

- **Pruebas unitarias del pipeline de datos:**

  ```powershell
  python -m unittest discover -s eval -p test_data_pipeline.py -v
  ```

- **Métricas de prueba** (evaluadas una vez en Colab): `outputs/entrenamiento_completo/test_metrics.json`. Incluye exactitud, precisión, recall y F1 por clase, matriz de confusión, ECE y las métricas de la prueba limpia. Las predicciones están en `test_predictions.npz`.
- **Análisis posterior:** `python -m src.analisis_resultados`. Genera:
  - Las figuras de `docs/figuras/`.
  - La medición de fuga por duplicados exactos y por rotación/espejo.
  - La prueba de "solo fondo".
  - El attention rollout.
  - La latencia PyTorch, ONNX y ONNX int8.

  Todo queda resumido en `outputs/analisis/resumen.json`. Las conclusiones están en `docs/analisis_resultados.md`.

## Pendiente

- `robustez.ipynb`: ruido, desenfoque, brillo, compresión JPEG y cambio de fondo sobre la prueba completa y la limpia; caída de exactitud en cada caso.
- `auditoria_subgrupos.ipynb`: el dataset **no tiene metadatos** de subgrupo (fuente, dispositivo, región), así que el notebook lo declarará explícitamente. Solo podrá desglosar por variables observables, por ejemplo el tipo de fondo, si se anota manualmente.
- **Prueba fuera de distribución** con al menos 50 fotos de teléfono del equipo, comparada con la prueba original.
