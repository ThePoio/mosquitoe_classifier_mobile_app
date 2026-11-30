# Evaluación

El inventario y manifiesto de datos están implementados en `src/data_pipeline.py`; las pruebas unitarias se ejecutan con:

```powershell
python -m unittest discover -s eval -p test_data_pipeline.py -v
```

La evaluación cuantitativa, las pruebas de robustez, la auditoría de subgrupos y el análisis de errores siguen pendientes de un modelo entrenado. No se reportarán métricas hasta ejecutar las evaluaciones correspondientes.
