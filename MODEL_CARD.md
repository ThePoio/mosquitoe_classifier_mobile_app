# Model card: clasificación de mosquitos por género

## Resumen

| | |
|---|---|
| Modelo | `vit_tiny_patch16_224` (timm, preentrenado en ImageNet) con fine-tuning en dos fases |
| Tarea | Clasificación de imagen en 3 clases: AEDES, ANOPHELES, CULEX |
| Entrada | Foto RGB; se redimensiona el lado corto a 256, se recorta el centro a 224 × 224 y se normaliza con estadísticas de ImageNet |
| Salida | Probabilidad de cada clase (softmax) |
| Versión desplegada | Partición sin filtrar, aumento ligero: `outputs/entrenamiento_completo/vit_tiny_patch16_224_ligera/best_model.pt`, exportado a ONNX |
| Estado | Prototipo académico. **Sin validación externa.** |

## Uso previsto

Apoyo a brigadas de control de vectores para **priorizar** especímenes de mosquito adulto, fotografiados inmóviles sobre un fondo uniforme, cuando el género sugerido es inesperado para la zona o la confianza es baja. La decisión final (rotar insecticidas, alertar a servicios de salud) corresponde a la confirmación entomológica de laboratorio. Ver `docs/caso_sector.md`.

## Usos no previstos (no recomendados)

- Diagnóstico clínico o decisiones de salud pública **sin confirmación de laboratorio**. No es una herramienta de diagnóstico ni de vigilancia oficial.
- Identificar especie, sexo, infección por patógenos o resistencia a insecticidas.
- Clasificar insectos que no sean mosquitos o géneros distintos de los tres entrenados: el modelo siempre responde uno de los tres.
- Larvas, pupas, especímenes muy dañados o fotos a distancia.

## Datos

MosqVision-3K / Mosquitos Classification Images (Kaggle), CC BY 4.0. Contiene 3.000 archivos (1.000 por clase), pero solo 1.081 son únicos (402 / 639 / 40). Muchos de los únicos son además rotaciones o espejos de la misma foto. Partición estratificada 2.430 / 270 / 300, semilla 42 (`data/splits/manifest_completo.csv`). Detalles en `docs/datasheet.md`.

## Entrenamiento

- **Fase 1:** backbone congelado; se entrena solo la cabeza durante 5 épocas con AdamW y LR 1e-3.
- **Fase 2:** fine-tuning completo durante 30 épocas como máximo, con AdamW (LR 1e-4 para el backbone y 1e-3 para la cabeza, weight decay 1e-4) y warmup de 3 épocas más coseno.
- **Regularización:** label smoothing 0,1, `drop_path_rate` 0,1, aumento "ligero" solo en entrenamiento (RandomResizedCrop 0,85–1,0, flip horizontal, rotaciones de 90°, ColorJitter 0,1) y early stopping con paciencia 7 sobre la pérdida de validación.
- **Hardware:** Colab T4 con precisión mixta; 12,6 minutos.
- **Selección:** entre 4 configuraciones (ViT-Tiny o MobileNetV3-Small, aumento ligero o completo) por F1 macro de validación y, en empate, menor pérdida de validación.

## Métricas

| Evaluación | n | Exactitud | F1 macro | Notas |
|---|---:|---:|---:|---|
| Validación | 270 | 1,000 | 1,000 | Comparte copias con entrenamiento |
| Prueba completa | 300 | 1,000 | 1,000 | 79 % con copia exacta en entrenamiento |
| Prueba limpia | 58 | 1,000 | 1,000 (2 clases) | 13 AEDES y 45 ANOPHELES; **0 CULEX** |
| Calibración (ECE, prueba) | 300 | — | — | 0,064, subconfianza causada por el label smoothing (confianza media 0,936) |
| Latencia CPU (1 hilo), ONNX fp32 / int8 | — | — | — | 24,6 ms / 14,1 ms |
| Prueba fuera de distribución (fotos de teléfono) | — | Pendiente | Pendiente | — |

Precisión, recall y F1 son 1,00 en cada clase en las tres evaluaciones internas. **Estas cifras no demuestran generalización.** El análisis completo, incluida la comparación con la versión filtrada, está en `docs/analisis_resultados.md`.

## Sesgos y limitaciones conocidos

1. **Atajo de fondo:** con solo el fondo visible, el modelo acierta el 100 % de ANOPHELES y CULEX. En fondos distintos a los del dataset puede fallar.
2. **CULEX casi sin diversidad:** 40 fotos únicas y ninguna imagen de prueba independiente.
3. **Fuga entre particiones** por duplicados y rotaciones: las métricas internas son un techo optimista.
4. **Procedencia desconocida:** no hay metadatos de región, especie ni dispositivo.
5. **Sin clase de rechazo:** cualquier imagen se asigna a uno de los tres géneros.

## Mitigaciones

- **Implementadas:**
  - Aviso en la app cuando la confianza máxima es menor que 0,6, con las probabilidades de las tres clases siempre visibles y lenguaje no diagnóstico.
  - Reporte obligatorio de la prueba limpia junto a la prueba completa.
  - Documentación del atajo de fondo.
  - Inferencia local, sin enviar fotos.
- **Concretas propuestas:**
  - Aumento de fondo: componer el mosquito sobre fondos aleatorios durante el entrenamiento.
  - Prueba fuera de distribución con al menos 50 fotos de campo etiquetadas por entomología, antes de cualquier piloto.
  - Protocolo de que un género inesperado siempre se confirma en laboratorio.

Ver `docs/informe_etico.md`.
