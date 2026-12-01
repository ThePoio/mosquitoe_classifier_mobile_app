# Costos de cómputo, hosting y mantenimiento

## 1. Entrenamiento (medido)

Ejecutado en Google Colab con GPU NVIDIA Tesla T4 (PyTorch 2.14.1 + CUDA, precisión mixta). Los tiempos salen de `outputs/entrenamiento_completo/comparison_validation.csv` (campo `training_seconds`, que incluye ambas fases y la evaluación de cada época).

| Experimento (partición sin filtrar, 2.430 imágenes) | Tiempo |
|---|---:|
| ViT-Tiny, aumento ligero | 12,6 min |
| ViT-Tiny, aumento completo | 16,9 min |
| MobileNetV3-Small, aumento ligero | 12,0 min |
| MobileNetV3-Small, aumento completo | 16,5 min |
| **Total de las 4 corridas** | **57,9 min** |

- Las 4 corridas caben en una sesión de Colab. Se usó la cuota de GPU del plan del equipo, sin pago adicional registrado.
- La ejecución filtrada (`outputs/comparacion_colab/`) no registró su duración. Con menos de la mitad de imágenes por época, debió tardar menos.
- El aumento completo cuesta un 34–38 % más de tiempo que el ligero, por las transformaciones extra en CPU (JPEG, RandAugment, ruido).
- El análisis posterior (`src/analisis_resultados.py`) corre en una CPU de escritorio en pocos minutos, sin GPU.

## 2. Hosting de la aplicación

Se eligió la **opción A del plan: inferencia en el navegador con ONNX Runtime Web**. No hay servidor de inferencia, así que el costo de hosting es el de servir archivos estáticos por HTTPS:

| Recurso | Tamaño |
|---|---:|
| App (HTML, JS, CSS) | ≈ 0,5 MB |
| Runtime WebAssembly de ONNX | 11,2 MB (≈ 3 MB con gzip) |
| Modelo ONNX fp32 / int8 | 22,2 MB / 6,3 MB |

- Cualquier hosting estático con HTTPS sirve, por ejemplo GitHub Pages (gratuito para repositorios públicos) u otro servicio estático.
- El costo variable es la **transferencia**: unos 34 MB por instalación nueva con fp32, o unos 18 MB con el modelo int8. Después de la primera carga, el service worker lo sirve desde la caché del teléfono.
- No hay costo por inferencia: el cómputo lo pone el teléfono de cada usuario, incluido el consumo de batería.

La opción B (backend FastAPI) se descartó: requiere un servidor siempre encendido, conexión en campo y envío de fotos a un tercero.

## 3. Mantenimiento

- **Reentrenamiento:** cuando lleguen fotos de campo, una corrida de ViT-Tiny cuesta unos 13 minutos de T4 por cada 2.400 imágenes. Cada versión nueva debe volver a pasar la prueba fuera de distribución antes de publicarse.
- **Actualización del modelo en la app:** basta con reemplazar el `.onnx`. El service worker pide el modelo primero a la red, así que los teléfonos con conexión reciben la versión nueva.
- **Dependencias:** versiones fijadas en `requirements.txt` y `app/package-lock.json`. Hay que revisar la compatibilidad de ONNX Runtime Web con los navegadores móviles en cada actualización.
- **Costos humanos (no medidos):** etiquetado y verificación entomológica de fotos de campo, que es el costo dominante de una piloto real.
