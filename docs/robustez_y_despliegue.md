# Robustez y despliegue

## Estado de pruebas

El modelo está entrenado y evaluado; la PWA con inferencia ONNX local está implementada y su flujo de foto se probó en navegador. Las pruebas de robustez, latencia y cámara en teléfonos reales siguen pendientes. No se atribuye rendimiento de campo.

## Protocolo previsto

Comparar el conjunto de prueba sin modificar con versiones sometidas a ruido, desenfoque, cambios de brillo, cambio de fondo y compresión JPEG. Reportar exactitud y métricas por clase, diferencia respecto a la condición original, parámetros de cada transformación y semilla.

La prueba fuera de distribución requerida por la rúbrica necesita al menos 50 imágenes reales nuevas o un video, con etiquetas fiables. La comprobación de la interfaz requiere al menos 20 fotografías reales de teléfono; ambas actividades están pendientes.

## Despliegue

La PWA implementa captura de foto y cámara continua con ONNX Runtime Web e inferencia local. Requiere exportar el checkpoint seleccionado mediante `python -m src.export_onnx` antes de compilar. El preprocesamiento usa RGB, resize/crop a 224 × 224 y normalización ImageNet. La cámara requiere HTTPS fuera de `localhost`.

## Latencia y optimización

| Entorno | Modelo | Latencia antes | Latencia después | Estado |
|---|---|---:|---:|---|
| Teléfono por especificar | Pendiente | Pendiente | Pendiente | Sin medir |

Se medirán latencia por cuadro y FPS en hardware especificado; no se afirmará que se alcanza el umbral de 10 FPS sin medición.
