# Robustez y despliegue

## Estado de pruebas

No hay modelo entrenado ni se han ejecutado pruebas de robustez, latencia, PWA o teléfonos. No se reportan métricas inventadas.

## Protocolo previsto

Comparar el conjunto de prueba sin modificar con versiones sometidas a ruido, desenfoque, cambios de brillo, cambio de fondo y compresión JPEG. Reportar exactitud y métricas por clase, diferencia respecto a la condición original, parámetros de cada transformación y semilla.

La prueba fuera de distribución requerida por la rúbrica necesita al menos 50 imágenes reales nuevas o un video, con etiquetas fiables. La comprobación de la interfaz requiere al menos 20 fotografías reales de teléfono; ambas actividades están pendientes.

## Despliegue

Se desarrollará una PWA con modo de captura de foto y modo de cámara continuo, ejecutando ONNX Runtime Web si el tamaño y rendimiento del modelo lo permiten. El preprocesamiento debe coincidir con la validación: RGB, resize/crop a 224 × 224 y normalización ImageNet. La cámara requiere HTTPS fuera de `localhost`.

## Latencia y optimización

| Entorno | Modelo | Latencia antes | Latencia después | Estado |
|---|---|---:|---:|---|
| Teléfono por especificar | Pendiente | Pendiente | Pendiente | Sin medir |

Se medirán latencia por cuadro y FPS en hardware especificado; no se afirmará que se alcanza el umbral de 10 FPS sin medición.
