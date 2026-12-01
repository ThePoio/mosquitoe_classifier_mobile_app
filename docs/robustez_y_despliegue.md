# Robustez y despliegue

## 1. Despliegue

- **Arquitectura:** PWA (Vite + ONNX Runtime Web 1.20.1, backend WebAssembly). Inferencia 100 % local en el navegador; las fotos no salen del dispositivo.
- **Modelo:** `vit_tiny_patch16_224`, aumento ligero, partición sin filtrar (`outputs/entrenamiento_completo/vit_tiny_patch16_224_ligera/best_model.pt`), exportado con `python -m src.export_onnx --checkpoint <ruta>` a `app/public/models/mosquito_classifier.onnx` (opset 17). El script verifica que la salida ONNX coincide con PyTorch.
- **Preprocesado en la app:** idéntico al de validación. Redimensiona el lado corto a 256, recorta el centro a 224 × 224, convierte a RGB y aplica la normalización de ImageNet. Se verificó con una misma foto en el navegador y en PyTorch: las probabilidades difieren en menos de 1 punto porcentual, por el remuestreo del canvas frente a PIL.
- **Entradas:** foto con `<input type="file" accept="image/*" capture="environment">` o cámara en vivo con `getUserMedia`. La cámara requiere HTTPS, salvo en `localhost`.
- **Fuera de línea:** un service worker guarda en caché la app, el runtime `.wasm` y el modelo tras la primera carga.

## 2. Latencia: antes y después de optimizar (criterio C5)

Medida con `python -m src.analisis_resultados`, a partir del mismo checkpoint, con lote 1, entrada 224 × 224, 1 hilo y la mediana de 50 ejecuciones tras 10 de calentamiento.

**Hardware:** CPU Intel x86-64 (familia 6, modelo 183), Windows 11, PyTorch 2.5.1 (CPU), ONNX Runtime 1.20.1.

| Variante | Latencia mediana | p90 | Tamaño | Exactitud en prueba (300) | Coincidencia con PyTorch |
|---|---:|---:|---:|---:|---:|
| PyTorch fp32 (antes) | 28,3 ms | 29,1 ms | 22,2 MB (checkpoint) | 1,000 | — |
| ONNX fp32 (desplegado) | 24,6 ms | 25,3 ms | 22,2 MB | 1,000 | 100 % |
| ONNX int8 dinámico (MatMul/Gemm) | **14,1 ms** | 14,8 ms | **6,3 MB** | 1,000 | 100 % |

- Pasar a ONNX reduce la latencia un 13 %. La cuantización dinámica int8 la reduce un 50 % y el tamaño un 72 %, sin cambiar ninguna predicción en prueba.
- Las tres variantes quedan muy por debajo del umbral de 100 ms por cuadro de la rúbrica (equivalente a más de 10 FPS) en esta CPU.
- Referencia en GPU (Colab, T4, AMP): 9,5 ms por imagen (forward), registrado durante el entrenamiento.
- **Pendiente:** medir en el navegador del teléfono (ONNX Runtime Web, WebAssembly). Será más lenta que la CPU de escritorio. La versión int8 es la candidata si la fp32 supera los 100 ms en el teléfono.

## 3. Robustez

### 3.1 Fondo (medido)

| Variante de las 300 imágenes de prueba | Exactitud |
|---|---:|
| Original | 1,000 |
| Solo mosquito (borde en gris) | 0,993 |
| Solo fondo (centro de 144 × 144 en gris) | 0,833 (AEDES 0,50; ANOPHELES 1,00; CULEX 1,00) |

El fondo basta para reconocer *Anopheles* y *Culex* en este dataset. Es el principal riesgo de robustez para el uso en campo (ver `interpretabilidad.md`).

### 3.2 Perturbaciones de foto de teléfono (pendiente)

`eval/robustez.ipynb` (pendiente) evaluará el conjunto de prueba con ruido gaussiano, desenfoque, cambios de brillo y contraste, compresión JPEG de baja calidad y cambio de fondo. Reportará la caída de exactitud y de F1 por clase en cada caso, con sus parámetros y semilla. Para que la comparación sea justa debe usarse también la prueba limpia, porque en la prueba completa el modelo ya vio la mayoría de las imágenes.

### 3.3 Prueba fuera de distribución (pendiente, criterio B6)

Se necesitan al menos 50 fotos tomadas por el equipo con teléfono (o un video), de preferencia de especímenes colectados en campo, sobre fondos variados y con etiqueta verificada por personal entomológico. También se requieren al menos 20 fotos de teléfono para probar la interfaz. Se reportarán exactitud, F1 macro y matriz de confusión, comparadas con la prueba original.

| Prueba | n | Exactitud | F1 macro | Notas |
|---|---:|---:|---:|---|
| Prueba original (sin filtrar) | 300 | 1,000 | 1,000 | 79 % con copia en entrenamiento |
| Prueba limpia | 58 | 1,000 | 1,000 (2 clases) | Sin CULEX |
| Fotos de teléfono del equipo | — | Pendiente | Pendiente | — |

## 4. Pendientes en la app frente a la rúbrica

| Criterio | Estado |
|---|---|
| C2: latencia o FPS **mostrados en pantalla** | Pendiente: la app mide el tiempo del ciclo de cámara, pero no lo muestra. Además, el modo en vivo espera hasta 850 ms entre cuadros. Hay que mostrar la latencia por cuadro y documentar el teléfono usado. |
| C4: umbral de confianza **ajustable** | Pendiente: el umbral está fijo en 0,6 (`CONFIDENCE_THRESHOLD`); falta un control en la interfaz. |
| Guía de captura en la interfaz | Pendiente de añadir a la pantalla principal (centrado, fondo uniforme, buena luz, sin zoom digital). |
| C5: exportado y optimizado | Cumplido: ONNX, más una variante int8 medida (tabla 2). |
