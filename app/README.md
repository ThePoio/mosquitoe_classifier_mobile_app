# PWA móvil de clasificación

Aplicación web progresiva en español para clasificar una foto capturada o analizar continuamente la cámara trasera. La inferencia se ejecuta en el navegador con ONNX Runtime Web y el modelo exportado seleccionado (`vit_tiny_patch16_224`, entrada 224 × 224). Las imágenes y fotogramas se procesan localmente; no se envían a un servidor.

## Preparar el modelo

Desde la raíz del proyecto, con Python 3.12 (compatible con PyTorch 2.5.1), las dependencias de `requirements.txt` instaladas y los pesos disponibles:

```powershell
python -m src.export_onnx
```

Por defecto, el comando convierte `outputs/comparacion_colab/vit_tiny_patch16_224_ligera/best_model.pt` a `app/public/models/mosquito_classifier.onnx` y comprueba el grafo y la equivalencia numérica con PyTorch. Para el modelo del notebook con el dataset completo, indica el checkpoint seleccionado; la arquitectura (ViT-Tiny o MobileNetV3) se lee de su `validation_metrics.json`:

```powershell
python -m src.export_onnx --checkpoint outputs/entrenamiento_completo/<experimento>/best_model.pt
```

El archivo ONNX no se versiona; hay que volver a generarlo o proporcionarlo al servir la app. **Si falta `app/public/models/mosquito_classifier.onnx`, la app muestra "Se recibió una página HTML en vez del modelo ONNX"**, porque el servidor responde con `index.html` a las rutas inexistentes.

## Ejecutar y compilar

```powershell
cd app
npm install
npm run dev -- --host 0.0.0.0
```

Abre la URL que muestra Vite. Para probar en un teléfono, ambos dispositivos deben estar en la misma red y el servidor debe exponerse mediante HTTPS: los navegadores móviles requieren un contexto seguro para conceder acceso a la cámara. `localhost` funciona sin HTTPS en el mismo dispositivo.

Para producción, ejecuta `npm run build` y publica **todo** el contenido de `app/dist/` en un host HTTPS, conservando juntos `index.html`, `assets/` y `models/`. La configuración usa rutas relativas para funcionar también bajo una subruta. No abras `index.html` con `file://` ni copies solo ese archivo: ONNX Runtime necesita sus archivos `.wasm` de `assets/`. La PWA guarda en caché el shell de la app y el modelo una vez descargado; la primera carga y la primera descarga del modelo requieren conexión.

Si el navegador conserva una versión anterior, cierra las pestañas de la app y borra los datos del sitio, incluyendo el service worker y Cache Storage (en Chrome/Edge: **DevTools > Application > Storage > Clear site data**). Después vuelve a abrir o recargar la app. La aplicación versiona sus cachés y ya no guarda respuestas HTML como si fueran el modelo.

## Alcance y validación pendiente

La app muestra probabilidades para Aedes, Anopheles y Culex y advierte si la confianza máxima es menor que 0,6. La cámara continua analiza fotogramas de forma secuencial para evitar acumular inferencias. El funcionamiento y la latencia aún deben probarse en teléfonos reales; las métricas de test no equivalen a validación con fotos de campo. La predicción es educativa y no confirma especie ni riesgo sanitario.
