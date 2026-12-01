# Defensa técnica: clasificación de géneros de mosquito para brigadas de control de vectores

**Integrante:** José Roberto Torres López (221455113)
**Duración:** 12 minutos de presentación con demo en vivo, más 8 minutos de preguntas.

## Guion (12 min)

| Min | Bloque | Contenido | Evidencia |
|---|---|---|---|
| 0–1 | Problema y usuario | Brigadas de control de vectores: detectar géneros inesperados para rotar insecticidas o preparar los servicios de salud. Tabla de géneros y enfermedades. | `docs/caso_sector.md` |
| 1–3 | Datos | 3.000 archivos, pero 1.081 únicos (CULEX: 40). Imágenes rotadas o espejadas de la misma foto. Fondo característico de cada clase. Licencia CC BY 4.0. | `docs/datasheet.md`, `figuras/datos/` |
| 3–4 | Particiones | Filtrada frente a sin filtrar: pros, contras y por qué se eligió sin filtrar. Fuga medida y prueba limpia. | `docs/analisis_resultados.md` §5 |
| 4–6 | Arquitectura y entrenamiento | ViT-Tiny frente a MobileNetV3-Small, dos fases, aumentos ligero y completo, label smoothing, early stopping. Selección solo por validación. | `figuras/entrenamiento_completo/curvas_entrenamiento.png` |
| 6–8 | Métricas e interpretabilidad | 100 % en prueba completa y limpia; ECE explicado por el label smoothing. Attention rollout sobre el cuerpo, pero la prueba de "solo fondo" acierta 100 % de ANOPHELES y CULEX. | `figuras/interpretabilidad/`, `docs/interpretabilidad.md` |
| 8–10 | Demo en vivo | PWA en el teléfono: foto, resultado con probabilidades, aviso de confianza baja, modo cámara. Inferencia local sin conexión. | `app/` |
| 10–11 | Despliegue | ONNX fp32 frente a int8: 24,6 a 14,1 ms y 22 a 6 MB, sin cambiar predicciones. | `docs/robustez_y_despliegue.md` |
| 11–12 | Ética y cierre | Costo de un falso negativo de género inesperado; mitigaciones; pendientes (prueba fuera de distribución con al menos 50 fotos). | `docs/informe_etico.md` |

**Plan B:** video de respaldo de 1 a 2 minutos con la demo (pendiente de grabar).

## Preguntas previsibles y respuestas

**¿Por qué usaron el dataset sin filtrar si tiene fuga?**
Filtrar no mejora lo que el modelo aprende, solo reduce los datos. La versión sin filtrar entrena con 978 imágenes únicas (incluidas las 40 de CULEX), frente a 874 (32 de CULEX). Sobre las imágenes que el modelo nunca vio, ambas versiones aciertan el 100 % y ninguna tiene CULEX limpio. Además, sigue la partición planificada (2.430 / 270 / 300) sin muestreo artificial. La fuga se compensa midiéndola (79 %) y reportando siempre la prueba limpia. Y la versión filtrada tampoco estaba libre de fuga: el 69 % de su prueba tiene una rotación o espejo en entrenamiento.

**¿Cómo saben que la prueba no se usó para elegir el modelo?**
La selección usa el F1 macro de validación, con desempate por pérdida de validación (celda de comparación de `entrenamiento_completo_colab.ipynb`; mismo criterio que `run_experiments` en `src/train.py`). La prueba se evalúa una vez en una celda separada que se niega a sobrescribir `test_metrics.json`.

**¿Por qué ViT-Tiny y no MobileNetV3-Small?**
ViT-Tiny tuvo la menor pérdida de validación (0,2915 frente a 0,2982), y su cabeza congelada ya era mucho mejor (pérdida 0,377 frente a 0,620): sus *features* preentrenadas se transfieren mejor con pocos datos. MobileNetV3 es 3,6 veces más pequeño y sería la alternativa si la latencia en teléfono no alcanza. Con int8, ViT ya corre en 14 ms en CPU.

**Si todo da 100 %, ¿cómo controlaron el sobreajuste?**
Con early stopping sobre la pérdida de validación, label smoothing 0,1, drop path 0,1, weight decay y aumento solo en entrenamiento. Además se compararon el aumento ligero y el completo. Pero la validación está contaminada, así que el gap nulo no prueba ausencia de sobreajuste. Por eso la evidencia clave pendiente es la prueba fuera de distribución.

**¿Por qué la confianza máxima es 93 % si acierta todo? ¿Por qué ECE 0,064?**
Por el label smoothing 0,1: la etiqueta objetivo es 0,9 + 0,1/3 ≈ 0,933, y el modelo aprende a no superar esa confianza. El ECE mide esa subconfianza; no es sobreconfianza.

**¿Qué pasa si se quita el label smoothing?** (tipo E3)
La confianza subiría hacia 1,0 y el ECE en esta prueba bajaría. Pero el modelo sería más sobreconfiado ante fotos de campo, y el aviso de confianza baja (menor que 0,6) se activaría menos.

**¿Qué pasa si cambian el umbral de 0,6?** (tipo E3)
Un umbral más alto marca más fotos como no concluyentes: más envíos a laboratorio y menos falsos negativos silenciosos. Uno más bajo hace lo contrario. En la prueba interna ninguna imagen baja de 0,92, así que el efecto solo se verá con fotos de campo.

**¿Qué hace la app con una foto que no es un mosquito?**
Siempre responde uno de los tres géneros. Solo el aviso de confianza baja puede alertar. Se propone añadir una clase de rechazo o detección de fuera de distribución.

**¿Por qué el preprocesado de la app es Resize 256 + CenterCrop 224?**
Porque es el mismo de validación (`src/augmentations.py`). Si difiere, el modelo recibe una distribución distinta a la de entrenamiento. Se verificó: las probabilidades del navegador y de PyTorch difieren en menos de 1 punto.

## Bloques de código candidatos para la pregunta de código

- `src/train.py`: `_run_phase` (early stopping y checkpoint), `_set_finetuning_optimizer` (dos tasas de aprendizaje) y la función `warmup_cosine`.
- `src/augmentations.py`: `build_transforms` (perfiles ligero y completo; validación sin aumento).
- `notebooks/entrenamiento_completo_colab.ipynb`: `particion_estratificada` y la celda de medición de fuga.
- `src/analisis_resultados.py`: `attention_rollout` y `prueba_fondo`.
- `app/src/main.js`: `preprocessImage` y `showResult` (umbral de confianza).
