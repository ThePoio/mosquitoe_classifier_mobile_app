# Defensa técnica

## Estado

Documento fuente de la presentación. El ajuste fino y la evaluación reservada de ViT-Tiny/MobileNetV3-Small ya se ejecutaron; los resultados están en `outputs/comparacion_colab/`. La PWA con inferencia ONNX local está implementada, pero las pruebas de cámara, latencia y funcionamiento en teléfonos reales siguen pendientes. El PDF se generará a partir de este Markdown cuando se complete el contenido y se verifique que existe una herramienta de conversión adecuada.

## Estructura propuesta para 12 minutos

1. Problema, usuario y límites (1 min).
2. Dataset, licencia y control de fuga (2 min).
3. Arquitectura y comparación experimental: ViT-Tiny frente a MobileNetV3-Small y aumento ligera/completa, seleccionados con validación (2 min).
4. Entrenamiento, aumentos y control de sobreajuste (2 min).
5. Métricas, errores, robustez e interpretabilidad (2 min).
6. Demo móvil y rendimiento medido (2 min).
7. Ética y conclusiones (1 min).

## Preguntas previsibles

- ¿Cómo se evitó que imágenes duplicadas o del mismo ejemplar aparezcan en particiones distintas?
- ¿Por qué ViT-Tiny y qué evidencia propia lo compara con una alternativa?
- ¿Cómo se fijaron los hiperparámetros sin consultar el conjunto de prueba?
- ¿Qué significa una confianza baja y qué hace la aplicación en ese caso?
- ¿Qué fallos aparecen con fondos, compresión o dispositivos distintos?
- ¿Por qué el prototipo no debe emplearse para diagnóstico o vigilancia sanitaria?

Las respuestas deberán basarse en experimentos y metadatos verificados, no en cifras supuestas.
