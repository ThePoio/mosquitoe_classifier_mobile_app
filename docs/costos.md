# Costos de cómputo, hosting y mantenimiento

## Estado

No se ha entrenado el modelo ni se ha desplegado la aplicación. Por ello, no se presentan costos observados como si fueran mediciones.

## Entrenamiento

El notebook `notebooks/entrenamiento_colab.ipynb` compara ViT-Tiny y MobileNetV3-Small, cada uno con aumentos ligera y completa: cuatro corridas, dos etapas de fine-tuning por corrida. Está pensado para Google Colab con T4; duración, memoria máxima, disponibilidad/cuota de GPU y costos reales quedan pendientes de medir en la sesión de Colab. No se inventan estimaciones. El código guarda hardware/configuración, historiales, checkpoints y métricas en `outputs/` por ejecución.

## Aplicación

Se prioriza una PWA que ejecute el modelo ONNX en el navegador; si se valida este enfoque, no requiere un servidor de inferencia permanente. El hosting de archivos estáticos puede requerir un proveedor HTTPS; costo y condiciones dependerán del proveedor elegido. Si la ejecución local no es viable en los teléfonos probados, habrá que evaluar otra alternativa y documentar sus costos antes de implementarla.

## Mantenimiento

Considerar actualización de dependencias, compatibilidad de navegador, seguridad del hosting, revisión de licencias y revalidación al cambiar modelo o datos. No hay costos de mantenimiento medidos todavía.
