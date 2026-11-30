# Costos de cómputo, hosting y mantenimiento

## Estado

No se ha entrenado el modelo ni se ha desplegado la aplicación. Por ello, no se presentan costos observados como si fueran mediciones.

## Entrenamiento

Arquitectura prevista: ViT-Tiny con dos etapas de fine-tuning. El costo dependerá de GPU, batch size, épocas, descargas de pesos y repeticiones de experimentos. Se registrarán hardware, duración, memoria máxima y configuración por ejecución en `outputs/` cuando se realice el entrenamiento.

## Aplicación

Se prioriza una PWA que ejecute el modelo ONNX en el navegador; si se valida este enfoque, no requiere un servidor de inferencia permanente. El hosting de archivos estáticos puede requerir un proveedor HTTPS; costo y condiciones dependerán del proveedor elegido. Si la ejecución local no es viable en los teléfonos probados, habrá que evaluar otra alternativa y documentar sus costos antes de implementarla.

## Mantenimiento

Considerar actualización de dependencias, compatibilidad de navegador, seguridad del hosting, revisión de licencias y revalidación al cambiar modelo o datos. No hay costos de mantenimiento medidos todavía.
