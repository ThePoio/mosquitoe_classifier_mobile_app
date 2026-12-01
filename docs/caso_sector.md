# Caso sectorial: clasificación educativa de mosquitos

## Problema

La identificación preliminar de mosquitos en imágenes puede servir como ejercicio de visión por computadora y como apoyo didáctico para explorar diferencias entre géneros. El proyecto estudia la clasificación de fotografías en Aedes, Anopheles y Culex.

## Usuario y alcance

Usuario previsto: estudiante o persona que realiza una demostración educativa. La salida es una predicción probabilística para una fotografía o un flujo de cámara; debe interpretarse como orientación experimental y no como identificación experta.

## Beneficio potencial y límites

Una interfaz móvil puede facilitar pruebas rápidas y mostrar incertidumbre. Sin embargo, calidad de imagen, diversidad biológica, etiquetas y datos de entrenamiento pueden limitar la generalización. No se debe inferir presencia de patógenos ni tomar decisiones de salud pública.

## Estado de evidencia

El dataset se auditó y comparó; el modelo seleccionado obtuvo exactitud y F1 macro de 1,00 en 110 imágenes de test, con solo cuatro imágenes byte-únicas de CULEX. La PWA está implementada, pero las pruebas con teléfonos y fotos externas siguen pendientes. Estos resultados no demuestran beneficios en condiciones de campo ni generalización.
