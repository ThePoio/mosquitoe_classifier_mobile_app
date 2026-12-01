# Interpretabilidad

Modelo analizado: `vit_tiny_patch16_224` con aumento ligero, entrenado con la partición sin filtrar (modelo desplegado). Las figuras se generan con `python -m src.analisis_resultados`.

## 1. Método: attention rollout

Para ViT se usa *attention rollout* (Abnar y Zuidema, 2020), la adaptación habitual de los mapas tipo Grad-CAM a transformers:

1. Se capturan las matrices de atención de los 12 bloques. Para poder leer la matriz, se desactiva la atención fusionada de PyTorch (`fused_attn = False`) y se registra un *hook* en `attn_drop`.
2. En cada bloque se promedian las 3 cabezas, se suma la identidad (para modelar la conexión residual) y se renormaliza cada fila.
3. Se multiplican las matrices de todos los bloques. La fila del token `[CLS]` indica cuánto "fluye" cada uno de los 14 × 14 parches hacia la decisión.

El mapa indica **dónde mira** el modelo, no **por qué** decide. No es una explicación causal.

## 2. Imágenes correctamente clasificadas

![Attention rollout](figuras/interpretabilidad/attention_rollout_prueba.png)

Muestra aleatoria (semilla 42) de 3 imágenes de prueba por clase:

- En las 9 imágenes la atención se concentra en el **cuerpo del mosquito** (tórax y abdomen) y casi nada en las patas o el fondo.
- Entre el 43 % y el 66 % de la atención total cae en la región central de 8 × 8 parches.
- En *Aedes*, la atención marca el tórax y el abdomen con escamas claras, un rasgo diagnóstico del género (patrón blanco y negro).
- En *Culex*, la atención se reparte a lo largo del cuerpo (abdomen pardo y romo).

## 3. Contraste: ¿usa el fondo?

Que el modelo mire al mosquito no significa que ignore el fondo. Para comprobarlo, se tapó con gris el centro de la imagen (144 × 144 px), dejando solo el fondo:

| Variante | Exactitud | AEDES | ANOPHELES | CULEX |
|---|---:|---:|---:|---:|
| Original | 1,000 | 1,00 | 1,00 | 1,00 |
| Solo mosquito (borde en gris) | 0,993 | 0,98 | 1,00 | 1,00 |
| Solo fondo (centro en gris) | 0,833 | 0,50 | 1,00 | 1,00 |

**Interpretación.** Cuando el mosquito está visible, el modelo lo usa: el mapa de atención está sobre el cuerpo y quitar el fondo apenas cambia la exactitud. Pero el fondo *por sí solo* también basta para reconocer *Anopheles* y *Culex*, porque en el dataset cada uno tiene una superficie característica. En campo, si el fondo no coincide con el de entrenamiento y el mosquito es difícil (dañado, desenfocado), el modelo puede recurrir a esa señal espuria. Esta es la principal hipótesis de fallo a validar con la prueba fuera de distribución.

## 4. Análisis de errores

El modelo seleccionado **no cometió ningún error** en las 300 imágenes de prueba ni en las 270 de validación. Por eso aún no se pueden mostrar 5 errores reales de este conjunto, y no se inventan ejemplos.

Fuentes previstas de errores reales para completar el criterio D3:
1. **Variantes de solo fondo** de la tabla anterior: 50 imágenes de *Aedes* mal clasificadas cuando se oculta el mosquito. Sirven para estudiar a qué clase "atrae" cada fondo.
2. **Pruebas de robustez** (`eval/robustez.ipynb`, pendiente): ruido, desenfoque, brillo, compresión JPEG.
3. **Fotos de teléfono fuera de distribución** (pendiente): la fuente de errores más relevante para el usuario real.

Tipos de error esperados e hipótesis:
- **Fondo engañoso:** foto de campo sobre una superficie parecida a la de otra clase.
- **Especimen dañado:** sin patas o alas, faltan rasgos del cuerpo.
- **Fuera de las tres clases:** otro insecto clasificado como mosquito.
- **Escala o enfoque:** mosquito pequeño en la foto; tras el recorte central de 224 px se pierden detalles de escamas y palpos.
