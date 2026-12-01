# Análisis de resultados y elección del modelo

Este documento resume las dos ejecuciones de entrenamiento del proyecto y justifica por qué el modelo desplegado es el que se entrenó **sin filtrar duplicados**. Todas las cifras salen de artefactos del repositorio:

- `outputs/comparacion_colab/` (partición filtrada) y `outputs/entrenamiento_completo/` (partición sin filtrar): generados en Google Colab con GPU T4.
- `outputs/analisis/resumen.json` y `docs/figuras/`: generados con `python -m src.analisis_resultados` sobre los artefactos anteriores, en una CPU local.
- Notebooks ejecutados: `notebooks/entrenamiento_colab_terminado.ipynb` y `notebooks/entrenamiento_completo_ejecutado_colab.ipynb`.

## 1. Las dos ejecuciones

| | Versión filtrada | Versión sin filtrar (**desplegada**) |
|---|---|---|
| Manifiesto | `data/splits/manifest.csv` | `data/splits/manifest_completo.csv` |
| Tratamiento de duplicados | Se agrupan copias exactas y casi-duplicados perceptuales; dentro de cada partición se queda una imagen por SHA-256 | Se usan los 3.000 archivos tal cual |
| Imágenes de entrenamiento (archivos / únicas) | 874 / 874 | 2.430 / 978 |
| Únicas por clase en entrenamiento (AEDES / ANOPHELES / CULEX) | 323 / 519 / **32** | 378 / 560 / **40** |
| Validación (archivos) | 97 (38 / 55 / 4) | 270 (90 / 90 / 90) |
| Prueba (archivos) | 110 (41 / 65 / 4) | 300 (100 / 100 / 100) |
| Balanceo de clases | Muestreo ponderado (`WeightedRandomSampler`) | No hace falta: 810 archivos por clase |
| Imágenes de prueba con copia exacta en entrenamiento | 0 | 236 de 300 (79 %); CULEX 100 % |

Ambas ejecuciones usan el mismo código (`src/train.py`, `src/augmentations.py`), la misma semilla (42), los mismos hiperparámetros (`configs/config.yaml`) y la misma comparación: ViT-Tiny y MobileNetV3-Small, cada uno con aumento ligero y completo.

![Distribución de clases](figuras/datos/distribucion_clases.png)

## 2. Resultados en validación (selección del modelo)

El criterio de selección es el F1 macro de validación; en empate, la menor pérdida de validación y después el menor número de parámetros. El conjunto de prueba no interviene en la selección.

**Versión sin filtrar**

| Modelo | Aumento | Exactitud val. | F1 macro val. | Pérdida val. | ECE val. | Mejor época | Tiempo T4 |
|---|---|---:|---:|---:|---:|---:|---:|
| **ViT-Tiny** | **ligera** | **1,000** | **1,000** | **0,2915** | 0,064 | 24 | 12,6 min |
| ViT-Tiny | completa | 1,000 | 1,000 | 0,2919 | 0,061 | 26 | 16,9 min |
| MobileNetV3-Small | ligera | 1,000 | 1,000 | 0,2982 | 0,069 | 27 | 12,0 min |
| MobileNetV3-Small | completa | 1,000 | 1,000 | 0,3079 | 0,062 | 30 | 16,5 min |

**Versión filtrada**

| Modelo | Aumento | Exactitud val. | F1 macro val. | Pérdida val. | ECE val. | Mejor época |
|---|---|---:|---:|---:|---:|---:|
| **ViT-Tiny** | **ligera** | **1,000** | **1,000** | **0,2919** | 0,064 | 25 |
| ViT-Tiny | completa | 1,000 | 1,000 | 0,2943 | 0,055 | 23 |
| MobileNetV3-Small | ligera | 1,000 | 1,000 | 0,3086 | 0,072 | 29 |
| MobileNetV3-Small | completa | 0,979 | 0,985 | 0,3402 | 0,071 | 25 |

En las dos ejecuciones gana ViT-Tiny con aumento ligero. Sin embargo, gana por un margen mínimo de pérdida de validación (0,0004 frente a ViT completa), porque casi todas las configuraciones llegan a 100 % en validación. **La validación de este dataset no distingue bien entre configuraciones**, por las razones de la sección 4.

![Curvas sin filtrar](figuras/entrenamiento_completo/curvas_entrenamiento.png)

Las curvas muestran convergencia estable. La cabeza congelada (épocas 1–5) llega a 0,88–0,99 de exactitud de validación en ViT y a 0,62–0,90 en MobileNetV3. El fine-tuning completo sube ambas a 1,0. Las pérdidas de entrenamiento y validación quedan prácticamente superpuestas, con un mínimo cercano a 0,29. Ese mínimo es el que impone el *label smoothing* de 0,1 y no indica error residual. Como la validación comparte imágenes con entrenamiento (sección 4), el gap nulo entre ambas **no** demuestra ausencia de sobreajuste.

## 3. Resultados en prueba (evaluada una sola vez)

| Conjunto de prueba | n | Exactitud | F1 macro | Errores |
|---|---:|---:|---:|---:|
| Sin filtrar, completa | 300 | 1,000 | 1,000 | 0 |
| Sin filtrar, "limpia" (sin copia exacta en train/val) | 58 (13 AEDES, 45 ANOPHELES, 0 CULEX) | 1,000 | 1,000* | 0 |
| Filtrada | 110 (41 / 65 / 4) | 1,000 | 1,000 | 0 |

\* F1 macro calculado solo sobre las dos clases con imágenes. CULEX no tiene ninguna imagen limpia en la partición sin filtrar.

La calibración (ECE ≈ 0,064 en ambos casos) refleja **subconfianza**, no sobreconfianza. El modelo acierta el 100 % y su confianza media es 0,936 (mínima 0,92). Con *label smoothing* 0,1 y 3 clases, la confianza objetivo de entrenamiento es 0,9 + 0,1/3 ≈ 0,933, y eso es lo que se observa. Ninguna imagen de prueba queda por debajo del umbral de confianza baja de la app (0,6).

![Prueba sin filtrar](figuras/entrenamiento_completo/prueba_confusion_calibracion.png)

## 4. Por qué un 100 % no demuestra generalización

1. **Duplicados exactos.** De los 3.000 archivos solo 1.081 son distintos byte a byte (402 / 639 / 40 por clase). CULEX tiene 40 fotos distintas repetidas hasta 1.000 archivos.
2. **El dataset ya viene aumentado.** Los nombres `transformed_XXXX` y la inspección visual indican que muchas imágenes "distintas" son rotaciones o espejos de la misma foto. Para medirlo se compararon hashes perceptuales (dHash) de las 8 rotaciones y espejos de cada imagen de prueba contra las imágenes de entrenamiento:

   | Partición | Imágenes de prueba sin copia exacta en train | Con variante rotada/espejada en train (misma clase) | Control: coincidencias con otra clase |
   |---|---:|---:|---:|
   | Filtrada | 110 | 76 (69 %) | 1 |
   | Sin filtrar | 59 | 31 (53 %) | 0 |

   El control con otras clases casi nunca coincide (1 de 110), así que la heurística es fiable. **Ni siquiera la partición filtrada está libre de fuga.** Solo quedan unas 34 imágenes de prueba realmente nuevas en la versión filtrada y unas 28 en la versión sin filtrar, **ninguna de CULEX** en ninguno de los dos casos.

   ![Pares rotados](figuras/datos/pares_rotados_prueba_vs_train.png)

3. **Atajo por el fondo.** Cada clase tiene un fondo característico: CULEX casi siempre aparece sobre la misma tela o papel blanco texturizado, y AEDES sobre fondos lisos claros. Para probarlo, se gris-uniformizó la zona central de 144 × 144 px (donde suele estar el mosquito) de las 300 imágenes de prueba, dejando visible solo el borde:

   | Variante de la imagen de prueba | Exactitud | AEDES | ANOPHELES | CULEX |
   |---|---:|---:|---:|---:|
   | Original | 1,000 | 1,00 | 1,00 | 1,00 |
   | Borde en gris (solo mosquito) | 0,993 | 0,98 | 1,00 | 1,00 |
   | Centro en gris (solo fondo) | 0,833 | 0,50 | **1,00** | **1,00** |

   El modelo acierta **el 100 % de ANOPHELES y CULEX viendo solo el fondo**. La máscara es aproximada (las patas pueden quedar fuera del recuadro), pero la conclusión es clara: el fondo basta para separar esas clases en este dataset. En campo, con otros fondos, la exactitud puede caer de forma importante. Los mapas de atención (ver `interpretabilidad.md`) se concentran en el cuerpo del mosquito, así que el modelo sí usa al insecto. Pero no podemos garantizar que no use el fondo cuando el insecto es ambiguo.

## 5. Versión filtrada frente a versión sin filtrar

### Versión filtrada (duplicados eliminados, partición agrupada)

**Pros**
- Evita la fuga por copias exactas entre particiones. La métrica de prueba es menos optimista.
- Cada imagen de validación y prueba cuenta una sola vez, así que no se infla el tamaño aparente de la evaluación.
- Es la práctica estándar para cumplir el criterio B3 de la rúbrica (particiones sin fuga).

**Contras**
- **Muy pocos datos.** Solo 874 imágenes de entrenamiento y **32 de CULEX**. El desbalance real es de 16:1 entre ANOPHELES y CULEX.
- El muestreo ponderado repite las 32 imágenes de CULEX unas 16 veces por época. En la práctica vuelve a duplicar datos, solo que de forma artificial.
- **Validación de 97 imágenes y prueba de 110, con 4 de CULEX en cada una.** Un error en CULEX mueve el recall de esa clase 25 puntos. El intervalo de confianza exacto (Clopper-Pearson) al 95 % de un 4/4 va de 0,40 a 1,00, así que no permite concluir nada sobre la clase.
- Pierde 8 de las 40 fotos únicas de CULEX para entrenar: quedan en validación y prueba.
- No sigue la partición planificada (2.430 / 270 / 300).
- Como muestra la sección 4, **tampoco elimina la fuga**: el 69 % de su prueba tiene una variante rotada en entrenamiento.

### Versión sin filtrar (3.000 imágenes, partición 2.430 / 270 / 300)

**Pros**
- Sigue la partición planificada: estratificada, semilla fija, 810 / 90 / 100 por clase.
- **Ve más información única**: 978 imágenes distintas frente a 874, y **las 40 fotos de CULEX** frente a 32. Cuando una clase tiene tan pocas fotos, cada foto extra importa.
- Clases balanceadas por número de archivos, sin depender de un muestreador artificial. La frecuencia de cada imagen refleja cómo la publicó el autor del dataset.
- Validación y prueba más grandes, con curvas de pérdida más estables para el *early stopping*.
- Alcanza el mismo rendimiento que la versión filtrada en los subconjuntos limpios: 100 % en las 58 imágenes sin copia exacta.

**Contras**
- **Fuga masiva**: el 79 % de la prueba (CULEX 100 %) tiene copia exacta en entrenamiento. La cifra de 100 % sobre 300 imágenes **no** mide generalización y siempre debe reportarse junto a la prueba limpia.
- El gap entre entrenamiento y validación no sirve para diagnosticar sobreajuste, y el *early stopping* vigila una validación contaminada.
- No cumple estrictamente el criterio B3. Se compensa documentando la fuga, midiéndola y reportando la prueba limpia.

### Por qué se eligió el modelo sin filtrar

1. **Las dos versiones obtienen la misma evaluación honesta.** Sobre las imágenes de prueba que el modelo nunca vio, ambos aciertan el 100 % y ninguno tiene datos limpios de CULEX. Filtrar no compra una evaluación mejor de lo que el modelo sabe hacer; solo reduce los datos de entrenamiento.
2. **Entrenar con más imágenes únicas** (+104, incluidas todas las de CULEX) es la única ventaja de capacidad real que se puede obtener de este dataset, y la versión sin filtrar la aprovecha.
3. **Respeta la partición planificada** y el balance 1.000 / 1.000 / 1.000 del dataset, con aprobación del evaluador para usar este dataset de Kaggle.
4. **Para el usuario final la diferencia está en los datos, no en el filtrado.** La limitación real es la falta de fotos de campo y la dependencia del fondo. Esa limitación es la misma en ambas versiones y solo se resuelve con datos externos (prueba fuera de distribución, criterio B6).

La versión filtrada se conserva en el repositorio (`manifest.csv`, `outputs/comparacion_colab/`) como evidencia de control de fuga y como comparación.

## 6. ViT-Tiny frente a MobileNetV3-Small

| | ViT-Tiny | MobileNetV3-Small |
|---|---:|---:|
| Parámetros | 5,52 M | 1,52 M |
| Checkpoint | 22,2 MB | 6,2 MB |
| Latencia forward T4 (AMP, lote 1) | 9,5 ms | 7,4 ms |
| Pérdida val. (mejor perfil, sin filtrar) | 0,2915 | 0,2982 |
| Pérdida de la cabeza congelada (fase 1) | 0,377 | 0,620 |

ViT-Tiny gana la selección por menor pérdida de validación. Además, su cabeza congelada ya separa las clases mucho mejor: sus *features* preentrenadas son más útiles para este problema con pocos datos. MobileNetV3-Small es 3,6 veces más pequeño y es la alternativa natural si la latencia en teléfonos de gama baja resulta insuficiente. Con el modelo ViT cuantizado a int8, la latencia en CPU de escritorio ya es de 14 ms (ver `robustez_y_despliegue.md`), así que por ahora no hace falta cambiar de arquitectura.

## 7. Conclusiones

- El sistema funciona de punta a punta: entrenamiento reproducible, selección por validación, prueba una vez, exportación a ONNX y app web local.
- Las métricas internas (100 %) son un **techo optimista**, porque el dataset tiene duplicados, variantes rotadas y fondos característicos de cada clase.
- La evidencia que falta para el usuario real es una **prueba fuera de distribución con fotos de campo** (al menos 50, con CULEX incluido), tomadas sobre fondos variados y etiquetadas por personal entomológico. Hasta tenerla, el modelo es un prototipo y no una herramienta de decisión.
