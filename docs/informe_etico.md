# Informe ético

## 1. Uso previsto y límites

La aplicación apoya a brigadas de control de vectores a **priorizar** especímenes de mosquito por género (*Aedes*, *Anopheles*, *Culex*), para detectar con rapidez la presencia de géneros inesperados en una zona (ver `caso_sector.md`). No es una herramienta de diagnóstico ni de vigilancia oficial:

- No confirma la especie, la infección por patógenos ni la resistencia a insecticidas.
- No ha sido validada con fotos de campo; las métricas internas (100 %) están infladas por duplicados y por un atajo de fondo (`analisis_resultados.md`).
- Toda decisión de rotar insecticidas o alertar a servicios de salud debe pasar por confirmación entomológica de laboratorio.

## 2. Riesgos de los errores y quién los sufre

| Error | Ejemplo | Consecuencia | Quién se perjudica |
|---|---|---|---|
| **Falso negativo de un género inesperado** | Un *Anopheles* en zona de *Aedes* se clasifica como *Aedes* | No se detecta la invasión; no se rotan insecticidas ni se prepara el sistema de salud para paludismo; casos que se diagnostican tarde | **Población de la zona**, sobre todo grupos con menor acceso a servicios de salud; personal de salud que recibe casos sin preparación |
| **Falso positivo de un género inesperado** | Un *Culex* se clasifica como *Anopheles* | Alarma injustificada; envíos innecesarios a laboratorio; posible rotación prematura de insecticidas, con su costo y su presión de selección de resistencias | **Programa de control** (presupuesto, tiempo del laboratorio); **ambiente** (uso de insecticidas); confianza de la comunidad en las brigadas |
| **Clasificar algo que no es mosquito** (otro insecto, foto borrosa) | La app siempre responde uno de los tres géneros | Conclusión falsa si se ignora el aviso de baja confianza | Brigada y coordinación que actúan sobre un dato espurio |
| **Confianza mal interpretada** | El usuario toma "93 %" como certeza | Se omite la confirmación de laboratorio | Población de la zona |

En vigilancia, **el falso negativo de un género inesperado es el error más costoso**, porque retrasa la respuesta sanitaria. El falso positivo cuesta dinero y tiempo, pero el laboratorio lo corrige.

## 3. Quién se beneficia

- **Brigadas:** respuesta más rápida en campo y sin conexión.
- **Coordinación de vigilancia:** priorización de muestras para el laboratorio.
- **Población:** detección más temprana de cambios en la composición de vectores, *si* el modelo se valida en campo.

## 4. Sesgos identificados

1. **Fondo como atajo.** En el dataset cada género aparece sobre un fondo característico. Con solo el fondo visible, el modelo acierta el 100 % de *Anopheles* y *Culex*. En campo, con fondos distintos, el rendimiento puede caer y los errores se concentrarían en esos géneros.
2. **Poca diversidad de *Culex*.** Solo hay 40 fotos únicas, repetidas hasta 1.000 archivos. El modelo conoce muy pocos ejemplares de *Culex* y no hay imágenes de prueba de *Culex* que no estén en entrenamiento.
3. **Origen geográfico y de captura desconocido.** No hay metadatos de país, dispositivo ni especie. Las especies del mismo género cambian por región, y un modelo entrenado con especies de otras regiones puede fallar con las locales.
4. **Mosquitos muertos y en buen estado.** El dataset muestra especímenes completos sobre superficies planas. Los especímenes dañados de trampa (sin patas, alas rotas) no están representados.

## 5. Mitigaciones

Implementadas:
- **Aviso de confianza baja** (umbral 0,6) en la interfaz, con mensaje de revisión experta, y probabilidades de las tres clases siempre visibles.
- **Lenguaje no diagnóstico** en la app ("estimación", "no confirma especie ni riesgo sanitario").
- **Reporte honesto de la fuga**: siempre se reporta la prueba limpia junto a la prueba completa, y se documenta el atajo de fondo.
- **Inferencia local**: las fotos no salen del teléfono.

Propuestas, antes de cualquier piloto:
- **Guía de captura** visible en la app (pendiente): mosquito centrado, fondo uniforme, buena iluminación, sin zoom digital. Reduce la variabilidad del fondo.
- **Prueba fuera de distribución** con al menos 50 fotos de campo por género, sobre fondos variados, etiquetadas por entomología.
- **Aumento de fondo**: recortar el mosquito y componerlo sobre fondos aleatorios durante el entrenamiento, para romper el atajo.
- **Clase "no reconocido"** o detección de fuera de distribución, para no forzar una de tres respuestas.
- **Protocolo operativo**: un género inesperado o una confianza baja siempre implican confirmación de laboratorio. Nunca se rota insecticida solo con la app.

## 6. Privacidad y datos

- El dataset no contiene personas ni datos personales. Licencia CC BY 4.0 (ver `data/LICENSE`).
- Las fotos que tomen las brigadas pueden incluir accidentalmente personas o viviendas. Como la inferencia es local y la app no sube imágenes, no se recolectan. Si en el futuro se guardan fotos para reentrenar, hará falta consentimiento y anonimización.
