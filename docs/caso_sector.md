# Caso sectorial: identificación de géneros de mosquito para brigadas de control de vectores

**Sector:** salud pública, programas de prevención y control de enfermedades transmitidas por vector (ETV).

## Justificación del proyecto

La idea principal de la aplicación es que las brigadas contra enfermedades transmitidas por vectores tengan a mano una herramienta accesible para identificar el género del vector. Con esa información pueden detectar si existe una invasión anormal de especies en la zona. En ese caso habría que rotar los insecticidas hacia los que sean efectivos contra esas especies, o preparar los servicios de salud para la llegada de enfermedades poco habituales que transmiten esos géneros de vectores.

## Problema

Los tres géneros que clasifica el proyecto transmiten enfermedades distintas y requieren respuestas distintas:

| Género | Enfermedades asociadas (ejemplos) | Implicación operativa |
|---|---|---|
| *Aedes* | Dengue, zika, chikungunya, fiebre amarilla | Control de criaderos en recipientes domésticos; vigilancia de arbovirosis |
| *Anopheles* | Paludismo (malaria) | Vigilancia de casos febriles; insecticidas e intervenciones específicas |
| *Culex* | Virus del Nilo Occidental, filariasis linfática, encefalitis | Control en aguas estancadas o contaminadas; vigilancia de encefalitis |

Hoy, la identificación del género depende de personal entomológico con microscopio estereoscópico y claves taxonómicas. Las brigadas de campo recolectan especímenes (trampas, colectas en vivienda) que se envían a laboratorio. Eso introduce **retrasos entre la colecta y la decisión**. Si aparece un género que normalmente no se encuentra en la zona (por ejemplo, *Anopheles* donde se vigila sobre todo *Aedes*), la respuesta (rotar insecticidas o alertar a los servicios de salud) llega tarde.

## Usuario

- **Usuario principal:** integrante de una brigada de control de vectores, con capacitación básica, que trabaja en campo con un teléfono propio o institucional, a veces sin conexión estable.
- **Usuario secundario:** coordinación de vigilancia entomológica, que recibe los hallazgos y decide si se confirma en laboratorio.

## Cómo encaja la herramienta

1. La brigada colecta un mosquito y lo coloca inmóvil sobre una superficie uniforme.
2. Abre la PWA (funciona sin conexión una vez instalada) y toma una foto o usa la cámara en vivo.
3. La app muestra el género más probable, la probabilidad de cada clase y un aviso si la confianza máxima es menor que 0,6.
4. Si el género **no es el esperado** para la zona, o la confianza es baja, el espécimen se **prioriza para confirmación en laboratorio**. La app es un filtro de priorización (*triage*), no un sustituto del entomólogo.
5. La coordinación decide, con la confirmación del laboratorio, si rota insecticidas o emite una alerta a los servicios de salud.

## Por qué una PWA con inferencia local

- **Sin conexión:** el modelo (ONNX, 22 MB, o 6 MB cuantizado) se ejecuta en el navegador del teléfono. Las zonas rurales de brigada suelen tener mala cobertura.
- **Sin tienda de apps ni servidor:** se instala desde el navegador en Android e iOS y no hay costo de servidor de inferencia (ver `costos.md`).
- **Privacidad:** las fotos no salen del dispositivo.

## Evidencia actual y límites

- En el dataset del proyecto el modelo alcanza 100 % de exactitud. Pero el dataset tiene duplicados, imágenes rotadas de la misma foto y un fondo característico de cada clase (ver `analisis_resultados.md`). **No hay todavía evidencia de rendimiento en campo.**
- No identifica especie (por ejemplo, *Aedes aegypti* frente a *Aedes albopictus*), sexo, estadio, infección ni resistencia a insecticidas. Las decisiones de rotación de insecticidas requieren, además, pruebas de susceptibilidad.
- Solo conoce tres géneros. Cualquier otro insecto (otros géneros de mosquito, moscas, jejenes) se clasificará forzosamente como uno de los tres. Por eso es indispensable el aviso de confianza baja y la confirmación de laboratorio.

## Indicadores de éxito propuestos para una piloto

- Recall por género ≥ 0,90 en fotos de campo etiquetadas por entomología, con al menos 50 fotos por género.
- Tiempo entre colecta y alerta de "género inesperado" menor que con el flujo actual solo de laboratorio.
- Porcentaje de especímenes enviados a confirmación que el laboratorio confirma como el género sugerido.
