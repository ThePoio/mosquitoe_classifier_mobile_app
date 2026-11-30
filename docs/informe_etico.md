# Informe ético

## Uso y límites

El prototipo tiene fines académicos y educativos. No identifica especies con autoridad, no detecta patógenos y no está validado para decisiones clínicas, sanitarias, ambientales o regulatorias.

## Riesgos de error

- Un falso positivo puede etiquetar incorrectamente un género y propagar una conclusión errónea.
- Un falso negativo puede ocultar un género que el usuario esperaba observar.
- La confianza del modelo puede estar mal calibrada y no representa certeza experta.
- Si las imágenes de entrenamiento comparten fondos, fuente o condiciones, el modelo podría aprender atajos visuales y fallar en otros contextos.

## Personas afectadas y mitigaciones

Estudiantes, docentes y personas que observen o utilicen la demo pueden beneficiarse de una herramienta didáctica, pero también recibir una clasificación incorrecta. Se mostrarán probabilidades y advertencia de baja confianza, se presentarán limitaciones, se evitará lenguaje diagnóstico y se solicitará revisión experta para cualquier uso fuera del aula.

## Equidad y privacidad

La representación por fuente, dispositivo y condiciones se desconoce hasta inspeccionar los metadatos. No se publicarán credenciales ni imágenes de datos protegidos por licencias. Para fotos nuevas se evitará capturar personas y se obtendrá permiso cuando corresponda.

## Estado

La revisión de etiquetas, auditoría de subgrupos y evaluación de impactos están pendientes; no se atribuyen resultados a pruebas aún no realizadas.
