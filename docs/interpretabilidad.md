# Interpretabilidad

## Método previsto

Se implementará atención acumulada (*attention rollout*) para visualizar qué parches de la imagen contribuyen a la atención de las capas del ViT. Las visualizaciones se generarán para ejemplos correctamente clasificados y errores reales del conjunto de prueba, una vez exista un modelo evaluado.

## Estado

No se han generado mapas ni seleccionado ejemplos; no hay pesos ni predicciones en este repositorio. Las visualizaciones futuras se describirán como indicios de atención, no como explicación causal ni garantía de corrección.

## Análisis de errores

Se mostrarán al menos cinco errores reales, agrupados por tipo y con hipótesis explícitas sobre posibles causas. No se crearán ejemplos ficticios para completar ese requisito.
