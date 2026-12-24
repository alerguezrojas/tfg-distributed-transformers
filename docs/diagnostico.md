# Diagnóstico de un run

*Dentro del modelo* → *Diagnóstico* contesta siete preguntas sobre un entrenamiento, con sus cifras, qué hacer y dónde
mirarlo. Primero sale lo que conviene mirar. Lo que el run no guardó va aparte, con la opción que haría falta.

| Pregunta | Conviene mirarlo si | De dónde sale |
|---|---|---|
| ¿Fue estable? | la pérdida dejó de ser un número, el gradiente se disparó sin recorte, o la métrica salta 0,012 o más de una época a otra (mediana de la segunda mitad) | avisos del monitor y tabla por época |
| ¿Le faltó entrenar? | la mejor época es la última y en las tres finales ganó 0,005 o más | tabla por época |
| ¿Memoriza? | la pérdida de validación acaba un 10 % por encima de su mínimo mientras la de train baja, y la métrica cae 0,01 o más desde su mejor época | tabla por época |
| ¿Falla con alguna clase? | la peor queda por debajo del 60 % de la media de todas | predicciones del monitor, o la tabla por clase |
| ¿Trabaja toda la red? | al final, algún bloque reparte la atención por igual o da a todos los tokens casi el mismo valor, o el monitor avisó de una capa apagada | atención y rango efectivo de cada bloque (`activations`), y avisos |
| ¿Aguanta con imágenes nuevas? | en test pierde 0,02 o más respecto a validación | evaluación en test |
| ¿Espera la GPU por los datos? | el 30 % del tiempo o más se va en esperar | ritmo medido |

Las cifras son puntos de la métrica principal (QWK, AUC o F1), de 0 a 1.

## De dónde salen los límites

De los 195 runs de `logs/` con cuatro épocas o más (24/12/2026): están donde empieza lo poco corriente. Por ejemplo, la
mitad de los runs salta 0,006 o menos de una época a otra y uno de cada siete, 0,012 o más. Son una guía para saber dónde
mirar, no una prueba estadística: para afirmar que un cambio mejora hacen falta varias semillas.

Con menos de cuatro épocas no se contesta a lo que depende de la curva. Las clases con menos de 20 imágenes en validación
no se juzgan, y se dice cuántas son.

Que la pérdida de validación suba no basta para decir que memoriza: en PANDA el QWK sigue mejorando varias épocas después
([estudio](estudio_capas.md)). Por eso se exige que caiga también la métrica.

*¿Trabaja toda la red?* solo contesta si se midió, y nombra lo que se midió. Las capas apagadas solo se miran con `--xray`.

## Código

`src/analysis/diagnosis.py` (las preguntas y los límites, puro), `src/api/diagnosis.py` (reúne los datos;
`GET /api/runs/{id}/diagnosis`) y `frontend/src/components/inside/DiagnosisView.tsx`. Es distinto del veredicto
(`src/analysis/verdict.py`), que resume el run en una frase.
