# Experimentos del modelo

Qué se probó para mejorar el modelo del pipeline, cómo se midió y qué se decidió. Antes de probar una idea nueva,
mirar acá si ya se descartó.

## Cómo se mide: walk forward con 2019

La consigna solo deja usar 2019 para definir modelos y estrategias. Para que una mejora no sea la suerte de un mes,
se mide en cinco meses seguidos, cada uno como lo vería el pipeline:

- Para cada mes **t de 201906 a 201910** se entrena con **201903 hasta t-2** (el hueco de 2 meses de la clase) y se
  predice t. 201910 es el último mes con la clase completa usando solo 2019.
- Entrenamiento con **todas las bajas y el 5 % de CONTINUA**, sorteado por semilla y mes. El sorteo es el mismo en
  todas las variantes, así la comparación es pareja.
- Se predice con **todos los clientes** del mes: las ganancias están en millones reales.
- Hiperparámetros del baseline (`config.yaml`), con `min_data_in_leaf` escalado a las filas, como el pipeline.
- **5 semillas**. La métrica principal es la ganancia del promedio de las 5 con el **corte del pipeline (3,2 %)**.
  También se miran la ganancia óptima y el AUC.
- **Criterio para adoptar una idea:** que gane en al menos 4 de los 5 meses y que la diferencia supere el ruido entre
  semillas (comparación pareada de las 25 combinaciones de mes y semilla).

Código en [`experimentos/walk_forward/`](experimentos/walk_forward/) (`wf.py`; el docstring dice cómo correrlo) y
[`experimentos/eleccion_campeona/`](experimentos/eleccion_campeona/). Los resultados, en CSV, en
`experimentos/walk_forward/resultados/` y `experimentos/eleccion_campeona/`. Con 4 CPU y todos los clientes, preparar
2019 tarda unos 3 minutos, las variables base unos segundos por mes y las de una variante nueva unos 3 minutos por mes
(con SQL); cada modelo, entre 30 y 45 segundos.

## Resultados (6/12/2026)

Diferencia contra la referencia, en promedio de los 5 meses (ganancia con el corte 3,2 %).

| Idea | Resultado | Meses que gana | Decisión |
|---|---|---|---|
| **Semillerío**: promediar 10 semillas contra 1 | **+2,0 %** (5 semillas +1,5 %, 20 +1,8 %); el AUC sube en todos los meses | **5 de 5** | **Adoptada**: 10 semillas en A y C; en B, 5 al principio y 10 desde el 8/12 (decisión del grupo, aunque achica el margen contra los 15 min) |
| 11 atributos nuevos de la primera competencia (c9923), con lags y deltas | −0,8 % | 1 de 5 | Descartada |
| Lo anterior más promedios y pendientes de 3 meses (`_avg3`, `_slope3`) | −0,4 % | 2 de 5 | Descartada |
| Peso x3 a BAJA+2 al entrenar | −0,4 %; el AUC baja en todos los meses | 2 de 5 | Descartada |
| Montos de Visa y Master sumados (14 variables nuevas) | 0,0 % | 3 de 5 | Descartada: empate dentro del ruido |
| Corte del envío de 2,8 % a 3,6 % (contra 3,2 %) | Meseta: el total de 5 meses va de 1291 a 1298 M; el óptimo de cada mes salta entre 2,5 % y 4,0 % | ningún corte gana más de 3 de 5 | Se mantiene el 3,2 % |
| Cómo elegir la campeona: ganancia con el corte 3,2 % (actual), promedio de la curva entre 3.000 y 6.000 envíos o máximo de la curva | Los tres criterios eligen lo mismo. Con el margen del 2 % se elige siempre B (1291 M); sin margen se pasa a A en 201907 y se pierden 5,5 M | — | Se mantiene el criterio actual con el margen del 2 % |

### Historia más larga (7/12/2026)

Idea del grupo *feature_historico*. Para las 40 variables más importantes de B (sumando la importancia de la variable
y de sus lags y deltas, en modelos entrenados con 201903-201904, antes de todos los meses evaluados) se agregan,
sobre el mismo valor que usa el modelo (montos rankeados, variables rotas en vacío): **máximo y rango de los últimos
6 meses, tendencia (pendiente) de los últimos 4 y cambio relativo contra el mes anterior**, `(a - b) / (|a| + |b|)`.
Son 160 variables más (920 en total). Se midió con el diseño de arriba pero con **10 semillas**, B como en el
pipeline (10 % de CONTINUA) y comparación pareada contra B sin estas variables, con las mismas filas sorteadas.

| Idea | Resultado | Meses que gana | Decisión |
|---|---|---|---|
| **Historia más larga** (40 variables x 4) | **+4,2 M por mes (+1,6 %)** por semilla, t = 5,2 (gana 40 de 50 pares); máximo de la curva +1,2 %; promedio de las 10 semillas +4,0 M por mes | **5 de 5** (promedio de semillas: 4 de 5) | **Adoptada** en A, B y C (8/12) |

Costo: calcular las variables nuevas lleva unos 5 segundos por mes; cada modelo tarda un 24 % más. Las 40 variables
están en `config.yaml` (`variables.historia`) y el cálculo en `src/churn/datos.py`.

Salvedad de las variables nuevas: se probaron con los hiperparámetros del baseline. En la primera competencia se
volvieron a optimizar al cambiar las variables, y eso acá no se hizo.

**No probadas, y por qué:**
- *Canaritos asesinos* (selección de variables): técnica más compleja; quedó para después.
- *Ventana creciente contra fija*: con 2019 solo hay 6 meses etiquetados, así que no se puede medir bien.
- *Undersampling al 10 % o 20 %*: lo más caro de correr y lo más incierto.
- *Optimización bayesiana*: no se puede usar 2020 y no entra en los 15 minutos.

## Rendimiento: variables con numpy

No cambia el modelo. El cálculo de lags, deltas y ranking pasó de DuckDB a numpy (`src/churn/datos.py`): cada mes se
rankea una sola vez y los lags salen de alinear clientes. Da exactamente lo mismo, valor por valor
(`tests/test_variables.py` lo compara con la versión anterior, que queda como `calcular_variables_sql`). Única
diferencia, desde el 8/12: si falta el archivo del mes anterior, el lag1 queda vacío (la versión SQL tomaba el de dos
meses antes). Con todos los
clientes, las variables de 2019 pasaron de 21,6 a 1,1 minutos, y las de un mes, de unos 2 minutos a 8 segundos.
