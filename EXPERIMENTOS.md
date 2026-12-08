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
| **Semillerío**: promediar 10 semillas contra 1 | **+2,0 %** (5 semillas +1,5 %, 20 +1,8 %); el AUC sube en todos los meses | **5 de 5** | **Adoptada**: 10 semillas en A y C, 5 en B (con 10, B no entra en los 15 min) |
| 11 atributos nuevos de la primera competencia (c9923), con lags y deltas | −0,8 % | 1 de 5 | Descartada |
| Lo anterior más promedios y pendientes de 3 meses (`_avg3`, `_slope3`) | −0,4 % | 2 de 5 | Descartada |
| Peso x3 a BAJA+2 al entrenar | −0,4 %; el AUC baja en todos los meses | 2 de 5 | Descartada |
| Montos de Visa y Master sumados (14 variables nuevas) | 0,0 % | 3 de 5 | Descartada: empate dentro del ruido |
| Corte del envío de 2,8 % a 3,6 % (contra 3,2 %) | Meseta: el total de 5 meses va de 1291 a 1298 M; el óptimo de cada mes salta entre 2,5 % y 4,0 % | ningún corte gana más de 3 de 5 | Se mantiene el 3,2 % |
| Cómo elegir la campeona: ganancia con el corte 3,2 % (actual), promedio de la curva entre 3.000 y 6.000 envíos o máximo de la curva | Los tres criterios eligen lo mismo. Con el margen del 2 % se elige siempre B (1291 M); sin margen se pasa a A en 201907 y se pierden 5,5 M | — | Se mantiene el criterio actual con el margen del 2 % |

Salvedad de las variables nuevas: se probaron con los hiperparámetros del baseline. En la primera competencia se
volvieron a optimizar al cambiar las variables, y eso acá no se hizo.

**No probadas, y por qué:**
- *Canaritos asesinos* (selección de variables): técnica más compleja; quedó para después.
- *Ventana creciente contra fija*: con 2019 solo hay 6 meses etiquetados, así que no se puede medir bien.
- *Undersampling al 10 % o 20 %*: lo más caro de correr y lo más incierto.
- *Optimización bayesiana*: no se puede usar 2020 y no entra en los 15 minutos.

## Hiperparámetros de B (8/12/2026)

Con `churn lab` sobre una carpeta aparte (`experimentos/preparar_lab.py` corre solo los pasos 1, 2, 3 y 5 del
bootstrap, en 3,7 minutos) se probaron cuatro variantes de los hiperparámetros de B contra los de `config.yaml`
(`experimentos/hp_b.yaml`). Configuración: variables rank, ventana de 6 meses (que de 201906 a 201909 son en realidad
2 a 5 meses), 10 % de CONTINUA, 5 semillas, corte fijo de 3,2 %. Resumen en `experimentos/hp_b_resumen.csv`
(`hp_b_resumen.py`). **Ninguna cumple el criterio** (gana en 3 o 4 de los 4 meses y por más de 3 M), así que no se
corrió el control en 201910 y **se mantienen los hiperparámetros actuales**.

| Variante | Diferencia media por mes | Meses que gana | Diferencia pareada (20 pares) | Segundos por modelo |
|---|---|---|---|---|
| `num_leaves` 127 | 0,0 M (mismas ganancias con corte fijo) | 0 de 4 | 0,0 ± 0,0 M | 30 (igual) |
| `learning_rate` 0,03 y 300 iteraciones | −1,1 M | 1 de 4 | −2,4 ± 3,9 M | **11** (contra 30) |
| `min_data_in_leaf` 1000 (escalado, ~200 por hoja) | +1,9 M | 3 de 4 | +0,1 ± 6,5 M | 54 |
| `feature_fraction` 0,4 | −1,1 M | 1 de 4 | −0,05 ± 5,8 M | 24 |

Con 10 % de CONTINUA B entrena con ~100 mil filas, y el `min_data_in_leaf` escalado (~500) es lo que limita el tamaño
de los árboles: por eso bajar `num_leaves` a 127 da las mismas ganancias con corte fijo. `min_data_in_leaf` 1000 gana
3 de 4 meses, pero por menos que el ruido, sin ventaja pareada por semilla, y tarda 1,8 veces más. Si B llegara a
quedar justa con los 15 minutos, `learning_rate` 0,03 con 300 iteraciones es casi 3 veces más rápida y pierde poco
(dentro del ruido por mes, aunque pierde en 4 de las 5 semillas).

## Rendimiento: variables con numpy

No cambia el modelo. El cálculo de lags, deltas y ranking pasó de DuckDB a numpy (`src/churn/datos.py`): cada mes se
rankea una sola vez y los lags salen de alinear clientes. Da exactamente lo mismo, valor por valor
(`tests/test_variables.py` lo compara con la versión anterior, que queda como `calcular_variables_sql`). Con todos los
clientes, las variables de 2019 pasaron de 21,6 a 1,1 minutos, y las de un mes, de unos 2 minutos a 8 segundos.
