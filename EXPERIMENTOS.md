# Experimentos

Todo lo que probamos para mejorar el pipeline, cómo lo medimos y qué decidimos. Probamos **43 ideas**; adoptamos 9
(5 mejoran la ganancia; las otras 4 son de velocidad, robustez, reporte u operación). Casi todo lo demás quedó dentro del ruido
o perdió. Antes de probar una idea nueva, mirar acá si ya se descartó.

## Resumen

Diferencia contra la referencia (B como en el pipeline), en ganancia con el corte de 3,2 %, promedio de los meses
evaluados. "Meses" = en cuántos de los meses evaluados gana.

| # | Idea | Resultado | Meses | Decisión |
|---|---|---|---|---|
| 1 | Variables con numpy en vez de SQL | Idéntico valor por valor; 20 veces más rápido | — | **Adoptada** |
| 2 | Semillerío (10 semillas contra 1) | **+2,0 %**, AUC sube | 5 de 5 | **Adoptada** en A y C |
| 3 | Variables de historia (top 40) | **+1,6 %** (t = 5,2) | 5 de 5 | **Adoptada** en A, B y C |
| 4 | B con 10 semillas (antes 5) | +0,5 puntos sobre 5 semillas | — | **Adoptada** |
| 5 | Undersampling de CONTINUA al 10 % (contra 5 %) | +0,8 % (t = 2,1), AUC sube | 5 de 5 | **Adoptada** (es lo que usa B) |
| 6 | Lag vacío si falta el mes anterior | Sin número: es robustez | — | **Adoptada** |
| 7 | PSI de B contra su mes anterior | Sin número: es reporte | — | **Adoptada** |
| 8 | 11 atributos de la primera competencia, con lags y deltas | −0,8 % | 1 de 5 | Descartada |
| 9 | Lo anterior más promedios y pendientes de 3 meses | −0,4 % | 2 de 5 | Descartada |
| 10 | Historia con 80 variables (contra 40) | −0,3 % y 10-20 % más lento | 2 de 5 | Descartada |
| 11 | Modelo más fino (learning rate / 2, el doble de árboles) | +0,03 % (t = 0,1), 2,1 veces más lento | 3 de 5 | Descartada |
| 12 | Corte fijo de 2,8 % a 3,6 % | Meseta: ±0,5 % | ninguno parejo | Se mantiene 3,2 % |
| 13 | Corte adaptable, 3 variantes | −0,6 % a −1,9 % | pierde 4 de 5 | Descartada |
| 14 | Corte por mes, 6 variantes (E1-E6) | Mejor variante −0,2 %; las demás hasta −17 % | ninguna pareja | Descartada |
| 15 | Ventana de entrenamiento de 9 meses (contra 6) | −1,3 % | — | Descartada |
| 16 | Ventana de 12 meses (contra 6) | −0,5 % | gana la mayoría, pero pierde fuerte en un mes | Descartada |
| 17 | Comité de ventanas (5 semillas con 6 meses + 5 con 12) | +0,3 % en promedio de repartos; el intervalo incluye 0 | — | Descartada |
| 18 | Peso a meses recientes (exponencial / lineal) | +0,05 % / −0,27 % | 3 de 5 | Descartada |
| 19 | Ensamble A+B+C (repetido con la configuración actual, 6 variantes) | −0,3 %; repetido: ninguna variante gana en las dos tandas de meses | 2 de 5 | Descartada |
| 20 | Undersampling al 20 % (contra 10 %) | +0,3 % (t = 0,6), 1,5 veces más lento | 2 de 5 | Descartada |
| 21 | Peso x3 a BAJA+2 | −0,4 %, AUC baja | 2 de 5 | Descartada |
| 22 | Montos de Visa y Master sumados | 0,0 % | 3 de 5 | Descartada |
| 23 | Elegir la campeona por máximo o promedio de curva | Igual que el criterio actual | — | Se mantiene el actual |
| 24 | Canaritos asesinos (selección fija D1 / mensual D2) | −1,0 % a −1,8 % / −1,4 % | 0-1 de 5 | Descartada |
| 25 | zLightGBM (canaritos 1 a 1) | −2,2 %, 2-3,5 veces más lento | 1 de 5 | Descartada |
| 26 | Hiperparámetros de B: `min_data_in_leaf` 1000 o `learning_rate` 0,03 con 300 iteraciones | +1,65 M en el ensamble (menos que el ruido); pareada −0,9 M y −1,7 M | 3 de 4 | Descartada; `learning_rate` 0,03 queda de plan B por velocidad |
| 27 | Revisión del corte fijo de 3,2 % con el modelo actual | ~5 M por mes debajo del óptimo (que mira la clase); ~3 M arriba del corte por curva | — | Se mantiene 3,2 % |
| 28 | Variables rotas del mes puntuado imputadas con el mes anterior del cliente | Empata en meses con rotas poco importantes; +5,7 % (t = 5,3) en B y +11 % en C en el mes con 32 rotas | no pierde ninguno | **Adoptada** |
| 29 | Optimización bayesiana de hiperparámetros de B (Optuna, 281 pruebas) | Mejor candidata +0,2 % (t = 0,6) en la verificación | 3 de 5 | Descartada; B sigue con los del baseline |
| 30 | Optimización bayesiana de hiperparámetros de C (Optuna) | +2,2 % (t = 5,4) en la búsqueda; en la segunda tanda de meses +0,2 % (t = 0,5) y −22 M en el mes roto sin imputar | 3 de 6 | Descartada; C sigue con los del baseline |
| 31 | Semillas adaptables en B (10 a 20 según el tiempo del mes) | Sin número: es operación (usa el margen contra los 15 minutos sin pasarse) | — | **Adoptada** |
| 32 | Indicadores de faltantes | Contra el manejo original de faltantes: crudo −0,88 M/mes; rankeado +0,22 M/mes | 1 de 5 en ambos | Descartada |
| 33 | Imputación Ridge de cinco variables | Contra el manejo original de faltantes: crudo −0,88 M/mes; rankeado +0,88 M/mes | 3 de 5 crudo; 2 de 5 rankeado | Descartada |
| 34 | `BAJA+3` positiva con peso 1 | +4,4 M contra B original (`t−2`) | 2 de 4 | Descartada |
| 35 | Optuna con pesos por clase | No superó a las tres bajas con peso igual; sin comparación directa contra B original | — | Descartada |
| 36 | Pesos fijos 0,25, 0,5 y 1 para `BAJA+3` | El mejor, 0,5: +7,7 M contra B original (`t−2`) | 2 de 4 con peso 0,5 | Descartada |
| 37 | Incorporar `BAJA+3` al target de A, B o C sin reordenar | Peso 0,5 frente a cada estrategia original: A −8,8 M, B −3,3 M y C −14,3 M | A 1 de 4; B 2 de 4; C 1 de 4 | Descartada |
| 38 | Reordenar B cerca del corte con el ranking de `BAJA+3` | Contra B original: −9,9 M con 50/50 y −5,5 M con 75/25 | 0 de 4 y 1 de 4 | Descartada |
| 39 | B con solo `BAJA+2` positiva (`t−2`) | Contra B original: −130,9 M; AUC 0,94226 → 0,93543 | 0 de 4 | Descartada |
| 40 | Reordenar A cerca del corte, 50/50 | Contra A original: +1,1 M (+0,2 %); AUC prácticamente igual | 2 de 4 | Descartada |
| 41 | Reordenar C cerca del corte, 50/50 o 75/25 | Contra C original: −1,1 M con 50/50 y −2,2 M con 75/25 | 0 de 4 en ambos | Descartada |
| 42 | Bajar el cupo cuando aumenta la proporción de clientes entrantes | Piloto 2019: −0,92 M/mes frente al 3,2 % fijo | 2 de 5 | Descartada |
| 43 | Bajar el cupo según la actividad de los clientes entre el 2,8 % y el 3,2 % | Piloto 2019: mismo cupo y ganancia en los cinco meses | 0 de 5 | Descartada |

## Cómo medimos

- **Validación temporal fuera de muestra.** Cada idea se evalúa en varios meses consecutivos, y cada mes se simula como
  lo vería el pipeline: se entrena solo con meses anteriores, respetando el hueco de 2 meses sin clase, y se predice el
  mes siguiente. Nunca se mira la clase del mes que se evalúa.
- **Todos los clientes** en la predicción, así las ganancias están en millones reales. Entrenamiento con todas las bajas
  y una muestra de CONTINUA sorteada por semilla y mes, **la misma en todas las variantes** que se comparan.
- **5 o 10 semillas** por variante. Las últimas tandas usaron 10.
- **Comparación pareada contra B**: misma semilla, mismo mes, mismas filas (controlado con un hash de las filas y
  reproduciendo la referencia exacta). Así el ruido de la semilla se cancela.
- **Métrica principal**: ganancia con el corte del pipeline (3,2 % de los clientes). También el máximo de la curva y el AUC.
- **Regla para adoptar**: ganar en al menos 4 de 5 meses y que la diferencia supere el ruido entre semillas (t ≥ 2). El
  ruido entre semillas es de unos 4-5 M por mes, alrededor del 2 % de la ganancia.

Código en [`experimentos/walk_forward/`](experimentos/walk_forward/) y
[`experimentos/eleccion_campeona/`](experimentos/eleccion_campeona/); `churn lab` sirve para correr variantes.

## Adoptadas

**1. Variables con numpy.** Lags, deltas y ranking pasaron de DuckDB a numpy (`src/churn/datos.py`): cada mes se rankea
una vez y los lags salen de alinear clientes. *Por qué:* el cálculo con SQL llevaba la mayor parte del tiempo de
preparación. *Resultado:* valores idénticos (`tests/test_variables.py` lo compara con `calcular_variables_sql`); un año de
variables pasa de 21,6 a 1,1 minutos y un mes de unos 2 minutos a 8 segundos.

**2. Semillerío.** Promediar modelos con semillas distintas. *Por qué:* técnica conocida para bajar la varianza, sin
costo de diseño. *Resultado:* contra 1 semilla, 5 dan +1,5 %, 10 dan +2,0 % y 20 dan +1,8 % (satura en 10); gana en
todos los meses y sube el AUC. *Decisión:* 10 semillas en A y C.

**3. Variables de historia.** Idea del grupo *feature_historico*. Para las 40 variables más importantes de B se agregan
máximo y rango de los últimos 6 meses, tendencia de los últimos 4 y cambio relativo contra el mes anterior,
`(a - b) / (|a| + |b|)`: 160 variables más (920 en total). *Por qué:* los lags de 1-2 meses no ven tendencias largas.
*Resultado:* +4,2 M por mes por semilla (+1,6 %, t = 5,2, gana 40 de 50 pares y 5 de 5 meses); máximo de la curva
+1,2 %. Cuesta unos 5 s por mes y 24 % más de tiempo de modelo. Lista en `config.yaml` (`variables.historia`).

**4. B con 10 semillas.** Por el mismo resultado del semillerío (10 semillas suman medio punto más que 5). Entra en los
15 minutos.

**5. Undersampling al 10 %.** B entrena con todas las bajas y el 10 % de CONTINUA. Contra el 5 %: +0,8 % por semilla
(t = 2,1), gana 5 de 5 meses y sube el AUC. Se confirma el 10 %.

**6. Lag vacío si falta un mes.** Si falta el archivo del mes anterior, el lag1 queda vacío en vez de tomar el de dos
meses antes. *Por qué:* robustez; con un hueco el modelo veía un dato viejo como si fuera el del mes anterior. No tiene
número de ganancia.

**7. PSI de B contra su mes anterior.** *Por qué:* B reentrena cada mes, y su PSI contra el modelo original daba
alarmas falsas (0,25 a 0,82) mientras A y C quedaban en 0,06 o menos. Comparar contra el mes anterior mide lo que importa:
si el score cambió de golpe. Solo reporte.

**8. Variables rotas del mes puntuado, imputadas.** Los chequeos ya anulaban las variables rotas (ceros o nulos
masivos) de cada mes. Para entrenar eso está bien, pero el mes que se puntúa perdía esa información. Ahora, solo para
puntuar, cada variable rota toma el valor del mismo cliente en el mes anterior (ya rankeado en ese mes; sus lags,
deltas e historia salen de ese valor, con delta1 = 0). Cuando ese mes entra al reentreno se usa la versión con las
rotas vacías. *Resultado:* en B, misma semilla y mismo modelo, no pierde en ningún mes; empata cuando se rompen
variables poco importantes y en el mes con 32 rotas (entre ellas 4 de las 40 más importantes) gana +14 M por semilla
(+5,7 %, t = 5,3, 10 de 10) y el AUC pasa de 0,931 a 0,947. En C, el mismo mes, +25 M. Dejarlas en cero en vez de
anularlas pierde (−15 M en ese mes), así que anular sigue siendo lo correcto para entrenar.
`src/churn/datos.py` (`_escribir_prediccion`), probado en `tests/test_imputacion.py`.

**9. Semillas adaptables en B.** B entrena siempre 10 semillas y agrega más, en un orden fijo y hasta 20, mientras el
mes completo vaya a terminar en 14 minutos (la reserva para puntuar, la salida y el reporte se mide con el mes
anterior). *Por qué:* el semillerío baja la varianza y el margen contra el límite estaba sin usar; si un mes viene
lento, B se queda en 10 y no se pasa. Más de 10 semillas casi no suma en promedio (con A y C, 20 dieron lo mismo que 10),
así que es una mejora de estabilidad, no de ganancia esperada. El reporte muestra cuántas usó cada mes.

## Descartadas

**Variables nuevas**
- *11 atributos de la primera competencia* con lags y deltas (815 variables): −0,8 %, t = −2,1, gana 1 de 5. Sumando
  promedios y pendientes de 3 meses (1141 variables): −0,4 %, gana 2 de 5. Agregan ruido sin señal nueva.
- *Historia con 80 variables* en vez de 40 (1080 variables): contra 40, −0,8 M por semilla (−0,3 %, t = −1,0), gana 2
  de 5; el modelo es 10-20 % más lento. Las 40 de abajo no aportan.
- *Montos de Visa y Master sumados* (14 variables): 0,0 %, gana 3 de 5. Empate.

**Modelo**
- *Modelo más fino*: learning rate a la mitad y el doble de árboles. +0,03 % por semilla (t = 0,1), gana 3 de 5; máximo
  y AUC iguales. Tarda 2,1 veces más. No vale el tiempo.
- *zLightGBM* (librería de la cátedra, un canarito por variable) con los hiperparámetros de la bayesiana de la primera
  competencia: −2,2 % (t = −5,3), gana 1 de 5; con las 216 variables de D1, −2,5 %. Tarda 2-3,5 veces más y con 10
  semillas no entra en 15 minutos. No hicimos una bayesiana nueva: perder 4 de 5 meses por 2 % es mucho para darlo vuelta.
  El script de compilación quedó probado (`experimentos/zlightgbm/codigo/compilar_zlightgbm.sh` en la carpeta del equipo).
- *Hiperparámetros de B* con el modelo actual, a mano (sin bayesiana): `min_data_in_leaf` 1000 y `learning_rate` 0,03
  con 300 iteraciones, contra la configuración actual. Las dos suman +1,65 M por mes en el ensamble, menos que el ruido,
  y pierden en la comparación pareada (−0,9 M y −1,7 M por semilla). Esta prueba se midió con menos meses y una regla
  más laxa (ganar 3 de 4 meses por más de 3 M); no pasa ni esa. `learning_rate` 0,03 empata y es unas 3 veces más rápido
  (13 s contra 36 s por modelo): queda como plan B si un mes se acerca a 11-12 minutos.
- *Canaritos asesinos* (selección de variables con 20 % de canaritos, voto 2 de 3, como en la primera competencia).
  D1, selección fija una vez: con corte media + 2 desvíos (216 variables) −1,0 % (t = −3,3, gana 1 de 5); con media
  + 1 desvío (160) −1,8 % (0 de 5). D2, reselección cada mes: −1,4 % (t = −5,1), pierde 5 de 5. Única ventaja:
  entrena 2,4 veces más rápido. Con LightGBM y 920 variables, sacar variables pierde señal.

**Entrenamiento**
- *Peso x3 a BAJA+2*: −0,4 %, gana 2 de 5, el AUC baja en todos los meses.
- *Undersampling al 20 %*: +0,3 % por semilla (t = 0,6), gana 2 de 5; el máximo de la curva sube 0,8 %, pero al corte
  no pasa la regla y cada modelo tarda 1,5 veces más.
- *Peso a meses recientes* (el mes más nuevo pesa 1). Exponencial con vida media de 3 meses: +0,05 % (t = 0,2), empate.
  Lineal: −0,27 %. Repetida con otra tanda de meses, la exponencial dio −0,18 %.
- *Ventana de 9 meses* (contra 6): empata en meses normales y pierde en un mes con datos rotos; −1,3 % en total.
- *Ventana de 12 meses*: +1,6 % en meses normales (gana 4 de 5), pero −19 M en el mes con datos rotos porque arrastra
  más meses con variables rotas; −0,5 % en total.
- *Comité de ventanas* (5 semillas con 6 meses y 5 con 12): un reparto dio +1,0 %, el reparto espejo −0,4 %; el promedio
  de los 252 repartos posibles da +0,3 % y el intervalo de confianza incluye 0. Cuesta ~40 % más de tiempo. Ruido.

**Combinación y elección**
- *Ensamble A+B+C* (promedio de probabilidades o de ranking): −0,3 %, gana 2 de 5. B+C dio +0,5 % pero t = 1,7: ruido.
  Repetido con la configuración actual (920 variables, 10 semillas) y 6 variantes (promedio de probabilidades, con B
  recalibrada, de rankings, de a pares y con pesos elegidos en una tanda y aplicados en otra): ninguna le gana a B en
  las dos tandas de meses. Las que pesan parejo a las tres pierden en el mes con variables rotas, donde A y C
  congeladas caen 9-10 %. No costaría tiempo (las tres ya se puntúan), pero no suma.
- *Elegir la campeona* por ganancia al corte (actual), promedio de la curva entre 3.000 y 6.000 envíos o máximo de la
  curva: los tres eligen lo mismo. Con el margen del 2 % se elige siempre la mejor; sin margen hay un cambio que pierde
  5,5 M. Se mantiene el criterio actual con margen.

**Corte de envío**
- *Corte fijo de 2,8 % a 3,6 %*: meseta (el total va de 1291 a 1298 M); el óptimo de cada mes salta entre 2,5 % y 4,0 %
  y ningún corte gana parejo.
- *Corte adaptable* sin mirar la clase del mes: umbral teórico de probabilidad corregida (−0,6 %, t = −2,9), modelo
  calibrado con el mes validado más reciente (−1,9 %), curva del mes validado más reciente (−1,0 %). Las tres pierden 4 de 5.
- *Corte por mes E1-E6*: factor fijo por bajas esperadas, factor del último mes o del promedio de 3, óptimo de los
  últimos 3 meses, mezcla con el fijo y meseta de la curva suavizada. Se midieron en dos tandas de meses: ninguna gana
  en las dos. La mejor, la meseta (E6), −0,2 % y −0,1 %; las que siguen a la suma de probabilidades pierden hasta −17 %
  porque el modelo sobreestima las bajas cuando el mes cambia.
- *Revisión del 3,2 % con el modelo actual*: queda unos 5 M por mes debajo del óptimo de cada mes (que es optimista,
  porque mira la clase del mismo mes) y le gana unos 3 M al corte por curva. Se mantiene.

- *Cupo según clientes entrantes (42).* Se baja al 2,8 % si la proporción de clientes ausentes el mes anterior supera el máximo de referencia. Con referencia de febrero a junio de 2019, ganó en agosto y octubre, perdió en septiembre y noviembre y empató en julio (−4,62 M en total con el ranking piloto). Con referencia de febrero a noviembre de 2019, en diciembre de 2019–abril de 2020 sumó 15,32 M en A y 9,82 M en B, con mejora solo en enero y febrero de 2020. La señal no fue consistente.
- *Actividad cerca del corte (43).* En el mismo piloto de tres semillas, se estimó la tasa de BAJA+2 del tramo según si cayeron las transacciones del cliente respecto del mes anterior, usando solo campañas con clase conocida. De julio a noviembre de 2019 la estimación siempre superó el 2,5 % de equilibrio. Mantuvo el cupo en los cinco meses, incluso en agosto y octubre, cuando convenía bajarlo.

**Faltantes**
- *Indicadores de ausencia e imputación Ridge (32–33).* La mejor variante fue Ridge con variables rankeadas
  (+0,88 M/mes), pero ganó solo dos de cinco meses y la diferencia quedó dentro del ruido entre semillas. Se mantiene
  el tratamiento original de LightGBM.

**Targets**
- *BAJA+3 y pesos por clase (34–36).* Los pilotos mejoraron frente al control de laboratorio con `t−3`, y Optuna no
  superó a las tres bajas con peso igual. Contra B original con `t−2`, los pesos fijos ganaron solo dos de cuatro
  meses. No alcanzaron para cambiar el target.
- *BAJA+3 en las estrategias del pipeline (37).* Con peso 0,5 perdieron A (−8,8 M), B (−3,3 M) y C (−14,3 M) frente
  a sus respectivos controles. Se mantienen los targets originales.
- *Reordenamiento de B cerca del corte (38).* Mezclar el ranking original con el de `BAJA+3` perdió 9,9 M con 50/50 y
  5,5 M con 75/25. El AUC quedó prácticamente igual.
- *B solo con BAJA+2 positiva (39).* Con la misma ventana hasta `t−2`, perdió 130,9 M frente a B original. El AUC
  sobre `BAJA+2` bajó de 0,94226 a 0,93543.
- *Reordenamiento de A y C cerca del corte (40–41).* A ganó 1,1 M y superó al control en solo dos de cuatro meses. C
  perdió con las dos mezclas. El AUC quedó prácticamente igual. Ninguna alcanzó el criterio de adopción.

**Hiperparámetros (optimización bayesiana).** Optuna (TPE) sobre `num_leaves`, `learning_rate`, `min_data_in_leaf`,
`feature_fraction`, `bagging_fraction` e iteraciones, replicando cada estrategia como corre en el pipeline, con un
límite de tiempo (1,5 veces el baseline en B, 2 en C) y verificación final de las 3 mejores con 5 semillas nuevas.
Código y guía para correrlo en VMs spot en [`experimentos/optuna/`](experimentos/optuna/).
- *B* (281 pruebas): la mejor le gana al baseline por +0,6 M por mes (+0,2 %, t = 0,6), gana 3 de 5. Los
  hiperparámetros del baseline ya están en el óptimo para B. Una candidata empata y entrena 1,8 veces más rápido: queda
  de plan B si faltara tiempo.
- *C*: en la búsqueda, +2,2 % (t = 5,4, 5 de 5). Validada en otra tanda de meses, con la misma C congelada del
  pipeline y 5 semillas: +0,2 % (t = 0,5, 3 de 6). Sin la imputación de rotas pierde 22 M en el mes roto (es más
  sensible a variables faltantes). No se adopta: lo que ganaba era propio de los meses de la búsqueda.
- Por eso A, B y C siguen con los hiperparámetros del baseline.

## Aprendizajes

- **Casi todo cae en el ruido.** El ruido entre semillas es de 4-5 M por mes (~2 %), y la mayoría de las ideas movió
  menos que eso. Por eso comparamos pareado y con varias semillas: con un solo mes y una semilla, varias de las
  descartadas hubieran parecido ganadoras (el comité o el undersampling al 20 % ganaban con un reparto o un criterio).
- **Lo que ganó es lo que baja la varianza o agrega señal nueva**: semillerío e historia larga. Agregar variables sin
  información nueva, sacar variables o cambiar pesos no ayudó.
- **El corte fijo es robusto.** El óptimo de cada mes salta mucho y el pasado no lo anticipa. Todo corte que intenta
  seguirlo (por probabilidad, por calibración, por el mes anterior) hereda los errores del modelo en meses raros. El
  3,2 % fijo está en la meseta de la curva y nunca se equivoca por mucho.
- **Los meses con datos rotos pesan más que las mejoras chicas.** Ventanas más largas ganaban en meses normales y perdían
  todo en un mes con variables rotas. Por eso el pipeline tiene controles de entrada y alerta de cambio de score.
- **El tiempo también decide.** Varias ideas que empataban (modelo fino, zLightGBM, comité) costaban 1,4 a 3,5 veces
  más y comían el margen contra los 15 minutos.
