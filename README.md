# Pipeline productivo de churn (DMEyF 2026)

Por cada archivo `input/<yyyymm>.csv` (un mes, sin clase) el pipeline escribe `output/churn_<yyyymm>.csv` con
`numero_de_cliente`, `probabilidad` y `enviar`, y regenera un reporte acumulativo en `reporte/index.html`.
Corre tres estrategias, elige una por mes y compara las tres en el reporte. Objetivo: menos de 15 minutos por mes.
Qué se probó para mejorar el modelo y qué se decidió: [EXPERIMENTOS.md](EXPERIMENTOS.md).

## Cómo funciona

```
input/202007.csv
  1 ingesta     guarda el mes en data/historia/ (parquet) y lo registra para no procesarlo dos veces
  2 chequeos    columnas faltantes, nulos, ceros, variables rotas y drift (PSI) contra 2019
  3 clase       con el mes M en el histórico ya se sabe quién de M-2 fue BAJA+2: ganancia real con rezago
  4 variables   lags y deltas (como el baseline), montos rankeados dentro del mes e historia de 6 meses
  5 reentreno   las estrategias que reentrenan suman el mes que acaba de tener clase
  6 scoring     cada estrategia predice el mes
  7 decisión    elige la campeona y escribe output/churn_202007.csv
  8 reporte     reporte/index.html
  (respaldo)    copia la salida, el reporte y la base al bucket; si falla, solo avisa
```

Cada paso se mide y queda en la tabla `tiempos`; el total del mes (`registro.segundos`) va de punta a punta, con el
reporte incluido. El reporte se genera una sola vez: el HTML de ese mes muestra el tiempo hasta la salida (pasos 1–7)
y el del reporte aparece desde la siguiente regeneración. Si recién con el reporte se pasa el límite, se agrega la
alerta y se regenera el HTML.

Todo lo calculado queda en `data/pipeline.duckdb` (registro, chequeos, alertas, clase, predicciones, métricas,
decisiones, tiempos y modelos). El reporte se arma solo desde esa base.

**Estrategias** (todas con los hiperparámetros del baseline de la cátedra; una optimización bayesiana de B y C no les
ganó, ver [EXPERIMENTOS.md](EXPERIMENTOS.md)):

| | Variables | ¿Reentrena? | Para qué |
|---|---|---|---|
| A | lags y deltas (baseline) + historia | No, 201903–201909 | control: muestra cómo se degrada un modelo fijo |
| C | lags y deltas con montos rankeados por mes + historia | No, 201903–201909 | cuánto aporta el ranking contra la inflación |
| B | lags y deltas con montos rankeados por mes + historia | Sí, últimos 6 meses con clase, todas las bajas y 10 % de CONTINUA | cuánto aporta reentrenar |

Las tres usan las mismas variables (A sin rankear los montos). A y C promedian 10 semillas. **B usa semillas
adaptables:** cada mes entrena siempre las 10 primeras de su lista y agrega las siguientes (hasta 20, siempre en el mismo
orden) mientras el mes completo vaya a terminar dentro de 14 minutos desde que se copió el archivo. Antes de cada semilla
extra calcula: tiempo transcurrido + lo que tarda una semilla + reserva para puntuar, escribir la salida y el reporte.
La reserva se mide sola con el mes anterior (puntuar se escala por cantidad de modelos); el primer mes usa 4 minutos.
Así un mes normal aprovecha el tiempo que sobra y un mes lento se queda en 10, sin pasarse del límite. El reporte
(pestaña Operación) muestra cuántas semillas usó cada mes, cuánto tardó y por qué cortó (tabla `semillas`). En el
bootstrap, sin reloj, B entrena las 10 mínimas. Todo en `config.yaml` (`semillas_min`, `objetivo_minutos`,
`reserva_inicial_minutos`). **Historia:** para las 40
variables más importantes (`variables.historia` en `config.yaml`) se agregan máximo y rango de los últimos 6 meses
(`_max6`, `_rango6`), tendencia de los últimos 4 (`_pend4`) y cambio relativo contra el mes anterior (`_relc1`); ver
[EXPERIMENTOS.md](EXPERIMENTOS.md). Si falta un mes en el histórico, los lags y la historia que caen en ese mes quedan
vacíos (no se usa el de dos meses antes como si fuera el anterior).

Todas respetan el hueco de 2 meses de la clase: para puntuar el mes m solo se entrena con meses ≤ m-2. Por eso las
congeladas terminan en 201909 (lo primero que puntúan es 201911) y, en el bootstrap, B se entrena dos veces:
con 201904–201909 antes de puntuar 201911 y con 201905–201910 antes de puntuar 201912.

**Sorteo de CONTINUA en B:** cada semilla sortea su propio subconjunto de CONTINUA (`np.random.default_rng(semilla)`,
todas las bajas siempre entran), así que los modelos del promedio ven filas distintas. El Dataset se construye una vez
con todas las filas y cada semilla usa un `subset` (el binning se calcula sobre todas las filas). Las estrategias sin
`fraccion_continua` (A y C) entrenan sobre el Dataset completo. El `meta.json` de cada versión guarda, por semilla,
`filas_por_semilla`: cantidad de filas y un hash de los índices sorteados (hashes distintos = sorteos distintos);
`filas` es el promedio entre semillas.

**Decisión:** hasta que hay ganancia real manda B; después, la de mayor ganancia real promedio en los últimos
2 meses con clase. **Corte:** se envía a la misma proporción de clientes que el baseline en 201910 (4322 envíos, 3,2 %).

**Chequeos:** detectan y avisan. Una variable faltante o rota (99 % de ceros o nulos, o un salto de más de 30 puntos
contra 2019) se anula ese mes, para que LightGBM use su camino de faltantes en vez de un cero falso. Para **puntuar**
ese mes, cada variable rota toma el valor del mismo cliente en el mes anterior (`data/variables/<tipo>_pred/`); para
**entrenar**, cuando el mes entra al reentreno, sigue vacía. La severidad depende de la importancia de la variable en
el baseline. Todos los umbrales están en `config.yaml`.

**Estabilidad del score** (tablero): PSI de las probabilidades de A y C contra las de 201911–201912; el de B, contra
su propio mes anterior, porque B cambia de modelo cada mes y contra 2019 daba falsas alarmas.

**Controles de la salida** (`src/churn/controles.py`, solo alertan: nunca cortan la corrida ni cambian la salida).
Después de escribir `output/churn_<mes>.csv` se relee el archivo y se controla:

| Control | Alerta |
|---|---|
| Filas e ids contra los clientes ingresados del mes | alta si faltan, sobran o se repiten |
| Probabilidades (la entregada y las de cada estrategia) | alta si hay vacías, fuera de [0, 1] o todas iguales |
| `enviar` | alta si no es 0/1; media si los envíos no son la proporción del corte o un no enviado tiene más probabilidad que un enviado |
| Cambio contra el mes anterior | media si el PSI del score de la misma estrategia pasa 0,10 o su media cambia más de 50 %, o si menos del 30 % de los contactados ya se había contactado el mes anterior |
| Tiempo | media si antes del reporte ya se usó más del 80 % del límite |

Umbrales calibrados con 2019 y sin etiquetas (201911 contra 201912 del bootstrap: PSI 0,002–0,021, media ±8–13 %,
62 % de contactados repetidos). Se pueden pisar con una sección `controles:` en `config.yaml`
(`psi_score`, `media_score`, `repiten_min`, `tiempo_aviso`). Si un control falla, queda una alerta baja y la corrida sigue.

## Instalación (una vez por máquina)

**Disco:** la imagen de la cátedra ocupa unos 62 GB del disco de arranque. Crear la VM con un disco de **150 GB o más**
y verificar con `df -h ~` que queden al menos 10 GB libres antes del bootstrap.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
git clone https://github.com/mariofreites/dmeyf-pipeline-churn.git ~/dmeyf-pipeline-churn
cd ~/dmeyf-pipeline-churn
uv sync
uv run churn bootstrap        # baja el dataset si no está en ~/datasets, carga 2019, entrena A, B y C (~2,5-3,5 h: 10 semillas cada una)
```

## Operación

```bash
cd ~/dmeyf-pipeline-churn
uv run churn watch            # deja mirando input/ cada 10 segundos (o `uv run churn run` para una sola pasada)
cp ~/202007.csv input/        # en otra terminal: el pipeline lo detecta y arranca
uv run churn serve               # imprime la dirección del reporte: http://<IP externa>:8080
```

### Ver el reporte

En la imagen de la cátedra el puerto 80 está ocupado, por eso se usa el 8080. Hay que abrirlo en el firewall
**una sola vez por proyecto de GCP** (desde Cloud Shell o cualquier máquina con `gcloud`):

```bash
gcloud compute firewall-rules create churn-reporte --allow tcp:8080 --source-ranges 0.0.0.0/0
```

O desde la consola: VPC network → Firewall → Create firewall rule, con "Targets: All instances in the network",
"Source IPv4 ranges: 0.0.0.0/0" y "TCP: 8080". El reporte no tiene datos de clientes, solo métricas.
Sin firewall: en la ventana SSH, "Download file" de `~/dmeyf-pipeline-churn/reporte/index.html` y abrirlo
con doble clic (es un solo archivo que funciona sin internet).
- Un archivo ya procesado se saltea. Para reprocesar desde un mes: `uv run churn reset --desde 202007`.
- Para empezar de cero: `uv run churn reset --todo` y de nuevo `bootstrap`.
- Si una corrida se corta a la mitad (Ctrl+C, VM apagada), el lock `data/.lock` se libera solo en la próxima
  corrida y el mes cortado se vuelve a procesar entero.

### Archivos raros en input/

| Qué llega | Qué hace el pipeline |
|---|---|
| Un mes ya procesado | Lo saltea (para reprocesar: `reset --desde <mes>`) |
| Un mes anterior al último procesado | Lo saltea y explica cómo incorporarlo (`reset --desde <mes>` y volver a copiar los siguientes) |
| Un mes salteado (llega 202009 sin 202008) | Lo procesa, con alerta alta: lo que cae en el mes faltante (lag1 de 202009, lag2 de 202010) queda vacío |
| Nombre que no es `<yyyymm>.csv` (`churn_202007.csv`, `202013.csv`) | Lo ignora y lo avisa |
| Un archivo que se está copiando (`watch`) | Espera a que no cambie por 5 segundos |
| Separado por `;` o tabs | Detecta el separador y lo procesa, con alerta |
| Columnas faltantes, sobrantes o en otro orden | Procesa: faltantes quedan nulas (alerta), sobrantes se ignoran |
| `numero_de_cliente` repetido o no numérico | Deja la primera fila / descarta la fila, con alerta |
| Vacío, solo encabezado, sin encabezado o sin `numero_de_cliente` | Falla con un mensaje claro, sin salida a medias. Se arregla el archivo y se reintenta |

Si un mes falla, `watch` no lo reintenta en loop: espera a que se reemplace el archivo (o a `uv run churn run`).
Todo esto está cubierto por pruebas automáticas (ver [Pruebas](#pruebas)).

## Día de clase (10/12)

Guía para que cualquiera del grupo opere. La VM oficial es `desktop-jr`, que ya tiene procesados 202001–202006.

**El día anterior (10 minutos)**

```bash
cd ~/dmeyf-pipeline-churn
git checkout main && git pull && uv sync
mountpoint ~/buckets/b1 || (mkdir -p ~/buckets/b1 && gcsfuse --implicit-dirs <nombre-del-bucket> ~/buckets/b1)   # respaldo
df -h ~                                        # que queden más de 10 GB libres
ls output/                                     # churn_202001.csv ... churn_202006.csv
CHURN_SNAPSHOTS=~/snapshots uv run churn snapshot guardar --nombre post_202006   # copia para volver atrás
```

**En clase**

1. Prender la VM y abrir SSH. Dejar el pipeline mirando `input/` dentro de tmux, así no se corta si se cierra la ventana:
   ```bash
   tmux new -s churn
   cd ~/dmeyf-pipeline-churn && uv run churn watch
   ```
   Ctrl+b, después c, abre otra pestaña de tmux. Ahí: `cd ~/dmeyf-pipeline-churn && uv run churn serve` (reporte).
   Ctrl+b, después d, sale sin cortar nada; `tmux attach -t churn` vuelve.
2. Subir el archivo de la cátedra (en la ventana SSH: "Upload file", queda en `~`) y copiarlo **de a uno**:
   `cp ~/202007.csv ~/dmeyf-pipeline-churn/input/`
3. En la pestaña de `watch` aparece `=== 202007 ===` y, unos 5 a 10 minutos después, `=== 202007 listo en X min ===`.
4. Mirar `output/churn_202007.csv` y el tablero de arriba del reporte: estado del mes (semáforo), qué pasó y estrategia entregada.
5. Recién entonces copiar el mes siguiente.

**Tiempos de referencia** (desktop-jr, 8 vCPU, todos los clientes): con B en 10 semillas fijas cada mes tardaba
10,1 a 10,3 min. Con semillas adaptables, B suma semillas hasta que el mes vaya a terminar en unos 14 minutos desde la
copia del archivo, así que **lo esperable es ~13-14 min por mes**: no es una señal de problema. Límite: 15 min. Si un
mes viene lento, B se queda en 10 semillas. Cuántas usó y por qué cortó: reporte, pestaña Operación. Después de cada
mes el log dice `respaldo en ...` (o un AVISO si el bucket no está montado: el mes igual queda bien).

**Si algo sale mal**

| Qué pasa | Qué hacer |
|---|---|
| El mes falla (mensaje `ERROR`) | Leer el mensaje (también queda como alerta en el reporte), corregir o volver a copiar el archivo: `watch` lo reintenta solo |
| Se cortó la VM o la conexión a mitad de un mes | Prender, `tmux attach -t churn` o volver a lanzar `watch`: el lock se libera solo y el mes cortado se procesa de nuevo |
| Se copió un mes equivocado o hay que rehacerlo | `uv run churn reset --desde 202008` y volver a copiar desde ese mes |
| Quedó todo inconsistente | `CHURN_SNAPSHOTS=~/snapshots uv run churn snapshot restaurar post_202006 --forzar` y volver a copiar 202007 en adelante |
| El reporte no carga en el navegador | Bajar `reporte/index.html` con "Download file" y abrirlo con doble clic |

Qué hace el pipeline con archivos mal formados está en [Archivos raros en input/](#archivos-raros-en-input).

## Snapshot

Para no repetir el bootstrap (2,5–3 h) en cada VM, una persona lo corre y guarda una copia de `data/` y `modelos/`
en el bucket. Las demás VMs la restauran en pocos minutos.

```bash
uv run churn snapshot guardar                  # nombre por defecto: AAAAMMDD_HHMM_<commit>_m<muestra>
uv run churn snapshot guardar --nombre post_bootstrap
uv run churn snapshot listar                   # snapshots disponibles, con commit, muestra y meses procesados
uv run churn snapshot restaurar post_bootstrap # en una VM sin pipeline (--forzar reemplaza data/ y modelos/,
                                               # salvo data/meses_prueba/)
```

- La carpeta del bucket está en `config.yaml` (`snapshot.carpeta`); en una VM sin bucket, anteponer
  `CHURN_SNAPSHOTS=~/snapshots` (carpeta local). Para pruebas, usar otra carpeta en la
  `config.yaml` de la carpeta de prueba, nunca la oficial.
- `restaurar` deja creadas `input/`, `output/` y `reporte/` (en un clon nuevo no existen), así que se puede
  seguir directo con `uv run churn watch`.
- `guardar` no corre si hay una corrida en curso (`data/.lock`), y bloquea el pipeline mientras arma la copia.
  No incluye `data/meses_prueba/` ni los temporales.
- Al lado de cada `.tar` queda un `.json` con el commit, el sha256 de `config.yaml`, la muestra y los meses procesados.
  `restaurar` avisa si la `config.yaml` actual es distinta: si cambiaron estrategias o hiperparámetros, hay que
  regenerar el snapshot.
- **Solo una VM corre el pipeline con estado a la vez.** El bucket guarda copias, no la base viva: DuckDB admite un
  solo escritor y el bucket montado no soporta bien escrituras parciales. Si otra VM sigue la operación, la que
  terminó guarda un snapshot y la otra lo restaura con `--forzar`.

## Respaldo en el bucket

Después de cada mes, el pipeline copia a `~/buckets/b1/pipeline/respaldo/` (`respaldo.carpeta` en `config.yaml`):
`output/churn_<mes>.csv`, `reporte/index.html` y `data/pipeline.duckdb`, más `ULTIMO.txt` con el último mes respaldado.
Cada `churn snapshot guardar` también copia el snapshot a `respaldo/snapshots/`. Si el bucket no está montado en
`~/buckets/b1` o la copia falla, el mes **no** falla: queda un aviso en el log y una alerta baja en el reporte.

Montar el bucket en una VM que no lo tiene (por ejemplo `desktop-jr`), una vez por arranque:
```bash
mkdir -p ~/buckets/b1 && gcsfuse --implicit-dirs <nombre-del-bucket> ~/buckets/b1
```

**Restaurar en otra VM** (si se pierde la que estaba corriendo):
1. Crear la VM, montar el bucket, clonar el repo y `uv sync` (ver Instalación).
2. Traer el último snapshot del respaldo:
   ```bash
   CHURN_SNAPSHOTS=~/buckets/b1/pipeline/respaldo/snapshots uv run churn snapshot listar
   CHURN_SNAPSHOTS=~/buckets/b1/pipeline/respaldo/snapshots uv run churn snapshot restaurar <nombre>
   ```
3. Traer las salidas ya entregadas y regenerar el reporte:
   `cp ~/buckets/b1/pipeline/respaldo/output/*.csv output/ && uv run churn report`
4. Si hay meses procesados después del snapshot (mirar `ULTIMO.txt`), volver a copiarlos de a uno en `input/`: el
   pipeline los procesa de nuevo y da la misma salida.

Solo para ver lo entregado no hace falta restaurar: `respaldo/output/` y `respaldo/reporte/index.html` ya están en el
bucket.

## Laboratorio

Sirve para probar mejoras del modelo (ventana, positivos, undersampling, semillas, tipo de variables, cortes) **sin usar
etiquetas de 2020**, con el mismo código de entrenamiento que el pipeline (`entrenar_modelos` en `estrategias.py`).
Hace falta un bootstrap hecho (o un snapshot restaurado): usa `data/variables/`, la tabla `clase` y la proporción de envíos del bootstrap (`meta`), y no toca el resto
(abre `data/pipeline.duckdb` solo para leer y escribe en `data/lab.duckdb`).

```bash
uv run churn lab experimentos/baseline_fiel.yaml               # todos los experimentos del archivo
uv run churn lab experimentos/ventanas.yaml --solo ventana_3   # uno solo
```

**Regla que no se puede romper: el laboratorio solo usa meses ≤ 201910.** Es el último mes con clase completa usando
solo 2019 (la clase de 201911 y 201912 necesita ver 202001). Si un experimento pide un mes posterior, corta con un error.
Además, para puntuar un mes `t` solo se entrena con meses ≤ `t-2` (hueco de 2 meses de la clase) y ≥ 201903, así que las
ventanas son de a lo sumo 6 meses (no se pueden probar 9 ni 12).

**Cómo se evalúa** (por defecto los meses 201906 a 201910): para cada mes `t` se entrena con los últimos `ventana_meses`
meses etiquetados ≤ `t-2` (o con `meses_train` fijos), se puntúa `t` y se mide la ganancia con dos cortes:
- **fijo:** la misma proporción de envíos del pipeline (3,2 %);
- **curva:** lo que maximiza la curva de ganancia suavizada (media móvil de 501) en el mes `t-2`, calculada con las
  predicciones del modelo que se entrenó para puntuar `t-2` (meses ≤ `t-4`), no con el modelo de `t`: ese modelo ya vio
  `t-2` al entrenar y su curva ahí sería optimista. Se aplica como proporción de clientes (`curva_envios: fraccion`) o
  como cantidad absoluta (`absoluto`, como hace el baseline). Queda vacío si ese modelo no existe: en los primeros meses (`t-4` < 201903) o, con `meses_train`
  fijos, si esos meses llegan más allá de `t-4`.

La predicción del `ensamble` es el promedio de las probabilidades de las semillas.

**Experimentos** (`experimentos/*.yaml`, uno o varios por archivo, también vale `experimentos: [...]`). Campos:

| Campo | Qué es | Por defecto |
|---|---|---|
| `nombre` | identifica el experimento (`--solo`) | obligatorio |
| `descripcion` | texto libre (no se guarda ni entra en el hash) | |
| `tipo` | variables `crudo` o `rank` | `crudo` |
| `positivos` | clases positivas al entrenar (la ganancia siempre se mide sobre BAJA+2) | los de `config.yaml` |
| `ventana_meses` o `meses_train` | últimos N meses etiquetados (1 a 6), o meses fijos (uno de los dos) | obligatorio |
| `fraccion_continua` | undersampling de CONTINUA, con un sorteo distinto por semilla | sin undersampling |
| `semillas` | lista de semillas | `[101737]` |
| `hiperparametros` | pisan a los de `config.yaml` | los globales |
| `iteraciones` | | las de `config.yaml` |
| `escalar_min_data` | escalar `min_data_in_leaf` con las filas de entrenamiento | `true` |
| `meses_evaluacion` | meses a puntuar (≤ 201910) | 201906 a 201910 |
| `curva_envios` | `fraccion` o `absoluto` | `fraccion` |

**Resultados.** `data/lab.duckdb`, tabla `experimentos`: una fila por experimento, mes y semilla (y una `ensamble`) con
el hash de la configuración, el commit, la muestra, las filas y los meses de entrenamiento, la ganancia con el corte fijo
y con el de la curva (y sus envíos), la ganancia óptima y sus envíos, el AUC y los segundos (en una semilla suelta son
el promedio del total). Volver a correr un experimento con la misma configuración y la misma muestra reemplaza sus filas. Ojo: el hash no
incluye los `hiperparametros` globales ni `filas_baseline` de `config.yaml`; si se cambian, conviene cambiar el `nombre`.
`lab/resultados.csv` resume cada experimento: media (del ensamble y de las semillas sueltas), desvío entre meses y desvío
entre semillas, para cada corte. Ganancias en millones. **Decidir siempre por la media de varios meses y semillas, nunca
por un mes**: el ruido entre semillas es de unos ±3 M. Con `CHURN_MUESTRA` las ganancias escalan con la muestra, pero el **corte de la curva no es comparable**: la media
móvil sigue siendo de 501 posiciones y, con el 5 %, es más ancha que el corte (unos 220 envíos), así que lo corre hacia
arriba. Usar la muestra solo para probar que corre; los números, con el 100 %.

`baseline_fiel` replica el baseline de la cátedra (entrena 201903–201906, evalúa 201910 con el corte elegido en 201908,
10 semillas). Con el 100 % de los clientes se espera que `media_semillas_curva` quede cerca de **278,9 M** (±2,9 M); si difiere mucho,
revisar primero que el pipeline anula variables rotas de 201905 y 201910 y que los lags salen de los 3 últimos archivos.

## Prueba completa 202001–202006

```bash
uv run churn simular 202001 202006    # exporta esos meses del dataset (sin clase) y los copia de a uno en input/
```

Prueba rápida con el 5 % de los clientes (unos minutos en total): anteponer `CHURN_MUESTRA=0.05` a `bootstrap` y a
`simular`, en una carpeta separada (cambia los datos guardados).

## Pruebas

`tests/` corre el pipeline de verdad con cada archivo raro de la tabla de arriba, sobre copias descartables de un
pipeline con el 5 % de los clientes (no toca el de producción). Preparar la base una vez y correr:

```bash
mkdir ~/prueba_base && cp config.yaml ~/prueba_base/
CHURN_HOME=~/prueba_base CHURN_MUESTRA=0.05 uv run churn bootstrap
CHURN_HOME=~/prueba_base CHURN_MUESTRA=0.05 uv run churn exportar 202001 202002
CHURN_PRUEBA_BASE=~/prueba_base uv run pytest -v      # unos minutos
```

Correrlas antes de mergear un cambio al pipeline.

## Estructura

```
config.yaml            todo lo configurable: meses, ganancia, corte, hiperparámetros, estrategias, umbrales
src/churn/cli.py       el comando `churn`
src/churn/pipeline.py  bootstrap, los 8 pasos y el orquestador
src/churn/datos.py     histórico y clase rezagada (DuckDB); variables: lags, ranking e historia (numpy)
src/churn/chequeos.py  calidad de datos y drift
src/churn/estrategias.py  entrenar y predecir (agregar una estrategia = sumarla en config.yaml)
src/churn/ganancia.py  ganancia, corte y métricas
src/churn/lab.py       laboratorio walk-forward con 2019 (`churn lab`)
src/churn/reporte.py   reporte HTML: tablero con desplegable de mes arriba, detalle en pestañas abajo
src/churn/respaldo.py  copia al bucket después de cada mes y de cada snapshot (si falla, solo avisa)
tests/                 pruebas con archivos raros en input/ y reglas del laboratorio (test_lab.py, sin datos)
experimentos/          experimentos del laboratorio (uno o varios por archivo YAML) y optimización bayesiana (optuna/)
```
