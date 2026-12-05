# Pipeline productivo de churn (DMEyF 2026)

Por cada archivo `input/<yyyymm>.csv` (un mes, sin clase) el pipeline escribe `output/churn_<yyyymm>.csv` con
`numero_de_cliente`, `probabilidad` y `enviar`, y regenera un reporte acumulativo en `reporte/index.html`.
Corre tres estrategias, elige una por mes y compara las tres en el reporte. Objetivo: menos de 15 minutos por mes.

## Cómo funciona

```
input/202007.csv
  1 ingesta     guarda el mes en data/historia/ (parquet) y lo registra para no procesarlo dos veces
  2 chequeos    columnas faltantes, nulos, ceros, variables rotas y drift (PSI) contra 2019
  3 clase       con el mes M en el histórico ya se sabe quién de M-2 fue BAJA+2: ganancia real con rezago
  4 variables   lags y deltas (como el baseline) y, aparte, montos rankeados dentro del mes
  5 reentreno   las estrategias que reentrenan suman el mes que acaba de tener clase
  6 scoring     cada estrategia predice el mes
  7 decisión    elige la campeona y escribe output/churn_202007.csv
  8 reporte     reporte/index.html
```

Todo lo calculado queda en `data/pipeline.duckdb` (registro, chequeos, alertas, clase, predicciones, métricas,
decisiones, tiempos y modelos). El reporte se arma solo desde esa base.

**Estrategias** (todas con los hiperparámetros del baseline de la cátedra, sin Optuna en el MVP):

| | Variables | ¿Reentrena? | Para qué |
|---|---|---|---|
| A | lags y deltas (baseline tal cual) | No, 201903–201909 | control: muestra cómo se degrada un modelo fijo |
| C | lags y deltas con montos rankeados por mes | No, 201903–201909 | cuánto aporta el ranking contra la inflación |
| B | lags y deltas con montos rankeados por mes | Sí, últimos 6 meses con clase, todas las bajas y 10 % de CONTINUA | cuánto aporta reentrenar |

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
contra 2019) se anula ese mes, para que LightGBM use su camino de faltantes en vez de un cero falso. La severidad
depende de la importancia de la variable en el baseline. Todos los umbrales están en `config.yaml`.

## Instalación (una vez por máquina)

**Disco:** la imagen de la cátedra ocupa unos 62 GB del disco de arranque. Crear la VM con un disco de **150 GB o más**
y verificar con `df -h ~` que queden al menos 10 GB libres antes del bootstrap.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
git clone https://github.com/mariofreites/dmeyf-pipeline-churn.git ~/dmeyf-pipeline-churn
cd ~/dmeyf-pipeline-churn
uv sync
uv run churn bootstrap        # baja el dataset si no está en ~/datasets, carga 2019, entrena A, B y C (~30-60 min)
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
| Un mes salteado (llega 202009 sin 202008) | Lo procesa, con alerta alta: los lags quedan incompletos |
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
3. En la pestaña de `watch` aparece `=== 202007 ===` y, unos 5 minutos después, `=== 202007 listo en X min ===`.
4. Mirar `output/churn_202007.csv` y el reporte (pestaña Resumen: alertas del mes y campeona elegida).
5. Recién entonces copiar el mes siguiente.

**Tiempos de referencia** (desktop-jr, 8 vCPU, todos los clientes, 4/12): 202001 5,4 min · 202002 4,7 · 202003 6,8 ·
202004 5,0 · 202005 5,2 · 202006 5,2. Límite: 15 min.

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

Para no repetir el bootstrap (30–60 min) en cada VM, una persona lo corre y guarda una copia de `data/` y `modelos/`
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
- `guardar` no corre si hay una corrida en curso (`data/.lock`), y bloquea el pipeline mientras arma la copia.
  No incluye `data/meses_prueba/` ni los temporales.
- Al lado de cada `.tar` queda un `.json` con el commit, el sha256 de `config.yaml`, la muestra y los meses procesados.
  `restaurar` avisa si la `config.yaml` actual es distinta: si cambiaron estrategias o hiperparámetros, hay que
  regenerar el snapshot.
- **Solo una VM corre el pipeline con estado a la vez.** El bucket guarda copias, no la base viva: DuckDB admite un
  solo escritor y el bucket montado no soporta bien escrituras parciales. Si otra VM sigue la operación, la que
  terminó guarda un snapshot y la otra lo restaura con `--forzar`.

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
src/churn/datos.py     histórico, clase rezagada y variables (DuckDB)
src/churn/chequeos.py  calidad de datos y drift
src/churn/estrategias.py  entrenar y predecir (agregar una estrategia = sumarla en config.yaml)
src/churn/ganancia.py  ganancia, corte y métricas
src/churn/reporte.py   reporte HTML
tests/                 pruebas con archivos raros en input/
```
