# Optimización bayesiana de B y C (Optuna)

`optimizar.py` busca los hiperparámetros de LightGBM de **una** estrategia (B o C) con Optuna, usando solo 2019.
A queda con los HP del baseline como control. Se corre una VM por estrategia, en paralelo.

## Qué mide cada prueba

- **B** (reentreno mensual): para cada mes t de 201906 a 201910 entrena con los últimos 6 meses etiquetados hasta
  t-2, todas las bajas + 10 % de CONTINUA, variables rankeadas. Es lo que hace el pipeline cada mes.
- **C** (congelada): entrena una sola vez con 201903-201904 completos y puntúa 201906-201910 sin reentrenar, como C
  puntúa 2020 con un modelo fijo.
- Meses de validación 201906-201910: los mismos de todo el walk forward (EXPERIMENTOS.md). 201910 es el último mes
  con clase sin mirar 2020 y desde 201906 hay al menos 2 meses para entrenar.
- Objetivo: ganancia media de la curva entre el 2,8 % y el 3,6 % de los clientes (el pipeline corta en 3,2 %),
  promediada en los 5 meses. Es casi lo mismo que el corte fijo, con menos ruido.
- Busca `num_leaves`, `learning_rate`, `min_data_in_leaf` (en la escala del baseline, como en config.yaml),
  `feature_fraction`, `bagging_fraction` e `iteraciones`. La prueba 0 es siempre el baseline.
- Tiempo: se descarta toda configuración que tarde más de 1,5 veces el baseline en B (para seguir dentro de los 15
  minutos por mes) o 2 veces en C (para que el bootstrap no se dispare).
- Al final las 3 mejores y el baseline se repiten con 5 semillas distintas (verificación). La ganadora tiene que
  ganarle al baseline con t >= 2 y en al menos 3 de 5 meses. Si no, el JSON dice que se siga con el baseline.

## Cuánto tarda

Medido con todos los clientes en 4 CPU: preparar los datos 5 minutos; una prueba con los HP del baseline tarda
3,2 min en B y 2,5 min en C (pico de ~9 GB de RAM). En una VM de 8 vCPU se espera ~2 min en B y ~1,5 min en C
por prueba (las podadas, menos). Lanzando a las 20:30 con límite 07:00 entran unas 200-250 pruebas de B y
250-300 de C, más la verificación (~50 min en B, ~40 en C, ya descontada de la hora límite).

## Paso a paso (una VM para B y otra para C)

1. **Crear la VM.** En Compute Engine > Instance templates, usar la template `to-064ram-08vcpu` (o una con más
   vCPU y al menos 32 GB de RAM). Cambiar el **disco de arranque a 150 GB** (la imagen deja solo ~5 GB libres).
   Nombres sugeridos: `hp-b` y `hp-c`. Al entrar, chequear que el bucket esté montado: `ls ~/buckets/b1`.

2. **Clonar el repo** (lo mismo en las dos):
   ```bash
   git clone https://github.com/mariofreites/dmeyf-pipeline-churn ~/dmeyf-pipeline-churn
   cd ~/dmeyf-pipeline-churn
   which uv || (curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc)
   ```

3. **Lanzar en tmux.** El script prepara solo los datos de 2019 (baja el dataset si no está en `~/datasets`,
   ~6 minutos) y después busca hasta la hora límite. En la VM de B:
   ```bash
   tmux new -s hp
   cd ~/dmeyf-pipeline-churn
   uv run --with optuna python experimentos/optuna/optimizar.py --estrategia B --hasta 2026-12-09T07:00-03:00 --apagar
   ```
   En la de C, lo mismo con `--estrategia C`. Salir de tmux sin cortarlo: `Ctrl+b` y después `d`.
   `--hasta` es la hora a la que tiene que estar todo listo (incluye la verificación final). `--apagar` apaga
   (borra) la VM cuando terminó y ya copió todo al bucket; sacarlo si se la quiere conservar.

4. **Ver el avance**, desde la misma VM:
   ```bash
   tmux attach -t hp                     # ver la salida en vivo (salir con Ctrl+b d)
   cd ~/dmeyf-pipeline-churn && uv run --with optuna python experimentos/optuna/optimizar.py --estrategia B --estado
   ```
   `--estado` muestra cuántas pruebas van, el baseline, las 5 mejores y los minutos por prueba.

5. **Si la spot se corta**, volver a lanzar el mismo comando del paso 3:
   - VM detenida: iniciarla, `tmux new -s hp` y el mismo comando. Repite la prueba que quedó a medias.
   - VM borrada: crear otra (pasos 1 y 2) y el mismo comando. Vuelve a preparar los datos (~6 min) y retoma desde
     el bucket. Se pierde como mucho la prueba que estaba corriendo.

6. **Resultados**, en `~/buckets/b1/exp/optuna_B/` (y `optuna_C/`):
   - `config_B.yaml`: lo que hay que pegar dentro de `estrategias.B` en config.yaml (`hiperparametros` e `iteraciones`).
   - `mejores_hp_B.json`: los HP, la recomendación y la comparación contra el baseline.
   - `verificacion_resumen.csv`: las candidatas y el baseline con 5 semillas (ganancia, AUC, tiempo, t, meses que gana).
   - `pruebas.csv`: todas las pruebas; `optuna.journal`: el estado de Optuna; `corrida.log`; `LISTO.txt` al terminar.

## Prueba rápida

Con 5 % de los clientes y pocas pruebas (unos 5 minutos, no necesita bucket):
```bash
CHURN_MUESTRA=0.05 uv run --with optuna python experimentos/optuna/optimizar.py --estrategia B --horas 0.3 \
    --max-pruebas 8 --top 1 --bucket /tmp/optuna_B --local /tmp/optuna_B_local
```
Ojo: arma `data/` con la muestra. Antes de la corrida real, borrar `data/` (`rm -rf data`).
