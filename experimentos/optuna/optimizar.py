"""Optimización bayesiana (Optuna) de los hiperparámetros de LightGBM para la estrategia B o la C, solo con 2019.

    uv run --with optuna python experimentos/optuna/optimizar.py --estrategia B --hasta 2026-12-09T07:00-03:00
    uv run --with optuna python experimentos/optuna/optimizar.py --estrategia B --estado     # cómo va

Cada prueba replica la estrategia tal como corre en el pipeline (mismo código: churn.lab.Datos y
churn.estrategias.entrenar_modelos) y mide la ganancia fuera de muestra en 201906-201910:

  B (reentreno mensual): para puntuar cada mes t entrena con los últimos 6 meses etiquetados hasta t-2 (desde 201903),
    todas las bajas + 10 % de CONTINUA (fraccion_continua de config.yaml), variables rankeadas.
  C (congelada): entrena UNA vez con 201903-201904 completos (sin undersampling, variables rankeadas) y puntúa
    201906-201910 sin reentrenar, como C puntúa 2020 con un modelo fijo.

Por qué 201906-201910: es la regla de siempre del walk forward de 2019 (EXPERIMENTOS.md). 201910 es el último mes con
clase completa sin mirar 2020 y desde 201906 ya hay al menos 2 meses etiquetados para entrenar (201903-201904).
Así los HP se comparan en los mismos meses que el resto de las pruebas.

Objetivo: promedio, en los 5 meses, de la ganancia media de la curva entre el 2,8 % y el 3,6 % de los clientes
(el pipeline corta en 3,2 %). Promediar la meseta alrededor del corte da casi lo mismo que el corte fijo pero con
menos ruido. También se guardan la ganancia al 3,2 % y el AUC de cada mes.

Tiempo: la prueba 0 es siempre el baseline (HP actuales de config.yaml). Una configuración que tarde más de
--max-tiempo veces lo que tarda el baseline se descarta (restricción de Optuna y poda temprana), para que B siga
entrando en los 15 minutos por mes y el bootstrap de C no se dispare.

Al terminar (por --hasta o --max-pruebas), las mejores --top configuraciones y el baseline se vuelven a correr con
5 semillas distintas de la usada en la búsqueda (verificación, sin sesgo de selección) y se escribe
mejores_hp_<E>.json + config_<E>.yaml con lo que habría que pegar en config.yaml.

Todo es reanudable: el estado de Optuna (journal) y los resultados van a --bucket después de cada prueba. Si la spot
se corta, se vuelve a lanzar el mismo comando y sigue desde donde quedó.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("CHURN_HOME", str(RAIZ_REPO))
sys.path.insert(0, str(RAIZ_REPO / "src"))

import optuna  # noqa: E402
from optuna.storages import JournalStorage  # noqa: E402
from optuna.storages.journal import JournalFileBackend  # noqa: E402
from optuna.trial import TrialState  # noqa: E402

from churn import ganancia  # noqa: E402
from churn.config import CFG, MUESTRA, NUM_THREADS, P, rango, sumar  # noqa: E402

MESES_EVAL = rango(201906, 201910)
MES_MIN_TRAIN = 201903
TRAIN_C = [201903, 201904]
BANDA = (0.028, 0.036)          # meseta alrededor del corte del pipeline (3,2 %)
SEMILLA_BUSQUEDA = 101737       # la primera de config.yaml
SEMILLAS_VERIF = CFG["estrategias"]["B"]["semillas"][1:6]   # otras 5, distintas de la de búsqueda
HP_NOMBRES = ["num_leaves", "learning_rate", "min_data_in_leaf", "feature_fraction", "bagging_fraction"]
LOG = None


def log(msg):
    linea = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(linea, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(linea + "\n")


# ---------------------------------------------------------------------------------------------
# Datos: lo mismo que los pasos 1, 2, 3 y 5 del bootstrap, sin entrenar ni puntuar (unos 15 minutos)
# ---------------------------------------------------------------------------------------------
def preparar_datos():
    import duckdb  # noqa: F401
    from churn import chequeos, datos
    from churn.db import conectar, get_meta, set_meta
    from churn.pipeline import dataset
    from churn.config import filtro_muestra

    if P.db.exists():
        con = duckdb.connect(str(P.db), read_only=True)
        listo = con.execute("SELECT count(*) FROM meta WHERE clave = 'fraccion_envios'").fetchone()[0]
        muestra = get_meta(con, "muestra")
        con.close()
        if muestra is not None and float(muestra) != MUESTRA:
            raise SystemExit(f"{P.data} está armado con muestra {muestra} y esta corrida usa {MUESTRA}. "
                             f"Borrar data/ (rm -rf {P.data}) y volver a lanzar.")
        faltan = [m for m in rango(MES_MIN_TRAIN, 201910) if not (P.variables / "rank" / f"{m}.parquet").exists()]
        if listo and not faltan:
            log(f"Datos ya preparados en {P.data}")
            return
        raise SystemExit(f"{P.data} quedó a medio preparar. Borrar data/ (rm -rf {P.data}) y volver a lanzar.")
    P.crear()
    con = conectar()
    set_meta(con, "muestra", MUESTRA)
    desde, hasta = CFG["datos"]["meses_bootstrap"]
    log(f"Preparando datos {desde}-{hasta} (muestra {MUESTRA:.0%}): carga")
    con.execute(f"""CREATE TEMP TABLE crudo AS SELECT * FROM read_csv('{dataset().as_posix()}', sample_size = -1)
                    WHERE foto_mes BETWEEN {desde} AND {hasta} AND {filtro_muestra()}""")
    columnas = [r[0] for r in con.execute("DESCRIBE crudo").fetchall() if r[0] not in ("numero_de_cliente", "foto_mes")]
    P.esquema.write_text(json.dumps(columnas))
    for m in rango(desde, hasta):
        con.execute(f"COPY (SELECT * FROM crudo WHERE foto_mes = {m} ORDER BY numero_de_cliente) "
                    f"TO '{datos.archivo_historia(m).as_posix()}' (FORMAT parquet)")
        n = con.execute(f"SELECT count(*) FROM crudo WHERE foto_mes = {m}").fetchone()[0]
        con.execute("INSERT INTO registro VALUES (?, 'bootstrap', ?, now(), now(), 'bootstrap', 0)", [m, n])
    con.execute("DROP TABLE crudo")
    log("Preparando datos: referencia, chequeos (anula las variables rotas de 201905 y 201910) y clase")
    chequeos.armar_referencia(con)
    for m in rango(desde, hasta):
        chequeos.chequear_mes(con, m)
    datos.actualizar_clase(con)
    log("Preparando datos: variables (lags, deltas, ranking e historia)")
    datos.calcular_variables(con, rango(sumar(desde, 2), hasta))
    n_base = con.execute(f"SELECT count(*) FROM read_parquet('{datos.archivo_historia(CFG['corte']['mes_baseline']).as_posix()}')").fetchone()[0]
    fraccion = CFG["corte"]["envios_baseline"] / (n_base / MUESTRA) if MUESTRA < 1 else CFG["corte"]["envios_baseline"] / n_base
    set_meta(con, "fraccion_envios", fraccion)
    con.close()
    log(f"Datos listos (corte del pipeline: {fraccion:.2%} de los clientes)")


# ---------------------------------------------------------------------------------------------
# Evaluación de una configuración de HP (misma lógica que el pipeline)
# ---------------------------------------------------------------------------------------------
class Evaluador:
    def __init__(self, estrategia):
        from churn.lab import Datos
        self.e = estrategia
        self.cfg_e = CFG["estrategias"][estrategia]
        self.positivos = CFG["modelo"]["positivos"]
        self.datos = Datos()
        self.datos.usar_tipo("rank" if self.cfg_e.get("ranking") else "crudo")
        self.fraccion = self.datos.fraccion_fija

    def precargar(self):
        """Carga las matrices y arma los Dataset de entrenamiento antes de la primera prueba, para que el tiempo
        medido de cada prueba (y la comparación con el baseline) sea solo entrenar y predecir."""
        t0 = time.perf_counter()
        for t in MESES_EVAL:
            self.datos.matriz(t)
            self.datos.dataset(self.meses_train(t), self.positivos)
        log(f"Datos en memoria en {time.perf_counter() - t0:.0f} s")

    def meses_train(self, t):
        if self.e == "B":
            return rango(MES_MIN_TRAIN, sumar(t, -2))[-self.cfg_e["ventana_meses"]:]
        return TRAIN_C

    def entrenar(self, meses, hp, iteraciones, semillas):
        from churn.estrategias import entrenar_modelos
        dtrain, clase = self.datos.dataset(meses, self.positivos)
        y = np.isin(clase, self.positivos)
        cfg = {"semillas": semillas, "iteraciones": int(iteraciones),
               "hiperparametros": {**CFG["modelo"]["hiperparametros"], **hp},
               "escalar_min_data": True, "fraccion_continua": self.cfg_e.get("fraccion_continua")}
        boosters, _, _ = entrenar_modelos(None, y, clase, cfg, dtrain=dtrain)
        return boosters

    def medir(self, t, prob):
        _, _, _, clase = self.datos.matriz(t)
        baja2 = clase == "BAJA+2"
        c = ganancia.curva(baja2, prob)
        n = len(clase)
        k_fijo = round(self.fraccion * n)
        k0, k1 = (max(1, round(f / 0.032 * self.fraccion * n)) for f in BANDA)
        return {"banda": float(c[k0 - 1:k1].mean()), "fija": float(c[k_fijo - 1]),
                "optima": float(c.max()), "auc": ganancia.auc(np.isin(clase, self.positivos), prob)}

    def evaluar(self, hp, iteraciones, semillas, al_terminar_mes=None):
        """Devuelve una fila por (mes, semilla) con banda, fija, óptima, AUC y segundos (entrenar + predecir)."""
        filas = []
        congelado = None
        for i, t in enumerate(MESES_EVAL):
            t0 = time.perf_counter()
            if self.e == "B":
                boosters = self.entrenar(self.meses_train(t), hp, iteraciones, semillas)
            else:
                if congelado is None:
                    congelado = self.entrenar(TRAIN_C, hp, iteraciones, semillas)
                boosters = congelado
            _, X, _, _ = self.datos.matriz(t)
            for s, b in boosters.items():
                prob = b.predict(X, num_threads=NUM_THREADS)
                filas.append({"mes": t, "semilla": s, **self.medir(t, prob)})
            seg = time.perf_counter() - t0
            for f in filas[-len(boosters):]:
                f["segundos"] = seg / len(boosters)
            if al_terminar_mes:
                al_terminar_mes(i, pd.DataFrame(filas))
        return pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------
# Optuna
# ---------------------------------------------------------------------------------------------
def baseline():
    return {**{k: CFG["modelo"]["hiperparametros"][k] for k in HP_NOMBRES}, "iteraciones": CFG["modelo"]["iteraciones"]}


def sugerir(trial):
    hp = {
        "num_leaves": trial.suggest_int("num_leaves", 8, 2048, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.1, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 20000, log=True),  # escala del baseline (se escala a las filas reales)
        "feature_fraction": trial.suggest_float("feature_fraction", 0.1, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.2, 1.0),
    }
    return hp, trial.suggest_int("iteraciones", 100, 2500, log=True)


class Sincronizador:
    """Journal y archivos de trabajo en disco local; copia al bucket después de cada prueba (gcsfuse no garantiza locks)."""

    def __init__(self, local, bucket):
        self.local, self.bucket = local, bucket
        local.mkdir(parents=True, exist_ok=True)
        bucket.mkdir(parents=True, exist_ok=True)
        for nombre in ("optuna.journal", "verificacion.csv", "corrida.log"):
            b, l = bucket / nombre, local / nombre
            if b.exists() and (not l.exists() or b.stat().st_size > l.stat().st_size):
                shutil.copy(b, l)
                log(f"Retomando: copiado {nombre} del bucket")

    def subir(self, *nombres):
        for nombre in nombres:
            l = self.local / nombre
            if l.exists():
                tmp = self.bucket / f".{nombre}.tmp"
                shutil.copy(l, tmp)
                os.replace(tmp, self.bucket / nombre)


def abrir_estudio(estrategia, carpeta_local, max_tiempo):
    storage = JournalStorage(JournalFileBackend(str(carpeta_local / "optuna.journal")))
    # la restricción de tiempo la marca cada prueba con trial.set_constraint (el TPE la usa sola)
    sampler = optuna.samplers.TPESampler(n_startup_trials=20, multivariate=True, seed=int(time.time()) % 100000)
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2) if estrategia == "B"
              else optuna.pruners.NopPruner())
    study = optuna.create_study(study_name=f"hp_{estrategia}", storage=storage, direction="maximize",
                                sampler=sampler, pruner=pruner, load_if_exists=True)
    study.set_user_attr("max_tiempo", max_tiempo)
    # una prueba que quedó RUNNING es de una corrida cortada (hay un solo proceso por estudio): se marca fallida y
    # sus parámetros se vuelven a encolar
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study._storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
        study.enqueue_trial(t.params, skip_if_exists=False)
        log(f"Prueba {t.number} había quedado a medias: se repite")
    if not study.trials:
        study.enqueue_trial(baseline())
    return study


def objetivo_factory(ev, study):
    def objetivo(trial):
        hp, it = sugerir(trial)
        es_base = trial.number == 0 or (hp == {k: v for k, v in baseline().items() if k != "iteraciones"} and it == baseline()["iteraciones"])
        seg_base = study.user_attrs.get("segundos_base_por_mes")   # acumulados por mes del baseline
        max_t = study.user_attrs["max_tiempo"]

        def al_terminar_mes(i, df):
            por_mes = df.groupby("mes")
            seg_acum = float(por_mes["segundos"].sum().cumsum().iloc[-1])
            valor = float(por_mes["banda"].mean().mean())
            trial.set_user_attr("segundos_acum", seg_acum)
            if seg_base:
                exceso = seg_acum / seg_base[i] - max_t
                trial.set_user_attr("exceso_tiempo", exceso)
                if exceso > 0.25 * max_t:          # claramente más lenta de lo permitido: no vale la pena seguir
                    trial.set_constraint("tiempo", exceso)
                    raise optuna.TrialPruned()
            trial.report(valor, i)
            if not es_base and trial.should_prune():
                trial.set_constraint("tiempo", trial.user_attrs.get("exceso_tiempo", 0.0))
                raise optuna.TrialPruned()

        t0 = time.perf_counter()
        df = ev.evaluar(hp, it, [SEMILLA_BUSQUEDA], al_terminar_mes)
        por_mes = df.groupby("mes")[["banda", "fija", "optima", "auc", "segundos"]].mean()
        for m, r in por_mes.iterrows():
            trial.set_user_attr(f"banda_{m}", round(r["banda"], 3))
            trial.set_user_attr(f"fija_{m}", round(r["fija"], 3))
            trial.set_user_attr(f"auc_{m}", round(r["auc"], 5))
        trial.set_user_attr("fija", float(por_mes["fija"].mean()))
        trial.set_user_attr("auc", float(por_mes["auc"].mean()))
        trial.set_user_attr("segundos", time.perf_counter() - t0)
        if seg_base is None and es_base:
            study.set_user_attr("segundos_base_por_mes", por_mes["segundos"].cumsum().tolist())
            trial.set_user_attr("exceso_tiempo", 1.0 - max_t)
        trial.set_constraint("tiempo", trial.user_attrs.get("exceso_tiempo", 0.0))   # <= 0: respeta el límite de tiempo
        return float(por_mes["banda"].mean())
    return objetivo


def tabla_pruebas(study):
    filas = []
    for t in study.trials:
        filas.append({"prueba": t.number, "estado": t.state.name, "valor": t.value,
                      **t.params, **{k: v for k, v in t.user_attrs.items()},
                      "inicio": t.datetime_start, "fin": t.datetime_complete})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------
# Verificación con 5 semillas y salida para config.yaml
# ---------------------------------------------------------------------------------------------
def candidatas(study, top):
    ok = [t for t in study.trials if t.state == TrialState.COMPLETE and t.user_attrs.get("exceso_tiempo", 0) <= 0]
    ok.sort(key=lambda t: -t.value)
    elegidas, vistos = [], set()
    base = next((t for t in study.trials if t.number == 0 and t.state == TrialState.COMPLETE), None)
    for t in ([base] if base else []) + ok:
        clave = json.dumps(t.params, sort_keys=True)
        if clave not in vistos:
            vistos.add(clave)
            elegidas.append(t)
        if len(elegidas) >= top + 1:
            break
    return elegidas


def verificar(ev, study, sync, top):
    archivo = sync.local / "verificacion.csv"
    hecho = pd.read_csv(archivo) if archivo.exists() else pd.DataFrame(columns=["prueba", "semilla"])
    for t in candidatas(study, top):
        hp = {k: t.params[k] for k in HP_NOMBRES}
        for s in SEMILLAS_VERIF:
            if ((hecho["prueba"] == t.number) & (hecho["semilla"] == s)).any():
                continue
            log(f"Verificación: prueba {t.number} semilla {s}")
            df = ev.evaluar(hp, t.params["iteraciones"], [s])
            df.insert(0, "prueba", t.number)
            hecho = pd.concat([hecho, df], ignore_index=True)
            hecho.to_csv(archivo, index=False)
            sync.subir("verificacion.csv")
    return hecho


def limpio(fila):
    """Fila de pandas -> dict apto para JSON (enteros donde corresponde, NaN -> null)."""
    out = {}
    for k, v in fila.items():
        v = float(v)
        out[k] = None if math.isnan(v) else (int(v) if k in ("prueba", "meses_que_gana", "pares") else round(v, 4))
    return out


def resumir(study, ver, estrategia, sync):
    ver = ver[ver["prueba"].isin([t.number for t in candidatas(study, 99)])]
    base = ver[ver["prueba"] == 0].set_index(["mes", "semilla"])
    filas = []
    for p, g in ver.groupby("prueba"):
        g = g.set_index(["mes", "semilla"])
        comunes = g.index.intersection(base.index)
        d = (g.loc[comunes, "banda"] - base.loc[comunes, "banda"])
        dm = d.groupby(level="mes").mean()
        t_stat = d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 and d.std() > 0 else float("nan")
        filas.append({"prueba": int(p), "banda": g["banda"].mean(), "fija": g["fija"].mean(), "auc": g["auc"].mean(),
                      "segundos_por_mes": g.groupby(level="semilla")["segundos"].sum().mean() / len(MESES_EVAL),
                      "dif_vs_base": d.mean(), "dif_pct": 100 * d.mean() / base.loc[comunes, "banda"].mean(),
                      "t": t_stat, "meses_que_gana": int((dm > 0).sum()), "pares": len(d)})
    r = pd.DataFrame(filas).sort_values("banda", ascending=False)
    r.round(4).to_csv(sync.local / "verificacion_resumen.csv", index=False)
    log("Verificación (5 semillas, promedio de los 5 meses, millones):\n" + r.round(3).to_string(index=False))

    mejor = r[r["prueba"] != 0].iloc[0] if (r["prueba"] != 0).any() else None
    pasa = mejor is not None and mejor["dif_vs_base"] > 0 and mejor["t"] >= 2 and mejor["meses_que_gana"] >= 3
    trial = study.trials[int(mejor["prueba"])] if mejor is not None else study.trials[0]
    hp = {k: trial.params[k] for k in HP_NOMBRES}
    hp["num_leaves"] = int(hp["num_leaves"]); hp["min_data_in_leaf"] = int(hp["min_data_in_leaf"])
    salida = {
        "estrategia": estrategia, "recomendacion": "usar estos HP" if pasa else "NO pasa la regla: seguir con el baseline",
        "prueba": int(trial.number), "hiperparametros": hp, "iteraciones": int(trial.params["iteraciones"]),
        "verificacion": None if mejor is None else limpio(mejor),
        "baseline": limpio(r[r["prueba"] == 0].iloc[0]) if (r["prueba"] == 0).any() else None,
        "pruebas_completas": sum(t.state == TrialState.COMPLETE for t in study.trials),
        "pruebas_podadas": sum(t.state == TrialState.PRUNED for t in study.trials),
        "muestra": MUESTRA, "meses_evaluacion": MESES_EVAL,
        "regla": "pasa si gana en promedio, t >= 2 (pares mes x semilla) y gana al menos 3 de 5 meses",
    }
    (sync.local / f"mejores_hp_{estrategia}.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    yaml_txt = (f"# Pegar dentro de estrategias.{estrategia} en config.yaml ({salida['recomendacion']})\n"
                f"    hiperparametros:\n" + "".join(f"      {k}: {v}\n" for k, v in hp.items()) +
                f"    iteraciones: {salida['iteraciones']}\n")
    (sync.local / f"config_{estrategia}.yaml").write_text(yaml_txt)
    log(f"Resultado: {salida['recomendacion']} (prueba {trial.number})\n{yaml_txt}")


# ---------------------------------------------------------------------------------------------
def estado(estrategia, bucket):
    j = bucket / "optuna.journal"
    if not j.exists():
        raise SystemExit(f"No hay estudio en {bucket}")
    tmp = Path("/tmp") / f"estado_{estrategia}.journal"
    shutil.copy(j, tmp)
    study = optuna.load_study(study_name=f"hp_{estrategia}", storage=JournalStorage(JournalFileBackend(str(tmp))))
    df = tabla_pruebas(study)
    print(df["estado"].value_counts().to_string())
    comp = df[df["estado"] == "COMPLETE"]
    if not comp.empty:
        cols = ["prueba", "valor", "fija", "auc", "segundos", "exceso_tiempo", "iteraciones", *HP_NOMBRES]
        print("\nBaseline:\n" + comp[comp["prueba"] == 0][[c for c in cols if c in comp]].round(4).to_string(index=False))
        print("\nMejores 5:\n" + comp.sort_values("valor", ascending=False).head(5)[[c for c in cols if c in comp]].round(4).to_string(index=False))
        print(f"\nMinutos por prueba (mediana de las completas): {comp['segundos'].median() / 60:.1f}")
    for f in ("verificacion_resumen.csv", f"mejores_hp_{estrategia}.json", "LISTO.txt"):
        if (bucket / f).exists():
            print(f"\n{f}:\n{(bucket / f).read_text()}")


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estrategia", choices=["B", "C"], required=True)
    ap.add_argument("--hasta", help="hora límite ISO con zona, p. ej. 2026-12-09T07:00-03:00 (incluye la verificación)")
    ap.add_argument("--horas", type=float, help="alternativa a --hasta: horas desde ahora")
    ap.add_argument("--max-pruebas", type=int, default=400)
    ap.add_argument("--max-tiempo", type=float, default=None, help="veces el tiempo del baseline (B 1.5, C 2.0)")
    ap.add_argument("--top", type=int, default=3, help="cuántas configuraciones se verifican con 5 semillas")
    ap.add_argument("--bucket", default=None, help="carpeta de resultados (por defecto ~/buckets/b1/exp/optuna_<E>)")
    ap.add_argument("--local", default=None, help="carpeta de trabajo local (por defecto ~/local/optuna_<E>)")
    ap.add_argument("--apagar", action="store_true", help="apaga la VM al terminar (después de copiar todo al bucket)")
    ap.add_argument("--estado", action="store_true", help="solo muestra cómo va")
    a = ap.parse_args()
    e = a.estrategia
    bucket = Path(a.bucket or f"~/buckets/b1/exp/optuna_{e}").expanduser()
    if a.estado:
        return estado(e, bucket)
    if not bucket.parent.exists():
        raise SystemExit(f"No existe {bucket.parent}: ¿está montado el bucket? (o pasar --bucket)")
    local = Path(a.local or f"~/local/optuna_{e}").expanduser()
    max_t = a.max_tiempo or (1.5 if e == "B" else 2.0)
    if a.hasta:
        fin = datetime.fromisoformat(a.hasta)
        fin = fin if fin.tzinfo else fin.replace(tzinfo=timezone(timedelta(hours=-3)))
    elif a.horas:
        fin = datetime.now(timezone.utc) + timedelta(hours=a.horas)
    else:
        raise SystemExit("Falta --hasta o --horas")

    sync = Sincronizador(local, bucket)
    LOG = local / "corrida.log"
    log(f"=== Optimización de {e} hasta {fin.isoformat()} | máx {a.max_pruebas} pruebas | tiempo <= {max_t}x baseline | "
        f"muestra {MUESTRA} | {NUM_THREADS} hilos | bucket {bucket}")
    preparar_datos()
    ev = Evaluador(e)
    ev.precargar()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = abrir_estudio(e, local, max_t)
    objetivo = objetivo_factory(ev, study)

    def resto():
        return (fin - datetime.now(timezone.utc)).total_seconds()

    while True:
        comp = [t for t in study.trials if t.state == TrialState.COMPLETE]
        hechas = len([t for t in study.trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)])
        seg_prueba = float(np.median([t.user_attrs["segundos"] for t in comp])) if comp else 600.0
        base_seg = next((t.user_attrs["segundos"] for t in comp if t.number == 0), seg_prueba)
        reserva = (a.top + 1) * len(SEMILLAS_VERIF) * base_seg * 1.3   # tiempo para verificar al final
        fallidas = [t for t in study.trials[-5:] if t.state == TrialState.FAIL]
        if len(study.trials) >= 5 and len(fallidas) == 5:
            raise SystemExit("Las últimas 5 pruebas fallaron: revisar el error en la salida")
        if hechas >= a.max_pruebas:
            log(f"Alcanzado el máximo de {a.max_pruebas} pruebas")
            break
        if comp and resto() < reserva + seg_prueba * max_t:
            log(f"Quedan {resto() / 60:.0f} min: se deja de buscar para verificar (reserva {reserva / 60:.0f} min)")
            break
        study.optimize(objetivo, n_trials=1, catch=(Exception,))
        t = study.trials[-1]
        msg = f"valor {t.value:.2f}" if t.value is not None else t.state.name
        ok = [x for x in study.trials if x.state == TrialState.COMPLETE and x.user_attrs.get("exceso_tiempo", 0) <= 0]
        mejor = max(ok, key=lambda x: x.value) if ok else None
        log(f"Prueba {t.number}: {msg} | {t.user_attrs.get('segundos_acum', 0) / 60:.1f} min"
            + (f" | mejor hasta ahora {mejor.value:.2f} (prueba {mejor.number})" if mejor else ""))
        tabla_pruebas(study).to_csv(local / "pruebas.csv", index=False)
        sync.subir("optuna.journal", "pruebas.csv", "corrida.log")

    ver = verificar(ev, study, sync, a.top)
    resumir(study, ver, e, sync)
    (local / "LISTO.txt").write_text(f"Terminado {datetime.now():%Y-%m-%d %H:%M}. Ver mejores_hp_{e}.json y config_{e}.yaml\n")
    sync.subir("optuna.journal", "pruebas.csv", "verificacion.csv", "verificacion_resumen.csv",
               f"mejores_hp_{e}.json", f"config_{e}.yaml", "corrida.log", "LISTO.txt")
    log(f"Listo. Resultados en {bucket}")
    if a.apagar:
        script = Path("~/machina/direct/apagar_vm.sh").expanduser()
        log("Apagando la VM")
        subprocess.run(["bash", str(script)] if script.exists() else ["sudo", "shutdown", "-h", "now"])


if __name__ == "__main__":
    main()
