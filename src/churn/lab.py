"""Laboratorio walk-forward con 2019: prueba mejoras del modelo SIN usar etiquetas de 2020.

    uv run churn lab experimentos/baseline_fiel.yaml [--solo nombre]

Qué hace, para cada experimento y cada mes t a evaluar:
  1. entrena con los meses etiquetados <= t-2 (y >= 201903), con el mismo código que el pipeline (entrenar_modelos);
  2. puntúa t y mide la ganancia con dos cortes:
       - fijo:   la misma proporción de envíos del pipeline (3,2 %);
       - curva:  la cantidad (o proporción) que maximiza la curva de ganancia suavizada (media móvil de 501) en el
                 mes t-2, calculada con las predicciones del modelo que se entrenó para puntuar t-2 (meses <= t-4),
                 NO con el modelo de t (ese modelo vio t-2 al entrenar y su curva ahí sería optimista);
  3. guarda una fila por semilla y una "ensamble" (promedio de las probabilidades) en data/lab.duckdb, tabla
     `experimentos`, y un resumen por experimento en lab/resultados.csv.

Reglas que no se pueden romper (se validan y cortan con un error claro):
  - ningún mes, ni de entrenamiento ni de evaluación, puede ser posterior a 201910: es el último mes con clase completa
    usando solo 2019 (la clase de 201911 y 201912 necesita ver 202001). La clase se lee solo hasta ese mes;
  - para puntuar t solo se entrena con meses <= t-2 (hueco de 2 meses de la clase);
  - las ventanas de entrenamiento son de a lo sumo 6 meses (desde 201903 y con t <= 201910 no hay más etiquetados).
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from . import ganancia
from .config import CFG, P, RAIZ, MUESTRA, NUM_THREADS, rango, sumar
from .datos import cargar_variables
from .db import get_meta
from .estrategias import construir_dataset, entrenar_modelos

MES_MAX = 201910              # último mes con clase completa usando solo 2019
MES_MIN_TRAIN = 201903        # primer mes con lag1 y lag2 completos
MAX_VENTANA = 6               # 201903-201908: lo máximo etiquetado para t <= 201910
EVAL_DEFECTO = rango(201906, 201910)
SUAVIZADO = 501               # media móvil de la curva de ganancia (como el baseline)
MAX_DATASETS = 6              # Datasets construidos que se guardan en memoria

CAMPOS = {"nombre", "descripcion", "tipo", "positivos", "ventana_meses", "meses_train", "fraccion_continua",
          "semillas", "hiperparametros", "iteraciones", "escalar_min_data", "meses_evaluacion", "curva_envios"}

TABLA = """
CREATE TABLE IF NOT EXISTS experimentos (
    experimento VARCHAR, hash_config VARCHAR, commit VARCHAR, muestra DOUBLE, mes INTEGER, semilla VARCHAR,
    meses_train VARCHAR, filas_train BIGINT,
    ganancia_fija DOUBLE, envios_fijo INTEGER, ganancia_curva DOUBLE, envios_curva INTEGER,
    ganancia_optima DOUBLE, envios_optimos INTEGER, auc DOUBLE, segundos DOUBLE, creado TIMESTAMP DEFAULT now());
"""


class ErrorLab(Exception):
    """Configuración inválida o regla del laboratorio violada."""


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Experimentos: lectura y validación
# ---------------------------------------------------------------------------------------------
def validar_mes(mes, para):
    if not isinstance(mes, int) or not 201901 <= mes <= 202112 or not 1 <= mes % 100 <= 12:
        raise ErrorLab(f"{para}: {mes!r} no es un mes AAAAMM válido")
    if mes > MES_MAX:
        raise ErrorLab(f"{para}: el mes {mes} es posterior a {MES_MAX}. El laboratorio solo usa 2019 "
                       f"({MES_MAX} es el último mes con clase completa sin usar 2020)")
    if mes < MES_MIN_TRAIN:
        raise ErrorLab(f"{para}: el mes {mes} es anterior a {MES_MIN_TRAIN} (no tiene los lags completos)")


def normalizar(exp):
    """Completa los valores por defecto y valida un experimento. Devuelve un dict nuevo."""
    desconocidos = set(exp) - CAMPOS
    if desconocidos:
        raise ErrorLab(f"campos desconocidos {sorted(desconocidos)} (válidos: {sorted(CAMPOS)})")
    if not exp.get("nombre"):
        raise ErrorLab("falta `nombre`")
    n = exp["nombre"]
    e = {
        "nombre": n,
        "tipo": exp.get("tipo", "crudo"),
        "positivos": list(exp.get("positivos", CFG["modelo"]["positivos"])),
        "ventana_meses": exp.get("ventana_meses"),
        "meses_train": exp.get("meses_train"),
        "fraccion_continua": exp.get("fraccion_continua"),
        "semillas": list(exp.get("semillas", [101737])),
        "hiperparametros": dict(exp.get("hiperparametros") or {}),
        "iteraciones": int(exp.get("iteraciones", CFG["modelo"]["iteraciones"])),
        "escalar_min_data": bool(exp.get("escalar_min_data", True)),
        "meses_evaluacion": list(exp.get("meses_evaluacion", EVAL_DEFECTO)),
        "curva_envios": exp.get("curva_envios", "fraccion"),
    }
    if e["tipo"] not in ("crudo", "rank"):
        raise ErrorLab(f"{n}: `tipo` debe ser crudo o rank")
    if not e["positivos"] or not set(e["positivos"]) <= {"BAJA+1", "BAJA+2"}:
        raise ErrorLab(f"{n}: `positivos` debe ser BAJA+1 y/o BAJA+2")
    if not e["semillas"] or not all(isinstance(s, int) for s in e["semillas"]) or len(set(e["semillas"])) != len(e["semillas"]):
        raise ErrorLab(f"{n}: `semillas` debe ser una lista de enteros distintos")
    f = e["fraccion_continua"]
    if f is not None and not 0 < f <= 1:
        raise ErrorLab(f"{n}: `fraccion_continua` debe estar en (0, 1]")
    if e["curva_envios"] not in ("fraccion", "absoluto"):
        raise ErrorLab(f"{n}: `curva_envios` debe ser fraccion o absoluto")
    if (e["ventana_meses"] is None) == (e["meses_train"] is None):
        raise ErrorLab(f"{n}: hay que dar `ventana_meses` o `meses_train` (uno solo)")
    if e["ventana_meses"] is not None:
        v = e["ventana_meses"]
        if not isinstance(v, int) or not 1 <= v <= MAX_VENTANA:
            raise ErrorLab(f"{n}: `ventana_meses` = {v}. Debe estar entre 1 y {MAX_VENTANA}: con t <= {MES_MAX} se entrena "
                           f"con meses <= 201908 y desde {MES_MIN_TRAIN} hay como mucho {MAX_VENTANA} etiquetados")
    else:
        e["meses_train"] = sorted(e["meses_train"])
        for m in e["meses_train"]:
            validar_mes(m, f"{n}: meses_train")
    for t in e["meses_evaluacion"]:
        validar_mes(t, f"{n}: meses_evaluacion")
        if sumar(t, -2) < MES_MIN_TRAIN:
            raise ErrorLab(f"{n}: no se puede evaluar {t}: no hay meses de entrenamiento <= {sumar(t, -2)}")
        if e["meses_train"] and max(e["meses_train"]) > sumar(t, -2):
            raise ErrorLab(f"{n}: para puntuar {t} solo se puede entrenar con meses <= {sumar(t, -2)} "
                           f"(hueco de 2 meses), pero meses_train llega a {max(e['meses_train'])}")
    if not e["meses_evaluacion"]:
        raise ErrorLab(f"{n}: `meses_evaluacion` vacío")
    e["meses_evaluacion"] = sorted(set(e["meses_evaluacion"]))
    return e


def leer_experimentos(archivo, solo=None):
    crudo = yaml.safe_load(Path(archivo).read_text(encoding="utf-8"))
    if isinstance(crudo, dict) and "experimentos" in crudo:
        crudo = crudo["experimentos"]
    if isinstance(crudo, dict):
        crudo = [crudo]
    if not isinstance(crudo, list) or not crudo:
        raise ErrorLab(f"{archivo}: tiene que ser un experimento, una lista o `experimentos: [...]`")
    exps = [normalizar(x) for x in crudo]
    nombres = [e["nombre"] for e in exps]
    if len(set(nombres)) != len(nombres):
        raise ErrorLab(f"{archivo}: nombres de experimento repetidos")
    if solo:
        exps = [e for e in exps if e["nombre"] == solo]
        if not exps:
            raise ErrorLab(f"{archivo}: no hay ningún experimento llamado {solo!r} (hay: {', '.join(nombres)})")
    return exps


def hash_config(exp):
    return hashlib.sha1(json.dumps(exp, sort_keys=True).encode()).hexdigest()[:12]


def commit_actual():
    repo = Path(__file__).resolve().parents[2]
    try:
        c = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        sucio = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "-uno"], capture_output=True, text=True, check=True).stdout.strip()
        return c + ("-sucio" if sucio else "")
    except Exception:
        return "desconocido"


# ---------------------------------------------------------------------------------------------
# Datos: clase (solo hasta MES_MAX) y matrices de variables, cada una cargada una sola vez
# ---------------------------------------------------------------------------------------------
class Datos:
    def __init__(self):
        if not P.db.exists():
            raise ErrorLab(f"no existe {P.db}: falta correr `churn bootstrap` (o restaurar un snapshot)")
        try:
            con = duckdb.connect(str(P.db), read_only=True)
        except duckdb.Error as ex:
            raise ErrorLab(f"no pude abrir {P.db} (¿hay un bootstrap o un run en curso?): {ex}")
        try:
            clase = con.execute(f"SELECT numero_de_cliente, mes, clase_ternaria FROM clase "
                                f"WHERE mes BETWEEN {MES_MIN_TRAIN} AND {MES_MAX}").df()
            self.fraccion_fija = get_meta(con, "fraccion_envios")
        finally:
            con.close()
        if self.fraccion_fija is None:
            raise ErrorLab("falta la proporción de envíos en la base del pipeline (meta `fraccion_envios`): correr el bootstrap")
        assert clase["mes"].max() <= MES_MAX
        self.clase = {int(m): g.set_index("numero_de_cliente")["clase_ternaria"] for m, g in clase.groupby("mes")}
        self.tipo = None
        self.matrices = {}    # mes -> (clientes, X, features, clase) del tipo actual
        self.datasets = {}    # (meses_train) -> (Dataset, clase de las filas) del tipo actual

    def usar_tipo(self, tipo):
        if tipo != self.tipo:  # un solo tipo de variables en memoria a la vez
            self.tipo, self.matrices, self.datasets = tipo, {}, {}

    def matriz(self, mes):
        validar_mes(mes, "matriz de variables")
        if mes not in self.matrices:
            if not (P.variables / self.tipo / f"{mes}.parquet").exists():
                raise ErrorLab(f"faltan las variables {self.tipo} de {mes} en {P.variables} (¿bootstrap hecho?)")
            if mes not in self.clase:
                raise ErrorLab(f"falta la clase de {mes} en la base del pipeline")
            ids, X, features = cargar_variables(self.tipo, [mes])
            clientes = ids["numero_de_cliente"].to_numpy()
            clase = self.clase[mes].reindex(clientes).to_numpy()
            if pd.isna(clase).any():
                raise ErrorLab(f"hay clientes de {mes} sin clase")
            self.matrices[mes] = (clientes, X, features, clase)
        return self.matrices[mes]

    def dataset(self, meses, positivos):
        """Dataset construido con todas las filas de esos meses (uno por combinación, se reutiliza)."""
        clave = tuple(meses)
        if clave not in self.datasets:
            partes = [self.matriz(m) for m in meses]
            features = partes[0][2]
            if any(p[2] != features for p in partes):
                raise ErrorLab(f"los meses {meses} no tienen las mismas variables")
            X = np.concatenate([p[1] for p in partes]) if len(partes) > 1 else partes[0][1]
            clase = np.concatenate([p[3] for p in partes])
            self.datasets[clave] = (construir_dataset(X, np.isin(clase, positivos), features, free_raw_data=True), clase)
            while len(self.datasets) > MAX_DATASETS:
                self.datasets.pop(next(iter(self.datasets)))
        return self.datasets[clave]


# ---------------------------------------------------------------------------------------------
# Métricas con un corte dado
# ---------------------------------------------------------------------------------------------
def ganancia_en(curva, k):
    k = int(min(max(k, 0), len(curva)))
    return float(curva[k - 1]) if k > 0 else 0.0


def corte_de_la_curva(baja2, prob):
    """Cantidad de envíos que maximiza la curva de ganancia suavizada con una media móvil de SUAVIZADO posiciones."""
    suave = pd.Series(ganancia.curva(baja2, prob)).rolling(SUAVIZADO, center=True, min_periods=1).mean().to_numpy()
    return int(suave.argmax() + 1)


def medir(clase_t, prob_t, k_fijo, k_curva):
    baja2 = clase_t == "BAJA+2"
    c = ganancia.curva(baja2, prob_t)
    return {
        "ganancia_fija": ganancia_en(c, k_fijo), "envios_fijo": int(k_fijo),
        "ganancia_curva": ganancia_en(c, k_curva) if k_curva is not None else np.nan,
        "envios_curva": int(k_curva) if k_curva is not None else None,
        "ganancia_optima": float(c.max()), "envios_optimos": int(c.argmax() + 1),
        "auc": ganancia.auc(np.isin(clase_t, ["BAJA+1", "BAJA+2"]), prob_t),
    }


# ---------------------------------------------------------------------------------------------
# Un experimento
# ---------------------------------------------------------------------------------------------
def meses_entrenamiento(exp, t):
    """Meses con los que se entrena para puntuar t: etiquetados (<= t-2), desde 201903."""
    if exp["meses_train"]:
        return exp["meses_train"]
    etiquetados = rango(MES_MIN_TRAIN, sumar(t, -2))
    return etiquetados[-exp["ventana_meses"]:]


def meses_entrenamiento_curva(exp, t):
    """Meses del modelo que se habría usado para puntuar t-2 (entrenado con meses <= t-4), o None si no existe."""
    if exp["meses_train"]:  # entrenamiento fijo: sirve el mismo modelo si no vio t-2 ni nada posterior a t-4
        return exp["meses_train"] if max(exp["meses_train"]) <= sumar(t, -4) else None
    if sumar(t, -4) < MES_MIN_TRAIN:
        return None
    return meses_entrenamiento(exp, sumar(t, -2))


class Corrida:
    """Entrena y puntúa los modelos de un experimento; guarda lo entrenado para no repetirlo entre meses."""

    def __init__(self, exp, datos):
        self.exp, self.datos = exp, datos
        self.cfg = {"semillas": exp["semillas"], "iteraciones": exp["iteraciones"],
                    "hiperparametros": {**CFG["modelo"]["hiperparametros"], **exp["hiperparametros"]},
                    "escalar_min_data": exp["escalar_min_data"], "fraccion_continua": exp["fraccion_continua"]}
        self.modelos = {}   # meses_train -> (boosters, filas por semilla, segundos de entrenamiento)

    def modelo(self, meses):
        clave = tuple(meses)
        if clave not in self.modelos:
            t0 = time.perf_counter()
            dtrain, clase = self.datos.dataset(meses, self.exp["positivos"])
            y = np.isin(clase, self.exp["positivos"])
            boosters, _, filas = entrenar_modelos(None, y, clase, self.cfg, dtrain=dtrain)
            self.modelos[clave] = (boosters, filas, time.perf_counter() - t0)
        return self.modelos[clave]

    def predecir(self, meses_train, mes):
        """Probabilidades por semilla y del ensamble (promedio) para `mes`, con el modelo de meses_train."""
        boosters = self.modelo(meses_train)[0]
        _, X, _, _ = self.datos.matriz(mes)
        probs = {s: b.predict(X, num_threads=NUM_THREADS) for s, b in boosters.items()}
        probs["ensamble"] = np.mean([probs[s] for s in boosters], axis=0)
        return probs

    def evaluar_mes(self, t):
        exp, datos = self.exp, self.datos
        mt = meses_entrenamiento(exp, t)
        assert max(mt) <= sumar(t, -2) and max(mt) <= MES_MAX and min(mt) >= MES_MIN_TRAIN
        # corte de la curva: el modelo de t-2 (entrenado con meses <= t-4) puntuando el mes t-2
        mc = meses_entrenamiento_curva(exp, t)
        if mc:
            assert max(mc) <= sumar(t, -4)
            self.modelo(mc)
        boosters, filas, seg_train = self.modelo(mt)   # el entrenamiento se mide aparte de la predicción
        t0 = time.perf_counter()
        probs_t = self.predecir(mt, t)
        _, _, _, clase_t = datos.matriz(t)
        n_t = len(clase_t)
        k_fijo = round(datos.fraccion_fija * n_t)
        probs_c, clase_c = None, None
        if mc:
            probs_c = self.predecir(mc, sumar(t, -2))
            clase_c = datos.matriz(sumar(t, -2))[3]
        seg_total = seg_train + (time.perf_counter() - t0)
        filas_media = int(round(np.mean([v["filas"] for v in filas.values()])))
        filas_semilla = {str(s): v["filas"] for s, v in filas.items()}
        filas_semilla["ensamble"] = filas_media

        filas_out = []
        for s in [*exp["semillas"], "ensamble"]:
            k_curva = None
            if probs_c is not None:
                k_c = corte_de_la_curva(clase_c == "BAJA+2", probs_c[s])
                k_curva = k_c if exp["curva_envios"] == "absoluto" else round(k_c / len(clase_c) * n_t)
            fila = medir(clase_t, probs_t[s], k_fijo, k_curva)
            n_semillas = len(exp["semillas"])
            fila.update({"mes": t, "semilla": str(s), "meses_train": f"{mt[0]}-{mt[-1]}",
                         "filas_train": filas_semilla[str(s)],
                         "segundos": seg_total if s == "ensamble" else seg_total / n_semillas})
            filas_out.append(fila)
        return filas_out


def correr_experimento(exp, datos):
    datos.usar_tipo(exp["tipo"])
    corrida = Corrida(exp, datos)
    filas = []
    for t in exp["meses_evaluacion"]:
        r = corrida.evaluar_mes(t)
        filas += r
        e = r[-1]
        curva = f"{e['ganancia_curva']:.1f}" if not pd.isna(e["ganancia_curva"]) else "s/d"
        log(f"   {exp['nombre']} {t}: ensamble fijo {e['ganancia_fija']:.1f} | curva {curva} | óptima {e['ganancia_optima']:.1f} "
            f"| AUC {e['auc']:.4f} | {e['segundos']:.0f} s (entrenado con {e['meses_train']})")
    return filas


# ---------------------------------------------------------------------------------------------
# Resultados: tabla `experimentos` y resumen en lab/resultados.csv
# ---------------------------------------------------------------------------------------------
def guardar(con, exp, filas, commit):
    h = hash_config(exp)
    df = pd.DataFrame(filas)
    df.insert(0, "experimento", exp["nombre"])
    df.insert(1, "hash_config", h)
    df.insert(2, "commit", commit)
    df.insert(3, "muestra", MUESTRA)
    df["meses_train"] = df["meses_train"].astype(str)
    df["envios_curva"] = df["envios_curva"].astype("Int64")
    cols = ["experimento", "hash_config", "commit", "muestra", "mes", "semilla", "meses_train", "filas_train",
            "ganancia_fija", "envios_fijo", "ganancia_curva", "envios_curva", "ganancia_optima", "envios_optimos",
            "auc", "segundos"]
    df = df[cols]
    con.execute("DELETE FROM experimentos WHERE experimento = ? AND hash_config = ? AND muestra = ?", [exp["nombre"], h, MUESTRA])
    con.execute(f"INSERT INTO experimentos ({', '.join(cols)}) SELECT * FROM df")


def resumir(con):
    """Una fila por experimento (y configuración): medias y desvíos. Las ganancias están en millones."""
    d = con.execute("SELECT * FROM experimentos").df()
    filas = []
    for (nombre, h, muestra), g in d.groupby(["experimento", "hash_config", "muestra"], sort=True):
        ens, sem = g[g["semilla"] == "ensamble"], g[g["semilla"] != "ensamble"]
        fila = {"experimento": nombre, "hash_config": h, "commit": g["commit"].iloc[-1], "muestra": muestra,
                "meses": ens["mes"].nunique(), "semillas": sem["semilla"].nunique(),
                "meses_con_curva": int(ens["ganancia_curva"].notna().sum())}
        for corte in ("fija", "curva"):
            c = f"ganancia_{corte}"
            fila[f"media_ensamble_{corte}"] = ens[c].mean()
            fila[f"media_semillas_{corte}"] = sem[c].mean()
            fila[f"desvio_meses_{corte}"] = ens[c].std()                            # entre meses, del ensamble
            fila[f"desvio_semillas_{corte}"] = sem.groupby("mes")[c].std().mean()   # entre semillas, promedio de los meses
        fila["media_ganancia_optima"] = ens["ganancia_optima"].mean()
        fila["media_envios_optimos"] = ens["envios_optimos"].mean()
        fila["media_auc"] = ens["auc"].mean()
        fila["segundos_por_mes"] = ens["segundos"].mean()
        filas.append(fila)
    r = pd.DataFrame(filas)
    carpeta = RAIZ / "lab"
    carpeta.mkdir(exist_ok=True)
    r.round(4).to_csv(carpeta / "resultados.csv", index=False)
    return r


def correr(archivo, solo=None):
    exps = leer_experimentos(archivo, solo)
    commit = commit_actual()
    datos = Datos()
    P.data.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(P.data / "lab.duckdb"))
    try:
        con.execute(TABLA)
        for exp in exps:
            log(f"=== {exp['nombre']} (config {hash_config(exp)}, commit {commit}, muestra {MUESTRA}) ===")
            t0 = time.perf_counter()
            guardar(con, exp, correr_experimento(exp, datos), commit)
            log(f"   {exp['nombre']} listo en {time.perf_counter() - t0:.0f} s")
        r = resumir(con)
    finally:
        con.close()
    log(f"Resumen en {RAIZ / 'lab' / 'resultados.csv'}")
    return r
