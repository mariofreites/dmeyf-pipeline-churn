"""Estrategias: todas comparten la misma interfaz (entrenar / predecir).

- Congelada: se entrena una sola vez en el bootstrap con 2019 y nunca se toca.
- Reentreno: cada mes que se conoce una clase nueva, reentrena con los últimos N meses etiquetados,
  todas las bajas y una fracción de CONTINUA, con los mismos hiperparámetros.
`ranking` elige qué variables usa: "crudo" (lags y deltas) o "rank" (montos rankeados dentro del mes).
Para agregar una estrategia alcanza con sumarla a config.yaml (o escribir otra clase con esta interfaz).
"""
import hashlib
import json
import time
from datetime import datetime

import lightgbm as lgb
import numpy as np

from .config import CFG, P, NUM_THREADS, rango
from .datos import cargar_variables

PARAMS_FIJOS = {
    "objective": "binary", "boosting": "gbdt", "bagging_freq": 1, "max_depth": -1,
    "min_gain_to_split": 0.0, "min_sum_hessian_in_leaf": 0.001, "lambda_l1": 0.0, "lambda_l2": 0.0,
    "max_bin": 31, "feature_pre_filter": False, "force_col_wise": True, "verbose": -1,
}


def construir_dataset(X, y, features, free_raw_data=False):
    """Dataset de LightGBM con todas las filas, ya construido (listo para sacarle subsets)."""
    dtrain = lgb.Dataset(X, label=np.asarray(y).astype(np.float32), feature_name=features,
                         params={"max_bin": 31, "feature_pre_filter": False, "verbose": -1},
                         free_raw_data=free_raw_data)
    dtrain.construct()
    return dtrain


def entrenar_modelos(X, y, clase, cfg, features=None, dtrain=None, destino=None, seguir=None):
    """Entrena un LightGBM por semilla. Lo usan el pipeline (Estrategia.entrenar) y el laboratorio (lab.py).

    X, y (bool) y clase (BAJA+1/BAJA+2/CONTINUA) tienen una fila por cliente y mes de entrenamiento.
    cfg: semillas, hiperparametros (ya mezclados con los globales), iteraciones, escalar_min_data y
         fraccion_continua (None = sin undersampling).
    dtrain: Dataset completo ya construido (el laboratorio lo reutiliza entre semillas y variantes).
    destino: carpeta donde guardar modelo_s<semilla>.txt (el laboratorio no guarda).
    seguir: función opcional (semillas ya entrenadas, segundos promedio por semilla) -> bool. Se consulta antes de cada
         semilla a partir de la segunda; si devuelve False se corta ahí (semillas adaptables de B, siempre en el orden
         de la lista). Sin `seguir` se entrenan todas.
    Devuelve (boosters por semilla, importancia media por ganancia, filas y hash de índices por semilla).
    """
    fraccion = cfg.get("fraccion_continua")
    continua = np.asarray(clase == "CONTINUA")
    if dtrain is None:
        # Dataset completo, una sola vez. Con undersampling cada semilla toma un subset distinto;
        # sin undersampling se entrena directo sobre el Dataset completo.
        dtrain = construir_dataset(X, y, features, free_raw_data=not fraccion)
    else:
        dtrain.set_label(np.asarray(y).astype(np.float32))  # el laboratorio cambia los positivos entre variantes
    boosters = {}
    importancia = np.zeros(dtrain.num_feature())
    filas_por_semilla = {}
    segundos = []
    for s in cfg["semillas"]:
        if seguir is not None and boosters and not seguir(len(boosters), float(np.mean(segundos))):
            break
        t_semilla = time.perf_counter()
        if fraccion:
            # todas las bajas + una fracción de CONTINUA, con un sorteo propio de cada semilla
            rng = np.random.default_rng(s)
            filas = np.sort(np.flatnonzero(~continua | (rng.random(len(y)) < fraccion)))
            dtrain_s = dtrain.subset(filas)
        else:
            filas = np.arange(len(y))
            dtrain_s = dtrain
        filas_por_semilla[str(s)] = {"filas": int(len(filas)),
                                     "hash": hashlib.sha1(filas.astype(np.int64).tobytes()).hexdigest()[:16]}
        params = {**PARAMS_FIJOS, **cfg["hiperparametros"], "num_threads": NUM_THREADS,
                  "seed": s, "bagging_seed": s, "feature_fraction_seed": s}
        params["num_leaves"] = int(params["num_leaves"])
        if cfg.get("escalar_min_data", True):
            # min_data_in_leaf se eligió para las ~507 mil filas del baseline: se escala a las filas reales
            # (con undersampling o con una muestra de clientes, el valor original no dejaría abrir hojas)
            escala = len(filas) / CFG["modelo"]["filas_baseline"]
            params["min_data_in_leaf"] = max(20, int(round(params["min_data_in_leaf"] * escala)))
        booster = lgb.train(params, dtrain_s, num_boost_round=cfg["iteraciones"])
        if destino is not None:
            booster.save_model(str(destino / f"modelo_s{s}.txt"))
        boosters[s] = booster
        importancia += booster.feature_importance("gain")
        segundos.append(time.perf_counter() - t_semilla)
    return boosters, importancia / len(boosters), filas_por_semilla


class Estrategia:
    def __init__(self, nombre, cfg):
        self.nombre = nombre
        self.cfg = cfg
        self.reentrena = cfg.get("reentrena", False)
        self.tipo = "rank" if cfg.get("ranking") else "crudo"
        self.semillas = cfg.get("semillas", [101737])
        # Semillas adaptables (B): se entrenan siempre las primeras `semillas_min` de la lista y se siguen agregando, en
        # orden, mientras el mes completo vaya a terminar dentro de `objetivo_minutos` (ver pipeline.paso_reentreno).
        self.semillas_min = cfg.get("semillas_min")
        # lo que cada estrategia puede pisar de la configuración global del modelo
        self.positivos = cfg.get("positivos", CFG["modelo"]["positivos"])
        self.hiperparametros = {**CFG["modelo"]["hiperparametros"], **cfg.get("hiperparametros", {})}
        self.iteraciones = cfg.get("iteraciones", CFG["modelo"]["iteraciones"])
        self.escalar_min_data = cfg.get("escalar_min_data", True)
        self.dir = P.modelos / nombre

    # --- versiones guardadas -------------------------------------------------------------
    def version_actual(self):
        versiones = sorted(p for p in self.dir.glob("v*") if (p / "meta.json").exists())
        return versiones[-1] if versiones else None

    def meta_actual(self):
        v = self.version_actual()
        return json.loads((v / "meta.json").read_text()) if v else None

    # --- entrenamiento -------------------------------------------------------------------
    def meses_entrenamiento(self, meses_etiquetados):
        if not self.reentrena:
            return rango(*CFG["modelo"]["meses_congelado"])
        return sorted(meses_etiquetados)[-self.cfg["ventana_meses"]:]

    def cfg_entrenamiento(self, semillas=None):
        return {"semillas": semillas or self.semillas, "hiperparametros": self.hiperparametros, "iteraciones": self.iteraciones,
                "escalar_min_data": self.escalar_min_data, "fraccion_continua": self.cfg.get("fraccion_continua")}

    def entrenar(self, con, meses, seguir=None):
        """Entrena una versión nueva. `seguir` (solo si la estrategia tiene semillas_min) decide si se agrega cada
        semilla después del mínimo; sin reloj (bootstrap) se entrenan solo las `semillas_min` primeras."""
        t0 = time.perf_counter()
        semillas = self.semillas
        if self.semillas_min and seguir is None:
            semillas = self.semillas[:self.semillas_min]
        minimo = self.semillas_min or len(semillas)
        seguir_min = None
        if self.semillas_min and seguir is not None:
            seguir_min = lambda n, seg: n < minimo or seguir(n, seg)
        ids, X, features = cargar_variables(self.tipo, meses)
        clase = con.execute(
            f"SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria FROM clase WHERE mes IN ({', '.join(map(str, meses))})"
        ).df()
        ids = ids.merge(clase, on=["numero_de_cliente", "foto_mes"], how="left")
        if ids["clase_ternaria"].isna().any():
            raise RuntimeError(f"{self.nombre}: hay filas sin clase en {meses}")
        y = ids["clase_ternaria"].isin(self.positivos).to_numpy()
        version = self.dir / f"v{datetime.now():%Y%m%d_%H%M%S}_{meses[-1]}"
        version.mkdir(parents=True, exist_ok=True)
        boosters, importancia, filas_por_semilla = entrenar_modelos(
            X, y, ids["clase_ternaria"].to_numpy(), self.cfg_entrenamiento(semillas), features=features, destino=version,
            seguir=seguir_min)
        usadas = list(boosters)
        filas_medias = int(round(np.mean([v["filas"] for v in filas_por_semilla.values()])))
        meta = {"estrategia": self.nombre, "meses": meses, "features": features, "semillas": usadas,
                "filas": filas_medias, "filas_por_semilla": filas_por_semilla,
                "segundos": time.perf_counter() - t0}
        (version / "meta.json").write_text(json.dumps(meta))
        con.execute("INSERT INTO modelos VALUES (?, ?, ?, ?, ?, now())",
                    [self.nombre, version.name, f"{meses[0]}-{meses[-1]}", filas_medias, meta["segundos"]])
        return dict(zip(features, importancia))

    # --- predicción ----------------------------------------------------------------------
    def predecir(self, mes):
        version = self.version_actual()
        meta = self.meta_actual()
        ids, X, _ = cargar_variables(self.tipo, [mes], features=meta["features"], prediccion=True)
        prob = np.zeros(len(ids))
        for s in meta["semillas"]:
            prob += lgb.Booster(model_file=str(version / f"modelo_s{s}.txt")).predict(X, num_threads=NUM_THREADS)
        return ids["numero_de_cliente"].to_numpy(), prob / len(meta["semillas"])


def todas():
    return {nombre: Estrategia(nombre, cfg) for nombre, cfg in CFG["estrategias"].items()}
