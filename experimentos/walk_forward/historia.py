"""Walk forward 2019: variables de B + variables de historia más larga (idea del grupo feature_historico).

Para las K variables originales más importantes del modelo base (sumando la importancia de la variable y de sus
lags/deltas) se agregan, sobre el mismo valor que usa B (montos rankeados por mes, variables rotas en nulo):
  _max6    máximo de los últimos 6 meses (mes actual incluido; con menos historia, lo que haya)
  _rango6  máximo - mínimo de los últimos 6 meses
  _pend4   pendiente (mínimos cuadrados) de los últimos 4 meses, con al menos 2 valores
  _relc1   cambio relativo contra el mes anterior: (a - b) / (|a| + |b|), 0 si los dos son 0 (b = lag1 de B)

Diseño común de la tanda del 7/12: se evalúan 201906-201910; el mes t entrena con 201903 .. t-2; todos los clientes;
semillas 1..10; undersampling como main (entrenar_modelos: default_rng(semilla) sobre todas las filas de
entrenamiento en orden mes, cliente; todas las bajas + 10 % de CONTINUA); HP baseline; corte 3,2 %.
La importancia para elegir las K variables sale de los modelos base del primer mes (entrenados con 201903-201904),
anteriores a todos los meses evaluados.

    mkdir -p ~/lab_hist && cp config.yaml ~/lab_hist/ && export CHURN_HOME=~/lab_hist
    uv run python experimentos/walk_forward/historia.py preparar     # 2019 con todos los clientes (wf.py preparar)
    uv run python experimentos/walk_forward/historia.py base         # variables de B 201901-201912
    uv run python experimentos/walk_forward/historia.py importancia  # modelos base de 201906 (10 semillas) y top K
    uv run python experimentos/walk_forward/historia.py variables    # variables nuevas (mide tiempo por mes)
    uv run python experimentos/walk_forward/historia.py correr       # 10 semillas x 5 meses (retoma si se corta)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import wf  # noqa: E402  (preparar)

from churn import datos, ganancia  # noqa: E402
from churn.config import CFG, P, rango, sumar  # noqa: E402
from churn.db import conectar, get_meta  # noqa: E402
from churn.estrategias import construir_dataset, entrenar_modelos  # noqa: E402

EVAL = [int(x) for x in os.environ.get("WF_EVAL", "201906 201907 201908 201909 201910").split()]
SEMILLAS = list(range(1, 11))
FRACCION = CFG["estrategias"]["B"]["fraccion_continua"]          # 0.10, como main
TOP_K = int(os.environ.get("HIST_TOP", "40"))
MESES_HIST = rango(201901, 201912)
RES = P.data / "historia_semillas.parquet"
SUFIJOS = ("_lag1", "_lag2", "_delta1", "_delta2")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def cfg_b():
    hp = {**CFG["modelo"]["hiperparametros"]}
    return {"hiperparametros": hp, "iteraciones": CFG["modelo"]["iteraciones"], "escalar_min_data": True,
            "fraccion_continua": FRACCION}


# ---------------------------------------------------------------------------------------------
def base():
    """Variables de B (rank) para 201901-201912 con el código de main (datos._variables_mes)."""
    con = conectar()
    columnas, anuladas = datos.columnas_esperadas(), datos.anuladas_por_mes(con)
    con.close()
    disponibles = set(datos.meses_historia())
    carpeta = P.variables / "rank"
    carpeta.mkdir(parents=True, exist_ok=True)
    cache = {}
    for m in MESES_HIST:
        if (carpeta / f"{m}.parquet").exists():
            continue
        t0 = time.perf_counter()
        pq.write_table(datos._variables_mes(m, columnas, True, anuladas, disponibles, cache), carpeta / f"{m}.parquet",
                       compression="zstd")
        log(f"base {m}: {time.perf_counter() - t0:.1f} s")


def clase_de(meses):
    import duckdb
    con = duckdb.connect(str(P.db), read_only=True)
    c = con.execute(f"SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria FROM clase "
                    f"WHERE mes IN ({', '.join(map(str, meses))})").df()
    fr = get_meta(con, "fraccion_envios")
    con.close()
    return c, fr


def datos_mes_eval(tipo, t, features):
    ids, X, _ = datos.cargar_variables(tipo, [t], features)
    c, fr = clase_de([t])
    ct = ids.merge(c, on=["numero_de_cliente", "foto_mes"], how="left")["clase_ternaria"].to_numpy()
    return ids, X, ct, fr


def entrenamiento(tipo, t):
    meses = rango(201903, sumar(t, -2))
    ids, X, features = datos.cargar_variables(tipo, meses)
    c, _ = clase_de(meses)
    ids = ids.merge(c, on=["numero_de_cliente", "foto_mes"], how="left")
    if ids["clase_ternaria"].isna().any():
        raise RuntimeError(f"filas sin clase en {meses}")
    clase = ids["clase_ternaria"].to_numpy()
    y = np.isin(clase, CFG["modelo"]["positivos"])
    return meses, ids, X, y, clase, features


def correr_variante(variante, tipo, meses_eval):
    hechas = pd.read_parquet(RES) if RES.exists() else pd.DataFrame(columns=["variante", "mes", "semilla"])
    filas_out = [hechas] if len(hechas) else []
    for t in meses_eval:
        pend = [s for s in SEMILLAS if not ((hechas["variante"] == variante) & (hechas["mes"] == t) & (hechas["semilla"] == s)).any()]
        if not pend:
            continue
        t0 = time.perf_counter()
        meses, ids_tr, X, y, clase, features = entrenamiento(tipo, t)
        dtrain = construir_dataset(X, y, features)
        t_dataset = time.perf_counter() - t0
        ids, Xt, ct, fr = datos_mes_eval(tipo, t, features)
        k_fijo = round(fr * len(ct))
        log(f"{variante} {t}: {len(y)} filas de {meses[0]}-{meses[-1]}, {len(features)} variables, dataset {t_dataset:.0f} s")
        for s in pend:
            t1 = time.perf_counter()
            boosters, imp, fps = entrenar_modelos(X, y, clase, {**cfg_b(), "semillas": [s]}, features=features, dtrain=dtrain)
            t_train = time.perf_counter() - t1
            t2 = time.perf_counter()
            p = boosters[s].predict(Xt)
            t_pred = time.perf_counter() - t2
            curva = ganancia.curva(ct == "BAJA+2", p)
            fila = dict(variante=variante, mes=t, semilla=s, meses_train=f"{meses[0]}-{meses[-1]}",
                        filas_train=fps[str(s)]["filas"], hash_filas=fps[str(s)]["hash"], variables=len(features),
                        ganancia_corte=float(curva[k_fijo - 1]), envios_corte=k_fijo,
                        ganancia_maxima=float(curva.max()), envios_maximo=int(curva.argmax() + 1),
                        auc=ganancia.auc(np.isin(ct, ["BAJA+1", "BAJA+2"]), p),
                        seg_entrenar=t_train, seg_predecir=t_pred, seg_dataset_mes=t_dataset)
            np.save(P.data / f"prob_{variante}_{t}_{s}.npy", p.astype(np.float32))
            if variante == "base" and t == EVAL[0]:
                np.save(P.data / f"imp_base_{s}.npy", imp)
                (P.data / "features_base.json").write_text(json.dumps(features))
            filas_out.append(pd.DataFrame([fila]))
            hechas = pd.concat(filas_out, ignore_index=True)
            hechas.to_parquet(RES)
            log(f"{variante} {t} s{s}: ganancia {fila['ganancia_corte']:.1f} (máx {fila['ganancia_maxima']:.1f}) "
                f"AUC {fila['auc']:.4f} | {fila['filas_train']} filas, entrenar {t_train:.0f} s, predecir {t_pred:.1f} s")
        np.save(P.data / f"ids_{t}.npy", ids["numero_de_cliente"].to_numpy())
        del X, Xt, dtrain


def importancia():
    """Modelos base del primer mes evaluado (10 semillas): sirven para elegir las K variables y para chequear la referencia."""
    correr_variante("base", "rank", [EVAL[0]])
    features = json.loads((P.data / "features_base.json").read_text())
    imp = np.mean([np.load(P.data / f"imp_base_{s}.npy") for s in SEMILLAS], axis=0)
    por_var = {}
    for f, g in zip(features, imp):
        raiz = f
        for suf in SUFIJOS:
            if f.endswith(suf):
                raiz = f[: -len(suf)]
        por_var[raiz] = por_var.get(raiz, 0.0) + g
    orden = sorted(por_var.items(), key=lambda kv: -kv[1])
    total = sum(por_var.values())
    top = [k for k, _ in orden[:TOP_K]]
    (P.data / "top_variables.json").write_text(json.dumps(top))
    pd.DataFrame(orden, columns=["variable", "ganancia_importancia"]).assign(
        parte=lambda d: d["ganancia_importancia"] / total).to_csv(P.data / "importancia_base.csv", index=False)
    log(f"top {TOP_K} = {sum(v for _, v in orden[:TOP_K]) / total:.1%} de la importancia: {', '.join(top)}")


# ---------------------------------------------------------------------------------------------
def _pendiente(V, ventana):
    """Pendiente de mínimos cuadrados por fila sobre las últimas `ventana` columnas de V (NaN ignorado, >= 2 valores)."""
    W = V[:, -ventana:]
    x = np.arange(W.shape[1], dtype=np.float64)[None, :]
    ok = ~np.isnan(W)
    n = ok.sum(1)
    xm = np.where(ok, x, 0).sum(1) / np.maximum(n, 1)
    ym = np.where(ok, W, 0).sum(1) / np.maximum(n, 1)
    dx = np.where(ok, x - xm[:, None], 0)
    dy = np.where(ok, W - ym[:, None], 0)
    sxx = (dx * dx).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n >= 2) & (sxx > 0), (dx * dy).sum(1) / sxx, np.nan)


def variables_historia(m, top, leer):
    """Tabla de B (rank) de m + las variables nuevas. `leer(mes)` -> (ids ordenados, {col: valores rank}) o None."""
    tb = pq.read_table(P.variables / "rank" / f"{m}.parquet")
    ids = tb.column("numero_de_cliente").to_numpy()
    n = len(ids)
    hist = []                                   # meses m-5 .. m, alineados a los clientes de m
    for k in range(5, -1, -1):
        prev = leer(sumar(m, -k))
        if prev is None:
            hist.append(None)
            continue
        pids, X = prev
        pos = np.searchsorted(pids, ids).clip(0, len(pids) - 1)
        ok = pids[pos] == ids
        hist.append((ok, pos, X))
    nuevas = {}
    for c in top:
        V = np.full((n, 6), np.nan)
        for j, h in enumerate(hist):
            if h is not None:
                ok, pos, X = h
                V[:, j] = np.where(ok, X[c][pos], np.nan)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mx, mn = np.nanmax(V, 1), np.nanmin(V, 1)
        a = tb.column(c).to_numpy(zero_copy_only=False).astype(np.float64)
        b = tb.column(f"{c}_lag1").to_numpy(zero_copy_only=False).astype(np.float64)
        den = np.abs(a) + np.abs(b)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.where(den > 0, (a - b) / den, np.where(np.isnan(den), np.nan, 0.0))
        nuevas[f"{c}_max6"] = mx
        nuevas[f"{c}_rango6"] = mx - mn
        nuevas[f"{c}_pend4"] = _pendiente(V, 4)
        nuevas[f"{c}_relc1"] = rel
    for k, v in nuevas.items():
        tb = tb.append_column(k, pa.array(v.astype(np.float32), from_pandas=True))
    return tb


def variables():
    top = json.loads((P.data / "top_variables.json").read_text())
    con = conectar()
    columnas, anuladas = datos.columnas_esperadas(), datos.anuladas_por_mes(con)
    con.close()
    disponibles = set(datos.meses_historia())
    carpeta = P.variables / "hist"
    carpeta.mkdir(parents=True, exist_ok=True)
    tiempos = []
    for m in rango(201903, 201910):
        # como lo haría el pipeline en un mes: sin cache entre meses (lee y rankea los 6 meses de historia)
        t0 = time.perf_counter()
        cache = {}

        def leer(x):
            if x not in cache:
                cache[x] = datos._leer_mes(x, top, True, anuladas) if x in disponibles else None
            return cache[x]
        tb = variables_historia(m, top, leer)
        seg = time.perf_counter() - t0
        pq.write_table(tb, carpeta / f"{m}.parquet", compression="zstd")
        tiempos.append(dict(mes=m, segundos_variables_nuevas=seg, variables=tb.num_columns - 2))
        log(f"hist {m}: {tb.num_columns - 2} variables, nuevas en {seg:.1f} s")
    pd.DataFrame(tiempos).to_csv(P.data / "tiempo_variables.csv", index=False)


def chequear():
    """Controles: mismas filas/ids que base, nuevas bien calculadas en un cliente al azar contra el crudo."""
    top = json.loads((P.data / "top_variables.json").read_text())
    con = conectar()
    anuladas = datos.anuladas_por_mes(con)
    con.close()
    for m in rango(201903, 201910):
        a = pq.read_table(P.variables / "rank" / f"{m}.parquet")
        b = pq.read_table(P.variables / "hist" / f"{m}.parquet")
        assert a.column("numero_de_cliente").equals(b.column("numero_de_cliente")), m
        for c in a.column_names[2:]:
            assert a.column(c).equals(b.column(c)), (m, c)
    # recálculo independiente con pandas en 300 clientes de 201908 y 201903
    rng = np.random.default_rng(0)
    for m in (201903, 201905, 201908, 201910):
        b = pq.read_table(P.variables / "hist" / f"{m}.parquet").to_pandas().set_index("numero_de_cliente")
        muestra = rng.choice(b.index.to_numpy(), 300, replace=False)
        meses = [x for x in rango(sumar(m, -5), m) if x >= 201901]
        largos = []
        for x in meses:
            ids, X = datos._leer_mes(x, top, True, anuladas)
            d = pd.DataFrame({c: X[c] for c in top}, index=ids)
            d = d.reindex(muestra)
            d["mes"] = x
            largos.append(d.reset_index(names="numero_de_cliente"))
        L = pd.concat(largos)
        for c in top:
            w = L.pivot(index="numero_de_cliente", columns="mes", values=c).reindex(columns=meses)
            mx = w.max(axis=1, skipna=True)
            rg = mx - w.min(axis=1, skipna=True)
            w4 = w.iloc[:, -4:]

            def pend(r):
                y = r.to_numpy(float)
                x = np.arange(len(y))[-len(y):] + (4 - len(y))
                ok = ~np.isnan(y)
                return np.polyfit(x[ok], y[ok], 1)[0] if ok.sum() >= 2 and np.ptp(x[ok]) > 0 else np.nan
            pe = w4.apply(pend, axis=1)
            for nombre, esperado in ((f"{c}_max6", mx), (f"{c}_rango6", rg), (f"{c}_pend4", pe)):
                got = b.loc[muestra, nombre].astype(float)
                exp = esperado.reindex(muestra).astype(np.float32).astype(float)
                assert np.allclose(got, exp, rtol=1e-4, atol=1e-5, equal_nan=True), (m, nombre)
            a, l1 = b.loc[muestra, c].astype(float), b.loc[muestra, f"{c}_lag1"].astype(float)
            den = a.abs() + l1.abs()
            rel = np.where(den > 0, (a - l1) / den, np.where(den.isna(), np.nan, 0.0))
            assert np.allclose(b.loc[muestra, f"{c}_relc1"].astype(float), rel, rtol=1e-4, atol=1e-6, equal_nan=True), (m, c)
    log("chequeos OK: base idéntica dentro de hist; max6/rango6/pend4/relc1 coinciden con recálculo en pandas")


def correr():
    correr_variante("hist", "hist", EVAL)


if __name__ == "__main__":
    {"preparar": wf.preparar, "base": base, "importancia": importancia, "variables": variables,
     "chequear": chequear, "correr": correr}[sys.argv[1]]()
