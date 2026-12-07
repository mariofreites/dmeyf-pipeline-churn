"""Walk forward con 2019 para probar mejoras del modelo sin tocar el pipeline (resultados en EXPERIMENTOS.md).

Arma su propia carpeta (CHURN_HOME) con todos los clientes de 2019 y compara variantes con los mismos meses, las mismas
semillas y las mismas filas de entrenamiento:
  base        las variables del pipeline para B y C: originales + lag1, delta1, lag2, delta2, montos con ranking de cero fijo
  nuevas      base + 11 atributos nuevos de c9923 (primera competencia) con sus lags y deltas
  fe          nuevas + promedio y pendiente de 3 meses (_avg3, _slope3) de cada campo base y de los 11 nuevos
  peso3       base, con peso 3 a BAJA+2 al entrenar
  visamaster  base + los 14 montos de Visa y Master sumados (mtc_*), con sus lags y deltas

Para cada mes t de 201906 a 201910 se entrena con 201903 .. t-2 (el hueco de 2 meses del pipeline) y se puntúa t con
todos sus clientes. Entrenamiento con todas las bajas y un 5 % de CONTINUA, sorteado por (semilla, mes): igual en todas
las variantes. Hiperparámetros del baseline (config.yaml), min_data_in_leaf escalado a las filas, como el pipeline.
Ganancia con el corte del pipeline (misma proporción de clientes, 3,2 %), y además la óptima y el AUC.

    mkdir ~/lab_wf && cp config.yaml ~/lab_wf/
    export CHURN_HOME=~/lab_wf WF_VARIANTES="base peso3" WF_SEMILLAS=5
    uv run python experimentos/walk_forward/wf.py preparar     # 2019 con todos los clientes, chequeos y clase
    uv run python experimentos/walk_forward/wf.py variables    # variables de cada variante (minutos por mes)
    uv run python experimentos/walk_forward/wf.py correr       # retoma lo que falte si se corta
    uv run python experimentos/walk_forward/wf.py resumir      # tablas por mes y comparación contra base
"""
import json
import os
import sys
import time

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from churn import chequeos, datos, ganancia
from churn.config import CFG, P, NUM_THREADS, rango, sumar
from churn.db import conectar, set_meta, get_meta
from churn.estrategias import PARAMS_FIJOS
from churn.pipeline import dataset

MESES_VAR = rango(201903, 201910)
EVAL = [int(x) for x in os.environ.get("WF_EVAL", "201906 201907 201908 201909 201910").split()]
SEMILLAS = [101737, 303011, 602909, 707717, 906007, 568318, 641463, 591763, 616818, 193376,
            100003, 200003, 300007, 400009, 500009, 600011, 700001, 800011, 900001, 999983][:int(os.environ.get("WF_SEMILLAS", "5"))]
FRACCION = 0.05
VARIANTES = os.environ.get("WF_VARIANTES", "base nuevas fe").split()
RES = P.data / "wf_fe.parquet"
CON_VARIABLES_DE = {"peso3": "base"}            # variantes que usan las variables de otra
PESO_BAJA2 = {"peso3": 3.0}                     # peso de BAJA+2 en el entrenamiento (el resto, 1)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
def preparar():
    """Pasos 1 y 2 del bootstrap con todos los clientes (histórico, chequeos de 2019, clase) y la proporción del corte."""
    P.crear()
    con = conectar()
    if con.execute("SELECT count(*) FROM registro").fetchone()[0]:
        log("ya preparado")
        return
    desde, hasta = CFG["datos"]["meses_bootstrap"]
    log(f"histórico {desde}-{hasta}")
    con.execute(f"CREATE TEMP TABLE crudo AS SELECT * FROM read_csv('{dataset().as_posix()}', sample_size = -1) "
                f"WHERE foto_mes BETWEEN {desde} AND {hasta}")
    columnas = [r[0] for r in con.execute("DESCRIBE crudo").fetchall() if r[0] not in ("numero_de_cliente", "foto_mes")]
    P.esquema.write_text(json.dumps(columnas))
    for m in rango(desde, hasta):
        con.execute(f"COPY (SELECT * FROM crudo WHERE foto_mes = {m} ORDER BY numero_de_cliente) "
                    f"TO '{datos.archivo_historia(m).as_posix()}' (FORMAT parquet)")
        n = con.execute(f"SELECT count(*) FROM crudo WHERE foto_mes = {m}").fetchone()[0]
        con.execute("INSERT INTO registro VALUES (?, 'bootstrap', ?, now(), now(), 'bootstrap', 0)", [m, n])
    con.execute("DROP TABLE crudo")
    log("chequeos y clase")
    chequeos.armar_referencia(con)
    for m in rango(desde, hasta):
        chequeos.chequear_mes(con, m)
    datos.actualizar_clase(con)
    n_base = con.execute(f"SELECT filas FROM registro WHERE mes = {CFG['corte']['mes_baseline']}").fetchone()[0]
    set_meta(con, "fraccion_envios", CFG["corte"]["envios_baseline"] / n_base)
    con.close()


# ---------------------------------------------------------------------------------------------
def _suma(*cols):
    """Suma con NA = 0, salvo que todos sean NA."""
    return f"CASE WHEN coalesce({', '.join(cols)}) IS NULL THEN NULL ELSE {' + '.join(f'coalesce({c}, 0)' for c in cols)} END"


def _activo(*cols):
    """1 si alguna fuente > 0; 0 si todas son 0; NA si ninguna es > 0 y alguna es NA."""
    alguna = " OR ".join(f"{c} > 0" for c in cols)
    todas = " AND ".join(f"{c} = 0" for c in cols)
    return f"CASE WHEN {alguna} THEN 1 WHEN {todas} THEN 0 ELSE NULL END"


PRODUCTOS = {
    "tarjetas": ["ctarjeta_visa", "ctarjeta_master"],
    "sueldo": ["cpayroll_trx", "cpayroll2_trx"],
    "debitos": ["ccuenta_debitos_automaticos", "ctarjeta_visa_debitos_automaticos", "ctarjeta_master_debitos_automaticos"],
    "pagos": ["cpagodeservicios", "cpagomiscuentas"],
    "prestamos": ["cprestamos_personales", "cprestamos_prendarios", "cprestamos_hipotecarios"],
    "inversiones": ["cplazo_fijo", "cinversion1", "cinversion2"],
    "seguros": ["cseguro_vida", "cseguro_auto", "cseguro_vivienda", "cseguro_accidentes_personales"],
    "caja": ["ccaja_seguridad"],
}

# los 11 atributos de c9923 que no dependen del mes anterior se calculan en `n1`; los otros 3, en `n2`
NUEVAS_1 = {
    "mfondos_pesos_total": _suma("mcaja_ahorro", "mcuenta_corriente", "mplazo_fijo_pesos"),
    "ctc_transacciones_total": _suma("ctarjeta_visa_transacciones", "ctarjeta_master_transacciones"),
    "mtc_saldo_total": _suma("Visa_msaldototal", "Master_msaldototal"),
    "mmargen_activo_pasivo": "mactivos_margen - mpasivos_margen",
    "mtc_pagominimo_total": _suma("Visa_mpagominimo", "Master_mpagominimo"),
    "rtc_saldo_limite": f"({_suma('Visa_msaldototal', 'Master_msaldototal')}) / nullif({_suma('Visa_mlimitecompra', 'Master_mlimitecompra')}, 0)",
    "rdigital_trx": (f"({_suma('chomebanking_transacciones', 'cmobile_app_trx')}) / nullif({_suma('chomebanking_transacciones', 'cmobile_app_trx', 'ccallcenter_transacciones', 'ccajas_transacciones', 'catm_trx', 'catm_trx_other')}, 0)"),
    "mpatrimonio_neto": (f"({_suma('mcuentas_saldo', 'mplazo_fijo_pesos', 'mplazo_fijo_dolares', 'minversion1_pesos', 'minversion1_dolares', 'minversion2')}) - "
                         f"({_suma('mprestamos_personales', 'mprestamos_prendarios', 'mprestamos_hipotecarios', 'Visa_msaldototal', 'Master_msaldototal')})"),
}
NUEVAS_2 = ["cproductos_perdidos", "tperdio_payroll", "tinicio_comision"]
NUEVAS = list(NUEVAS_1) + NUEVAS_2


def sql_variables(archivos, mes, columnas, anuladas, variante):
    """Como datos._sql_variables con ranking, más las variables nuevas (variante nuevas) y _avg3/_slope3 (variante fe)."""
    if variante == "base":
        return datos._sql_variables(archivos, [mes], columnas, True, anuladas)
    base = []
    for c in columnas:
        meses_nulos = sorted(m for m, cols in anuladas.items() if c in cols)
        expr = f'CASE WHEN foto_mes IN ({", ".join(map(str, meses_nulos))}) THEN NULL ELSE "{c}" END' if meses_nulos else f'"{c}"'
        base.append(f'CAST({expr} AS DOUBLE) AS "{c}"')
    if variante == "visamaster":
        sufijos = [c[len("Visa_"):] for c in columnas if c.startswith("Visa_m") and f"Master_{c[len('Visa_'):]}" in columnas]
        extra = {f"mtc_{x[1:]}": _suma(f'"Visa_{x}"', f'"Master_{x}"') for x in sufijos}
        cols_extra, n1, act, n2 = list(extra), ", ".join(f"{e} AS {k}" for k, e in extra.items()), "1 AS _x", "1 AS _y"
    else:
        cols_extra = NUEVAS
        n1 = ", ".join(f"{e} AS {k}" for k, e in NUEVAS_1.items())
        act = ", ".join(f"{_activo(*cols)} AS act_{k}" for k, cols in PRODUCTOS.items())
    w = "OVER (PARTITION BY numero_de_cliente ORDER BY foto_mes)"
    perdidos = "0" if variante == "visamaster" else " + ".join(f"CASE WHEN lag(act_{k}) {w} = 1 AND act_{k} = 0 THEN 1 ELSE 0 END" for k in PRODUCTOS)
    n2 = n2 if variante == "visamaster" else (f"CASE WHEN lag(foto_mes) {w} IS NULL THEN NULL ELSE {perdidos} END AS cproductos_perdidos, "
          f"CASE WHEN lag(foto_mes) {w} IS NULL OR lag(cpayroll_trx) {w} IS NULL OR cpayroll_trx IS NULL THEN NULL "
          f"     WHEN lag(cpayroll_trx) {w} > 0 AND cpayroll_trx = 0 THEN 1 ELSE 0 END AS tperdio_payroll, "
          f"CASE WHEN lag(foto_mes) {w} IS NULL OR lag(mcomisiones_mantenimiento) {w} IS NULL OR mcomisiones_mantenimiento IS NULL THEN NULL "
          f"     WHEN mcomisiones_mantenimiento > 0 AND lag(mcomisiones_mantenimiento) {w} <= 0 THEN 1 ELSE 0 END AS tinicio_comision")
    todas = list(columnas) + cols_extra
    rank = []
    for c in todas:
        q = f'"{c}"'
        if datos.es_monto(c):
            wr = f"PARTITION BY foto_mes, sign({q})"
            rank.append(f"CASE WHEN {q} > 0 THEN rank() OVER ({wr} ORDER BY {q}) / count(*) OVER ({wr}) "
                        f"WHEN {q} < 0 THEN -(rank() OVER ({wr} ORDER BY {q} DESC)) / count(*) OVER ({wr}) ELSE {q} END AS {q}")
        else:
            rank.append(q)
    salida = []
    for c in todas:
        salida.append(f'CAST("{c}" AS FLOAT) AS "{c}"')
        for k in (1, 2):
            salida.append(f'CAST(lag("{c}", {k}) OVER w AS FLOAT) AS "{c}_lag{k}"')
            salida.append(f'CAST("{c}" - lag("{c}", {k}) OVER w AS FLOAT) AS "{c}_delta{k}"')
        if variante == "fe":
            salida.append(f'CAST(CASE WHEN count("{c}") OVER w3 >= 2 THEN avg("{c}") OVER w3 END AS FLOAT) AS "{c}_avg3"')
            salida.append(f'CAST(CASE WHEN count("{c}") OVER w3 >= 2 THEN regr_slope("{c}", periodo) OVER w3 END AS FLOAT) AS "{c}_slope3"')
    lista = ", ".join(f"'{a}'" for a in archivos)
    return f"""
        WITH b AS (
            SELECT CAST(numero_de_cliente AS BIGINT) AS numero_de_cliente, CAST(foto_mes AS INTEGER) AS foto_mes, {", ".join(base)}
            FROM read_parquet([{lista}], union_by_name = true)
        ), b1 AS (SELECT *, {n1}, {act} FROM b
        ), b2 AS (SELECT *, {n2} FROM b1
        ), r AS (
            SELECT numero_de_cliente, foto_mes, (foto_mes // 100) * 12 + foto_mes % 100 AS periodo, {", ".join(rank)} FROM b2
        )
        SELECT * EXCLUDE (periodo) FROM (
            SELECT numero_de_cliente, foto_mes, periodo, {", ".join(salida)}
            FROM r WINDOW w AS (PARTITION BY numero_de_cliente ORDER BY foto_mes),
                          w3 AS (PARTITION BY numero_de_cliente ORDER BY foto_mes ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
        ) WHERE foto_mes = {mes}
        ORDER BY numero_de_cliente
    """


def variables():
    con = conectar()
    con.execute("SET preserve_insertion_order = false")
    columnas = datos.columnas_esperadas()
    anuladas = datos.anuladas_por_mes(con)
    disponibles = set(datos.meses_historia())
    for v in VARIANTES:
        if v in CON_VARIABLES_DE:
            continue
        destino = P.variables / v
        destino.mkdir(parents=True, exist_ok=True)
        for m in MESES_VAR:
            if (destino / f"{m}.parquet").exists():
                continue
            t0 = time.perf_counter()
            archivos = [datos.archivo_historia(x).as_posix() for x in (sumar(m, -2), sumar(m, -1), m) if x in disponibles]
            tmp = destino / f"{m}.parquet.tmp"
            if v == "base":   # las del pipeline, con su versión rápida (segundos por mes)
                pq.write_table(datos._variables_mes(m, columnas, True, anuladas, disponibles, {}), tmp, compression="zstd")
            else:
                con.execute(f"COPY ({sql_variables(archivos, m, columnas, anuladas, v)}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
            tmp.replace(destino / f"{m}.parquet")
            ncol = len(pq.read_schema(destino / f"{m}.parquet")) - 2
            log(f"{v} {m}: {ncol} variables, {time.perf_counter() - t0:.0f} s")
    con.close()


# ---------------------------------------------------------------------------------------------
def correr():
    con = duckdb.connect(str(P.db), read_only=True)
    clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201903 AND 201910").df()
    fraccion_envios = get_meta(con, "fraccion_envios")
    con.close()
    clase = {int(m): g.set_index("numero_de_cliente")["clase_ternaria"] for m, g in clase.groupby("mes")}
    hechas = pd.read_parquet(RES) if RES.exists() else pd.DataFrame(columns=["variante", "mes", "semilla"])
    filas_out = [hechas] if len(hechas) else []
    hp = {**PARAMS_FIJOS, **CFG["modelo"]["hiperparametros"], "num_threads": NUM_THREADS}

    for v in VARIANTES:
        cache = {}   # mes -> (X de las filas que usa alguna semilla, clase, sorteo por semilla)

        def entrenamiento(m):
            if m not in cache:
                ids, X, features = datos.cargar_variables(CON_VARIABLES_DE.get(v, v), [m])
                c = clase[m].reindex(ids["numero_de_cliente"].to_numpy()).to_numpy()
                # sorteo de CONTINUA propio de cada (mes, semilla): igual en las tres variantes
                u = np.stack([np.random.default_rng([s, m]).random(len(c)) for s in SEMILLAS], axis=1)
                usa = (c != "CONTINUA")[:, None] | (u < FRACCION)
                keep = usa.any(axis=1)
                cache[m] = (X[keep], c[keep], usa[keep], features)
            return cache[m]

        for t in EVAL:
            pend = [s for s in SEMILLAS if not ((hechas["variante"] == v) & (hechas["mes"] == t) & (hechas["semilla"] == s)).any()]
            if not pend:
                continue
            meses = rango(201903, sumar(t, -2))
            partes = [entrenamiento(m) for m in meses]
            features = partes[0][3]
            Xtr = np.concatenate([p[0] for p in partes])
            ctr = np.concatenate([p[1] for p in partes])
            usa = np.concatenate([p[2] for p in partes])
            ids, Xt, ft = datos.cargar_variables(CON_VARIABLES_DE.get(v, v), [t], features)
            ct = clase[t].reindex(ids["numero_de_cliente"].to_numpy()).to_numpy()
            k_fijo = round(fraccion_envios * len(ct))
            for j, s in enumerate(SEMILLAS):
                if s not in pend:
                    continue
                t0 = time.perf_counter()
                filas = usa[:, j]
                y = np.isin(ctr[filas], ["BAJA+1", "BAJA+2"]).astype(np.float32)
                params = {**hp, "seed": s, "bagging_seed": s, "feature_fraction_seed": s}
                params["num_leaves"] = int(params["num_leaves"])
                params["min_data_in_leaf"] = max(20, int(round(params["min_data_in_leaf"] * filas.sum() / CFG["modelo"]["filas_baseline"])))
                peso = np.where(ctr[filas] == "BAJA+2", PESO_BAJA2.get(v, 1.0), 1.0)
                d = lgb.Dataset(Xtr[filas], label=y, weight=peso, feature_name=features, params={"max_bin": 31, "verbose": -1})
                b = lgb.train(params, d, num_boost_round=CFG["modelo"]["iteraciones"])
                p = b.predict(Xt, num_threads=NUM_THREADS)
                curva = ganancia.curva(ct == "BAJA+2", p)
                fila = dict(variante=v, mes=t, semilla=s, meses_train=f"{meses[0]}-{meses[-1]}", filas_train=int(filas.sum()),
                            variables=len(features), ganancia_fija=float(curva[k_fijo - 1]), envios_fijo=k_fijo,
                            ganancia_optima=float(curva.max()), envios_optimos=int(curva.argmax() + 1),
                            auc=ganancia.auc(np.isin(ct, ["BAJA+1", "BAJA+2"]), p), segundos=time.perf_counter() - t0)
                np.save(P.data / f"prob_{v}_{t}_{s}.npy", p.astype(np.float32))
                filas_out.append(pd.DataFrame([fila]))
                pd.concat(filas_out, ignore_index=True).to_parquet(RES)
                log(f"{v} {t} s{s}: ganancia {fila['ganancia_fija']:.1f} (óptima {fila['ganancia_optima']:.1f}) "
                    f"AUC {fila['auc']:.4f} | {fila['filas_train']} filas, {len(features)} vars, {fila['segundos']:.0f} s")
            del Xtr, Xt
        cache.clear()


def resumir():
    r = pd.read_parquet(RES)
    r = r[r["semilla"].isin(SEMILLAS) & r["variante"].isin(VARIANTES)]
    con = duckdb.connect(str(P.db), read_only=True)
    fr = get_meta(con, "fraccion_envios")
    clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201906 AND 201910").df()
    con.close()
    # ensamble de las 5 semillas por variante y mes (promedio de probabilidades)
    ens = []
    for (v, t), g in r.groupby(["variante", "mes"]):
        ids = pq.read_table(P.variables / CON_VARIABLES_DE.get(v, v) / f"{t}.parquet", columns=["numero_de_cliente"]).column(0).to_numpy()
        ct = clase[clase["mes"] == t].set_index("numero_de_cliente")["clase_ternaria"].reindex(ids).to_numpy()
        p = np.mean([np.load(P.data / f"prob_{v}_{t}_{s}.npy") for s in g["semilla"]], axis=0)
        c = ganancia.curva(ct == "BAJA+2", p)
        ens.append(dict(variante=v, mes=t, ganancia_fija=c[round(fr * len(ct)) - 1], ganancia_optima=c.max(),
                        auc=ganancia.auc(np.isin(ct, ["BAJA+1", "BAJA+2"]), p)))
    ens = pd.DataFrame(ens)
    print("\n== Ensamble de 5 semillas: ganancia con el corte del pipeline (millones) ==")
    print(ens.pivot(index="mes", columns="variante", values="ganancia_fija")[VARIANTES].round(1).to_string())
    print("\n== Ensamble: ganancia óptima ==")
    print(ens.pivot(index="mes", columns="variante", values="ganancia_optima")[VARIANTES].round(1).to_string())
    print("\n== Ensamble: AUC ==")
    print(ens.pivot(index="mes", columns="variante", values="auc")[VARIANTES].round(4).to_string())
    print("\n== Semilla por semilla, contra base (pares mes-semilla) ==")
    ancha = r.pivot_table(index=["mes", "semilla"], columns="variante", values="ganancia_fija")
    for v in VARIANTES[1:]:
        if v not in ancha:
            continue
        d = (ancha[v] - ancha["base"]).dropna()
        por_mes = d.groupby(level="mes").mean()
        tstat = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
        print(f"{v}: dif media {d.mean():+.2f} M ({d.mean() / ancha['base'].mean():+.1%}), t = {tstat:.2f}, "
              f"gana en {(d > 0).sum()} de {len(d)} pares y en {(por_mes > 0).sum()} de {len(por_mes)} meses")
        print("   por mes:", ", ".join(f"{m} {x:+.1f}" for m, x in por_mes.items()))
    print("\n== Tiempo medio de entrenamiento + predicción por semilla (s) ==")
    print(r.groupby("variante")["segundos"].mean().round(0).to_string())
    ens.to_csv(P.data / "wf_fe_ensamble.csv", index=False)
    r.to_csv(P.data / "wf_fe_semillas.csv", index=False)


if __name__ == "__main__":
    {"preparar": preparar, "variables": variables, "correr": correr, "resumir": resumir}[sys.argv[1]]()
