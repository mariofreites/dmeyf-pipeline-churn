"""Variables de historia más larga (max6, rango6, pend4, relc1), lag vacío cuando falta un mes y PSI de B contra su
mes anterior. Las primeras pruebas usan un histórico chico armado a mano (no necesitan la base); las últimas, la base."""
import json
import shutil

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from churn import datos, reporte
from churn.config import CFG, rango, sumar

SUFIJOS = ("_max6", "_rango6", "_pend4", "_relc1")


# ---------------------------------------------------------------------------------------------
# Histórico chico: 3 clientes, una variable `v` (cantidad, no se rankea) y otra `mmonto` (monto, se rankea)
# ---------------------------------------------------------------------------------------------
VALORES = {  # cliente -> valores de v en 201901..201907 (None = el cliente no está ese mes)
    1: [1, 2, 3, 4, 5, 6, 7],
    2: [5, None, 3, 0, 0, 2, 9],
    3: [None, None, None, None, None, 4, 0],
}


def armar_historia(carpeta, meses_faltantes=()):
    shutil.rmtree(carpeta, ignore_errors=True)
    carpeta.mkdir(parents=True)
    for j, m in enumerate(rango(201901, 201907)):
        if m in meses_faltantes:
            continue
        filas = [(c, vals[j]) for c, vals in VALORES.items() if vals[j] is not None]
        pq.write_table(pa.table({
            "numero_de_cliente": pa.array([c for c, _ in filas], pa.int64()),
            "foto_mes": pa.array([m] * len(filas), pa.int32()),
            "v": pa.array([float(x) for _, x in filas]),
            "mmonto": pa.array([float(x) * 10 for _, x in filas]),
        }), carpeta / f"{m}.parquet")


def variables(tmp_path, monkeypatch, mes, faltantes=(), ranking=False):
    monkeypatch.setattr(datos.P, "historia", tmp_path / "historia")
    armar_historia(tmp_path / "historia", faltantes)
    t = datos._variables_mes(mes, ["v", "mmonto"], ranking, {}, set(datos.meses_historia()), {}, ["v", "mmonto"], {})
    return t.to_pandas().set_index("numero_de_cliente")


def test_historia_a_mano(tmp_path, monkeypatch):
    t = variables(tmp_path, monkeypatch, 201907)
    # cliente 1: 201902..201907 = 2..7
    assert t.loc[1, "v_max6"] == 7 and t.loc[1, "v_rango6"] == 5
    assert t.loc[1, "v_pend4"] == pytest.approx(1.0)                      # 4, 5, 6, 7
    assert t.loc[1, "v_relc1"] == pytest.approx((7 - 6) / (7 + 6))
    # cliente 2: 201902..201907 = (no está), 3, 0, 0, 2, 9
    assert t.loc[2, "v_max6"] == 9 and t.loc[2, "v_rango6"] == 9
    assert t.loc[2, "v_pend4"] == pytest.approx(np.polyfit([0, 1, 2, 3], [0, 0, 2, 9], 1)[0], rel=1e-6)
    assert t.loc[2, "v_relc1"] == pytest.approx((9 - 2) / (9 + 2))
    # cliente 3: solo 201906 = 4 y 201907 = 0
    assert t.loc[3, "v_max6"] == 4 and t.loc[3, "v_rango6"] == 4
    assert t.loc[3, "v_pend4"] == pytest.approx(-4.0)
    assert t.loc[3, "v_relc1"] == pytest.approx(-1.0)
    # lags de siempre
    assert t.loc[1, "v_lag1"] == 6 and t.loc[1, "v_lag2"] == 5 and t.loc[1, "v_delta1"] == 1


def test_historia_casos_borde(tmp_path, monkeypatch):
    t = variables(tmp_path, monkeypatch, 201905)
    # cliente 2 en 201905: 0 y antes 0 -> cambio relativo 0 (no vacío)
    assert t.loc[2, "v_relc1"] == 0
    t = variables(tmp_path, monkeypatch, 201906)
    # cliente 3 recién aparece: sin mes anterior el cambio relativo y la pendiente quedan vacíos; max y rango con lo que hay
    assert np.isnan(t.loc[3, "v_relc1"]) and np.isnan(t.loc[3, "v_pend4"])
    assert t.loc[3, "v_max6"] == 4 and t.loc[3, "v_rango6"] == 0
    # primer mes con menos de 6 de historia: 201903 usa 201901-201903
    t = variables(tmp_path, monkeypatch, 201903)
    assert t.loc[1, "v_max6"] == 3 and t.loc[1, "v_rango6"] == 2 and t.loc[1, "v_pend4"] == pytest.approx(1.0)


def test_historia_sobre_montos_rankeados(tmp_path, monkeypatch):
    # con ranking, la historia se calcula sobre el monto ya rankeado dentro de cada mes (lo mismo que ve el modelo)
    t = variables(tmp_path, monkeypatch, 201907, ranking=True)
    crudo = variables(tmp_path, monkeypatch, 201907, ranking=False)
    assert list(t.columns) == list(crudo.columns)
    assert t.loc[1, "mmonto"] <= 1 and t.loc[1, "mmonto_max6"] <= 1
    assert crudo.loc[1, "mmonto_max6"] == 70
    # v no es un monto: igual con y sin ranking
    for s in ("", "_lag1") + SUFIJOS:
        assert np.allclose(t[f"v{s}"], crudo[f"v{s}"], equal_nan=True)


def test_lag_vacio_si_falta_el_mes_anterior(tmp_path, monkeypatch):
    # falta 201906 en el histórico: el lag1 de 201907 queda vacío (antes tomaba 201905) y el lag2 es 201905
    t = variables(tmp_path, monkeypatch, 201907, faltantes=[201906])
    assert t["v_lag1"].isna().all() and t["v_delta1"].isna().all() and t["v_relc1"].isna().all()
    assert t.loc[1, "v_lag2"] == 5 and t.loc[2, "v_lag2"] == 0 and np.isnan(t.loc[3, "v_lag2"])
    # la historia salta el mes faltante: cliente 1 = 2, 3, 4, 5, (falta), 7
    assert t.loc[1, "v_max6"] == 7 and t.loc[1, "v_rango6"] == 5
    assert t.loc[1, "v_pend4"] == pytest.approx(np.polyfit([0, 1, 3], [4, 5, 7], 1)[0])
    # si el que falta es m-2 (201905): lag1 normal y lag2 vacío
    t = variables(tmp_path, monkeypatch, 201907, faltantes=[201905])
    assert t.loc[1, "v_lag1"] == 6 and t["v_lag2"].isna().all()


def test_cliente_que_no_estuvo_el_mes_anterior_sigue_igual(tmp_path, monkeypatch):
    # si el MES está pero el cliente no estuvo (cliente 2 en 201902), el lag1 de 201903 sigue siendo su fila anterior
    t = variables(tmp_path, monkeypatch, 201903)
    assert t.loc[2, "v_lag1"] == 5 and np.isnan(t.loc[2, "v_lag2"])


def test_config_historia():
    hist = datos.variables_historia()
    assert len(hist) == 40 and len(set(hist)) == 40
    assert hist[0] == "ctrx_quarter"


def test_b_con_10_a_20_semillas():
    s = CFG["estrategias"]
    assert len(s["B"]["semillas"]) == 20 and len(set(s["B"]["semillas"])) == 20
    assert s["B"]["semillas_min"] == 10
    assert len(s["A"]["semillas"]) == len(s["C"]["semillas"]) == 10
    assert s["B"]["semillas"][:10] == s["A"]["semillas"] == s["C"]["semillas"]
    assert s["B"]["ventana_meses"] == 6 and s["B"]["fraccion_continua"] == 0.10
    assert CFG["modelo"]["positivos"] == ["BAJA+1", "BAJA+2"]


# ---------------------------------------------------------------------------------------------
# PSI de B contra su propio mes anterior
# ---------------------------------------------------------------------------------------------
def consultas(pred):
    con = duckdb.connect()
    con.register("predicciones", pred)
    return lambda sql: con.execute(sql).df()


def test_psi_de_b_contra_su_mes_anterior():
    rng = np.random.default_rng(0)
    filas = []
    base = rng.beta(1, 30, 5000)
    for m, desplazamiento in ((201911, 0), (201912, 0), (202001, 0.05), (202002, 0.05), (202003, 0.05)):
        for e in ("A", "B", "C"):
            p = base + (desplazamiento if e == "B" else 0)   # B se corre en 202001 y después se queda quieta
            filas.append(pd.DataFrame({"mes": m, "estrategia": e, "numero_de_cliente": np.arange(5000), "probabilidad": p}))
    q = consultas(pd.concat(filas, ignore_index=True))
    psi = reporte._psi_score(q, ["A", "B", "C"], [202001, 202002, 202003])
    assert psi["A"] == {"202001": 0, "202002": 0, "202003": 0}
    # B: salta en 202001 contra 201912 y después queda estable contra su mes anterior (contra 2019 seguiría alta)
    assert psi["B"]["202001"] > CFG["chequeos"]["psi_alerta"]
    assert psi["B"]["202002"] == 0 and psi["B"]["202003"] == 0


def test_psi_cubos_igual_que_el_de_sql():
    # misma cuenta que la de A y C (cubos p <= borde de los deciles de la referencia)
    rng = np.random.default_rng(1)
    ref, act = rng.beta(1, 30, 3000), rng.beta(1, 20, 3000)
    pred = pd.concat([pd.DataFrame({"mes": 201912, "estrategia": "A", "numero_de_cliente": 1, "probabilidad": ref}),
                      pd.DataFrame({"mes": 202001, "estrategia": "A", "numero_de_cliente": 1, "probabilidad": act})])
    sql = reporte._psi_score(consultas(pred), ["A"], [202001])["A"]["202001"]
    assert reporte._psi_cubos(ref, act) == pytest.approx(sql, abs=1e-4)


# ---------------------------------------------------------------------------------------------
# Con la base (bootstrap 5 %)
# ---------------------------------------------------------------------------------------------
def test_a_b_c_usan_las_mismas_variables(pipe):
    features = {}
    for e in ("A", "B", "C"):
        versiones = sorted(p for p in (pipe.raiz / "modelos" / e).glob("v*") if (p / "meta.json").exists())
        meta = json.loads((versiones[-1] / "meta.json").read_text())
        features[e] = meta["features"]
        assert len(meta["semillas"]) == 10, e
    assert features["A"] == features["B"] == features["C"]
    hist = datos.variables_historia()
    nuevas = [f"{c}{s}" for c in hist for s in SUFIJOS]
    assert set(nuevas) <= set(features["A"])
    assert features["A"][-len(nuevas):] == nuevas                    # al final, como en el experimento
    esquema = json.loads((pipe.raiz / "data" / "esquema.json").read_text())
    assert len(features["A"]) == 5 * len(esquema) + 4 * len(hist)
    for tipo in datos.TIPOS:
        assert pq.read_schema(pipe.raiz / "data" / "variables" / tipo / "201912.parquet").names[2:] == features["A"]


RECALCULO = r"""
import json, sys
import duckdb, numpy as np, pandas as pd, pyarrow.parquet as pq
from churn import datos
from churn.config import P, rango, sumar

con = duckdb.connect(str(P.db), read_only=True)
anuladas = datos.anuladas_por_mes(con)
con.close()
hist = datos.variables_historia()
rng = np.random.default_rng(0)
problemas = []
for tipo, ranking in datos.TIPOS.items():
    for m in (201903, 201905, 201908, 201910, 201912):
        b = pq.read_table(P.variables / tipo / f"{m}.parquet").to_pandas().set_index("numero_de_cliente")
        muestra = rng.choice(b.index.to_numpy(), min(300, len(b)), replace=False)
        meses = [x for x in rango(sumar(m, -5), m) if x >= 201901]
        largos = []
        for x in meses:
            ids, X = datos._leer_mes(x, hist, ranking, anuladas)
            d = pd.DataFrame({c: X[c] for c in hist}, index=ids).reindex(muestra)
            d["mes"] = x
            largos.append(d.reset_index(names="numero_de_cliente"))
        L = pd.concat(largos)
        for c in hist:
            w = L.pivot(index="numero_de_cliente", columns="mes", values=c).reindex(columns=rango(sumar(m, -5), m))
            mx = w.max(axis=1, skipna=True)
            rg = mx - w.min(axis=1, skipna=True)
            def pend(r):
                y = r.to_numpy(float)
                x = np.arange(4)
                ok = ~np.isnan(y)
                return np.polyfit(x[ok], y[ok], 1)[0] if ok.sum() >= 2 else np.nan
            pe = w.iloc[:, -4:].apply(pend, axis=1)
            a, l1 = b.loc[muestra, c].astype(float), b.loc[muestra, f"{c}_lag1"].astype(float)
            den = a.abs() + l1.abs()
            rel = pd.Series(np.where(den > 0, (a - l1) / den, np.where(den.isna(), np.nan, 0.0)), index=muestra)
            for nombre, esperado, tol in ((f"{c}_max6", mx, 1e-5), (f"{c}_rango6", rg, 1e-5), (f"{c}_pend4", pe, 1e-5),
                                          (f"{c}_relc1", rel, 1e-6)):
                got = b.loc[muestra, nombre].astype(float).to_numpy()
                exp = esperado.reindex(muestra).astype(np.float32).astype(float).to_numpy()
                if not np.allclose(got, exp, rtol=1e-4, atol=tol, equal_nan=True):
                    problemas.append(f"{tipo} {m} {nombre}")
print("RESULTADO: " + (" | ".join(problemas[:20]) or "IGUALES"))
"""


def test_historia_recalculada_con_pandas(pipe):
    """Las variables de historia de la base, recalculadas por otro camino (pandas) en 300 clientes de 5 meses."""
    import os
    import subprocess
    import sys
    env = {**os.environ, "CHURN_HOME": str(pipe.raiz)}
    r = subprocess.run([sys.executable, "-c", RECALCULO], cwd=pipe.raiz, env=env, capture_output=True, text=True,
                       timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    assert [l for l in r.stdout.splitlines() if l.startswith("RESULTADO: ")][-1] == "RESULTADO: IGUALES"
