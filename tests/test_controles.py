"""Controles de scoring y salida: solo alertan. Los unitarios no necesitan datos; el último usa la base de prueba."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from churn import controles
from churn.db import TABLAS, set_meta


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute(TABLAS)
    set_meta(c, "fraccion_envios", 0.1)
    return c


def alertas(con, severidad=None):
    q = "SELECT severidad, mensaje FROM alertas" + (f" WHERE severidad = '{severidad}'" if severidad else "")
    return con.execute(q).df()


def salida_ok(n=100, k=10, seed=0):
    p = np.sort(np.random.default_rng(seed).random(n))[::-1]
    return pd.DataFrame({"numero_de_cliente": np.arange(1, n + 1), "probabilidad": p,
                         "enviar": (np.arange(n) < k).astype(int), "prob_A": p, "prob_B": p / 2})


def test_salida_correcta_no_alerta(con, tmp_path, monkeypatch):
    s = salida_ok()
    pq = tmp_path / "m.parquet"
    s[["numero_de_cliente"]].to_parquet(pq)
    monkeypatch.setattr(controles, "archivo_historia", lambda mes: pq)
    ruta = tmp_path / "churn_202001.csv"
    s.to_csv(ruta, index=False)
    controles.controlar_salida(con, 202001, ruta, "B")
    assert alertas(con).empty


def test_ids_faltantes_sobrantes_y_repetidos(con, tmp_path, monkeypatch):
    pq = tmp_path / "m.parquet"
    pd.DataFrame({"numero_de_cliente": np.arange(1, 101)}).to_parquet(pq)
    monkeypatch.setattr(controles, "archivo_historia", lambda mes: pq)
    s = salida_ok()
    s.loc[0, "numero_de_cliente"] = 999    # falta el 1 y sobra el 999
    s.loc[1, "numero_de_cliente"] = 3      # el 3 repetido y falta el 2
    controles.control_ids(con, 202001, s)
    m = alertas(con, "alta")["mensaje"].iloc[0]
    assert "2 faltan, 1 sobran, 1 repetidos" in m


def test_probabilidades_invalidas(con):
    s = salida_ok()
    s.loc[0, "probabilidad"] = np.nan
    s.loc[1, "probabilidad"] = 1.5
    s["prob_B"] = 0.3
    controles.control_probabilidades(con, 202001, s)
    m = " | ".join(alertas(con, "alta")["mensaje"])
    assert "1 vacías" in m and "1 fuera de [0, 1]" in m and "prob_B: todas iguales" in m


def test_enviar_proporcion_valores_y_orden(con):
    s = salida_ok()
    s.loc[50, "enviar"] = 1                       # 11 envíos en lugar de 10, y uno fuera del top
    controles.control_enviar(con, 202001, s)
    m = " | ".join(alertas(con, "media")["mensaje"])
    assert "11 envíos" in m and "más probabilidad" in m
    s.loc[3, "enviar"] = 2
    controles.control_enviar(con, 202001, s)
    assert "no son 0 ni 1" in " | ".join(alertas(con, "alta")["mensaje"])


def _previo(con, s, mes, estrategia="B", decision=True):
    df = pd.DataFrame({"mes": mes, "estrategia": estrategia, "numero_de_cliente": s["numero_de_cliente"],
                       "probabilidad": s["probabilidad"], "rank": np.arange(1, len(s) + 1), "enviar": s["enviar"]})
    con.execute("INSERT INTO predicciones SELECT * FROM df")
    if decision:
        con.execute("INSERT INTO decisiones VALUES (?, ?, 'x')", [mes, estrategia])


def test_sin_cambio_no_alerta_y_cambio_fuerte_si(con):
    s = salida_ok(1000, 100)
    _previo(con, s, 201912, decision=False)        # el mes del bootstrap no tiene decisión: se compara con B
    controles.control_cambio(con, 202001, s, "B")
    assert alertas(con).empty
    otra = s.copy()
    otra["probabilidad"] = otra["probabilidad"] ** 4         # otro score: media -80 %
    otra["enviar"] = 0
    otra.loc[otra.index[-100:], "enviar"] = 1               # contacta a otros clientes
    controles.control_cambio(con, 202001, otra, "B")
    m = " | ".join(alertas(con, "media")["mensaje"])
    assert "cambió mucho" in m and "solo el 0%" in m


def test_un_control_que_falla_no_corta(con):
    controles._seguro(con, 202001, "roto", lambda c, m: 1 / 0)
    assert "no pudo correr" in alertas(con, "baja")["mensaje"].iloc[0]


def test_tiempo_cercano_al_limite(con):
    limite = controles.CFG["limite_minutos"] * 60
    controles.controlar_tiempo(con, 202001, 0.5 * limite)
    controles.controlar_tiempo(con, 202001, 1.1 * limite)   # pasado el límite ya alerta el pipeline (alta)
    assert alertas(con).empty
    controles.controlar_tiempo(con, 202001, 0.9 * limite)
    assert "cerca del límite" in alertas(con, "media")["mensaje"].iloc[0]


def test_mes_normal_sin_alertas_de_salida(pipe):
    pipe.copiar("202001.csv", pipe.mes(202001))
    pipe.churn("run")
    assert pipe.estado(202001) == "ok"
    a = pipe.sql("SELECT severidad, mensaje FROM alertas WHERE mes = 202001 AND paso = 'salida'")
    assert a.empty, a.to_string()
