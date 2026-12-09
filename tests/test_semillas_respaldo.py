"""Semillas adaptables de B y respaldo al bucket. Las primeras pruebas no necesitan la base; las demás corren el
pipeline sobre una copia de la base (ver conftest.py)."""
import json
from pathlib import Path

import duckdb
import numpy as np

from churn import pipeline
from churn.config import CFG
from churn.db import TABLAS
from churn.estrategias import entrenar_modelos


def _datos(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = X[:, 0] + rng.normal(size=n) > 1
    clase = np.where(y, "BAJA+2", "CONTINUA")
    return X, y, clase


def _cfg(semillas):
    return {"semillas": semillas, "iteraciones": 5, "escalar_min_data": False, "fraccion_continua": 0.5,
            "hiperparametros": {"num_leaves": 4, "learning_rate": 0.1, "min_data_in_leaf": 5,
                                "feature_fraction": 1.0, "bagging_fraction": 1.0}}


def test_seguir_corta_en_orden_y_ve_el_tiempo_por_semilla():
    X, y, clase = _datos()
    vistos = []

    def seguir(n, seg):
        vistos.append((n, seg))
        return n < 3
    boosters, _, filas = entrenar_modelos(X, y, clase, _cfg([5, 4, 3, 2, 1]), features=list("abcde"), seguir=seguir)
    assert list(boosters) == [5, 4, 3] and list(filas) == ["5", "4", "3"]
    assert [n for n, _ in vistos] == [1, 2, 3] and all(seg > 0 for _, seg in vistos)


def test_sin_seguir_entrena_todas():
    X, y, clase = _datos()
    boosters, imp, _ = entrenar_modelos(X, y, clase, _cfg([1, 2, 3]), features=list("abcde"))
    assert list(boosters) == [1, 2, 3] and imp.shape == (5,)


def test_config_de_b():
    b = CFG["estrategias"]["B"]
    assert b["semillas_min"] == 10 and len(b["semillas"]) == 20 and len(set(b["semillas"])) == 20
    # las 10 primeras son las de siempre (y las de A y C): con el mínimo, B entrena exactamente lo mismo que antes
    assert b["semillas"][:10] == CFG["estrategias"]["A"]["semillas"] == CFG["estrategias"]["C"]["semillas"]
    assert b["objetivo_minutos"] < CFG["limite_minutos"]


def test_reserva_sale_del_mes_anterior():
    con = duckdb.connect()
    con.execute(TABLAS)
    # sin historia: reserva inicial
    assert pipeline.reserva_despues_del_reentreno(con, 202001, 20)(10) == CFG["estrategias"]["B"]["reserva_inicial_minutos"] * 60
    con.execute("INSERT INTO registro VALUES (202001, 'x', 1, now(), now(), 'ok', 600)")
    con.executemany("INSERT INTO tiempos VALUES (202001, ?, ?)",
                    [("6 scoring", 120.0), ("7 decision y salida", 10.0), ("8 reporte", 20.0)])
    con.execute("INSERT INTO semillas VALUES (202001, 'B', 10, 10, 20, 5, 30, 9, 3, '')")
    reserva = pipeline.reserva_despues_del_reentreno(con, 202002, 20)
    # puntuar 30 modelos llevó 120 s -> 4 s por modelo; el resto (salida + reporte) 30 s
    assert reserva(10) == 30 + 4 * 30 and reserva(15) == 30 + 4 * 35


# ---------------------------------------------------------------------------------------------
# Con la base (pipeline de verdad, 5 % de los clientes)
# ---------------------------------------------------------------------------------------------
def _meta_b(pipe):
    versiones = sorted(p for p in (pipe.raiz / "modelos" / "B").glob("v*") if (p / "meta.json").exists())
    return json.loads((versiones[-1] / "meta.json").read_text())


def test_b_agrega_semillas_si_sobra_tiempo_y_lo_registra(pipe):
    cfg = pipe.raiz / "config.yaml"
    cfg.write_text(cfg.read_text().replace("objetivo_minutos: 0.01", "objetivo_minutos: 14"))
    pipe.copiar("202001.csv", pipe.mes(202001))
    pipe.churn("run")
    s = pipe.sql("SELECT * FROM semillas WHERE mes = 202001")
    assert len(s) == 1 and s["estrategia"].iloc[0] == "B"
    n = int(s["semillas"].iloc[0])
    assert 10 <= n <= 20
    assert _meta_b(pipe)["semillas"] == CFG["estrategias"]["B"]["semillas"][:n]   # siempre en el orden de la lista
    assert len(list(_meta_b(pipe)["filas_por_semilla"])) == n
    html = (pipe.raiz / "reporte" / "index.html").read_text()
    assert "Semillas adaptables" in html


def test_b_se_queda_en_el_minimo_si_no_hay_tiempo(pipe):
    assert "objetivo_minutos: 0.01" in (pipe.raiz / "config.yaml").read_text()   # lo pone conftest
    pipe.copiar("202001.csv", pipe.mes(202001))
    pipe.churn("run")
    s = pipe.sql("SELECT semillas, motivo FROM semillas WHERE mes = 202001")
    assert int(s["semillas"].iloc[0]) == 10 and "terminaría el mes" in s["motivo"].iloc[0]
    assert _meta_b(pipe)["semillas"] == CFG["estrategias"]["B"]["semillas"][:10]
    assert pipe.estado(202001) == "ok"


def test_respaldo_despues_de_cada_mes(pipe):
    pipe.copiar("202001.csv", pipe.mes(202001))
    pipe.churn("run")
    r = pipe.respaldo
    assert (r / "output" / "churn_202001.csv").read_bytes() == (pipe.output / "churn_202001.csv").read_bytes()
    assert (r / "reporte" / "index.html").exists() and (r / "data" / "pipeline.duckdb").exists()
    con = duckdb.connect(str(r / "data" / "pipeline.duckdb"), read_only=True)
    assert con.execute("SELECT estado FROM registro WHERE mes = 202001").fetchone()[0] == "ok"
    con.close()
    assert "respaldar" not in pipe.alertas(202001)


def test_sin_bucket_montado_solo_avisa(pipe):
    pipe.env = {"CHURN_RESPALDO": ""}   # vuelve a la carpeta de config.yaml, con el montaje que en la prueba no existe
    cfg = pipe.raiz / "config.yaml"
    cfg.write_text(cfg.read_text().replace("montaje: ~/buckets/b1", f"montaje: {pipe.raiz / 'no_montado'}"))
    pipe.copiar("202001.csv", pipe.mes(202001))
    salida = pipe.churn("run")
    assert pipe.estado(202001) == "ok" and (pipe.output / "churn_202001.csv").exists()
    assert "no se pudo respaldar" in salida and "no está montado" in pipe.alertas(202001)
