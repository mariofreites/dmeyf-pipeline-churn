"""El tiempo del reporte se mide (antes se sumaban 5 segundos fijos)."""
import duckdb

from churn import pipeline
from churn.db import TABLAS


def test_alerta_de_limite_solo_si_se_pasa():
    con = duckdb.connect()
    con.execute(TABLAS)
    assert not pipeline.alerta_limite(con, 202001, 900, 900)
    assert pipeline.alerta_limite(con, 202001, 901, 900)
    assert con.execute("SELECT count(*) FROM alertas WHERE paso = 'operacion' AND severidad = 'alta'").fetchone()[0] == 1


def test_tiempo_del_reporte_medido(pipe):
    pipe.copiar("202001.csv", pipe.mes(202001))
    pipe.churn("run")
    t = pipe.sql("SELECT paso, segundos FROM tiempos WHERE mes = 202001")
    reporte = t.loc[t["paso"] == "8 reporte", "segundos"]
    assert len(reporte) == 1 and 0 < reporte.iloc[0] and reporte.iloc[0] != 5
    total = pipe.sql("SELECT segundos FROM registro WHERE mes = 202001")["segundos"].iloc[0]
    # el total es lo medido de punta a punta: incluye todos los pasos (con el reporte) y solo un poco más
    assert t["segundos"].sum() <= total <= t["segundos"].sum() + 10
    assert (pipe.raiz / "reporte" / "index.html").exists()


def test_limite_superado_queda_como_alerta_en_el_reporte(pipe):
    cfg = pipe.raiz / "config.yaml"
    cfg.write_text(cfg.read_text().replace("limite_minutos: 15", "limite_minutos: 0.001"))
    pipe.copiar("202001.csv", pipe.mes(202001))
    pipe.churn("run")
    assert "la corrida tardó" in pipe.alertas(202001)
    assert "la corrida tard" in (pipe.raiz / "reporte" / "index.html").read_text()
