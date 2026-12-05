"""Qué hace el pipeline con los archivos que pueden aparecer en input/ el día de la clase.

Regla general: si se puede puntuar, se puntúa y queda una alerta en el reporte; si no se puede, la corrida falla
con un mensaje claro, no deja salida a medias, libera el lock y el mes se puede reintentar.
"""
import os
import time

import pandas as pd


def salida(pipe, mes):
    return pd.read_csv(pipe.output / f"churn_{mes}.csv")


def test_mes_normal_y_repetido(pipe):
    df = pipe.mes(202001)
    pipe.copiar("202001.csv", df)
    pipe.churn("run")
    assert pipe.estado(202001) == "ok"
    out = salida(pipe, 202001)
    assert {"numero_de_cliente", "probabilidad", "enviar"} <= set(out.columns)
    assert len(out) == df["numero_de_cliente"].nunique() and out["enviar"].isin([0, 1]).all()
    # el mismo archivo otra vez: se saltea y no cambia nada
    antes = pipe.sql("SELECT * FROM registro WHERE mes = 202001")
    log = pipe.churn("run")
    assert "ya fue procesado" in log
    pd.testing.assert_frame_equal(antes, pipe.sql("SELECT * FROM registro WHERE mes = 202001"))


def test_separador_punto_y_coma(pipe):
    pipe.copiar("202001.csv", pipe.mes(202001), sep=";")
    pipe.churn("run")
    assert pipe.estado(202001) == "ok"
    assert "separador" in pipe.alertas(202001)


def test_columnas_faltantes_sobrantes_y_desordenadas(pipe):
    df = pipe.mes(202001)
    importantes = list(pipe.sql("SELECT variable FROM importancia ORDER BY rank LIMIT 5")["variable"])
    df = df.drop(columns=importantes + ["foto_mes"])
    df = df.assign(columna_nueva=1)
    df = df[list(reversed(df.columns))]
    pipe.copiar("202001.csv", df)
    pipe.churn("run")
    assert pipe.estado(202001) == "ok"
    alertas = pipe.alertas(202001)
    assert "faltan 5 columnas" in alertas and "columna_nueva" in alertas
    assert salida(pipe, 202001)["probabilidad"].notna().all()


def test_ids_invalidos_y_repetidos(pipe):
    df = pipe.mes(202001)
    n = df["numero_de_cliente"].nunique()
    df = pd.concat([df, df.head(3)])                       # 3 clientes repetidos
    df["numero_de_cliente"] = df["numero_de_cliente"].astype(object)
    df.iloc[-6, df.columns.get_loc("numero_de_cliente")] = "sin_dato"  # uno que no es número
    pipe.copiar("202001.csv", df)
    pipe.churn("run")
    assert pipe.estado(202001) == "ok"
    alertas = pipe.alertas(202001)
    assert "sin numero_de_cliente válido" in alertas and "repetidos" in alertas
    assert len(salida(pipe, 202001)) == n - 1


def test_sin_encabezado_falla_claro_y_se_puede_reintentar(pipe):
    df = pipe.mes(202001)
    pipe.copiar("202001.csv", df, header=False)
    log = pipe.churn("run", ok=False)
    assert "no tiene encabezado" in log
    assert pipe.estado(202001).startswith("error")
    assert not (pipe.output / "churn_202001.csv").exists()
    assert not (pipe.raiz / "data" / ".lock").exists()
    # se reemplaza por el archivo bueno y se vuelve a correr: queda bien y sin tiempos repetidos
    pipe.copiar("202001.csv", df)
    pipe.churn("run")
    assert pipe.estado(202001) == "ok"
    assert pipe.sql("SELECT count(*) - count(DISTINCT paso) AS d FROM tiempos WHERE mes = 202001")["d"][0] == 0


def test_vacio_o_solo_encabezado(pipe):
    pipe.copiar("202001.csv", texto="")
    assert "vacío" in pipe.churn("run", ok=False)
    pipe.copiar("202001.csv", pipe.mes(202001).head(0))
    assert "no tiene filas" in pipe.churn("run", ok=False)
    assert not (pipe.output / "churn_202001.csv").exists()


def test_nombres_que_no_son_un_mes(pipe):
    df = pipe.mes(202001).head(100)
    for nombre in ("churn_202001.csv", "202013.csv", "2020-01.csv", "202001.CSV"):
        pipe.copiar(nombre, df)
    log = pipe.churn("run")
    assert log.count("se ignora") == 4
    assert pipe.sql("SELECT count(*) AS n FROM registro WHERE estado <> 'bootstrap'")["n"][0] == 0


def test_mes_salteado_y_mes_atrasado(pipe):
    pipe.copiar("202002.csv", pipe.mes(202002))  # falta 202001
    pipe.churn("run")
    assert pipe.estado(202002) == "ok"
    assert "no está 202001" in pipe.alertas(202002)
    # 202001 llega tarde: no se procesa, porque los lags de 202002 ya se calcularon sin él
    pipe.copiar("202001.csv", pipe.mes(202001))
    log = pipe.churn("run")
    assert "anterior al último mes procesado" in log and pipe.estado(202001) is None


def test_lock_de_una_corrida_que_murio(pipe):
    (pipe.raiz / "data" / ".lock").write_text("999999")  # un proceso que no existe
    pipe.copiar("202001.csv", pipe.mes(202001))
    log = pipe.churn("run")
    assert "ya no existe" in log and pipe.estado(202001) == "ok"


def test_lock_de_una_corrida_viva(pipe):
    (pipe.raiz / "data" / ".lock").write_text(str(os.getppid()))
    pipe.copiar("202001.csv", pipe.mes(202001).head(10))
    assert "otra corrida en curso" in pipe.churn("run", ok=False)
    assert pipe.estado(202001) is None


def test_archivo_copiandose_espera(pipe, monkeypatch):
    monkeypatch.setenv("CHURN_HOME", str(pipe.raiz))
    import importlib
    import churn.config, churn.db, churn.datos, churn.pipeline
    for m in (churn.config, churn.db, churn.datos, churn.pipeline):
        importlib.reload(m)
    from churn.db import conectar
    from churn.pipeline import pendientes
    viejo = pipe.copiar("202001.csv", pipe.mes(202001).head(10))
    os.utime(viejo, (time.time() - 60, time.time() - 60))
    pipe.copiar("202002.csv", pipe.mes(202002).head(10))  # recién escrito
    con = conectar()
    nuevos, _, _, copiando, _ = pendientes(con, estable_segundos=5)
    con.close()
    assert [p.name for p in nuevos] == ["202001.csv"] and [p.name for p in copiando] == ["202002.csv"]


def test_reintento_despues_de_fallar_a_mitad(pipe):
    """Si un mes falla después de los chequeos (acá, falta un modelo al puntuar), al reintentarlo no quedan
    chequeos ni alertas duplicadas o viejas, y el reporte se sigue generando."""
    modelo = next((pipe.raiz / "modelos" / "A").glob("v*/modelo_s*.txt"))
    guardado = modelo.read_bytes()
    modelo.unlink()
    pipe.copiar("202001.csv", pipe.mes(202001))
    pipe.churn("run", ok=False)
    assert pipe.estado(202001).startswith("error")
    modelo.write_bytes(guardado)
    pipe.churn("run")
    assert pipe.estado(202001) == "ok"
    dup = pipe.sql("SELECT count(*) - count(DISTINCT variable) AS d FROM chequeos WHERE mes = 202001")["d"][0]
    assert dup == 0
    assert "falló" not in pipe.alertas(202001)
    # el mes siguiente también anda (el reporte no se rompe por filas repetidas)
    pipe.copiar("202002.csv", pipe.mes(202002))
    pipe.churn("run")
    assert pipe.estado(202002) == "ok"


def test_reset_no_borra_el_bootstrap(pipe):
    assert "bootstrap" in pipe.churn("reset", "--desde", "201912", ok=False)
    assert (pipe.raiz / "data" / "historia" / "201912.parquet").exists()
