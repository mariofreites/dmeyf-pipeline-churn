"""Base DuckDB del pipeline: todo lo que se calcula cada mes queda acá y el reporte se arma desde acá."""
import json

import duckdb

from .config import P, NUM_THREADS

TABLAS = """
CREATE TABLE IF NOT EXISTS registro (mes INTEGER PRIMARY KEY, archivo VARCHAR, filas INTEGER,
    inicio TIMESTAMP, fin TIMESTAMP, estado VARCHAR, segundos DOUBLE);
CREATE TABLE IF NOT EXISTS chequeos (mes INTEGER, variable VARCHAR, nulos DOUBLE, ceros DOUBLE,
    nulos_ref DOUBLE, ceros_ref DOUBLE, psi DOUBLE, estado VARCHAR, importancia_rank INTEGER);
CREATE TABLE IF NOT EXISTS anuladas (mes INTEGER, variable VARCHAR, motivo VARCHAR);
CREATE TABLE IF NOT EXISTS alertas (mes INTEGER, paso VARCHAR, severidad VARCHAR, mensaje VARCHAR);
CREATE TABLE IF NOT EXISTS clase (numero_de_cliente BIGINT, mes INTEGER, clase_ternaria VARCHAR);
CREATE TABLE IF NOT EXISTS predicciones (mes INTEGER, estrategia VARCHAR, numero_de_cliente BIGINT,
    probabilidad DOUBLE, rank INTEGER, enviar TINYINT);
CREATE TABLE IF NOT EXISTS metricas (mes INTEGER, estrategia VARCHAR, envios INTEGER, ganancia DOUBLE,
    ganancia_optima DOUBLE, envios_optimos INTEGER, auc DOUBLE, baja2 INTEGER);
CREATE TABLE IF NOT EXISTS decisiones (mes INTEGER, campeona VARCHAR, motivo VARCHAR);
CREATE TABLE IF NOT EXISTS tiempos (mes INTEGER, paso VARCHAR, segundos DOUBLE);
CREATE TABLE IF NOT EXISTS modelos (estrategia VARCHAR, version VARCHAR, meses VARCHAR, filas INTEGER,
    segundos DOUBLE, creado TIMESTAMP);
CREATE TABLE IF NOT EXISTS semillas (mes INTEGER, estrategia VARCHAR, semillas INTEGER, minimo INTEGER, maximo INTEGER,
    minutos_entreno DOUBLE, segundos_por_semilla DOUBLE, minutos_al_terminar DOUBLE, reserva_minutos DOUBLE, motivo VARCHAR);
CREATE TABLE IF NOT EXISTS importancia (variable VARCHAR, ganancia DOUBLE, rank INTEGER);
CREATE TABLE IF NOT EXISTS meta (clave VARCHAR PRIMARY KEY, valor VARCHAR);
"""


def conectar():
    P.data.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(P.db))
    con.execute(f"SET threads = {NUM_THREADS}")
    con.execute(TABLAS)
    return con


def set_meta(con, clave, valor):
    con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", [clave, json.dumps(valor)])


def get_meta(con, clave, default=None):
    fila = con.execute("SELECT valor FROM meta WHERE clave = ?", [clave]).fetchone()
    return json.loads(fila[0]) if fila else default


def alerta(con, mes, paso, severidad, mensaje):
    con.execute("INSERT INTO alertas VALUES (?, ?, ?, ?)", [mes, paso, severidad, mensaje])
    print(f"   {mes} [{severidad}] {paso}: {mensaje}", flush=True)
