"""Histórico crudo, clase rezagada y variables (lags, deltas y ranking por mes), todo con DuckDB."""
import json

import numpy as np
import pyarrow.parquet as pq

from .config import P, ID, NUM_THREADS, periodo, sumar
from .db import alerta


def archivo_historia(mes):
    return P.historia / f"{mes}.parquet"


def meses_historia():
    return sorted(int(p.stem) for p in P.historia.glob("*.parquet"))


def columnas_esperadas():
    return json.loads(P.esquema.read_text())


def es_monto(col):
    """Montos en pesos o dólares: los que más sufren la inflación. Ej: mcuentas_saldo, Visa_msaldototal."""
    nombre = col
    for prefijo in ("Master_", "Visa_"):
        if nombre.startswith(prefijo):
            nombre = nombre[len(prefijo):]
    return nombre.startswith("m")


# ---------------------------------------------------------------------------------------------
# Clase rezagada: la de un mes X se conoce cuando ya están X+1 y X+2 en el histórico
# ---------------------------------------------------------------------------------------------
def actualizar_clase(con):
    """Calcula la clase de todos los meses que ya se pueden etiquetar y todavía no lo están. Devuelve esos meses."""
    meses = meses_historia()
    hechos = {r[0] for r in con.execute("SELECT DISTINCT mes FROM clase").fetchall()}
    nuevos = [m for m in meses if m not in hechos and sumar(m, 1) in meses and sumar(m, 2) in meses]
    for m in nuevos:
        a, b, c = (archivo_historia(x).as_posix() for x in (m, sumar(m, 1), sumar(m, 2)))
        con.execute(f"""
            INSERT INTO clase
            SELECT CAST(a.numero_de_cliente AS BIGINT), {m},
                   CASE WHEN b.numero_de_cliente IS NULL THEN 'BAJA+1'
                        WHEN c.numero_de_cliente IS NULL THEN 'BAJA+2'
                        ELSE 'CONTINUA' END
            FROM (SELECT DISTINCT numero_de_cliente FROM read_parquet('{a}')) a
            LEFT JOIN (SELECT DISTINCT numero_de_cliente FROM read_parquet('{b}')) b USING (numero_de_cliente)
            LEFT JOIN (SELECT DISTINCT numero_de_cliente FROM read_parquet('{c}')) c USING (numero_de_cliente)
        """)
    return nuevos


# ---------------------------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------------------------
TIPOS = {"crudo": False, "rank": True}  # tipo de variables -> ¿rankea los montos?


def _sql_variables(archivos, meses_salida, columnas, ranking, anuladas):
    base = []
    for c in columnas:
        expr = f'"{c}"'
        meses_nulos = sorted(m for m, cols in anuladas.items() if c in cols)
        if meses_nulos:
            expr = f'CASE WHEN foto_mes IN ({", ".join(map(str, meses_nulos))}) THEN NULL ELSE "{c}" END'
        base.append(f'CAST({expr} AS DOUBLE) AS "{c}"')

    rankeadas = []
    for c in columnas:
        q = f'"{c}"'
        if ranking and es_monto(c):
            # ranking con cero fijo: positivos en (0, 1], negativos en [-1, 0), el cero queda en cero
            w = f"PARTITION BY foto_mes, sign({q})"
            rankeadas.append(
                f"CASE WHEN {q} > 0 THEN rank() OVER ({w} ORDER BY {q}) / count(*) OVER ({w}) "
                f"WHEN {q} < 0 THEN -(rank() OVER ({w} ORDER BY {q} DESC)) / count(*) OVER ({w}) "
                f"ELSE {q} END AS {q}")
        else:
            rankeadas.append(q)

    salida = []
    for c in columnas:
        salida.append(f'CAST("{c}" AS FLOAT) AS "{c}"')
        for k in (1, 2):
            salida.append(f'CAST(lag("{c}", {k}) OVER w AS FLOAT) AS "{c}_lag{k}"')
            salida.append(f'CAST("{c}" - lag("{c}", {k}) OVER w AS FLOAT) AS "{c}_delta{k}"')

    lista = ", ".join(f"'{a}'" for a in archivos)
    return f"""
        WITH b AS (
            SELECT CAST(numero_de_cliente AS BIGINT) AS numero_de_cliente, CAST(foto_mes AS INTEGER) AS foto_mes,
                   {", ".join(base)}
            FROM read_parquet([{lista}], union_by_name = true)
        ), r AS (
            SELECT numero_de_cliente, foto_mes, {", ".join(rankeadas)} FROM b
        )
        SELECT * FROM (
            SELECT numero_de_cliente, foto_mes, {", ".join(salida)}
            FROM r WINDOW w AS (PARTITION BY numero_de_cliente ORDER BY foto_mes)
        ) WHERE foto_mes IN ({", ".join(map(str, meses_salida))})
        ORDER BY foto_mes, numero_de_cliente
    """


def anuladas_por_mes(con):
    out = {}
    for mes, var in con.execute("SELECT mes, variable FROM anuladas").fetchall():
        out.setdefault(mes, set()).add(var)
    return out


def calcular_variables(con, meses_salida):
    """Escribe data/variables/<tipo>/<mes>.parquet para cada mes pedido (los lags salen del histórico)."""
    disponibles = set(meses_historia())
    necesarios = sorted({sumar(m, k) for m in meses_salida for k in (-2, -1, 0)} & disponibles)
    faltan = [m for m in meses_salida if sumar(m, -1) not in disponibles or sumar(m, -2) not in disponibles]
    for m in faltan:
        alerta(con, m, "variables", "alta", "faltan meses previos en el histórico: los lags de este mes quedan vacíos")
    archivos = [archivo_historia(m).as_posix() for m in necesarios]
    columnas = columnas_esperadas()
    anuladas = anuladas_por_mes(con)
    for tipo, ranking in TIPOS.items():
        destino = P.variables / tipo
        destino.mkdir(parents=True, exist_ok=True)
        tabla = con.sql(_sql_variables(archivos, meses_salida, columnas, ranking, anuladas)).to_arrow_table()
        if hasattr(tabla, "read_all"):
            tabla = tabla.read_all()
        meses_col = tabla.column("foto_mes").to_numpy()
        for m in meses_salida:
            idx = np.flatnonzero(meses_col == m)
            tmp = destino / f"{m}.parquet.tmp"
            pq.write_table(tabla.take(idx), tmp)
            tmp.replace(destino / f"{m}.parquet")
        del tabla


def cargar_variables(tipo, meses, features=None):
    """Devuelve (ids DataFrame, X float32, nombres de variables) para los meses pedidos."""
    tablas = [pq.read_table(P.variables / tipo / f"{m}.parquet") for m in meses]
    import pyarrow as pa
    tabla = pa.concat_tables(tablas, promote_options="default") if len(tablas) > 1 else tablas[0]
    if features is None:
        features = [c for c in tabla.column_names if c not in ID]
    ids = tabla.select(ID).to_pandas()
    X = np.full((tabla.num_rows, len(features)), np.nan, dtype=np.float32)
    presentes = set(tabla.column_names)
    for j, nombre in enumerate(features):
        if nombre in presentes:
            X[:, j] = tabla.column(nombre).to_numpy(zero_copy_only=False)
    return ids, X, features


def borrar_desde(mes):
    """Para `churn reset`: borra histórico y variables desde ese mes."""
    for m in meses_historia():
        if m >= mes:
            archivo_historia(m).unlink()
    for tipo in TIPOS:
        for p in (P.variables / tipo).glob("*.parquet"):
            if int(p.stem) >= mes:
                p.unlink()
