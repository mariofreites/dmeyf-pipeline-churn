"""Histórico crudo y clase rezagada (DuckDB), y variables: lags, deltas y ranking por mes (numpy)."""
import json

import numpy as np
import pyarrow as pa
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


def _rank_cero_fijo(x):
    """Ranking con cero fijo, igual a rank() de SQL: positivos en (0, 1], negativos en [-1, 0), cero y nulos quedan igual."""
    out = x.copy()
    pos, neg = x > 0, x < 0
    if pos.any():
        s = np.sort(x[pos])
        out[pos] = (np.searchsorted(s, x[pos], "left") + 1) / s.size
    if neg.any():
        s = np.sort(x[neg])
        out[neg] = -(s.size - np.searchsorted(s, x[neg], "right") + 1) / s.size
    return out


def _leer_mes(m, columnas, ranking, anuladas):
    """Un mes del histórico: (ids ordenados, {columna: valores float64}), con las anuladas en nulo y los montos rankeados."""
    t = pq.read_table(archivo_historia(m))
    ids = t.column("numero_de_cliente").to_numpy().astype(np.int64)
    nulas, presentes = anuladas.get(m, set()), set(t.column_names)
    orden = np.argsort(ids, kind="stable")
    X = {}
    for c in columnas:
        if c in nulas or c not in presentes:
            v = np.full(len(ids), np.nan)
        else:
            v = t.column(c).cast(pa.float64()).to_numpy(zero_copy_only=False)
        if ranking and es_monto(c):
            v = _rank_cero_fijo(v)
        X[c] = v[orden]
    return ids[orden], X


def _variables_mes(m, columnas, ranking, anuladas, disponibles, cache):
    """Tabla de variables de un mes: originales + lag1, delta1, lag2, delta2 de cada una.

    Igual que la ventana de SQL (_sql_variables) sobre los 3 últimos archivos: lag1 es la fila anterior del cliente
    (m-1, o m-2 si no estuvo en m-1) y lag2 existe solo si estuvo en m-1 y en m-2.
    Cada mes se lee y rankea una sola vez (cache) y los lags salen de alinear los clientes.
    """
    def leer(x):
        if x not in cache:
            cache[x] = _leer_mes(x, columnas, ranking, anuladas) if x in disponibles else None
        return cache[x]

    ids, X = leer(m)
    n = len(ids)

    def alinear(previo):
        if previo is None or len(previo[0]) == 0:
            return np.zeros(n, bool), np.zeros(n, np.int64)
        pids = previo[0]
        pos = np.searchsorted(pids, ids).clip(0, len(pids) - 1)
        return pids[pos] == ids, pos

    p1, p2 = leer(sumar(m, -1)), leer(sumar(m, -2))
    ok1, i1 = alinear(p1)
    ok2, i2 = alinear(p2)
    lag1_de_m2, lag2_ok = ~ok1 & ok2, ok1 & ok2
    nulo = np.full(n, np.nan)
    cols = {"numero_de_cliente": pa.array(ids), "foto_mes": pa.array(np.full(n, m, np.int32))}
    f32 = lambda a: pa.array(a.astype(np.float32), from_pandas=True)  # NaN -> nulo, como SQL
    for c in columnas:
        v = X[c]
        a1 = p1[1][c][i1] if p1 is not None and len(p1[0]) else nulo
        a2 = p2[1][c][i2] if p2 is not None and len(p2[0]) else nulo
        l1 = np.where(ok1, a1, np.where(lag1_de_m2, a2, np.nan))
        l2 = np.where(lag2_ok, a2, np.nan)
        cols[c] = f32(v)
        cols[f"{c}_lag1"] = f32(l1)
        cols[f"{c}_delta1"] = f32(v - l1)
        cols[f"{c}_lag2"] = f32(l2)
        cols[f"{c}_delta2"] = f32(v - l2)
    return pa.table(cols)


def calcular_variables(con, meses_salida, destino=None):
    """Escribe data/variables/<tipo>/<mes>.parquet para cada mes pedido (los lags salen del histórico).

    Con numpy: cada mes del histórico se lee y rankea una sola vez y los lags salen de alinear clientes.
    Da lo mismo que _sql_variables (comparado valor por valor en tests/test_variables.py) y tarda unos segundos
    por mes en vez de minutos. `destino` cambia la carpeta raíz (lo usan las pruebas).
    """
    disponibles = set(meses_historia())
    columnas = columnas_esperadas()
    anuladas = anuladas_por_mes(con)
    for m in meses_salida:
        if sumar(m, -1) not in disponibles or sumar(m, -2) not in disponibles:
            alerta(con, m, "variables", "alta", "faltan meses previos en el histórico: los lags de este mes quedan vacíos")
    for tipo, ranking in TIPOS.items():
        carpeta = (destino or P.variables) / tipo
        carpeta.mkdir(parents=True, exist_ok=True)
        cache = {}
        for m in sorted(meses_salida):
            tmp = carpeta / f"{m}.parquet.tmp"
            pq.write_table(_variables_mes(m, columnas, ranking, anuladas, disponibles, cache), tmp, compression="zstd")
            tmp.replace(carpeta / f"{m}.parquet")
            for k in [k for k in cache if k < sumar(m, -1)]:
                del cache[k]


def calcular_variables_sql(con, meses_salida, destino=None):
    """Versión anterior, con DuckDB (un mes por vez). Queda como referencia para comparar en las pruebas."""
    disponibles = set(meses_historia())
    columnas = columnas_esperadas()
    anuladas = anuladas_por_mes(con)
    for m in meses_salida:
        archivos = [archivo_historia(x).as_posix() for x in (sumar(m, -2), sumar(m, -1), m) if x in disponibles]
        for tipo, ranking in TIPOS.items():
            carpeta = (destino or P.variables) / tipo
            carpeta.mkdir(parents=True, exist_ok=True)
            con.execute(f"COPY ({_sql_variables(archivos, [m], columnas, ranking, anuladas)}) "
                        f"TO '{(carpeta / f'{m}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")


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
