"""Histórico crudo y clase rezagada (DuckDB), y variables: lags, deltas, ranking por mes e historia más larga (numpy)."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import CFG, P, ID, NUM_THREADS, periodo, sumar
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


def _pendiente(V, ventana):
    """Pendiente de mínimos cuadrados por fila sobre las últimas `ventana` columnas de V (meses seguidos, el último es
    el actual). Los vacíos no cuentan; hacen falta al menos 2 valores."""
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


def variables_historia():
    """Variables con historia más larga (config.yaml, variables.historia)."""
    return list((CFG.get("variables") or {}).get("historia") or [])


def _alinear(ids, previo):
    """(está en el mes previo, posición en el mes previo) para cada cliente de `ids`. previo = (ids, X) o None."""
    n = len(ids)
    if previo is None or len(previo[0]) == 0:
        return np.zeros(n, bool), np.zeros(n, np.int64)
    pids = previo[0]
    pos = np.searchsorted(pids, ids).clip(0, len(pids) - 1)
    return pids[pos] == ids, pos


def _variables_mes(m, columnas, ranking, anuladas, disponibles, cache, historia=(), cache_hist=None):
    """Tabla de variables de un mes: originales + lag1, delta1, lag2, delta2 de cada una + historia más larga.

    Lags: igual que la ventana de SQL (_sql_variables) sobre los 3 últimos archivos (lag1 es la fila anterior del
    cliente: m-1, o m-2 si el cliente no estuvo en m-1; lag2 existe solo si estuvo en m-1 y en m-2), salvo cuando
    falta el archivo de m-1 en el histórico: ahí lag1 queda vacío (no se toma m-2 como si fuera el mes anterior) y
    lag2 es el valor de m-2.
    Historia (para las columnas de `historia`, sobre el mismo valor: crudo o rankeado, anuladas en vacío):
      _max6   máximo de los últimos 6 meses (m-5 .. m; con menos historia, lo que haya)
      _rango6 máximo - mínimo de los últimos 6 meses
      _pend4  pendiente (mínimos cuadrados) de los últimos 4 meses (m-3 .. m), con al menos 2 valores
      _relc1  cambio relativo contra el mes anterior: (v - lag1) / (|v| + |lag1|); 0 si los dos son 0
    Cada mes se lee y rankea una sola vez (cache, cache_hist) y los lags salen de alinear los clientes.
    """
    def leer(x):
        if x not in cache:
            cache[x] = _leer_mes(x, columnas, ranking, anuladas) if x in disponibles else None
        return cache[x]

    ids, X = leer(m)
    n = len(ids)
    p1, p2 = leer(sumar(m, -1)), leer(sumar(m, -2))
    ok1, i1 = _alinear(ids, p1)
    ok2, i2 = _alinear(ids, p2)
    if p1 is None:  # falta el mes anterior en el histórico: lag1 vacío, lag2 = m-2
        lag1_de_m2, lag2_ok = np.zeros(n, bool), ok2
    else:
        lag1_de_m2, lag2_ok = ~ok1 & ok2, ok1 & ok2
    nulo = np.full(n, np.nan)
    cols = {"numero_de_cliente": pa.array(ids), "foto_mes": pa.array(np.full(n, m, np.int32))}
    f32 = lambda a: pa.array(a.astype(np.float32), from_pandas=True)  # NaN -> nulo, como SQL
    lag1 = {}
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
        if c in historia:
            lag1[c] = l1

    if historia:
        cache_hist = {} if cache_hist is None else cache_hist

        def leer_hist(x):  # solo las columnas de historia; si el mes ya está leído completo, se reutiliza
            if x not in cache_hist:
                if cache.get(x) is not None:  # solo las columnas de historia: el resto se libera con `cache`
                    cache_hist[x] = (cache[x][0], {c: cache[x][1][c] for c in historia})
                else:
                    cache_hist[x] = _leer_mes(x, historia, ranking, anuladas) if x in disponibles else None
            return cache_hist[x]
        meses = [leer_hist(sumar(m, -k)) for k in range(5, 0, -1)]   # m-5 .. m-1
        alineados = [_alinear(ids, h) + (h,) for h in meses]
        for c in historia:
            V = np.full((n, 6), np.nan)
            for j, (ok, pos, h) in enumerate(alineados):
                if h is not None:
                    V[:, j] = np.where(ok, h[1][c][pos], np.nan)
            V[:, 5] = X[c]
            hay = ~np.isnan(V).all(1)
            mx = np.full(n, np.nan)
            mn = np.full(n, np.nan)
            mx[hay], mn[hay] = np.nanmax(V[hay], 1), np.nanmin(V[hay], 1)
            # como en el experimento: el cambio relativo sale de los valores ya guardados en float32
            a = X[c].astype(np.float32).astype(np.float64)
            b = lag1[c].astype(np.float32).astype(np.float64)
            den = np.abs(a) + np.abs(b)
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.where(den > 0, (a - b) / den, np.where(np.isnan(den), np.nan, 0.0))
            cols[f"{c}_max6"] = f32(mx)
            cols[f"{c}_rango6"] = f32(mx - mn)
            cols[f"{c}_pend4"] = f32(_pendiente(V, 4))
            cols[f"{c}_relc1"] = f32(rel)
    return pa.table(cols)


def calcular_variables(con, meses_salida, destino=None):
    """Escribe data/variables/<tipo>/<mes>.parquet para cada mes pedido (los lags salen del histórico).

    Con numpy: cada mes del histórico se lee y rankea una sola vez y los lags salen de alinear clientes.
    Los lags dan lo mismo que _sql_variables (comparado valor por valor en tests/test_variables.py) y tarda unos
    segundos por mes en vez de minutos. Las variables de historia (variables.historia en config.yaml) se agregan al
    final, iguales en los dos tipos: A, B y C usan las mismas variables. `destino` cambia la carpeta raíz (pruebas).
    """
    disponibles = set(meses_historia())
    columnas = columnas_esperadas()
    historia = variables_historia()
    desconocidas = [c for c in historia if c not in columnas]
    if desconocidas:
        raise ValueError(f"variables.historia en config.yaml tiene columnas que no existen: {desconocidas}")
    anuladas = anuladas_por_mes(con)
    for m in meses_salida:
        if sumar(m, -1) not in disponibles or sumar(m, -2) not in disponibles:
            alerta(con, m, "variables", "alta", "faltan meses previos en el histórico: los lags de este mes quedan vacíos")
    for tipo, ranking in TIPOS.items():
        carpeta = (destino or P.variables) / tipo
        carpeta.mkdir(parents=True, exist_ok=True)
        cache, cache_hist = {}, {}
        for m in sorted(meses_salida):
            tmp = carpeta / f"{m}.parquet.tmp"
            tabla = _variables_mes(m, columnas, ranking, anuladas, disponibles, cache, historia, cache_hist)
            pq.write_table(tabla, tmp, compression="zstd")
            tmp.replace(carpeta / f"{m}.parquet")
            _escribir_prediccion(m, tipo, columnas, ranking, anuladas, disponibles, historia, destino)
            for k in [k for k in cache if k < sumar(m, -1)]:
                del cache[k]
            for k in [k for k in cache_hist if k < sumar(m, -4)]:
                del cache_hist[k]


def carpeta_prediccion(tipo, destino=None):
    """Variables para PREDECIR un mes con variables rotas (imputadas). Solo existe el archivo de los meses con rotas."""
    return (destino or P.variables) / f"{tipo}_pred"


def _escribir_prediccion(m, tipo, columnas, ranking, anuladas, disponibles, historia, destino=None):
    """Si el mes tiene variables rotas (anuladas por los chequeos), escribe una versión para predecir donde cada rota
    toma el valor del mismo cliente en el mes anterior (ya rankeado en ese mes; vacío si no estuvo o si también estaba
    rota). Lags, deltas e historia del mes salen de ese valor (delta1 = 0).

    Solo se usa para puntuar el mes: cuando el mes entra al reentreno (2 meses después) se entrena con la versión
    normal, con las rotas en vacío. Medido en el walk forward: no pierde en ningún mes y gana mucho cuando se rompen
    variables importantes (EXPERIMENTOS.md, meses rotos).
    """
    salida = carpeta_prediccion(tipo, destino) / f"{m}.parquet"
    rotas = anuladas.get(m, set()) & set(columnas)
    if not rotas or sumar(m, -1) not in disponibles:
        salida.unlink(missing_ok=True)
        return
    ids, X = _leer_mes(m, columnas, ranking, anuladas)
    pids, PX = _leer_mes(sumar(m, -1), columnas, ranking, anuladas)
    ok, pos = _alinear(ids, (pids, PX))
    X = dict(X)
    for c in rotas:
        X[c] = np.where(ok, PX[c][pos], np.nan)
    tabla = _variables_mes(m, columnas, ranking, anuladas, disponibles, {m: (ids, X)}, historia, {})
    salida.parent.mkdir(parents=True, exist_ok=True)
    tmp = salida.with_suffix(".parquet.tmp")
    pq.write_table(tabla, tmp, compression="zstd")
    tmp.replace(salida)


def calcular_variables_sql(con, meses_salida, destino=None):
    """Versión anterior, con DuckDB (un mes por vez). Queda como referencia para comparar los lags en las pruebas.

    No calcula las variables de historia, y si falta el archivo de m-1 toma m-2 como lag1 (la versión numpy lo deja
    vacío): solo se compara con meses sin huecos en el histórico."""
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


def cargar_variables(tipo, meses, features=None, prediccion=False):
    """Devuelve (ids DataFrame, X float32, nombres de variables) para los meses pedidos.

    prediccion=True usa, para los meses con variables rotas, la versión imputada con el mes anterior (ver
    _escribir_prediccion). Para entrenar siempre se usa la versión normal."""
    def archivo(m):
        imp = carpeta_prediccion(tipo) / f"{m}.parquet"
        return imp if prediccion and imp.exists() else P.variables / tipo / f"{m}.parquet"
    tablas = [pq.read_table(archivo(m)) for m in meses]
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
    for tipo in [*TIPOS, *(f"{t}_pred" for t in TIPOS)]:
        for p in (P.variables / tipo).glob("*.parquet"):
            if int(p.stem) >= mes:
                p.unlink()
