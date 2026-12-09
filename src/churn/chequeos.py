"""Chequeos de calidad de datos de un mes: columnas, filas, nulos, ceros, variables rotas y drift (PSI).

Regla del MVP: los chequeos detectan y avisan. La única acción automática es anular (pasar a vacío) una
variable rota o faltante, para que LightGBM use su camino de faltantes en vez de un valor falso.
"""
import json

import numpy as np

from .config import CFG, P, ID
from .datos import archivo_historia, columnas_esperadas, meses_historia
from .db import alerta, get_meta

EPS = 1e-4


def _tabla(resultado):
    t = resultado.to_arrow_table()
    return t.read_all() if hasattr(t, "read_all") else t


def _a_float(columna):
    """Columna de Arrow a float64, con NaN donde hay vacíos."""
    import pyarrow as pa
    return columna.cast(pa.float64()).to_numpy(zero_copy_only=False)


def _columna(resultado, nombre):
    return _a_float(_tabla(resultado).column(nombre))


def _proporciones(valores, cortes):
    """Proporción de valores en cada tramo (los vacíos van en un tramo aparte, el último)."""
    v = np.asarray(valores, dtype=np.float64)
    nulos = np.isnan(v)
    tramo = np.searchsorted(cortes, v[~nulos], side="right")
    cuentas = np.bincount(tramo, minlength=len(cortes) + 1).astype(float)
    cuentas = np.append(cuentas, nulos.sum())
    return cuentas / max(len(v), 1)


def psi(ref, act):
    ref = np.clip(np.asarray(ref), EPS, None)
    act = np.clip(np.asarray(act), EPS, None)
    return float(np.sum((act - ref) * np.log(act / ref)))


def armar_referencia(con):
    """Perfil de cada variable en los meses de referencia: cortes por deciles, proporciones, nulos y ceros.

    Si una variable vino rota en alguno de esos meses (99 % de ceros o nulos, como pasa en 201905 y 201910),
    ese mes no entra en su referencia: si no, compararíamos contra un dato roto.
    """
    rota = CFG["chequeos"]["rota_pct"]
    meses = CFG["datos"]["meses_referencia"]
    ref = {}
    for col in columnas_esperadas():
        por_mes = {m: _columna(con.sql(f'SELECT CAST("{col}" AS DOUBLE) AS v FROM read_parquet(\'{archivo_historia(m).as_posix()}\')'), "v")
                   for m in meses}
        sanos = [m for m, v in por_mes.items() if np.isnan(v).mean() < rota and (v == 0).mean() < rota] or meses
        v = np.concatenate([por_mes[m] for m in sanos])
        validos = v[~np.isnan(v)]
        cortes = np.unique(np.quantile(validos, np.linspace(0.1, 0.9, 9))) if len(validos) else np.array([])
        ref[col] = {
            "meses": sanos,
            "cortes": cortes.tolist(),
            "proporciones": _proporciones(v, cortes).tolist(),
            "nulos": float(np.isnan(v).mean()),
            "ceros": float((v == 0).mean()),
        }
    P.referencia.write_text(json.dumps(ref))


def chequear_mes(con, mes):
    """Corre los chequeos del mes, guarda el detalle en `chequeos` y las variables a anular en `anuladas`."""
    cfg = CFG["chequeos"]
    ref = json.loads(P.referencia.read_text())
    archivo = archivo_historia(mes).as_posix()
    faltantes = set(get_meta(con, f"faltantes_{mes}", []))
    importancia = {v: r for v, r in con.execute("SELECT variable, rank FROM importancia").fetchall()}
    top = cfg["top_importantes"]

    def severidad(var):
        return "alta" if importancia.get(var, 10**6) <= top else "baja"

    # filas contra el mes anterior
    n = con.execute(f"SELECT count(*) FROM read_parquet('{archivo}')").fetchone()[0]
    previos = [m for m in meses_historia() if m < mes]
    if previos:
        n_prev = con.execute(f"SELECT count(*) FROM read_parquet('{archivo_historia(previos[-1]).as_posix()}')").fetchone()[0]
        variacion = n / max(n_prev, 1) - 1
        if abs(variacion) > cfg["filas_variacion"]:
            alerta(con, mes, "chequeos", "media", f"{n} clientes, {variacion:+.0%} contra {previos[-1]}")

    filas, anular = [], []
    datos = _tabla(con.sql(f"SELECT * EXCLUDE (numero_de_cliente, foto_mes) FROM read_parquet('{archivo}')"))
    for col in columnas_esperadas():
        v = _a_float(datos.column(col)) if col in datos.column_names else np.full(n, np.nan)
        nulos, ceros = float(np.isnan(v).mean()), float((v == 0).mean())
        r = ref[col]
        valor_psi = psi(r["proporciones"], _proporciones(v, np.asarray(r["cortes"])))
        estado = "ok"
        if col in faltantes:
            estado, motivo = "faltante", "la columna no vino en el archivo"
        elif (nulos >= cfg["rota_pct"] and r["nulos"] < cfg["rota_ref_max"]) or \
             (ceros >= cfg["rota_pct"] and r["ceros"] < cfg["rota_ref_max"]):
            estado, motivo = "rota", f"{max(nulos, ceros):.0%} de {'nulos' if nulos >= ceros else 'ceros'}"
        elif nulos - r["nulos"] > cfg["salto_pct"] or ceros - r["ceros"] > cfg["salto_pct"]:
            # solo saltos hacia MÁS vacíos o ceros: si bajan (ej. más uso de homebanking en 2020) es drift, no rotura
            estado = "rota"
            motivo = f"nulos {r['nulos']:.0%} -> {nulos:.0%}, ceros {r['ceros']:.0%} -> {ceros:.0%}"
        elif valor_psi > cfg["psi_alerta"]:
            estado = "drift"
        elif valor_psi > cfg["psi_vigilar"]:
            estado = "vigilar"
        if estado in ("faltante", "rota"):
            anular.append((mes, col, motivo))
        filas.append((mes, col, nulos, ceros, r["nulos"], r["ceros"], valor_psi, estado, importancia.get(col)))

    con.executemany("INSERT INTO chequeos VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", filas)
    if anular:
        con.executemany("INSERT INTO anuladas VALUES (?, ?, ?)", anular)
    # una alerta por tipo de problema (no una por variable), con las importantes nombradas
    rotas = [f for f in filas if f[7] in ("rota", "faltante")]
    rotas_imp = [f[1] for f in rotas if severidad(f[1]) == "alta"]
    if rotas_imp:
        alerta(con, mes, "chequeos", "alta", f"{len(rotas_imp)} variables importantes rotas o faltantes (al puntuar este mes se imputan con el mes anterior del "
                                               f"cliente; para entrenar quedan vacías): {', '.join(rotas_imp)}")
    if len(rotas) > len(rotas_imp):
        otras = [f[1] for f in rotas if severidad(f[1]) != "alta"]
        alerta(con, mes, "chequeos", "baja", f"{len(otras)} variables menos importantes rotas o faltantes (imputadas con el mes anterior al puntuar, vacías para entrenar): "
                                                f"{', '.join(otras[:12])}{'…' if len(otras) > 12 else ''}")
    drift_imp = [f"{f[1]} ({f[6]:.2f})" for f in filas if f[7] == "drift" and severidad(f[1]) == "alta"]
    if drift_imp:
        alerta(con, mes, "chequeos", "media", f"drift fuerte en variables importantes: {', '.join(drift_imp)}")
    n_drift = sum(f[7] == "drift" for f in filas)
    if n_drift > len(drift_imp):
        alerta(con, mes, "chequeos", "baja", f"{n_drift} variables con PSI > {cfg['psi_alerta']}")
    return n
