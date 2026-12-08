"""Variables con numpy (datos.calcular_variables) contra la versión anterior con DuckDB (calcular_variables_sql):
originales, lags y deltas tienen que dar lo mismo, valor por valor, en todos los meses de 2019 de la base y en los dos
tipos (crudo y rank). La versión numpy además agrega al final las variables de historia (tests/test_historia.py)."""
import os
import subprocess
import sys

COMPARAR = r"""
import sys
from pathlib import Path
import duckdb, numpy as np, pyarrow.parquet as pq
from churn import datos
from churn.config import P, rango

meses = [int(x) for x in sys.argv[1].split(",")]
con = duckdb.connect(str(P.db))
nuevo, viejo = P.data / "v_nuevo", P.data / "v_viejo"
datos.calcular_variables(con, meses, destino=nuevo)
datos.calcular_variables_sql(con, meses, destino=viejo)
con.close()
problemas = []
for tipo in datos.TIPOS:
    for m in meses:
        a, b = pq.read_table(viejo / tipo / f"{m}.parquet"), pq.read_table(nuevo / tipo / f"{m}.parquet")
        n = len(a.column_names)
        extras = [c.rsplit("_", 1)[0] for c in b.column_names[n:]]
        historia = [c for c in datos.variables_historia() for _ in range(4)]
        if b.column_names[:n] != a.column_names or extras != historia or a.num_rows != b.num_rows:
            problemas.append(f"{tipo} {m}: columnas o filas distintas")
            continue
        b = b.select(a.column_names)
        if a.schema != b.schema:
            problemas.append(f"{tipo} {m}: tipos distintos {a.schema} {b.schema}")
        for c in a.column_names:
            x, y = a.column(c), b.column(c)
            if x.null_count != y.null_count:
                problemas.append(f"{tipo} {m} {c}: nulos {x.null_count} contra {y.null_count}")
                continue
            xn, yn = x.to_numpy(zero_copy_only=False), y.to_numpy(zero_copy_only=False)
            if not np.array_equal(xn, yn, equal_nan=True):
                problemas.append(f"{tipo} {m} {c}: valores distintos")
print("RESULTADO: " + (" | ".join(problemas[:20]) or "IGUALES"))
"""


def comparar(pipe, meses):
    env = {**os.environ, "CHURN_HOME": str(pipe.raiz)}
    r = subprocess.run([sys.executable, "-c", COMPARAR, ",".join(map(str, meses))], cwd=pipe.raiz, env=env,
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    return [l for l in r.stdout.splitlines() if l.startswith("RESULTADO: ")][-1].removeprefix("RESULTADO: ")


def test_variables_iguales_a_la_version_sql(pipe):
    # 201905 y 201910 traen variables anuladas; 201903 es el primer mes con los dos lags
    assert comparar(pipe, list(range(201903, 201913))) == "IGUALES"


def test_lag_vacio_con_un_mes_faltante(pipe):
    # sin 201906 en el histórico: el lag1 de 201907 queda vacío (antes salía de 201905) y su lag2 es 201905;
    # 201908 tiene lag1 (201907) y queda sin lag2. El resto de las variables, igual que la versión SQL.
    (pipe.raiz / "data" / "historia" / "201906.parquet").unlink()
    assert comparar(pipe, [201907, 201908]) != "IGUALES"   # la versión SQL toma 201905 como lag1
    env = {**os.environ, "CHURN_HOME": str(pipe.raiz)}
    r = subprocess.run([sys.executable, "-c", LAG_FALTANTE], cwd=pipe.raiz, env=env, capture_output=True, text=True,
                       timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    assert [l for l in r.stdout.splitlines() if l.startswith("RESULTADO: ")][-1] == "RESULTADO: OK"


LAG_FALTANTE = r"""
import duckdb, numpy as np, pyarrow.parquet as pq
from churn import datos
from churn.config import P

con = duckdb.connect(str(P.db))
datos.calcular_variables(con, [201907, 201908], destino=P.data / "v_nuevo")
con.close()
crudo = lambda m: pq.read_table(P.historia / f"{m}.parquet").to_pandas().set_index("numero_de_cliente")
v = lambda m: pq.read_table(P.data / "v_nuevo" / "crudo" / f"{m}.parquet").to_pandas().set_index("numero_de_cliente")
problemas = []
t7, t8 = v(201907), v(201908)
c = "ctrx_quarter"
if t7[f"{c}_lag1"].notna().any() or t7[f"{c}_delta1"].notna().any():
    problemas.append("201907 tiene lag1")
esperado = crudo(201905)[c].reindex(t7.index).astype(np.float32)
if not np.allclose(t7[f"{c}_lag2"], esperado, equal_nan=True):
    problemas.append("201907 lag2 distinto de 201905")
if t8[f"{c}_lag2"].notna().any():
    problemas.append("201908 tiene lag2")
esperado = crudo(201907)[c].reindex(t8.index).astype(np.float32)
if not np.allclose(t8[f"{c}_lag1"], esperado, equal_nan=True):
    problemas.append("201908 lag1 distinto de 201907")
print("RESULTADO: " + (" | ".join(problemas) or "OK"))
"""
