"""Variables con numpy (datos.calcular_variables) contra la versión anterior con DuckDB (calcular_variables_sql):
tienen que dar lo mismo, valor por valor, en todos los meses de 2019 de la base y en los dos tipos (crudo y rank)."""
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
        if a.column_names != b.column_names or a.num_rows != b.num_rows:
            problemas.append(f"{tipo} {m}: columnas o filas distintas")
            continue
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


def test_variables_iguales_con_un_mes_faltante(pipe):
    # sin 201906 en el histórico: el lag1 de 201907 sale de 201905 y 201908 queda sin lag2
    (pipe.raiz / "data" / "historia" / "201906.parquet").unlink()
    assert comparar(pipe, [201907, 201908]) == "IGUALES"
