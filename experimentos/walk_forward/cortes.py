"""Corte del envío: ganancia con cortes de 2,8 % a 3,6 % de los clientes contra el 3,2 % del pipeline, con las
predicciones de la variante base de wf.py (5 semillas), y el corte óptimo de cada mes.

    CHURN_HOME=~/lab_wf uv run python experimentos/walk_forward/cortes.py
"""
import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from churn import ganancia
from churn.config import P
from churn.db import get_meta

S = [101737, 303011, 602909, 707717, 906007]
CORTES = [0.028, 0.030, 0.032, 0.034, 0.036]
con = duckdb.connect(str(P.db), read_only=True)
fr = get_meta(con, "fraccion_envios")
cl = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201906 AND 201910").df()
con.close()
filas = []
for t in range(201906, 201911):
    ids = pq.read_table(P.variables / "base" / f"{t}.parquet", columns=["numero_de_cliente"]).column(0).to_numpy()
    ct = cl[cl.mes == t].set_index("numero_de_cliente")["clase_ternaria"].reindex(ids).to_numpy()
    n = len(ct)
    ps = [np.load(P.data / f"prob_base_{t}_{s}.npy") for s in S]
    ce = ganancia.curva(ct == "BAJA+2", np.mean(ps, 0))
    cs = [ganancia.curva(ct == "BAJA+2", p) for p in ps]
    for c in CORTES:
        k = round(c * n)
        filas.append(dict(mes=t, corte=c, ens=ce[k - 1], **{f"s{i}": cs[i][k - 1] for i in range(len(S))}))
    filas.append(dict(mes=t, corte=-1, ens=ce.max(), envios_opt=int(ce.argmax() + 1), pct_opt=(ce.argmax() + 1) / n))
d = pd.DataFrame(filas)
e = d[d.corte > 0].pivot(index="mes", columns="corte", values="ens")
print(e.round(1))
print("total", e.sum().round(1).to_dict())
print(d[d.corte < 0][["mes", "ens", "envios_opt", "pct_opt"]].round(4))
semillas = [f"s{i}" for i in range(len(S))]
for c in CORTES:
    if c == 0.032:
        continue
    dd = e[c] - e[0.032]
    sem = d[d.corte == c][semillas].to_numpy() - d[d.corte == 0.032][semillas].to_numpy()
    print(f"{c:.1%}: dif {dd.mean():+.2f} M/mes, gana {(dd > 0).sum()}/5 meses; pares semilla gana {(sem > 0).sum()}/{sem.size}")
d.to_csv(P.data / "cortes.csv", index=False)
