"""Simula la elección de campeona mes a mes (201906-201910) sin mirar el futuro: al decidir el mes t solo se conoce la
clase hasta t-2, y hay predicciones desde 201905. Criterios: el actual (ganancia real con el corte 3,2 %), el promedio de
la curva entre 3.000 y 6.000 envíos y el máximo de la curva; todos con los últimos 2 meses y con o sin el margen del 2 %.
Lo entregado se mide siempre con el corte del pipeline (3,2 %)."""
import numpy as np, pandas as pd, duckdb
from churn import ganancia
from churn.config import P, rango, sumar
from churn.db import get_meta
D = P.data / "wf_camp"
SEMILLAS = [101737, 303011, 602909, 707717, 906007]
T_ALL = rango(201905, 201910); EVAL = rango(201906, 201910)
con = duckdb.connect(str(P.db), read_only=True); fr = get_meta(con, "fraccion_envios")
clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201905 AND 201910").df(); con.close()
ESC = {"pipeline (A y C congeladas, B reentrena)": {"A": "crudocong", "B": "rank", "C": "rankcong"},
       "todas reentrenan (A crudo, B rank)": {"A": "crudo", "B": "rank"}}
CRIT = {"corte 3,2 % (actual)": "corte", "promedio 3000-6000": "prom", "máximo de la curva": "max"}

def metricas(v, t, semillas):
    ids = np.load(D / f"ids_{t}.npy")
    c = clase[clase.mes == t].set_index("numero_de_cliente")["clase_ternaria"].reindex(ids).to_numpy()
    p = np.mean([np.load(D / f"p_{v}_{t}_{s}.npy") for s in semillas], axis=0)
    cu = ganancia.curva(c == "BAJA+2", p)
    return {"corte": cu[round(fr * len(ids)) - 1], "prom": cu[2999:6000].mean(), "max": cu.max()}

def elegir(M, est, t, crit, margen, anterior):
    meses = [m for m in T_ALL if m <= sumar(t, -2)][-2:]
    if not meses: return "B"
    prom = {e: np.mean([M[(e, m)][crit] for m in meses]) for e in est}
    mejor = max(prom, key=prom.get)
    if margen and anterior and anterior != mejor and prom[mejor] <= prom[anterior] * (1 + margen):
        return anterior
    return mejor

filas = []
replicas = {"semillerío 5": SEMILLAS, **{f"semilla {s}": [s] for s in SEMILLAS}}
for esc, est in ESC.items():
    for rep, ss in replicas.items():
        M = {(e, t): metricas(v, t, ss) for e, v in est.items() for t in T_ALL}
        for e in est:
            for t in EVAL: filas.append(dict(esc=esc, rep=rep, regla=f"siempre {e}", mes=t, elegida=e, ganancia=M[(e, t)]["corte"]))
        for t in EVAL:
            mejor = max(est, key=lambda e: M[(e, t)]["corte"])
            filas.append(dict(esc=esc, rep=rep, regla="oráculo (mira el futuro)", mes=t, elegida=mejor, ganancia=M[(mejor, t)]["corte"]))
        for cn, ck in CRIT.items():
            for margen in (0.02, 0.0):
                ant = None
                for t in EVAL:
                    ant = elegir(M, est, t, ck, margen, ant)
                    filas.append(dict(esc=esc, rep=rep, regla=f"{cn}{' + margen 2 %' if margen else ''}", mes=t, elegida=ant, ganancia=M[(ant, t)]["corte"]))
r = pd.DataFrame(filas); r.to_csv(P.data / "eleccion_campeona.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
for esc in ESC:
    s = r[(r.esc == esc) & (r.rep == "semillerío 5")]
    print(f"\n===== {esc} | semillerío de 5 =====")
    tab = s.pivot(index="regla", columns="mes", values="ganancia").round(1)
    tab["total"] = s.groupby("regla")["ganancia"].sum().round(1)
    eleg = s.pivot(index="regla", columns="mes", values="elegida").apply(lambda x: "".join(x), axis=1)
    tab["elegidas"] = eleg
    print(tab.sort_values("total", ascending=False).to_string())
    s1 = r[(r.esc == esc) & (r.rep != "semillerío 5")]
    tot = s1.groupby(["regla", "rep"])["ganancia"].sum().unstack()
    print(f"\n-- por semilla suelta (total 5 meses) --")
    tot["media"] = tot.mean(axis=1)
    print(tot.round(1).sort_values("media", ascending=False).to_string())
