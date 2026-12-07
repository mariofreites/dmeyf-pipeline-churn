"""Walk forward 2019: ¿conviene una estrategia D = ensamble de A, B y C? Solo medición, no toca el pipeline.

Cada estrategia se entrena como en el pipeline (estrategias.entrenar_modelos, misma config.yaml), con 5 semillas:
  A  congelada, variables crudas, sin undersampling. Se entrena una sola vez con 201903-201904 (lo único con clase
     al puntuar 201906, el primer mes evaluado) y puntúa todos los meses sin reentrenar.
  C  igual que A, con montos rankeados.
  B  reentrena cada mes t con 201903 .. t-2 (ventana de hasta 6 meses), montos rankeados, todas las bajas y el 10 %
     de CONTINUA (fraccion_continua de config.yaml).
  D  ensamble de A, B y C de dos formas: promedio de probabilidades y promedio de rankings (percentil dentro del mes).
Se evalúa 201906-201910 con todos los clientes: ganancia con el corte del pipeline (3,2 %), máximo de la curva y AUC.
Para el ruido se arma también D semilla por semilla (A_s, B_s, C_s) y se compara contra B_s: 25 pares mes-semilla.

    mkdir ~/lab_ens && cp config.yaml ~/lab_ens/ && export CHURN_HOME=~/lab_ens
    uv run python experimentos/ensamble/ensamble.py preparar    # 2019 con todos los clientes + variables
    uv run python experimentos/ensamble/ensamble.py correr      # retoma lo que falte si se corta
    uv run python experimentos/ensamble/ensamble.py resumir     # tablas y CSV en data/
"""
import sys
import time
import importlib.util
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from churn import datos, ganancia
from churn.config import CFG, P, NUM_THREADS, rango, sumar
from churn.db import conectar, get_meta
from churn.estrategias import Estrategia, entrenar_modelos

SEMILLAS = [101737, 303011, 602909, 707717, 906007]
EVAL = rango(201906, 201910)
MESES_CONGELADO = rango(201903, sumar(EVAL[0], -2))
OUT = P.data / "ensamble"


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def preparar():
    ruta = Path(__file__).resolve().parents[1] / "walk_forward" / "wf.py"
    spec = importlib.util.spec_from_file_location("wf", ruta)
    wf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wf)
    wf.preparar()                                   # histórico 2019, chequeos, clase y fracción de envíos
    con = conectar()
    datos.calcular_variables(con, rango(201903, 201910))   # crudo y rank, como el pipeline
    con.close()
    log("variables listas")


def _clase(con, meses):
    return con.execute(f"SELECT numero_de_cliente, mes AS foto_mes, clase_ternaria FROM clase "
                       f"WHERE mes IN ({', '.join(map(str, meses))})").df()


def _entrenar(est, con, meses):
    ids, X, features = datos.cargar_variables(est.tipo, meses)
    ids = ids.merge(_clase(con, meses), on=["numero_de_cliente", "foto_mes"], how="left")
    assert not ids["clase_ternaria"].isna().any(), f"filas sin clase en {meses}"
    cfg = {**est.cfg_entrenamiento(), "semillas": SEMILLAS}
    y = ids["clase_ternaria"].isin(est.positivos).to_numpy()
    boosters, _, filas = entrenar_modelos(X, y, ids["clase_ternaria"].to_numpy(), cfg, features=features)
    return boosters, features, filas


def _predecir(est, boosters, features, t):
    ids, X, _ = datos.cargar_variables(est.tipo, [t], features=features)
    np.save(OUT / f"ids_{t}.npy", ids["numero_de_cliente"].to_numpy())
    for s, b in boosters.items():
        np.save(OUT / f"p_{est.nombre}_{t}_{s}.npy", b.predict(X, num_threads=NUM_THREADS).astype(np.float32))


def correr():
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(P.db), read_only=True)
    est = {n: Estrategia(n, c) for n, c in CFG["estrategias"].items()}
    assert not est["A"].reentrena and not est["C"].reentrena and est["B"].reentrena
    assert est["A"].tipo == "crudo" and est["C"].tipo == "rank" and est["B"].tipo == "rank"
    for n in ("A", "C"):
        if all((OUT / f"p_{n}_{t}_{s}.npy").exists() for t in EVAL for s in SEMILLAS):
            continue
        t0 = time.perf_counter()
        boosters, f, filas = _entrenar(est[n], con, MESES_CONGELADO)
        for t in EVAL:
            _predecir(est[n], boosters, f, t)
        log(f"{n} congelada {MESES_CONGELADO[0]}-{MESES_CONGELADO[-1]}: {filas[str(SEMILLAS[0])]['filas']} filas, "
            f"{len(f)} vars, {time.perf_counter() - t0:.0f} s")
    for t in EVAL:
        if all((OUT / f"p_B_{t}_{s}.npy").exists() for s in SEMILLAS):
            continue
        t0 = time.perf_counter()
        meses = rango(201903, sumar(t, -2))[-est["B"].cfg["ventana_meses"]:]
        boosters, f, filas = _entrenar(est["B"], con, meses)
        _predecir(est["B"], boosters, f, t)
        log(f"B {t} ({meses[0]}-{meses[-1]}): {filas[str(SEMILLAS[0])]['filas']} filas, {time.perf_counter() - t0:.0f} s")
    con.close()


def _pct(p):
    """Percentil del score dentro del mes (1 = el más probable). Empates: rango promedio."""
    return pd.Series(p).rank(method="average").to_numpy() / len(p)


def _scores(t, semillas):
    p = {n: np.mean([np.load(OUT / f"p_{n}_{t}_{s}.npy").astype(np.float64) for s in semillas], axis=0) for n in "ABC"}
    p["D prom. prob."] = (p["A"] + p["B"] + p["C"]) / 3
    p["D prom. ranking"] = (_pct(p["A"]) + _pct(p["B"]) + _pct(p["C"])) / 3
    p["B+C prom. prob."] = (p["B"] + p["C"]) / 2          # extra, solo como referencia
    return p


def resumir():
    con = duckdb.connect(str(P.db), read_only=True)
    fr = get_meta(con, "fraccion_envios")
    clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201906 AND 201910").df()
    con.close()
    filas = []
    replicas = {"semillerío 5": SEMILLAS, **{f"semilla {s}": [s] for s in SEMILLAS}}
    for t in EVAL:
        ids = np.load(OUT / f"ids_{t}.npy")
        c = clase[clase.mes == t].set_index("numero_de_cliente")["clase_ternaria"].reindex(ids).to_numpy()
        assert not pd.isna(c).any()
        k = round(fr * len(ids))
        for rep, ss in replicas.items():
            for est, p in _scores(t, ss).items():
                cu = ganancia.curva(c == "BAJA+2", p)
                filas.append(dict(replica=rep, estrategia=est, mes=t, ganancia_corte=float(cu[k - 1]), envios_corte=k,
                                  ganancia_max=float(cu.max()), envios_max=int(cu.argmax() + 1),
                                  auc=ganancia.auc(np.isin(c, ["BAJA+1", "BAJA+2"]), p)))
    r = pd.DataFrame(filas)
    r.to_csv(P.data / "ensamble_wf.csv", index=False)
    pd.set_option("display.width", 200)
    s5 = r[r.replica == "semillerío 5"]
    orden = ["A", "B", "C", "D prom. prob.", "D prom. ranking", "B+C prom. prob."]
    for m, nombre in (("ganancia_corte", "ganancia con corte 3,2 % (M)"), ("ganancia_max", "máximo de la curva (M)"), ("auc", "AUC")):
        tab = s5.pivot(index="estrategia", columns="mes", values=m).loc[orden]
        if m != "auc":
            tab["total"] = tab.sum(axis=1)
        print(f"\n== Semillerío de 5: {nombre} ==\n{tab.round(4 if m == 'auc' else 1).to_string()}")
    print("\n== Contra cada estrategia (semillerío de 5 por mes; semilla por semilla para el ruido) ==")
    por = r[r.replica != "semillerío 5"].pivot_table(index=["mes", "replica"], columns="estrategia", values="ganancia_corte")
    resumen = []
    for d in ("D prom. prob.", "D prom. ranking", "B+C prom. prob."):
        for ref in ("A", "B", "C"):
            a = s5.pivot(index="mes", columns="estrategia", values="ganancia_corte")
            dm = a[d] - a[ref]
            dp = (por[d] - por[ref]).dropna()
            tst = dp.mean() / (dp.std(ddof=1) / np.sqrt(len(dp)))
            fila = dict(ensamble=d, contra=ref, dif_total_5_meses=dm.sum(), dif_pct=dm.sum() / a[ref].sum(),
                        meses_que_gana=int((dm > 0).sum()), pares_que_gana=int((dp > 0).sum()), pares=len(dp),
                        dif_media_par=dp.mean(), t_pares=tst)
            resumen.append(fila)
            print(f"{d} vs {ref}: {dm.sum():+.1f} M en 5 meses ({fila['dif_pct']:+.1%}), gana {fila['meses_que_gana']} de 5 meses; "
                  f"por semilla {dp.mean():+.2f} M/mes, t = {tst:.2f}, gana {fila['pares_que_gana']} de {len(dp)} pares | "
                  + ", ".join(f"{m} {x:+.1f}" for m, x in dm.items()))
    pd.DataFrame(resumen).to_csv(P.data / "ensamble_resumen.csv", index=False)


if __name__ == "__main__":
    {"preparar": preparar, "correr": correr, "resumir": resumir}[sys.argv[1]]()
