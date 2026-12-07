"""Walk forward 2019: estrategia B con undersampling de CONTINUA al 10 % (us10, el de main) contra 5 % (us05) y 20 % (us20).

Mismo diseño que experimentos/walk_forward/wf.py (EXPERIMENTOS.md): variables de B (base: lags/deltas 1-2 + montos con
ranking), HP baseline, min_data_in_leaf escalado a las filas, para cada mes t de 201906 a 201910 se entrena con
201903 .. t-2 y se puntúa t con TODOS sus clientes. 5 semillas. El sorteo de CONTINUA usa el mismo número al azar u por
(semilla, mes) en las tres variantes: us10 = las filas de us05 + otro 5 % de CONTINUA, us20 = las de us10 + otro 10 %
(comparación pareada).

    export CHURN_HOME=~/lab_wf WF_VARIANTES=base
    uv run python experimentos/walk_forward/wf.py preparar && uv run python experimentos/walk_forward/wf.py variables
    uv run python experimentos/undersampling/wf_us.py correr
    uv run python experimentos/undersampling/wf_us.py resumir      # deja us_semillas.csv y us_ensamble.csv en CHURN_HOME/data
"""
import sys
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "walk_forward"))
from wf import SEMILLAS, EVAL, log  # noqa: E402  (mismas semillas y meses que los experimentos anteriores)

from churn import datos, ganancia
from churn.config import CFG, P, NUM_THREADS, rango, sumar
from churn.db import get_meta
from churn.estrategias import PARAMS_FIJOS

FRACCIONES = {"us05": 0.05, "us10": 0.10, "us20": 0.20}
RES = P.data / "wf_us.parquet"


def cargar_clase():
    con = duckdb.connect(str(P.db), read_only=True)
    clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201903 AND 201910").df()
    fr = get_meta(con, "fraccion_envios")
    con.close()
    return {int(m): g.set_index("numero_de_cliente")["clase_ternaria"] for m, g in clase.groupby("mes")}, fr


def correr():
    clase, fraccion_envios = cargar_clase()
    hechas = pd.read_parquet(RES) if RES.exists() else pd.DataFrame(columns=["variante", "mes", "semilla"])
    filas_out = [hechas] if len(hechas) else []
    hp = {**PARAMS_FIJOS, **CFG["modelo"]["hiperparametros"], "num_threads": NUM_THREADS}
    fmax = max(FRACCIONES.values())
    cache = {}

    def entrenamiento(m):
        if m not in cache:
            ids, X, features = datos.cargar_variables("base", [m])
            c = clase[m].reindex(ids["numero_de_cliente"].to_numpy()).to_numpy()
            assert not pd.isna(c).any(), f"filas sin clase en {m}"
            u = np.stack([np.random.default_rng([s, m]).random(len(c)) for s in SEMILLAS], axis=1)
            keep = (c != "CONTINUA") | (u < fmax).any(axis=1)
            cache[m] = (X[keep], c[keep], u[keep], features)
        return cache[m]

    for t in EVAL:
        meses = rango(201903, sumar(t, -2))
        partes = [entrenamiento(m) for m in meses]
        features = partes[0][3]
        Xtr = np.concatenate([p[0] for p in partes])
        ctr = np.concatenate([p[1] for p in partes])
        utr = np.concatenate([p[2] for p in partes])
        ids, Xt, _ = datos.cargar_variables("base", [t], features)
        ct = clase[t].reindex(ids["numero_de_cliente"].to_numpy()).to_numpy()
        k_fijo = round(fraccion_envios * len(ct))
        for v, f in FRACCIONES.items():
            for j, s in enumerate(SEMILLAS):
                if ((hechas["variante"] == v) & (hechas["mes"] == t) & (hechas["semilla"] == s)).any():
                    continue
                t0 = time.perf_counter()
                filas = (ctr != "CONTINUA") | (utr[:, j] < f)
                y = np.isin(ctr[filas], ["BAJA+1", "BAJA+2"]).astype(np.float32)
                params = {**hp, "seed": s, "bagging_seed": s, "feature_fraction_seed": s}
                params["num_leaves"] = int(params["num_leaves"])
                params["min_data_in_leaf"] = max(20, int(round(params["min_data_in_leaf"] * filas.sum() / CFG["modelo"]["filas_baseline"])))
                d = lgb.Dataset(Xtr[filas], label=y, feature_name=features, params={"max_bin": 31, "verbose": -1})
                b = lgb.train(params, d, num_boost_round=CFG["modelo"]["iteraciones"])
                t_train = time.perf_counter() - t0
                p = b.predict(Xt, num_threads=NUM_THREADS)
                curva = ganancia.curva(ct == "BAJA+2", p)
                fila = dict(variante=v, fraccion=f, mes=t, semilla=s, meses_train=f"{meses[0]}-{meses[-1]}",
                            filas_train=int(filas.sum()), min_data_in_leaf=params["min_data_in_leaf"], variables=len(features),
                            ganancia_fija=float(curva[k_fijo - 1]), envios_fijo=k_fijo,
                            ganancia_optima=float(curva.max()), envios_optimos=int(curva.argmax() + 1),
                            auc=ganancia.auc(np.isin(ct, ["BAJA+1", "BAJA+2"]), p),
                            segundos_entrenar=t_train, segundos=time.perf_counter() - t0)
                np.save(P.data / f"prob_{v}_{t}_{s}.npy", p.astype(np.float32))
                filas_out.append(pd.DataFrame([fila]))
                pd.concat(filas_out, ignore_index=True).to_parquet(RES)
                log(f"{v} {t} s{s}: ganancia {fila['ganancia_fija']:.1f} (óptima {fila['ganancia_optima']:.1f}) "
                    f"AUC {fila['auc']:.4f} | {fila['filas_train']} filas, {fila['segundos']:.0f} s")
        del Xtr, Xt


def resumir():
    r = pd.read_parquet(RES)
    clase, fr = cargar_clase()
    ens = []
    for (v, t), g in r.groupby(["variante", "mes"]):
        ids = pq.read_table(P.variables / "base" / f"{t}.parquet", columns=["numero_de_cliente"]).column(0).to_numpy()
        ct = clase[t].reindex(ids).to_numpy()
        p = np.mean([np.load(P.data / f"prob_{v}_{t}_{s}.npy") for s in g["semilla"]], axis=0)
        c = ganancia.curva(ct == "BAJA+2", p)
        ens.append(dict(variante=v, mes=t, semillas=len(g), ganancia_fija=c[round(fr * len(ct)) - 1], ganancia_optima=c.max(),
                        envios_optimos=int(c.argmax() + 1), auc=ganancia.auc(np.isin(ct, ["BAJA+1", "BAJA+2"]), p)))
    ens = pd.DataFrame(ens)
    otras = [v for v in FRACCIONES if v != "us10" and v in set(r["variante"])]
    for col, tit in [("ganancia_fija", "ganancia con el corte 3,2 %"), ("ganancia_optima", "máximo de la curva"), ("auc", "AUC")]:
        tab = ens.pivot(index="mes", columns="variante", values=col)
        print(f"\n== Ensamble de 5 semillas: {tit} ==")
        print(tab.round(4 if col == "auc" else 1).to_string())
        for v in otras:
            dif = tab[v] - tab["us10"]
            if col == "auc":
                print(f"   {v} - us10: AUC sube en {(dif > 0).sum()} de 5 meses (dif media {dif.mean():+.4f})")
            else:
                print(f"   {v} - us10: total 5 meses {tab[v].sum():.1f} vs {tab['us10'].sum():.1f}, dif {dif.sum():+.1f} "
                      f"({dif.sum() / tab['us10'].sum():+.2%}), {v} gana en {(dif > 0).sum()} de 5 meses")
    for col in ("ganancia_fija", "ganancia_optima"):
        ancha = r.pivot_table(index=["mes", "semilla"], columns="variante", values=col)
        sd = ancha.groupby(level="mes").std().mean()
        print(f"\n== Semilla por semilla ({col}), contra us10 (el de main) ==")
        print("   ruido entre semillas (desvío medio dentro del mes): " + ", ".join(f"{v} {sd[v]:.1f}" for v in ancha.columns))
        for v in otras:
            d = (ancha[v] - ancha["us10"]).dropna()
            por_mes = d.groupby(level="mes").mean()
            tstat = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            print(f"   {v} - us10: dif media {d.mean():+.2f} M ({d.mean() / ancha['us10'].mean():+.2%}), t = {tstat:.2f}, "
                  f"gana en {(d > 0).sum()} de {len(d)} pares y en {(por_mes > 0).sum()} de {len(por_mes)} meses")
            print("      por mes:", ", ".join(f"{m} {x:+.1f}" for m, x in por_mes.items()))
    print("\n== Tiempo por modelo (s): entrenar / entrenar+predecir; filas de entrenamiento ==")
    print(r.groupby(["variante", "mes"])[["segundos_entrenar", "segundos", "filas_train"]].mean().round(0).unstack(0).to_string())
    ens.to_csv(P.data / "us_ensamble.csv", index=False)
    r.to_csv(P.data / "us_semillas.csv", index=False)


if __name__ == "__main__":
    {"correr": correr, "resumir": resumir}[sys.argv[1]]()
