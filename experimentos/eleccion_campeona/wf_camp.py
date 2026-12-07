"""Walk forward 2019 para la prueba 3 (cómo elegir la campeona): entrena crudo y rank para cada mes 201905-201910
con 201903..t-2, 5 % de CONTINUA, 5 semillas, y guarda las probabilidades de cada semilla."""
import time, numpy as np, pandas as pd, duckdb, lightgbm as lgb
from churn import datos
from churn.config import CFG, P, NUM_THREADS, rango, sumar
from churn.estrategias import PARAMS_FIJOS
SEMILLAS = [101737, 303011, 602909, 707717, 906007]
FRACCION = 0.05
T_ALL = rango(201905, 201910)
con = duckdb.connect(str(P.db), read_only=True)
clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201903 AND 201910").df(); con.close()
clase = {int(m): g.set_index("numero_de_cliente")["clase_ternaria"] for m, g in clase.groupby("mes")}
hp = {**PARAMS_FIJOS, **CFG["modelo"]["hiperparametros"], "num_threads": NUM_THREADS}
out = P.data / "wf_camp"; out.mkdir(exist_ok=True)
for v in ("crudo", "rank"):
    cache = {}
    def ent(m):
        if m not in cache:
            ids, X, f = datos.cargar_variables(v, [m])
            c = clase[m].reindex(ids["numero_de_cliente"].to_numpy()).to_numpy()
            u = np.stack([np.random.default_rng([s, m]).random(len(c)) for s in SEMILLAS], axis=1)
            usa = (c != "CONTINUA")[:, None] | (u < FRACCION); k = usa.any(axis=1)
            cache[m] = (X[k], c[k], usa[k], f)
        return cache[m]
    for t in T_ALL:
        meses = rango(201903, sumar(t, -2))
        partes = [ent(m) for m in meses]; f = partes[0][3]
        Xtr = np.concatenate([p[0] for p in partes]); ctr = np.concatenate([p[1] for p in partes]); usa = np.concatenate([p[2] for p in partes])
        ids, Xt, _ = datos.cargar_variables(v, [t], f)
        np.save(out / f"ids_{t}.npy", ids["numero_de_cliente"].to_numpy())
        for j, s in enumerate(SEMILLAS):
            dst = out / f"p_{v}_{t}_{s}.npy"
            if dst.exists(): continue
            t0 = time.time(); filas = usa[:, j]
            y = np.isin(ctr[filas], ["BAJA+1", "BAJA+2"]).astype(np.float32)
            prm = {**hp, "seed": s, "bagging_seed": s, "feature_fraction_seed": s}; prm["num_leaves"] = int(prm["num_leaves"])
            prm["min_data_in_leaf"] = max(20, int(round(prm["min_data_in_leaf"] * filas.sum() / CFG["modelo"]["filas_baseline"])))
            b = lgb.train(prm, lgb.Dataset(Xtr[filas], label=y, feature_name=f, params={"max_bin": 31, "verbose": -1}), CFG["modelo"]["iteraciones"])
            np.save(dst, b.predict(Xt, num_threads=NUM_THREADS).astype(np.float32))
            print(time.strftime("%H:%M:%S"), v, t, s, f"{meses[0]}-{meses[-1]}", int(filas.sum()), f"{time.time()-t0:.0f}s", flush=True)
        del Xtr, Xt
