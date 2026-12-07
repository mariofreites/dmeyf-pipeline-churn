"""Congeladas (como A y C del pipeline): entrenadas una vez con 201903 (lo único con clase al puntuar 201905), 5 % de CONTINUA,
5 semillas, y puntúan todos los meses 201905-201910 sin reentrenar."""
import time, numpy as np, duckdb, lightgbm as lgb
from churn import datos
from churn.config import CFG, P, NUM_THREADS, rango
from churn.estrategias import PARAMS_FIJOS
SEMILLAS = [101737, 303011, 602909, 707717, 906007]
con = duckdb.connect(str(P.db), read_only=True)
cl = con.execute("SELECT numero_de_cliente, clase_ternaria FROM clase WHERE mes = 201903").df().set_index("numero_de_cliente")["clase_ternaria"]; con.close()
hp = {**PARAMS_FIJOS, **CFG["modelo"]["hiperparametros"], "num_threads": NUM_THREADS}
out = P.data / "wf_camp"
for v in ("crudo", "rank"):
    ids, X, f = datos.cargar_variables(v, [201903])
    c = cl.reindex(ids["numero_de_cliente"].to_numpy()).to_numpy()
    for s in SEMILLAS:
        filas = (c != "CONTINUA") | (np.random.default_rng([s, 201903]).random(len(c)) < 0.05)
        y = np.isin(c[filas], ["BAJA+1", "BAJA+2"]).astype(np.float32)
        prm = {**hp, "seed": s, "bagging_seed": s, "feature_fraction_seed": s}; prm["num_leaves"] = int(prm["num_leaves"])
        prm["min_data_in_leaf"] = max(20, int(round(prm["min_data_in_leaf"] * filas.sum() / CFG["modelo"]["filas_baseline"])))
        b = lgb.train(prm, lgb.Dataset(X[filas], label=y, feature_name=f, params={"max_bin": 31, "verbose": -1}), CFG["modelo"]["iteraciones"])
        for t in rango(201905, 201910):
            _, Xt, _ = datos.cargar_variables(v, [t], f)
            np.save(out / f"p_{v}cong_{t}_{s}.npy", b.predict(Xt, num_threads=NUM_THREADS).astype(np.float32))
        print(time.strftime("%H:%M:%S"), v, s, flush=True)
