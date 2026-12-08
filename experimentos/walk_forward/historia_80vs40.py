"""80 contra 40 variables con historia (pareado por mes y semilla, y ensamble de 10). Rutas: lab de 40, lab de 80, salida."""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from churn import ganancia
from churn.db import get_meta

L40, L80, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
a = pd.read_parquet(L40 / "data/historia_semillas.parquet").query("variante == 'hist'").set_index(["mes", "semilla"])
b = pd.read_parquet(L80 / "data/historia_semillas.parquet").query("variante == 'hist'").set_index(["mes", "semilla"])
assert (a["filas_train"] == b.loc[a.index, "filas_train"]).all() and (a["hash_filas"] == b.loc[a.index, "hash_filas"]).all()
print("\n== Por semilla, 80 - 40 ==")
filas = []
for col in ("ganancia_corte", "ganancia_maxima", "auc"):
    d = b.loc[a.index, col] - a[col]
    pm = d.groupby(level="mes").mean()
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    print(f"{col}: dif media {d.mean():+.3f} ({d.mean() / a[col].mean():+.2%}), t = {t:.2f}, gana {(d > 0).sum()} de 50 pares, "
          f"{(pm > 0).sum()} de 5 meses | " + ", ".join(f"{m} {x:+.2f}" for m, x in pm.items()))
    filas.append(dict(metrica=col, dif_media=d.mean(), t=t, pares=int((d > 0).sum()), meses=int((pm > 0).sum()), **{str(m): x for m, x in pm.items()}))
seg = pd.DataFrame({"seg_40": (a["seg_entrenar"] + a["seg_predecir"]).groupby(level="mes").mean(),
                    "seg_80": (b["seg_entrenar"] + b["seg_predecir"]).groupby(level="mes").mean()})
print("\n== Segundos por modelo ==\n" + seg.round(1).to_string())
con = duckdb.connect(str(L80 / "data/pipeline.duckdb"), read_only=True)
fr = get_meta(con, "fraccion_envios")
clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201906 AND 201910").df()
con.close()
ens = []
for t in (201906, 201907, 201908, 201909, 201910):
    ids = np.load(L80 / f"data/ids_{t}.npy")
    assert (ids == np.load(L40 / f"data/ids_{t}.npy")).all()
    ct = clase[clase["mes"] == t].set_index("numero_de_cliente")["clase_ternaria"].reindex(ids).to_numpy()
    for n, L in (("40", L40), ("80", L80)):
        p = np.mean([np.load(L / f"data/prob_hist_{t}_{s}.npy") for s in range(1, 11)], axis=0)
        c = ganancia.curva(ct == "BAJA+2", p)
        ens.append(dict(variante=n, mes=t, ganancia_corte=c[round(fr * len(ct)) - 1], ganancia_maxima=c.max()))
ens = pd.DataFrame(ens)
w = ens.pivot(index="mes", columns="variante", values="ganancia_corte")
w["dif"] = w["80"] - w["40"]
w.loc["media"] = w.mean()
print("\n== Ensamble 10 semillas, corte 3,2 % ==\n" + w.round(1).to_string())
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(filas).to_csv(OUT / "80_vs_40_pareado.csv", index=False)
ens.to_csv(OUT / "80_vs_40_ensamble.csv", index=False)
seg.to_csv(OUT / "80_vs_40_tiempos.csv")
