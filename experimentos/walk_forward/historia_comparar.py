"""Compara la variante hist (historia.py) contra la B de referencia de la tanda del 7/12 (pareado por mes y semilla).

    CHURN_HOME=~/lab_hist uv run python experimentos/walk_forward/historia_comparar.py <carpeta_referencia> <carpeta_salida>
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from churn import ganancia
from churn.config import P
from churn.db import get_meta

REF, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
EVAL = [201906, 201907, 201908, 201909, 201910]
r = pd.read_parquet(P.data / "historia_semillas.parquet")
ref = pd.read_csv(REF / "resultados.csv")
ref = ref[ref["semilla"].astype(str) != "ensamble"].copy()
ref["semilla"] = ref["semilla"].astype(int)
con = duckdb.connect(str(P.db), read_only=True)
fr = get_meta(con, "fraccion_envios")
clase = con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201906 AND 201910").df()
con.close()

# 1) control: mi base de 201906 reproduce la referencia (mismas filas sorteadas, misma ganancia)
b = r[(r["variante"] == "base")].set_index("semilla")
rf = ref[ref["mes"] == 201906].set_index("semilla")
ids_mio = np.load(P.data / "ids_201906.npy")
ids_ref = np.load(REF / "ids_201906.npy")
assert (ids_mio == ids_ref).all(), "ids distintos"
dif_prob = max(np.abs(np.load(P.data / f"prob_base_201906_{s}.npy") - np.load(REF / f"prob_201906_s{s}.npy")).max() for s in range(1, 11))
print(f"control 201906 base vs referencia: filas iguales {(b['filas_train'] == rf['filas_train']).all()}, "
      f"dif. máx. ganancia {np.abs(b['ganancia_corte'] - rf['ganancia_fija']).max():.4f}, dif. máx. probabilidad {dif_prob:.2e}")

# 2) por semilla, pareado
h = r[r["variante"] == "hist"].set_index(["mes", "semilla"])
rr = ref.set_index(["mes", "semilla"])
assert (h["filas_train"] == rr.loc[h.index, "filas_train"]).all(), "filas de entrenamiento distintas"
par = pd.DataFrame({
    "gan_ref": rr.loc[h.index, "ganancia_fija"], "gan_hist": h["ganancia_corte"],
    "max_ref": rr.loc[h.index, "ganancia_optima"], "max_hist": h["ganancia_maxima"],
    "auc_ref": rr.loc[h.index, "auc"], "auc_hist": h["auc"],
    "seg_ref": rr.loc[h.index, "segundos"], "seg_hist": h["seg_entrenar"] + h["seg_predecir"],
})
par.reset_index().to_csv(OUT / "pareado_por_semilla.csv", index=False)


def resumen(col_r, col_h, nombre):
    d = par[col_h] - par[col_r]
    pm = d.groupby(level="mes").mean()
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    print(f"{nombre}: dif media {d.mean():+.2f} ({d.mean() / par[col_r].mean():+.2%}), t = {t:.2f}, "
          f"gana {(d > 0).sum()} de {len(d)} pares, {(pm > 0).sum()} de 5 meses | por mes: "
          + ", ".join(f"{m} {x:+.1f}" for m, x in pm.items()))
    return dict(metrica=nombre, dif_media=d.mean(), dif_pct=d.mean() / par[col_r].mean(), t=t,
                pares_ganados=int((d > 0).sum()), meses_ganados=int((pm > 0).sum()), **{f"dif_{m}": x for m, x in pm.items()})


print("\n== Por semilla (50 pares mes-semilla), hist - referencia ==")
filas = [resumen("gan_ref", "gan_hist", "ganancia corte 3,2 %"), resumen("max_ref", "max_hist", "máximo de la curva"),
         resumen("auc_ref", "auc_hist", "AUC")]

# 3) ensamble de 10 semillas
ens = []
for t in EVAL:
    ids = np.load(P.data / f"ids_{t}.npy")
    assert (ids == np.load(REF / f"ids_{t}.npy")).all(), t
    ct = clase[clase["mes"] == t].set_index("numero_de_cliente")["clase_ternaria"].reindex(ids).to_numpy()
    k = round(fr * len(ct))
    for nombre, p in (("referencia", np.mean([np.load(REF / f"prob_{t}_s{s}.npy") for s in range(1, 11)], axis=0)),
                      ("hist", np.mean([np.load(P.data / f"prob_hist_{t}_{s}.npy") for s in range(1, 11)], axis=0))):
        c = ganancia.curva(ct == "BAJA+2", p)
        ens.append(dict(variante=nombre, mes=t, ganancia_corte=c[k - 1], ganancia_maxima=c.max(),
                        envios_maximo=int(c.argmax() + 1), auc=ganancia.auc(np.isin(ct, ["BAJA+1", "BAJA+2"]), p)))
ens = pd.DataFrame(ens)
ens.to_csv(OUT / "ensamble_10_semillas.csv", index=False)
print("\n== Ensamble de 10 semillas (millones) ==")
for col in ("ganancia_corte", "ganancia_maxima", "auc"):
    w = ens.pivot(index="mes", columns="variante", values=col)[["referencia", "hist"]]
    w["dif"] = w["hist"] - w["referencia"]
    w.loc["media"] = w.mean()
    print(f"-- {col}\n{w.round(4 if col == 'auc' else 1).to_string()}")

# 4) tiempos
print("\n== Segundos por modelo (entrenar + predecir) ==")
tm = par.groupby(level="mes")[["seg_ref", "seg_hist"]].mean()
tm["seg_hist_entrenar"] = h.groupby(level="mes")["seg_entrenar"].mean()
tm["seg_hist_predecir"] = h.groupby(level="mes")["seg_predecir"].mean()
tm["seg_dataset_hist"] = h.groupby(level="mes")["seg_dataset_mes"].first()
print(tm.round(1).to_string())
bt = r[r["variante"] == "base"]
print(f"misma máquina, 201906: base {(bt['seg_entrenar'] + bt['seg_predecir']).mean():.1f} s/modelo, "
      f"hist {par.loc[201906, 'seg_hist'].mean():.1f} s/modelo")
tm.to_csv(OUT / "tiempos_por_mes.csv")
pd.DataFrame(filas).to_csv(OUT / "resumen_pareado.csv", index=False)
