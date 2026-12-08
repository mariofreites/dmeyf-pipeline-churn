"""Compara cada variante de hp_b.yaml contra b_actual (ganancia con el corte fijo del pipeline, 3,2 %).

    CHURN_HOME=~/lab uv run python experimentos/hp_b_resumen.py

Lee data/lab.duckdb del laboratorio (la última configuración de cada experimento, con el 100 % de los clientes) y
escribe experimentos/hp_b_resumen.csv. Por variante:
  - diferencia del ensamble por mes y meses que gana;
  - diferencia pareada por semilla: la misma semilla y el mismo mes en las dos configuraciones (20 pares);
  - segundos por modelo (entrenamiento y predicción del mes, dividido por la cantidad de semillas).
Criterio: gana en 3 o 4 de los 4 meses y la diferencia media del ensamble supera el ruido entre semillas (3 M).
La que cumpla (solo la mejor) se corre además en 201910 como control.
"""
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd

if "CHURN_HOME" not in os.environ:
    sys.exit("Definir CHURN_HOME con la carpeta del laboratorio (ej.: CHURN_HOME=~/lab)")

from churn.config import P  # noqa: E402

REFERENCIA = "b_actual"
RUIDO = 3.0               # millones: desvío típico entre semillas (README)
MIN_MESES = 3             # gana en al menos 3 de los 4 meses
SALIDA = Path(__file__).resolve().parent / "hp_b_resumen.csv"


def leer():
    con = duckdb.connect(str(P.data / "lab.duckdb"), read_only=True)
    try:
        d = con.execute("SELECT * FROM experimentos WHERE muestra = 1").df()
    finally:
        con.close()
    # la última configuración de cada experimento (si se volvió a correr con otra, manda la más nueva)
    ultima = d.sort_values("creado").groupby("experimento")["hash_config"].last()
    return d[d["hash_config"] == d["experimento"].map(ultima)]


def comparar(d, variante, referencia, conjunto):
    v, r = d[d["experimento"] == variante], d[d["experimento"] == referencia]
    clave = ["mes", "semilla"]
    m = v.merge(r, on=clave, suffixes=("", "_ref"))
    ens = m[m["semilla"] == "ensamble"].sort_values("mes")
    sem = m[m["semilla"] != "ensamble"]
    dif_mes = ens["ganancia_fija"] - ens["ganancia_fija_ref"]
    dif_sem = sem["ganancia_fija"] - sem["ganancia_fija_ref"]
    por_semilla = (sem.assign(d=dif_sem).groupby("semilla")["d"].mean())
    n_semillas = sem["semilla"].nunique()
    fila = {
        "conjunto": conjunto, "variante": variante, "referencia": referencia,
        "meses": len(ens), "meses_gana": int((dif_mes > 0).sum()),
        "ganancia_ref": ens["ganancia_fija_ref"].mean(), "ganancia_variante": ens["ganancia_fija"].mean(),
        "dif_media_ensamble": dif_mes.mean(),
        "dif_pareada_media": dif_sem.mean(), "dif_pareada_desvio": dif_sem.std(),
        "pares": len(dif_sem), "pares_gana": int((dif_sem > 0).sum()),
        "semillas_gana": int((por_semilla > 0).sum()), "semillas": n_semillas,
        "auc_dif": (ens["auc"] - ens["auc_ref"]).mean(),
        "seg_modelo_ref": (ens["segundos_ref"] / n_semillas).mean(),
        "seg_modelo_variante": (ens["segundos"] / n_semillas).mean(),
    }
    for mes, x in zip(ens["mes"], dif_mes):
        fila[f"dif_{mes}"] = x
    for s, x in por_semilla.items():
        fila[f"dif_semilla_{s}"] = x
    fila["cumple"] = bool(fila["meses_gana"] >= min(MIN_MESES, len(ens)) and fila["dif_media_ensamble"] > RUIDO)
    return fila


def main():
    d = leer()
    filas = [comparar(d, v, REFERENCIA, "walk_forward_201906_201909")
             for v in sorted(d["experimento"].unique()) if v != REFERENCIA]
    r = pd.DataFrame(filas)
    r.round(4).to_csv(SALIDA, index=False)
    columnas = ["conjunto", "variante", "meses_gana", "dif_media_ensamble", "dif_pareada_media", "dif_pareada_desvio",
                "pares_gana", "semillas_gana", "seg_modelo_ref", "seg_modelo_variante", "cumple"]
    columnas += sorted(c for c in r.columns if c.startswith("dif_2019"))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(r[columnas].round(2).to_string(index=False))
    print(f"\nResumen en {SALIDA}")


if __name__ == "__main__":
    main()
