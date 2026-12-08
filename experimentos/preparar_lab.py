"""Prepara una carpeta de laboratorio con las variables actuales, sin entrenar A ni C.

    mkdir -p ~/lab && cp config.yaml ~/lab/
    CHURN_HOME=~/lab uv run python experimentos/preparar_lab.py

Corre solo los pasos del bootstrap que necesita `churn lab` (las mismas funciones de pipeline.py):
  1 carga 2019 al histórico, 2 referencia, chequeos (anula variables rotas) y clase,
  3 variables con historia (lags, deltas y ranking), y 5 la meta `fraccion_envios`.
Tarda unos minutos con todos los clientes, contra 2,5-3 h del bootstrap completo.
Después: CHURN_HOME=~/lab uv run churn lab experimentos/<archivo>.yaml
"""
import os
import sys
import time
from pathlib import Path

if "CHURN_HOME" not in os.environ:
    sys.exit("Definir CHURN_HOME con la carpeta del laboratorio (ej.: CHURN_HOME=~/lab), nunca la del pipeline")

from churn.config import P, RAIZ, MUESTRA          # noqa: E402  (CHURN_HOME se lee al importar)
from churn.db import conectar                      # noqa: E402
from churn.pipeline import (cargar_historia, referencia_chequeos_clase, variables_bootstrap,  # noqa: E402
                            guardar_fraccion_envios, log)

REPO = Path(__file__).resolve().parents[1]


def main():
    if RAIZ == REPO.resolve():
        sys.exit(f"CHURN_HOME apunta al repositorio ({RAIZ}): usar una carpeta aparte")
    if P.db.exists():
        sys.exit(f"Ya existe {P.db}: el laboratorio ya está preparado (para rehacerlo, borrar {P.data})")
    t0 = time.perf_counter()
    log(f"Preparando el laboratorio en {RAIZ} (muestra {MUESTRA:.0%}): pasos 1, 2, 3 y 5 del bootstrap")
    P.crear()
    con = conectar()
    try:
        cargar_historia(con)
        referencia_chequeos_clase(con)
        variables_bootstrap(con)
        guardar_fraccion_envios(con)
        con.execute("CHECKPOINT")
    finally:
        con.close()
    log(f"Laboratorio listo en {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
