"""Configuración (config.yaml), carpetas del pipeline y utilidades de meses."""
from pathlib import Path
import os

import yaml

RAIZ = Path(os.environ.get("CHURN_HOME", Path.cwd())).resolve()
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))

# MUESTRA < 1 corre todo con una fracción fija de clientes (para probar rápido). En producción es 1.
MUESTRA = float(os.environ.get("CHURN_MUESTRA", "1"))
NUM_THREADS = int(os.environ.get("NUM_THREADS", os.cpu_count() or 4))
ID = ["numero_de_cliente", "foto_mes"]


class Carpetas:
    input = RAIZ / "input"
    output = RAIZ / "output"
    reporte = RAIZ / "reporte"
    data = RAIZ / "data"
    historia = RAIZ / "data" / "historia"        # crudo de cada mes: <yyyymm>.parquet
    variables = RAIZ / "data" / "variables"      # variables de cada mes: <tipo>/<yyyymm>.parquet
    modelos = RAIZ / "modelos"
    db = RAIZ / "data" / "pipeline.duckdb"
    esquema = RAIZ / "data" / "esquema.json"
    referencia = RAIZ / "data" / "referencia.json"
    lock = RAIZ / "data" / ".lock"

    @classmethod
    def crear(cls):
        for p in (cls.input, cls.output, cls.reporte, cls.historia, cls.variables, cls.modelos):
            p.mkdir(parents=True, exist_ok=True)


P = Carpetas


def periodo(mes: int) -> int:
    return (mes // 100) * 12 + mes % 100 - 1


def mes_de(per: int) -> int:
    return (per // 12) * 100 + per % 12 + 1


def sumar(mes: int, k: int) -> int:
    return mes_de(periodo(mes) + k)


def rango(desde: int, hasta: int) -> list[int]:
    return [mes_de(p) for p in range(periodo(desde), periodo(hasta) + 1)]


def filtro_muestra(col: str = "numero_de_cliente") -> str:
    """Condición SQL que elige siempre los mismos clientes cuando MUESTRA < 1."""
    if MUESTRA >= 1:
        return "TRUE"
    return f"(CAST({col} AS BIGINT) * 2654435761) % 1000 < {int(MUESTRA * 1000)}"
