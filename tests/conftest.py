"""Pruebas de archivos raros en input/: cada prueba corre el pipeline de verdad sobre una copia de un pipeline ya
inicializado con muestra (bootstrap con CHURN_MUESTRA=0.05), así no se toca el pipeline de producción.

Preparar la base una vez (unos minutos con el 5 %):
    mkdir ~/prueba_base && cp config.yaml ~/prueba_base/   # cambiar snapshot.carpeta si se va a usar
    CHURN_HOME=~/prueba_base CHURN_MUESTRA=0.05 uv run churn bootstrap
    CHURN_HOME=~/prueba_base CHURN_MUESTRA=0.05 uv run churn exportar 202001 202002
Correr:
    CHURN_PRUEBA_BASE=~/prueba_base uv run pytest -v
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

BASE = Path(os.environ.get("CHURN_PRUEBA_BASE", "~/prueba_base")).expanduser()


class Pipeline:
    """Una copia descartable del pipeline base, con ayudas para copiar archivos a input/ y mirar el resultado."""

    def __init__(self, raiz: Path):
        self.raiz = raiz
        self.input = raiz / "input"
        self.output = raiz / "output"
        self.respaldo = raiz.parent / "respaldo"   # respaldo "al bucket" de la prueba
        self.env = {}                              # variables de entorno extra para `churn`

    def mes(self, mes) -> pd.DataFrame:
        """Un mes de prueba exportado del dataset (sin clase), como lo entregaría la cátedra."""
        return pd.read_csv(BASE / "data" / "meses_prueba" / f"{mes}.csv")

    def copiar(self, nombre, df=None, texto=None, **to_csv):
        destino = self.input / nombre
        if texto is not None:
            destino.write_text(texto)
        else:
            df.to_csv(destino, index=False, **to_csv)
        return destino

    def churn(self, *args, ok=True):
        env = {**os.environ, "CHURN_HOME": str(self.raiz), "CHURN_MUESTRA": muestra(),
               "CHURN_RESPALDO": str(self.respaldo), **self.env}
        r = subprocess.run([sys.executable, "-m", "churn.cli", *args], cwd=self.raiz, env=env,
                           capture_output=True, text=True, timeout=1800)
        salida = r.stdout + r.stderr
        assert (r.returncode == 0) == ok, f"código {r.returncode}:\n{salida[-4000:]}"
        return salida

    def sql(self, consulta, *params):
        con = duckdb.connect(str(self.raiz / "data" / "pipeline.duckdb"), read_only=True)
        try:
            return con.execute(consulta, list(params)).df()
        finally:
            con.close()

    def estado(self, mes):
        df = self.sql("SELECT estado FROM registro WHERE mes = ?", mes)
        return None if df.empty else df["estado"].iloc[0]

    def alertas(self, mes):
        return " | ".join(self.sql("SELECT mensaje FROM alertas WHERE mes = ?", mes)["mensaje"])


def muestra():
    con = duckdb.connect(str(BASE / "data" / "pipeline.duckdb"), read_only=True)
    try:
        return con.execute("SELECT valor FROM meta WHERE clave = 'muestra'").fetchone()[0]
    finally:
        con.close()


@pytest.fixture
def pipe(tmp_path):
    if not (BASE / "data" / "pipeline.duckdb").exists() or not (BASE / "data" / "meses_prueba" / "202002.csv").exists():
        pytest.skip(f"No hay pipeline base en {BASE}: ver cómo prepararlo en tests/conftest.py")
    raiz = tmp_path / "pipeline"
    raiz.mkdir()
    shutil.copy(BASE / "config.yaml", raiz / "config.yaml")
    # B con semillas adaptables llenaría cada mes hasta objetivo_minutos: en las pruebas se queda en el mínimo
    # (solo test_semillas_respaldo prueba que agrega semillas, y vuelve a poner el objetivo)
    cfg = raiz / "config.yaml"
    cfg.write_text(cfg.read_text().replace("objetivo_minutos: 14", "objetivo_minutos: 0.01"))
    shutil.copytree(BASE / "modelos", raiz / "modelos")
    shutil.copytree(BASE / "data", raiz / "data", ignore=shutil.ignore_patterns("meses_prueba", ".lock", "*.tmp"))
    for carpeta in ("input", "output", "reporte"):
        (raiz / carpeta).mkdir()
    return Pipeline(raiz)
