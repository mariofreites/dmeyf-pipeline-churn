"""Ganancia, corte y métricas de las predicciones (en millones)."""
import numpy as np
import pandas as pd

from .config import CFG

G_BAJA2 = CFG["ganancia"]["baja2"]
G_OTRO = CFG["ganancia"]["otro"]


def enviar_top(probabilidad, fraccion):
    """1 a los round(fraccion * n) clientes de mayor probabilidad, 0 al resto. Devuelve (rank, enviar)."""
    p = np.asarray(probabilidad)
    orden = np.argsort(-p, kind="stable")
    rank = np.empty(len(p), dtype=np.int64)
    rank[orden] = np.arange(1, len(p) + 1)
    k = int(round(fraccion * len(p)))
    return rank, (rank <= k).astype(np.int8)


def auc(positivo, score):
    positivo = np.asarray(positivo, dtype=bool)
    n_pos = int(positivo.sum())
    n_neg = len(positivo) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = pd.Series(np.asarray(score, dtype=np.float64)).rank(method="average").to_numpy()
    return float((r[positivo].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def curva(baja2, score):
    orden = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    return np.cumsum(np.where(np.asarray(baja2, dtype=bool)[orden], G_BAJA2, G_OTRO))


def metricas(df):
    """df con probabilidad, enviar y clase_ternaria de un mes y una estrategia."""
    baja2 = (df["clase_ternaria"] == "BAJA+2").to_numpy()
    c = curva(baja2, df["probabilidad"].to_numpy())
    enviados = df["enviar"].to_numpy() == 1
    return {
        "envios": int(enviados.sum()),
        "ganancia": float(np.where(baja2[enviados], G_BAJA2, G_OTRO).sum()),
        "ganancia_optima": float(c.max()),
        "envios_optimos": int(c.argmax() + 1),
        "auc": auc(df["clase_ternaria"].isin(["BAJA+1", "BAJA+2"]).to_numpy(), df["probabilidad"].to_numpy()),
        "baja2": int(baja2.sum()),
    }
