"""Controles de scoring y salida: SOLO alertan, nunca cortan la corrida ni cambian la salida.

Controles que ya existían (en otros módulos), para no duplicarlos:
  ingesta    separador distinto de ',', ids no numéricos o repetidos, foto_mes distinto del nombre, columnas faltantes
             o sobrantes, mes anterior ausente (pipeline.paso_ingesta); archivo vacío o sin ids: falla con mensaje
  datos      filas contra el mes anterior, variables rotas o faltantes (se anulan), drift PSI (chequeos.chequear_mes)
  variables  faltan meses previos para los lags (datos.calcular_variables)
  operación  corrida que pasó el límite de minutos o que falló (pipeline.procesar_mes)

Los de acá, después de escribir output/churn_<mes>.csv (se relee el archivo escrito: se controla lo que se entrega):
  1 filas e ids del output contra los clientes ingresados del mes (data/historia/<mes>.parquet)
  2 probabilidades válidas: sin vacíos, entre 0 y 1, no todas iguales (también las de cada estrategia)
  3 enviar: solo 0 y 1, la proporción del corte y que los enviados sean los de mayor probabilidad
  4 cambio fuerte contra el mes anterior: PSI del score y media de la probabilidad (misma estrategia) y cuántos de
    los contactados ya se habían contactado el mes anterior
  5 tiempo cercano al límite (antes del reporte)

Umbrales (se pueden pisar con una sección `controles:` en config.yaml). Calibrados solo con 2019, sin etiquetas:
entre las predicciones de 201911 y 201912 del bootstrap, el PSI del score fue 0,002-0,021, la media de la
probabilidad cambió 8-13 % y el 62 % de los contactados de 201912 ya estaba en 201911 (en las tres estrategias).
"""
import numpy as np
import pandas as pd

from .config import CFG
from .datos import archivo_historia
from .db import alerta, get_meta

UMBRALES = {
    "psi_score": 0.10,          # 5 veces lo normal entre meses de 2019
    "media_score": 0.50,        # cambio relativo de la probabilidad media (normal: hasta 13 %)
    "repiten_min": 0.30,        # proporción de contactados que ya se contactaron el mes anterior (normal: 62 %)
    "tiempo_aviso": 0.80,       # fracción del límite de minutos a partir de la cual se avisa
}


def umbral(clave):
    return (CFG.get("controles") or {}).get(clave, UMBRALES[clave])


def _seguro(con, mes, nombre, funcion, *args):
    """Corre un control; si el control mismo falla, lo avisa con severidad baja y sigue."""
    try:
        funcion(con, mes, *args)
    except Exception as e:  # un control nunca corta la corrida
        alerta(con, mes, "salida", "baja", f"el control '{nombre}' no pudo correr: {e}")


def _psi(ref, act):
    cortes = np.unique(np.quantile(ref, np.linspace(0.1, 0.9, 9)))
    p = [np.clip(np.bincount(np.searchsorted(cortes, v, side="right"), minlength=len(cortes) + 1) / len(v), 1e-4, None)
         for v in (np.asarray(ref, float), np.asarray(act, float))]
    return float(np.sum((p[1] - p[0]) * np.log(p[1] / p[0])))


def control_ids(con, mes, salida):
    entrada = con.execute(f"SELECT numero_de_cliente FROM read_parquet('{archivo_historia(mes).as_posix()}')").df()
    ids_in = set(entrada["numero_de_cliente"].astype(np.int64))
    ids_out = salida["numero_de_cliente"]
    repetidos = int(ids_out.duplicated().sum())
    faltan = len(ids_in - set(ids_out.astype(np.int64)))
    sobran = len(set(ids_out.astype(np.int64)) - ids_in)
    if len(salida) != len(ids_in) or repetidos or faltan or sobran:
        alerta(con, mes, "salida", "alta", f"el output tiene {len(salida)} filas para {len(ids_in)} clientes ingresados "
               f"({faltan} faltan, {sobran} sobran, {repetidos} repetidos)")


def control_probabilidades(con, mes, salida):
    columnas = ["probabilidad"] + [c for c in salida.columns if c.startswith("prob_")]
    for c in columnas:
        p = pd.to_numeric(salida[c], errors="coerce")
        problemas = []
        if p.isna().any():
            problemas.append(f"{int(p.isna().sum())} vacías o no numéricas")
        if ((p < 0) | (p > 1)).any():
            problemas.append(f"{int(((p < 0) | (p > 1)).sum())} fuera de [0, 1]")
        if p.notna().any() and p.nunique() <= 1:
            problemas.append("todas iguales")
        if problemas:
            alerta(con, mes, "salida", "alta", f"probabilidades inválidas en {c}: {', '.join(problemas)}")


def control_enviar(con, mes, salida):
    e = pd.to_numeric(salida["enviar"], errors="coerce")
    if not e.isin([0, 1]).all():
        alerta(con, mes, "salida", "alta", f"enviar tiene {int((~e.isin([0, 1])).sum())} valores que no son 0 ni 1")
        return
    fraccion = get_meta(con, "fraccion_envios")
    esperado = int(round(fraccion * len(salida)))
    envios = int(e.sum())
    if envios != esperado:
        alerta(con, mes, "salida", "media", f"{envios} envíos ({envios / max(len(salida), 1):.2%}); el corte pide "
               f"{esperado} ({fraccion:.2%})")
    p = pd.to_numeric(salida["probabilidad"], errors="coerce")
    if 0 < envios < len(salida) and p[e == 1].min() < p[e == 0].max():
        alerta(con, mes, "salida", "media", "hay clientes no enviados con más probabilidad que alguno enviado")


def control_cambio(con, mes, salida, campeona):
    anterior = con.execute("SELECT max(mes) FROM predicciones WHERE mes < ?", [mes]).fetchone()[0]
    if anterior is None:
        return
    previa = con.execute("SELECT probabilidad FROM predicciones WHERE mes = ? AND estrategia = ?",
                         [anterior, campeona]).df()["probabilidad"].to_numpy()
    actual = pd.to_numeric(salida["probabilidad"], errors="coerce").dropna().to_numpy()
    if len(previa) and len(actual):
        psi = _psi(previa, actual)
        media = actual.mean() / max(previa.mean(), 1e-12) - 1
        if psi > umbral("psi_score") or abs(media) > umbral("media_score"):
            alerta(con, mes, "salida", "media", f"el score de {campeona} cambió mucho contra {anterior}: PSI {psi:.2f}, "
                   f"probabilidad media {media:+.0%}")
    # lista contactada: contra la que se entregó el mes anterior (la de su campeona)
    # (si ese mes no tuvo decisión, como 201912 del bootstrap, contra la misma estrategia)
    previa_campeona = con.execute("SELECT campeona FROM decisiones WHERE mes = ?", [anterior]).fetchone()
    entregada = con.execute("SELECT numero_de_cliente FROM predicciones WHERE mes = ? AND estrategia = ? AND enviar = 1",
                            [anterior, previa_campeona[0] if previa_campeona else campeona]).df()["numero_de_cliente"]
    enviados = salida.loc[pd.to_numeric(salida["enviar"], errors="coerce") == 1, "numero_de_cliente"]
    if len(entregada) and len(enviados):
        repiten = enviados.isin(set(entregada)).mean()
        if repiten < umbral("repiten_min"):
            alerta(con, mes, "salida", "media", f"solo el {repiten:.0%} de los contactados ya se había contactado en "
                   f"{anterior} (lo normal en 2019: ~60 %)")


def controlar_salida(con, mes, ruta, campeona):
    """Controles 1 a 4 sobre el archivo entregado."""
    try:
        salida = pd.read_csv(ruta)
    except Exception as e:
        alerta(con, mes, "salida", "alta", f"no se pudo releer {ruta.name}: {e}")
        return
    _seguro(con, mes, "filas e ids", control_ids, salida)
    _seguro(con, mes, "probabilidades", control_probabilidades, salida)
    _seguro(con, mes, "enviar", control_enviar, salida)
    _seguro(con, mes, "cambio contra el mes anterior", control_cambio, salida, campeona)


def controlar_tiempo(con, mes, segundos):
    """Control 5: aviso si la corrida ya usó buena parte del límite (el límite mismo lo controla el pipeline)."""
    limite = CFG["limite_minutos"] * 60
    if umbral("tiempo_aviso") * limite < segundos <= limite:
        alerta(con, mes, "operacion", "media", f"la corrida va en {segundos / 60:.1f} min, cerca del límite de "
               f"{CFG['limite_minutos']} (aviso desde el {umbral('tiempo_aviso'):.0%})")
