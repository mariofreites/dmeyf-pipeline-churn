"""Orquestador: el bootstrap (una vez) y los 8 pasos que corren con cada archivo de input/.

Cada paso es una función chica que lee y escribe en la base (data/pipeline.duckdb) o en data/.
El orden está en PASOS: para reemplazar un paso alcanza con cambiar su función.
"""
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from .config import CFG, P, MUESTRA, filtro_muestra, rango, sumar
from . import datos, chequeos, controles, ganancia, reporte, respaldo
from .db import conectar, alerta, set_meta, get_meta
from .estrategias import todas

PATRON = re.compile(r"^(\d{6})\.csv$")
RELOJ = {}   # inicio del mes en curso (cuando se copió el archivo): lo usan las semillas adaptables de B
PASOS_DESPUES_DEL_REENTRENO = ("6 scoring", "7 decision y salida", "8 reporte")


def log(*partes):
    print(time.strftime("%H:%M:%S"), *partes, flush=True)


# ---------------------------------------------------------------------------------------------
# Bootstrap: carga 2019, arma referencias, entrena las estrategias y puntúa 201911-201912
# ---------------------------------------------------------------------------------------------
def dataset():
    ruta = Path(CFG["datos"]["archivo"]).expanduser()
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        log("Bajando el dataset a", ruta)
        urlretrieve(CFG["datos"]["url"], ruta.with_suffix(".tmp"))
        ruta.with_suffix(".tmp").replace(ruta)
    return ruta


def bootstrap():
    P.crear()
    if P.db.exists():
        raise SystemExit("Ya hay un pipeline en data/. Para empezar de cero: uv run churn reset --todo")
    con = conectar()
    set_meta(con, "muestra", MUESTRA)
    desde, hasta = CFG["datos"]["meses_bootstrap"]
    log(f"1/6 Cargando {desde}-{hasta} al histórico (muestra de clientes: {MUESTRA:.0%})")
    con.execute(f"""CREATE TEMP TABLE crudo AS SELECT * FROM read_csv('{dataset().as_posix()}', sample_size = -1)
                    WHERE foto_mes BETWEEN {desde} AND {hasta} AND {filtro_muestra()}""")
    columnas = [r[0] for r in con.execute("DESCRIBE crudo").fetchall() if r[0] not in ("numero_de_cliente", "foto_mes")]
    P.esquema.write_text(json.dumps(columnas))
    for m in rango(desde, hasta):
        con.execute(f"COPY (SELECT * FROM crudo WHERE foto_mes = {m} ORDER BY numero_de_cliente) "
                    f"TO '{datos.archivo_historia(m).as_posix()}' (FORMAT parquet)")
        n = con.execute(f"SELECT count(*) FROM crudo WHERE foto_mes = {m}").fetchone()[0]
        con.execute("INSERT INTO registro VALUES (?, 'bootstrap', ?, now(), now(), 'bootstrap', 0)", [m, n])
    con.execute("DROP TABLE crudo")

    log("2/6 Referencia de 2019 para drift, chequeos de cada mes de 2019 y clase")
    chequeos.armar_referencia(con)
    for m in rango(desde, hasta):  # las variables rotas de 2019 (201905, 201910) se anulan antes de entrenar
        chequeos.chequear_mes(con, m)
    datos.actualizar_clase(con)

    log("3/6 Variables de 2019 (lags, deltas, ranking e historia)")
    datos.calcular_variables(con, rango(sumar(desde, 2), hasta))

    log("4/6 Entrenando las estrategias (puede tardar)")
    etiquetados = etiquetados_con_variables(con)
    for nombre, e in todas().items():
        if e.reentrena:  # se entrenan en el paso 6, una vez por mes puntuado, respetando el hueco de 2 meses
            log(f"   {nombre}: {e.cfg['descripcion']} | se entrena en el paso 6")
            continue
        meses = e.meses_entrenamiento(etiquetados)
        log(f"   {nombre}: {e.cfg['descripcion']} | meses {meses[0]}-{meses[-1]}")
        imp = e.entrenar(con, meses)
        if nombre == "A":  # la importancia del baseline define qué variables son críticas en los chequeos
            por_variable = {}
            for f, g in imp.items():
                base = re.sub(r"_(lag1|lag2|delta1|delta2|max6|rango6|pend4|relc1)$", "", f)
                por_variable[base] = por_variable.get(base, 0) + g
            orden = sorted(por_variable.items(), key=lambda kv: -kv[1])
            con.executemany("INSERT INTO importancia VALUES (?, ?, ?)",
                            [(v, g, i + 1) for i, (v, g) in enumerate(orden)])

    log("5/6 Corte: misma proporción de clientes que el baseline")
    n_base = con.execute(f"SELECT count(*) FROM read_parquet('{datos.archivo_historia(CFG['corte']['mes_baseline']).as_posix()}')").fetchone()[0]
    fraccion = CFG["corte"]["envios_baseline"] / (n_base / MUESTRA) if MUESTRA < 1 else CFG["corte"]["envios_baseline"] / n_base
    set_meta(con, "fraccion_envios", fraccion)
    log(f"   se envía al {fraccion:.2%} de los clientes de cada mes")

    log("6/6 Puntuando 201911 y 201912, para tener ganancia real desde que entra 202001")
    for m in (sumar(hasta, -1), hasta):
        for nombre, e in todas().items():  # al puntuar m solo se conoce la clase hasta m-2
            if e.reentrena:
                meses = e.meses_entrenamiento(etiquetados_con_variables(con, hasta=sumar(m, -2)))
                log(f"   {nombre}: entrenando con {meses[0]}-{meses[-1]} para puntuar {m}")
                e.entrenar(con, meses)
        paso_scoring(con, m)
    con.close()
    reporte.generar()
    log("Bootstrap listo. Siguiente: copiar <yyyymm>.csv en input/ y correr `uv run churn run`")


# ---------------------------------------------------------------------------------------------
# Los 8 pasos de cada mes
# ---------------------------------------------------------------------------------------------
def paso_ingesta(con, mes, ruta):
    """Lee el CSV, controla columnas, ids y mes, y lo guarda en el histórico."""
    esperadas = datos.columnas_esperadas()
    if Path(ruta).stat().st_size == 0:
        raise RuntimeError(f"{Path(ruta).name} está vacío (¿se copió a medias?)")
    leer = f"read_csv('{Path(ruta).as_posix()}', header = true, sample_size = -1"
    con.execute(f"CREATE OR REPLACE TEMP TABLE nuevo AS SELECT * FROM {leer}, sep = ',')")
    columnas = [r[0] for r in con.execute("DESCRIBE nuevo").fetchall()]
    if len(columnas) == 1:  # la consigna dice ',', pero si vino con ';' o tabs se detecta el separador
        con.execute(f"CREATE OR REPLACE TEMP TABLE nuevo AS SELECT * FROM {leer})")
        columnas = [r[0] for r in con.execute("DESCRIBE nuevo").fetchall()]
        if len(columnas) > 1:
            alerta(con, mes, "ingesta", "media", "el archivo no está separado por ',': se detectó el separador solo")
    if "numero_de_cliente" not in columnas:
        sin_encabezado = all(re.fullmatch(r"column\d+", c) for c in columnas)
        raise RuntimeError("el archivo no tiene encabezado" if sin_encabezado else
                           f"el archivo no tiene numero_de_cliente (columnas: {', '.join(columnas[:5])}...): "
                           "no se puede identificar a nadie")
    tipos = dict(con.execute(f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM read_parquet('{datos.archivo_historia(datos.meses_historia()[0]).as_posix()}'))").fetchall())
    tipo_id = tipos.get("numero_de_cliente", "DOUBLE")
    invalidos = con.execute(f"SELECT count(*) FROM nuevo WHERE TRY_CAST(numero_de_cliente AS {tipo_id}) IS NULL").fetchone()[0]
    total = con.execute("SELECT count(*) FROM nuevo").fetchone()[0]
    if total == invalidos:
        raise RuntimeError("el archivo no tiene filas con numero_de_cliente válido" if total else "el archivo no tiene filas")
    if invalidos:
        alerta(con, mes, "ingesta", "media", f"{invalidos} filas sin numero_de_cliente válido: se descartan")
        con.execute(f"DELETE FROM nuevo WHERE TRY_CAST(numero_de_cliente AS {tipo_id}) IS NULL")
    if "foto_mes" in columnas:
        otros = con.execute(f"SELECT DISTINCT foto_mes FROM nuevo WHERE foto_mes <> {mes}").fetchall()
        if otros:
            alerta(con, mes, "ingesta", "media", f"foto_mes distinto del nombre del archivo ({otros[:3]}): se usa {mes}")
    faltantes = [c for c in esperadas if c not in columnas]
    sobrantes = [c for c in columnas if c not in esperadas + ["numero_de_cliente", "foto_mes"]]
    set_meta(con, f"faltantes_{mes}", faltantes)
    if faltantes:
        alerta(con, mes, "ingesta", "media", f"faltan {len(faltantes)} columnas: {', '.join(faltantes[:10])}")
    if sobrantes:
        alerta(con, mes, "ingesta", "baja", f"columnas que no se usan: {', '.join(sobrantes[:10])}")
    duplicados = con.execute("SELECT count(*) - count(DISTINCT numero_de_cliente) FROM nuevo").fetchone()[0]
    if duplicados:
        alerta(con, mes, "ingesta", "media", f"{duplicados} clientes repetidos: se deja la primera fila")
    select = ", ".join(
        (f'TRY_CAST("{c}" AS {tipos.get(c, "DOUBLE")}) AS "{c}"' if c in columnas else f'CAST(NULL AS {tipos.get(c, "DOUBLE")}) AS "{c}"')
        for c in esperadas)
    destino = datos.archivo_historia(mes)
    con.execute(f"""COPY (
        SELECT CAST(numero_de_cliente AS {tipo_id}) AS numero_de_cliente, {mes} AS foto_mes, {select}
        FROM nuevo QUALIFY row_number() OVER (PARTITION BY numero_de_cliente) = 1 ORDER BY numero_de_cliente
    ) TO '{destino.with_suffix(".tmp").as_posix()}' (FORMAT parquet)""")
    destino.with_suffix(".tmp").replace(destino)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{destino.as_posix()}')").fetchone()[0]
    con.execute("DROP TABLE nuevo")
    anterior = sumar(mes, -1)
    if anterior not in datos.meses_historia():
        alerta(con, mes, "ingesta", "alta", f"no está {anterior} en el histórico: los lags quedan incompletos")
    return n


def paso_chequeos(con, mes):
    chequeos.chequear_mes(con, mes)


def paso_clase(con, mes):
    nuevos = datos.actualizar_clase(con)
    if nuevos:
        log(f"   clase conocida para {nuevos}")


def paso_variables(con, mes):
    datos.calcular_variables(con, [mes])


def etiquetados_con_variables(con, hasta=None):
    """Meses con clase y con variables calculadas (opcionalmente, solo hasta `hasta` inclusive)."""
    etiquetados = [r[0] for r in con.execute("SELECT DISTINCT mes FROM clase ORDER BY mes").fetchall()]
    return [m for m in etiquetados
            if (P.variables / "rank" / f"{m}.parquet").exists() and (hasta is None or m <= hasta)]


def reserva_despues_del_reentreno(con, mes, modelos_fijos):
    """Segundos que se estima que llevan los pasos posteriores al reentreno (puntuar, salida y reporte), en función de
    cuántos modelos de B haya que puntuar. Sale del último mes procesado: lo que no es puntuar se toma tal cual y
    puntuar se escala por modelo. Sin historia (primer mes después del bootstrap) usa `reserva_inicial_minutos`."""
    previo = con.execute("SELECT max(mes) FROM registro WHERE estado = 'ok' AND mes < ?", [mes]).fetchone()[0]
    t = {} if previo is None else dict(con.execute(
        "SELECT paso, sum(segundos) FROM tiempos WHERE mes = ? GROUP BY paso", [previo]).fetchall())
    n_prev = con.execute("SELECT sum(semillas) FROM semillas WHERE mes = ?", [previo]).fetchone()[0] if previo else None
    if previo is None or not all(p in t for p in PASOS_DESPUES_DEL_REENTRENO) or not n_prev:
        inicial = CFG["estrategias"]["B"].get("reserva_inicial_minutos", 4) * 60
        return lambda n: inicial
    por_modelo = t["6 scoring"] / (modelos_fijos + n_prev)
    resto = sum(t[p] for p in PASOS_DESPUES_DEL_REENTRENO) - t["6 scoring"]
    return lambda n: resto + por_modelo * (modelos_fijos + n)


def paso_reentreno(con, mes):
    etiquetados = etiquetados_con_variables(con)
    estrategias = todas()
    adaptables = [e for e in estrategias.values() if e.reentrena and e.semillas_min]
    # modelos que se puntúan sí o sí: todas las estrategias que no son adaptables
    fijos = sum(len(e.meta_actual()["semillas"]) if e.meta_actual() else len(e.semillas)
                for e in estrategias.values() if e not in adaptables)
    reserva = reserva_despues_del_reentreno(con, mes, fijos)
    for nombre, e in todas().items():
        if not e.reentrena:
            continue
        meses = e.meses_entrenamiento(etiquetados)
        assert all(x <= sumar(mes, -2) for x in meses), \
            f"{nombre}: entrenaría con {meses} para puntuar {mes}, pero solo se conoce la clase hasta {sumar(mes, -2)}"
        actual = e.meta_actual()
        if actual and actual["meses"] == meses:
            log(f"   {nombre}: no hay meses etiquetados nuevos, sigue el modelo {meses[0]}-{meses[-1]}")
            if e.semillas_min:
                con.execute("DELETE FROM semillas WHERE mes = ? AND estrategia = ?", [mes, nombre])
                con.execute("INSERT INTO semillas VALUES (?, ?, ?, ?, ?, 0, NULL, NULL, NULL, 'sin reentreno: sigue el modelo anterior')",
                            [mes, nombre, len(actual["semillas"]), e.semillas_min, len(e.semillas)])
            continue
        log(f"   {nombre}: reentrenando con {meses[0]}-{meses[-1]}")
        if not e.semillas_min:
            e.entrenar(con, meses)
            continue
        # Semillas adaptables: después de las `semillas_min` primeras, se agrega la siguiente de la lista solo si
        # (tiempo desde que se copió el archivo + lo que tarda una semilla + reserva para puntuar, salida y reporte)
        # entra en `objetivo_minutos`. La reserva se recalcula para la cantidad de semillas que quedaría.
        objetivo = e.cfg.get("objetivo_minutos", CFG["limite_minutos"] - 1) * 60
        inicio = RELOJ.get("inicio")
        estado = {"motivo": "sin reloj: semillas mínimas"}

        def seguir(n, seg_semilla):
            transcurrido = (datetime.now() - inicio).total_seconds()
            if n >= len(e.semillas):
                estado["motivo"] = "todas las semillas de la lista"
                return False
            ok = transcurrido + seg_semilla + reserva(n + 1) <= objetivo
            estado["motivo"] = ("" if ok else
                                f"la semilla {n + 1} terminaría el mes en ~{(transcurrido + seg_semilla + reserva(n + 1)) / 60:.1f} min "
                                f"(objetivo {objetivo / 60:.0f})")
            return ok
        e.entrenar(con, meses, seguir=seguir if inicio else None)
        meta = e.meta_actual()
        n = len(meta["semillas"])
        if inicio and n == len(e.semillas):
            estado["motivo"] = "todas las semillas de la lista"
        al_terminar = (datetime.now() - inicio).total_seconds() / 60 if inicio else None
        con.execute("DELETE FROM semillas WHERE mes = ? AND estrategia = ?", [mes, nombre])
        con.execute("INSERT INTO semillas VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [mes, nombre, n, e.semillas_min, len(e.semillas), meta["segundos"] / 60, meta["segundos"] / n,
                     al_terminar, reserva(n) / 60, estado["motivo"]])
        log(f"   {nombre}: {n} semillas en {meta['segundos'] / 60:.1f} min ({estado['motivo']})")


def paso_scoring(con, mes):
    fraccion = get_meta(con, "fraccion_envios")
    con.execute("DELETE FROM predicciones WHERE mes = ?", [mes])
    for nombre, e in todas().items():
        clientes, prob = e.predecir(mes)
        rank, enviar = ganancia.enviar_top(prob, fraccion)
        df = pd.DataFrame({"mes": mes, "estrategia": nombre, "numero_de_cliente": clientes.astype(np.int64),
                           "probabilidad": prob, "rank": rank, "enviar": enviar})
        con.execute("INSERT INTO predicciones SELECT * FROM df")


def elegir_campeona(con):
    """La de mayor ganancia real promedio en los últimos N meses etiquetados; si no hay, la inicial."""
    n = CFG["decision"]["meses_comparacion"]
    m = con.execute("SELECT mes, estrategia, ganancia FROM metricas").df()
    estrategias = list(CFG["estrategias"])
    m = m[m["estrategia"].isin(estrategias)]
    completos = m.groupby("mes")["estrategia"].nunique()
    meses = sorted(completos[completos == len(estrategias)].index)[-n:]
    if not meses:  # sin clase todavía, o una estrategia nueva que aún no tiene ganancia real en ningún mes
        return CFG["decision"]["inicial"], "todavía no hay ganancia real de todas las estrategias: se usa la inicial"
    prom = m[m["mes"].isin(meses)].groupby("estrategia")["ganancia"].mean().sort_values(ascending=False)
    detalle = ", ".join(f"{k} {v:.1f}" for k, v in prom.items())
    periodo = f"{meses[0]}-{meses[-1]}" if meses[0] != meses[-1] else f"{meses[0]}"
    # Histéresis: solo se cambia de campeona si la nueva gana por más que el ruido entre semillas
    anterior = con.execute("SELECT campeona FROM decisiones ORDER BY mes DESC LIMIT 1").fetchone()
    margen = CFG["decision"]["margen_cambio"]
    mejor = prom.index[0]
    if anterior and anterior[0] in prom.index and anterior[0] != mejor:
        actual = anterior[0]
        if prom[mejor] <= prom[actual] * (1 + margen):
            return actual, (f"se mantiene: {mejor} gana por menos de {margen:.0%} en {periodo}, dentro del ruido "
                            f"({detalle} millones)")
    return mejor, f"mayor ganancia real promedio en {periodo} ({detalle} millones)"


def paso_decision(con, mes):
    paso_monitoreo(con, mes)  # metricas al día antes de elegir
    campeona, motivo = elegir_campeona(con)
    con.execute("DELETE FROM decisiones WHERE mes = ?", [mes])
    con.execute("INSERT INTO decisiones VALUES (?, ?, ?)", [mes, campeona, motivo])
    log(f"   campeona: {campeona} ({motivo})")
    pred = con.execute("SELECT * FROM predicciones WHERE mes = ?", [mes]).df()
    ancha = pred.pivot(index="numero_de_cliente", columns="estrategia", values="probabilidad").add_prefix("prob_")
    elegida = pred[pred["estrategia"] == campeona].set_index("numero_de_cliente")
    salida = pd.DataFrame({
        "numero_de_cliente": elegida.index,
        "probabilidad": elegida["probabilidad"].round(6).to_numpy(),
        "enviar": elegida["enviar"].to_numpy(),
        "rank": elegida["rank"].to_numpy(),
        "estrategia": campeona,
    }).join(ancha.round(6), on="numero_de_cliente").sort_values("rank")
    destino = P.output / f"churn_{mes}.csv"
    salida.to_csv(destino.with_suffix(".tmp"), index=False)
    destino.with_suffix(".tmp").replace(destino)
    log(f"   {destino.name}: {int(salida['enviar'].sum())} envíos de {len(salida)} clientes")
    controles.controlar_salida(con, mes, destino, campeona)  # solo alertan


def paso_monitoreo(con, mes=None):
    """Recalcula las métricas de todos los meses que ya tienen clase y predicciones."""
    filas = []
    df = con.execute("""SELECT p.mes, p.estrategia, p.probabilidad, p.enviar, c.clase_ternaria
                        FROM predicciones p JOIN clase c USING (numero_de_cliente, mes)""").df()
    for (m, e), g in df.groupby(["mes", "estrategia"]):
        r = ganancia.metricas(g)
        filas.append((m, e, r["envios"], r["ganancia"], r["ganancia_optima"], r["envios_optimos"], r["auc"], r["baja2"]))
    con.execute("DELETE FROM metricas")
    if filas:
        con.executemany("INSERT INTO metricas VALUES (?, ?, ?, ?, ?, ?, ?, ?)", filas)


PASOS = [
    ("1 ingesta", None),            # especial: recibe la ruta
    ("2 chequeos", paso_chequeos),
    ("3 clase", paso_clase),
    ("4 variables", paso_variables),
    ("5 reentreno", paso_reentreno),
    ("6 scoring", paso_scoring),
    ("7 decision y salida", paso_decision),
]


def alerta_limite(con, mes, segundos, limite):
    """Alerta alta si la corrida pasó el límite. Devuelve si alertó."""
    if segundos <= limite:
        return False
    alerta(con, mes, "operacion", "alta", f"la corrida tardó {segundos / 60:.1f} min (límite {CFG['limite_minutos']})")
    return True


def procesar_mes(con, ruta):
    mes = int(PATRON.match(Path(ruta).name).group(1))
    inicio_archivo = datetime.fromtimestamp(Path(ruta).stat().st_mtime)
    RELOJ["inicio"] = inicio_archivo
    t_total = time.perf_counter()
    log(f"=== {mes} ===")
    # Si es un reintento de un mes que falló a la mitad, se borra lo que dejó el intento anterior: si no, los chequeos
    # quedan duplicados (y el reporte no se puede armar) y la alerta del fallo marca el mes como "Revisar".
    for tabla in ("tiempos", "chequeos", "anuladas", "alertas", "predicciones", "decisiones", "semillas"):
        con.execute(f"DELETE FROM {tabla} WHERE mes = ?", [mes])
    con.execute("DELETE FROM clase WHERE mes >= ?", [sumar(mes, -2)])  # se recalcula en el paso 3 con el archivo nuevo
    con.execute("INSERT INTO registro VALUES (?, ?, NULL, now(), NULL, 'en curso', NULL)", [mes, Path(ruta).name])
    try:
        for nombre, funcion in PASOS:
            t = time.perf_counter()
            log(nombre)
            if funcion is None:
                n = paso_ingesta(con, mes, ruta)
                con.execute("UPDATE registro SET filas = ? WHERE mes = ?", [n, mes])
            else:
                funcion(con, mes)
            con.execute("INSERT INTO tiempos VALUES (?, ?, ?)", [mes, nombre, time.perf_counter() - t])
        controles.controlar_tiempo(con, mes, time.perf_counter() - t_total)
        log("8 reporte")
        # El reporte se genera una sola vez y se mide (antes se sumaban 5 s fijos). Mientras se arma, el mes figura
        # con el tiempo hasta la salida (pasos 1-7); al terminar se guardan el tiempo real del reporte y el total,
        # que el HTML muestra desde la siguiente regeneración. Si recién con el reporte se pasa el límite, se agrega
        # la alerta y se regenera para que se vea.
        limite = CFG["limite_minutos"] * 60
        segundos = time.perf_counter() - t_total
        con.execute("UPDATE registro SET fin = now(), estado = 'ok', segundos = ? WHERE mes = ?", [segundos, mes])
        alertado = alerta_limite(con, mes, segundos, limite)
        con.execute("CHECKPOINT")
        t = time.perf_counter()
        reporte.generar(con)
        con.execute("INSERT INTO tiempos VALUES (?, '8 reporte', ?)", [mes, time.perf_counter() - t])
        segundos = time.perf_counter() - t_total
        con.execute("UPDATE registro SET fin = now(), segundos = ? WHERE mes = ?", [segundos, mes])
        if not alertado and alerta_limite(con, mes, segundos, limite):
            reporte.generar(con)
        con.execute("CHECKPOINT")
        respaldo.respaldar_mes(mes, log=lambda m: log(m),
                               alertar=lambda m: alerta(con, mes, "respaldo", "baja", m))
        espera = (datetime.now() - inicio_archivo).total_seconds()
        log(f"=== {mes} listo en {segundos / 60:.1f} min ({espera / 60:.1f} min desde que se copió el archivo) ===")
    except Exception as e:
        con.execute("UPDATE registro SET fin = now(), estado = ? WHERE mes = ?", [f"error: {e}"[:500], mes])
        alerta(con, mes, "operacion", "alta", f"la corrida falló: {e}")
        reporte.generar(con)
        raise
    finally:
        RELOJ.clear()


def pendientes(con, estable_segundos=0):
    """Clasifica los archivos de input/. Devuelve (nuevos, repetidos, atrasados, copiando, ignorados)."""
    procesados = {r[0] for r in con.execute("SELECT mes FROM registro WHERE estado IN ('ok', 'bootstrap')").fetchall()}
    ultimo = max(procesados, default=0)
    nuevos, repetidos, atrasados, copiando, ignorados = [], [], [], [], []
    for p in sorted(P.input.iterdir()):
        if p.name.startswith(".") or p.is_dir():
            continue
        if not PATRON.match(p.name) or not 1 <= int(p.stem) % 100 <= 12:
            ignorados.append(p)
        elif int(p.stem) in procesados:
            repetidos.append(p)
        elif int(p.stem) < ultimo:  # llegó después de un mes posterior: los lags de ese mes ya se calcularon sin él
            atrasados.append(p)
        elif estable_segundos and time.time() - p.stat().st_mtime < estable_segundos:
            copiando.append(p)
        else:
            nuevos.append(p)
    return nuevos, repetidos, atrasados, copiando, ignorados


def tomar_lock():
    """Evita dos corridas a la vez. Si el lock quedó de una corrida que murió (VM apagada, Ctrl+C), lo libera."""
    if P.lock.exists():
        try:
            pid = int(P.lock.read_text().strip())
            os.kill(pid, 0)
            vivo = pid != os.getpid()
        except (ValueError, ProcessLookupError):
            vivo = False
        except PermissionError:
            vivo = True
        if vivo:
            raise SystemExit(f"Hay otra corrida en curso (proceso {pid}). Si no es así, borrar {P.lock}")
        log(f"Había un lock de una corrida que ya no existe: se libera")
    P.lock.write_text(str(os.getpid()))


def run(estable_segundos=0, avisar=True):
    """Procesa, en orden de mes, cada CSV de input/ que todavía no se procesó."""
    if not P.db.exists():
        raise SystemExit("Falta el bootstrap: uv run churn bootstrap")
    tomar_lock()
    try:
        con = conectar()
        nuevos, repetidos, atrasados, copiando, ignorados = pendientes(con, estable_segundos)
        if avisar:
            for p in repetidos:
                log(f"{p.name} ya fue procesado: se saltea (para reprocesarlo: uv run churn reset --desde {p.stem})")
            for p in atrasados:
                log(f"{p.name} es anterior al último mes procesado: se saltea. Para incorporarlo: "
                    f"uv run churn reset --desde {p.stem} y volver a copiar los meses siguientes")
            for p in ignorados:
                log(f"{p.name} no tiene el formato <yyyymm>.csv: se ignora")
        for p in copiando:
            log(f"{p.name} se está copiando: se procesa cuando termine")
        con.execute("DELETE FROM registro WHERE estado LIKE 'error%' OR estado = 'en curso'")
        if not nuevos and not copiando and avisar:
            log("No hay archivos nuevos en input/")
        for p in nuevos:
            procesar_mes(con, p)
        con.close()
    finally:
        P.lock.unlink(missing_ok=True)


def watch(intervalo=10, estable_segundos=5):
    log(f"Mirando {P.input} cada {intervalo} s (Ctrl+C para salir)")
    vistos, con_error = None, None
    while True:
        actuales = sorted((p.name, p.stat().st_mtime) for p in P.input.iterdir())
        if actuales != con_error:  # si falló un archivo, se reintenta recién cuando cambie algo en input/
            try:
                run(estable_segundos, avisar=actuales != vistos)  # los avisos se repiten solo si cambió input/
                con_error = None
            except SystemExit as e:
                log(e)
            except Exception as e:  # el error ya quedó registrado en el reporte
                log(f"ERROR: {e}")
                log("Se reintenta cuando se reemplace el archivo o se agregue otro (o con `uv run churn run`)")
                con_error = actuales
            vistos = actuales
        time.sleep(intervalo)


def reset(desde=None, todo=False):
    import shutil
    if todo:
        for p in (P.data, P.modelos, P.output, P.reporte):
            shutil.rmtree(p, ignore_errors=True)
        log("Pipeline borrado. Siguiente: uv run churn bootstrap")
        return
    fin_bootstrap = CFG["datos"]["meses_bootstrap"][1]
    if desde <= fin_bootstrap:
        raise SystemExit(f"reset --desde {desde} borraría meses del bootstrap (hasta {fin_bootstrap}). "
                         f"Para rehacer el bootstrap: uv run churn reset --todo")
    con = conectar()
    for tabla in ("registro", "chequeos", "anuladas", "alertas", "predicciones", "decisiones", "tiempos"):
        con.execute(f"DELETE FROM {tabla} WHERE mes >= ?", [desde])
    con.execute("DELETE FROM clase WHERE mes >= ?", [sumar(desde, -2)])
    datos.borrar_desde(desde)
    for e in todas().values():  # versiones reentrenadas con meses que ya no existen
        for v in e.dir.glob("v*"):
            meta = json.loads((v / "meta.json").read_text()) if (v / "meta.json").exists() else {"meses": []}
            if e.reentrena and meta["meses"] and meta["meses"][-1] >= sumar(desde, -2):
                shutil.rmtree(v)
    for p in P.output.glob("churn_*.csv"):
        if int(p.stem.split("_")[1]) >= desde:
            p.unlink()
    datos.actualizar_clase(con)
    paso_monitoreo(con)
    reporte.generar(con)
    con.close()
    log(f"Borrado todo lo procesado desde {desde}")
