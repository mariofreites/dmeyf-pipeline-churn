"""Tablero de seguimiento: reporte/index.html, regenerado entero desde la base después de cada mes.

Es un solo archivo HTML (Plotly va adentro), así que se abre sin internet y se puede mandar por mail.
Arriba, el tablero: se elige el mes en un desplegable y todo muestra lo que se sabía ese día (estado, 6 indicadores,
qué pasó, 6 gráficos y la tabla de meses). Sus datos van como JSON dentro de la página y se dibujan en el navegador.
Abajo, el detalle en pestañas, hasta el último mes procesado:
  Estrategias  ganancia acumulada, curva de ganancia, plata dejada por el corte, coincidencia, perfil de contactados
  Datos        drift de las variables importantes, variables con problemas por mes, clientes por archivo
  Operación    minutos por paso, alertas, archivos procesados, modelos
"""
import html
import json
import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .config import CFG, P
from . import ganancia

# Estrategias: tres tonos apagados de matiz bien distinto (azul, ocre, verde) y además distinta forma de marcador,
# para poder compararlas aunque se impriman en gris o quien mira no distinga bien los colores.
COLOR = {"A": "#2f6db3", "B": "#cc8a2c", "C": "#2b9474", "D": "#8a5aa8"}
SIMBOLO = {"A": "circle", "B": "square", "C": "diamond", "D": "triangle-up"}
EXTRA = ["#8a5aa8", "#5b6475", "#b0567a"]
# Estados (semáforo), reservados para estado del mes, alertas y salud de datos.
ESTADO = {"ok": "#067647", "media": "#b54708", "alta": "#b42318", "baja": "#8a94a6"}
NAVY, ORO = "#0b2545", "#a07d3b"
TINTA, TINTA2, GRILLA, EJE, FONDO = "#101828", "#5b6475", "#e6e8ec", "#c9ced6", "#f5f6f8"
FUENTE = '"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif'


MESES = ["ENE", "FEB", "MAR", "ABR", "MAY", "JUN", "JUL", "AGO", "SEP", "OCT", "NOV", "DIC"]


def mes_txt(m):
    """201911 -> NOV-2019, para ejes y títulos (las tablas siguen con 201911, como los archivos)."""
    m = int(m)
    return f"{MESES[m % 100 - 1]}-{m // 100}"


def num_es(x, d=1):
    """Número con formato argentino: punto de miles y coma decimal (1.234,5)."""
    if x is None or pd.isna(x):
        return ""
    return f"{float(x):,.{d}f}".replace(",", "@").replace(".", ",").replace("@", ".")


def pct_es(x, d=1):
    return "" if x is None or pd.isna(x) else num_es(float(x) * 100, d) + " %"


def decimales_es(texto):
    """Mensajes guardados por el pipeline con punto decimal (13.4 min, PSI 0.15) -> coma decimal."""
    return re.sub(r"(?<=\d)\.(?=\d)", ",", str(texto)) if isinstance(texto, str) else texto


def color(e, i=0):
    return COLOR.get(e, EXTRA[i % len(EXTRA)])


def simbolo(e):
    return SIMBOLO.get(e, "circle")


def _layout(fig, alto=320, titulo=None, leyenda=True):
    fig.update_layout(
        height=alto, margin=dict(l=56, r=24, t=44 if titulo else 12, b=44),
        title=dict(text=titulo, x=0, xanchor="left", font=dict(size=14, color=TINTA)) if titulo else None,
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(family=FUENTE, size=12, color=TINTA2), separators=",.",
        hoverlabel=dict(font=dict(family=FUENTE)), hovermode="x unified",
        showlegend=leyenda, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=EJE, tickfont=dict(color=TINTA2), type="category")
    fig.update_yaxes(gridcolor=GRILLA, zeroline=False, tickfont=dict(color=TINTA2))
    return fig


def _html_fig(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displaylogo": False, "responsive": True, "displayModeBar": False})


def _tabla(df, max_filas=200):
    if df is None or df.empty:
        return "<p class='nota'>Sin datos todavía.</p>"
    return df.head(max_filas).to_html(index=False, classes="tabla", border=0, na_rep="",
                                      float_format=lambda x: num_es(x, 3))


def _plegable(titulo, contenido):
    return f"<details><summary>{titulo}</summary>{contenido}</details>"


def _sin_datos(texto):
    return f"<div class='vacio'>{texto}</div>"


def _num(x, d=4):
    return None if x is None or pd.isna(x) else round(float(x), d)


def baja2_enviados(m):
    """BAJA+2 entre los contactados, despejado de la ganancia: g = G2 * k + G_OTRO * (envios - k)."""
    g2, otro = CFG["ganancia"]["baja2"], CFG["ganancia"]["otro"]
    return ((m["ganancia"] - otro * m["envios"]) / (g2 - otro)).round().astype(int)


PERFIL = {"cliente_edad": "Edad", "cliente_antiguedad": "Antigüedad (meses)", "cproductos": "Productos",
          "mcuentas_saldo": "Saldo en cuentas ($)", "mrentabilidad_annual": "Rentabilidad anual ($)",
          "ctrx_quarter": "Transacciones del trimestre", "mpayroll": "Sueldo acreditado ($)",
          "ctarjeta_visa": "Tarjetas Visa", "ctarjeta_master": "Tarjetas Master"}


def _perfil_contactados(q, mes, decisiones):
    """Mediana de algunas variables de negocio: contactados del mes, contactados del mes anterior y toda la cartera."""
    from .datos import archivo_historia, meses_historia
    dec = decisiones.set_index("mes")["campeona"] if not decisiones.empty else pd.Series(dtype=str)
    if mes not in dec.index or not archivo_historia(mes).exists():
        return ""
    cols = q(f"DESCRIBE SELECT * FROM read_parquet('{archivo_historia(mes).as_posix()}')")["column_name"].tolist()
    vars_ = [v for v in PERFIL if v in cols]
    if not vars_:
        return ""

    def medianas(m, solo_enviados):
        if m is None or not archivo_historia(m).exists() or (solo_enviados and m not in dec.index):
            return None
        filtro = (f"JOIN predicciones p ON p.numero_de_cliente = h.numero_de_cliente AND p.mes = {m} "
                  f"AND p.estrategia = '{dec[m]}' AND p.enviar = 1") if solo_enviados else ""
        sel = ", ".join(f'median(h."{v}") AS "{v}"' for v in vars_)
        return q(f"SELECT {sel} FROM read_parquet('{archivo_historia(m).as_posix()}') h {filtro}").iloc[0]

    previos = [m for m in meses_historia() if m < mes]
    ant = previos[-1] if previos else None
    cont, cont_ant, cartera = medianas(mes, True), medianas(ant, True), medianas(mes, False)
    def rotas(m):
        return set() if m is None else set(q(f"SELECT variable FROM anuladas WHERE mes = {m}")["variable"])

    def columna(meds, m):
        # una variable que vino rota ese mes trae ceros o vacíos: su mediana no dice nada de los clientes
        r = rotas(m)
        return ["-" if meds is None or pd.isna(meds[v]) else "rota" if v in r else num_es(meds[v], 0) for v in vars_]

    filas = pd.DataFrame({
        "variable": [PERFIL[v] for v in vars_],
        f"contactados {mes}": columna(cont, mes),
        f"contactados {ant}": columna(cont_ant, ant),
        f"toda la cartera {mes}": columna(cartera, mes),
    })
    nota = ("<p class='nota'>Mediana de cada variable entre los clientes con enviar = 1 de la estrategia entregada, contra el "
            "mes anterior y contra toda la cartera. Sirve a marketing para armar el mensaje y para ver si cambió a quién "
            "se contacta. <b>rota</b> = esa variable vino en cero o vacía ese mes, así que su mediana no se muestra.</p>")
    return _plegable(f"Perfil de los clientes contactados en {mes_txt(mes)} (estrategia {dec[mes]})", nota + _tabla(filas))



# ---- datos del tablero (van como JSON en la página) ---------------------------------------
DECILES = np.linspace(0.1, 0.9, 9)


def _psi_cubos(ref, act):
    """PSI de `act` contra `ref` en los deciles de `ref` (mismos cubos que _psi_score: p <= borde)."""
    bordes = np.unique(np.quantile(ref, DECILES))
    p = [np.clip(np.bincount(np.searchsorted(bordes, v, side="left"), minlength=len(bordes) + 1) / len(v), 1e-4, None)
         for v in (np.asarray(ref, float), np.asarray(act, float))]
    return float(np.sum((p[1] - p[0]) * np.log(p[1] / p[0])))


def _psi_contra_anterior(q, estrategia, prod):
    """PSI del score de una estrategia que reentrena (B) contra su propio mes puntuado anterior.

    Contra 2019 no sirve: B cambia de modelo todos los meses y su score se corre aunque los datos estén bien (en el
    ensayo de clase daba 0,25 / 0,50 / 0,82 en 202007-09, falsa alarma, mientras A y C quedaban en 0,06 o menos)."""
    pred = q(f"SELECT mes, probabilidad FROM predicciones WHERE estrategia = '{estrategia}'")
    por_mes = {int(m): g["probabilidad"].to_numpy() for m, g in pred.groupby("mes")}
    out = {}
    for m in prod:
        previos = [x for x in por_mes if x < m]
        if m in por_mes and previos and len(por_mes[m]) and len(por_mes[max(previos)]):
            out[str(m)] = _num(_psi_cubos(por_mes[max(previos)], por_mes[m]))
    return out


def _psi_score(q, estrategias, prod):
    """PSI de las probabilidades de cada estrategia en cada mes procesado, en deciles de la referencia. No necesita la
    clase: avisa el mismo día. Referencia: las congeladas (A, C), los meses puntuados antes del primero (los del
    bootstrap: 201911-201912); las que reentrenan (B), su propio mes anterior (_psi_contra_anterior)."""
    if not prod:
        return {}
    primero = min(prod)
    ref = q(f"""SELECT estrategia, quantile_cont(probabilidad, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) AS q
                FROM predicciones WHERE mes < {primero} GROUP BY estrategia""")
    out = {e: _psi_contra_anterior(q, e, prod) for e in estrategias
           if (CFG["estrategias"].get(e) or {}).get("reentrena")}
    for r in ref.itertuples():
        if r.estrategia not in estrategias or r.estrategia in out:
            continue
        bordes = sorted({float(x) for x in r.q})
        caso = "CASE " + " ".join(f"WHEN probabilidad <= {b:.17g} THEN {i}" for i, b in enumerate(bordes)) + f" ELSE {len(bordes)} END"
        c = q(f"SELECT mes, {caso} AS cubo, count(*) AS n FROM predicciones WHERE estrategia = '{r.estrategia}' GROUP BY ALL")
        t = c.pivot_table(index="mes", columns="cubo", values="n", fill_value=0)
        base = t[t.index < primero].sum()
        base = (base / base.sum()).clip(lower=1e-4)
        frac = t[t.index >= primero]
        frac = frac.div(frac.sum(axis=1), axis=0).clip(lower=1e-4)
        psi = ((frac - base) * np.log(frac / base)).sum(axis=1)
        out[r.estrategia] = {str(int(m)): _num(v) for m, v in psi.items()}
    return out


def _datos_tablero(q, estrategias, registro, decisiones, alertas, metricas, chequeos, envios):
    prod = [int(m) for m in registro["mes"]]
    top = CFG["chequeos"]["top_importantes"]
    met = []
    if not metricas.empty:
        k = baja2_enviados(metricas.fillna({"ganancia": 0, "envios": 0}))
        for r, kk in zip(metricas.itertuples(), k):
            met.append(dict(mes=int(r.mes), e=r.estrategia, g=_num(r.ganancia, 3), opt=_num(r.ganancia_optima, 3),
                            auc=_num(r.auc), env=int(r.envios or 0), kopt=int(r.envios_optimos or 0),
                            b2=int(r.baja2 or 0), b2env=int(kk)))
    env = {}
    for r in envios.itertuples():
        env.setdefault(str(int(r.mes)), {})[r.estrategia] = [int(r.envios), int(r.clientes)]
    n = {str(int(r.mes)): int(r.clientes) for r in envios.drop_duplicates("mes").itertuples()}
    orden_sev = {"alta": 0, "media": 1, "baja": 2}
    al = {}
    for r in alertas.sort_values("severidad", key=lambda s: s.map(orden_sev).fillna(3), kind="stable").itertuples():
        al.setdefault(str(int(r.mes)), []).append([r.severidad, r.mensaje])
    ch = chequeos[chequeos["mes"].isin(prod)]
    vars_ = (chequeos.dropna(subset=["importancia_rank"]).drop_duplicates("variable")
             .sort_values("importancia_rank")["variable"].head(10).tolist())
    chq = {v: {} for v in vars_}
    for r in ch[ch["variable"].isin(vars_)].itertuples():
        chq[r.variable][str(int(r.mes))] = [_num(r.psi, 3), r.estado]
    cnt = {}
    for mes in prod:
        c = ch[ch["mes"] == mes]
        rotas = c[c["estado"].isin(["rota", "faltante"])]
        cnt[str(mes)] = [len(rotas), int((rotas["importancia_rank"].fillna(999) <= top).sum()),
                         int((c["estado"] == "drift").sum())]
    return dict(
        E=[e for e in estrategias], desc={e: CFG["estrategias"][e].get("descripcion", "") for e in estrategias},
        col={e: color(e, i) for i, e in enumerate(estrategias)}, sim={e: simbolo(e) for e in estrategias},
        inicial=CFG["decision"]["inicial"], limite=CFG["limite_minutos"],
        psi_vigilar=CFG["chequeos"]["psi_vigilar"], psi_alerta=CFG["chequeos"]["psi_alerta"], top=top,
        reg={str(int(r.mes)): [int(r.filas or 0), _num((r.segundos or 0) / 60, 2), str(r.estado)] for r in registro.itertuples()},
        dec={str(int(r.mes)): [r.campeona, r.motivo] for r in decisiones.itertuples()},
        met=met, env=env, n=n, al=al, vars=vars_, chq=chq, cnt=cnt,
        psi=_psi_score(q, estrategias, prod),
    )


# ---- detalle, en pestañas debajo del tablero --------------------------------------------------
def _detalle(q, estrategias, registro, decisiones, alertas, metricas, chequeos, tiempos, modelos, envios):
    prod = registro["mes"].tolist()
    mes = int(prod[-1]) if prod else None
    estr, datos, oper = [], [], []

    if not metricas.empty:
        m = metricas.copy()
        m["mes_txt"] = m["mes"].map(mes_txt)
        # ganancia acumulada
        acum = m.sort_values("mes").copy()
        acum["acum"] = acum.groupby("estrategia")["ganancia"].cumsum()
        fig = go.Figure()
        for i, e in enumerate(estrategias):
            g = acum[acum["estrategia"] == e]
            if not g.empty:
                fig.add_trace(go.Scatter(x=g["mes_txt"], y=g["acum"], name=e, mode="lines+markers",
                                         line=dict(color=color(e, i), width=2.5),
                                         marker=dict(size=8, symbol=simbolo(e)), hovertemplate="%{y:,.1f} M"))
        _layout(fig, 300, "Ganancia acumulada (millones): ¿qué estrategia habría convenido sostener?")
        estr.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        # curva de ganancia del último mes con clase
        ult_etq = int(m["mes"].max())
        pred = q(f"""SELECT p.estrategia, p.probabilidad, p.enviar, c.clase_ternaria FROM predicciones p
                     JOIN clase c USING (numero_de_cliente, mes) WHERE p.mes = {ult_etq}""")
        fig = go.Figure()
        for i, e in enumerate(estrategias):
            g = pred[pred["estrategia"] == e]
            if g.empty:
                continue
            curva = ganancia.curva((g["clase_ternaria"] == "BAJA+2").to_numpy(), g["probabilidad"].to_numpy())
            tope = min(len(curva), int(g["enviar"].sum() * 3))
            xs = np.arange(1, tope + 1, max(1, tope // 300))
            fig.add_trace(go.Scatter(x=xs, y=curva[xs - 1], name=e, mode="lines", line=dict(color=color(e, i), width=2.5),
                                     hovertemplate="%{x:,} envíos: %{y:,.1f} M"))
        corte = int(pred[pred["estrategia"] == estrategias[0]]["enviar"].sum()) if not pred.empty else 0
        _layout(fig, 320, f"Curva de ganancia de {mes_txt(ult_etq)}: ganancia según cuántos clientes se contactan")
        fig.update_xaxes(type="linear", title=dict(text="clientes contactados (ordenados por probabilidad)", font=dict(color=TINTA2)))
        fig.update_layout(hovermode="closest")
        if corte:
            fig.add_vline(x=corte, line=dict(color=TINTA2, dash="dash", width=1),
                          annotation_text=f"corte usado: {corte:,}", annotation_position="top left")
        estr.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        # plata que se dejó por el corte
        m["perdida_corte"] = m["ganancia_optima"] - m["ganancia"]
        fig = go.Figure()
        for i, e in enumerate(estrategias):
            g = m[m["estrategia"] == e]
            if not g.empty:
                fig.add_trace(go.Bar(x=g["mes_txt"], y=g["perdida_corte"], name=e,
                                     marker=dict(color=color(e, i), cornerradius=3), hovertemplate="%{y:,.1f} M"))
        _layout(fig, 280, "Plata que se dejó por el corte (techo − ganancia real, millones)")
        fig.update_layout(bargap=0.3, bargroupgap=0.08)
        estr.append("<div class='panel'>" + _html_fig(fig) +
                    "<p class='nota'>Si es grande, el problema no es el orden de los clientes sino cuántos se contactan.</p></div>")
    else:
        estr.append(_sin_datos("Las comparaciones con clase aparecen dos meses después del primer mes procesado."))

    if not envios.empty:
        solap = q("""
            WITH env AS (SELECT mes, estrategia, numero_de_cliente FROM predicciones WHERE enviar = 1)
            SELECT a.mes, a.estrategia || ' y ' || bb.estrategia AS par,
                   count(b.numero_de_cliente) * 1.0 / count(*) AS coincidencia
            FROM env a JOIN (SELECT DISTINCT mes, estrategia FROM env) bb ON bb.mes = a.mes AND a.estrategia < bb.estrategia
            LEFT JOIN env b ON b.mes = a.mes AND b.estrategia = bb.estrategia AND b.numero_de_cliente = a.numero_de_cliente
            GROUP BY ALL ORDER BY 1, 2""")
        if not solap.empty:
            solap["mes_txt"] = solap["mes"].map(mes_txt)
            fig = go.Figure()
            for i, (par, g) in enumerate(solap.groupby("par")):
                fig.add_trace(go.Scatter(x=g["mes_txt"], y=g["coincidencia"], name=par, mode="lines+markers",
                                         line=dict(color=[NAVY, ORO, "#8a94a6"][i % 3], width=2), marker=dict(size=7),
                                         hovertemplate="%{y:.0%}"))
            _layout(fig, 280, "¿Coinciden las estrategias? % de clientes contactados en común")
            fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
            estr.append("<div class='panel'>" + _html_fig(fig) +
                        "<p class='nota'>Una caída brusca indica que algo en los datos del mes afectó a una estrategia y no a la "
                        "otra: es una alarma temprana, antes de conocer la ganancia.</p></div>")
    if mes is not None:
        estr.append(_perfil_contactados(q, mes, decisiones))
    if not metricas.empty:
        mt = metricas
        tabla = pd.DataFrame({
            "mes": mt["mes"], "estrategia": mt["estrategia"], "envíos": mt["envios"].map(lambda x: num_es(x, 0)),
            "ganancia (M)": mt["ganancia"].map(num_es), "techo (M)": mt["ganancia_optima"].map(num_es),
            "envíos del techo": mt["envios_optimos"].map(lambda x: num_es(x, 0)),
            "dejado por el corte (M)": (mt["ganancia_optima"] - mt["ganancia"]).map(num_es),
            "AUC": mt["auc"].map(lambda x: num_es(x, 3)), "BAJA+2 del mes": mt["baja2"].map(lambda x: num_es(x, 0))})
        estr.append(_plegable("Tabla de métricas por mes y estrategia",
                              "<p class='nota'>Ganancia en millones. Techo: la ganancia con el mejor corte posible ese mes.</p>"
                              + _tabla(tabla)))
    if not decisiones.empty:
        estr.append(_plegable("Historial de decisiones", _tabla(decisiones)))

    ch = chequeos[chequeos["mes"].isin(prod)] if prod else chequeos.iloc[0:0]
    if not ch.empty:
        top_n = 25
        orden = (chequeos.dropna(subset=["importancia_rank"]).drop_duplicates("variable")
                 .sort_values("importancia_rank")["variable"].head(top_n).tolist())
        mapa = ch[ch["variable"].isin(orden)].pivot(index="variable", columns="mes", values="psi").reindex(orden)
        estado = ch[ch["variable"].isin(orden)].pivot(index="variable", columns="mes", values="estado").reindex(orden)
        texto = estado.map(lambda s: "rota" if s in ("rota", "faltante") else "")
        fig = go.Figure(go.Heatmap(
            z=mapa.values.clip(0, 1), x=[mes_txt(c) for c in mapa.columns], y=[f"{i + 1}. {v}" for i, v in enumerate(mapa.index)],
            text=texto.values, texttemplate="%{text}", textfont=dict(color="#ffffff", size=11),
            zmin=0, zmax=0.5, colorscale=[[0, "#f3f5f8"], [0.2, "#c3cfdf"], [0.5, "#6f8db3"], [1, NAVY]],
            colorbar=dict(title="PSI", thickness=12), xgap=2, ygap=2,
            hovertemplate="%{y}<br>%{x}: PSI %{z:.2f} %{text}<extra></extra>"))
        _layout(fig, 620, f"Drift de las {top_n} variables más importantes (PSI contra 2019)", leyenda=False)
        fig.update_layout(hovermode="closest")
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        datos.append("<div class='panel'>" + _html_fig(fig) +
                     f"<p class='nota'>Ordenadas por importancia en el modelo A. PSI menor a {CFG['chequeos']['psi_vigilar']}: estable; "
                     f"mayor a {CFG['chequeos']['psi_alerta']}: cambio fuerte. <b>rota</b> = vino casi toda en cero o vacía y se anuló ese mes.</p></div>")

        conteo = ch.groupby(["mes", "estado"]).size().unstack(fill_value=0).reindex(columns=["rota", "faltante", "drift", "vigilar"], fill_value=0)
        fig = go.Figure()
        for est, col, nombre in (("rota", ESTADO["alta"], "rotas"), ("faltante", "#d9826f", "faltantes"),
                                 ("drift", ORO, "drift fuerte"), ("vigilar", "#c9ced6", "a vigilar")):
            fig.add_trace(go.Bar(x=[mes_txt(c) for c in conteo.index], y=conteo[est], name=nombre, marker=dict(color=col),
                                 hovertemplate="%{y} variables"))
        _layout(fig, 280, "Cantidad de variables con problemas, por mes")
        fig.update_layout(barmode="stack", bargap=0.35)
        datos.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        clientes = envios.drop_duplicates("mes")[["mes", "clientes"]]
        clientes = clientes[clientes["mes"].isin(prod)]
        if not clientes.empty:
            fig = go.Figure(go.Bar(x=clientes["mes"].map(mes_txt), y=clientes["clientes"], marker=dict(color="#8aa4c8", cornerradius=3),
                                   hovertemplate="%{y:,} clientes<extra></extra>"))
            _layout(fig, 240, "Clientes en cada archivo", leyenda=False)
            datos.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        problemas = ch[ch["estado"].isin(["rota", "faltante", "drift"])].sort_values(["mes", "importancia_rank"], ascending=[False, True])
        tabla = pd.DataFrame({
            "mes": problemas["mes"], "variable": problemas["variable"], "estado": problemas["estado"],
            "puesto en importancia": problemas["importancia_rank"].map(lambda x: num_es(x, 0)),
            "PSI": problemas["psi"].map(lambda x: num_es(x, 2)),
            "nulos": problemas["nulos"].map(pct_es), "nulos en la referencia": problemas["nulos_ref"].map(pct_es),
            "ceros": problemas["ceros"].map(pct_es), "ceros en la referencia": problemas["ceros_ref"].map(pct_es)})
        datos.append(_plegable("Detalle de variables rotas, faltantes o con drift",
                               "<p class='nota'>Referencia: los meses de 2019 contra los que se mide el drift.</p>" + _tabla(tabla)))
    else:
        datos.append(_sin_datos("Sin chequeos todavía."))

    limite = CFG["limite_minutos"]
    t = tiempos[tiempos["mes"].isin(prod)].copy()
    if not t.empty:
        t["minutos"] = t["segundos"] / 60
        fig = go.Figure()
        pasos = list(dict.fromkeys(t["paso"]))
        tonos = ["#dbe3ee", "#b9c8dc", "#94abc8", "#6f8db3", "#4c709d", "#2f5584", "#1a3c68", NAVY]
        for i, p in enumerate(pasos):
            g = t[t["paso"] == p]
            fig.add_trace(go.Bar(x=g["mes"].map(mes_txt), y=g["minutos"], name=p, marker=dict(color=tonos[i % len(tonos)]),
                                 hovertemplate="%{y:.1f} min"))
        fig.add_hline(y=limite, line=dict(color=ESTADO["alta"], dash="dash", width=1.5), annotation_text=f"límite {limite} min",
                      annotation_position="top left")
        _layout(fig, 320, "Minutos por paso y por mes")
        fig.update_layout(barmode="stack", bargap=0.35)
        fig.update_yaxes(range=[0, limite * 1.1])
        oper.append("<div class='panel'>" + _html_fig(fig) + "</div>")
    sem = q("SELECT * FROM semillas ORDER BY mes")
    sem = sem[sem["mes"].isin(prod)]
    if not sem.empty:
        fig = go.Figure()
        for est, g in sem.groupby("estrategia"):
            fig.add_trace(go.Bar(x=g["mes"].map(mes_txt), y=g["semillas"], name=f"{est}: semillas",
                                 marker=dict(color=color(est), cornerradius=3), customdata=g[["minutos_entreno", "motivo"]],
                                 hovertemplate="%{y} semillas · %{customdata[0]:.1f} min de entrenamiento<br>%{customdata[1]}<extra></extra>"))
            fig.add_hline(y=int(g["minimo"].iloc[-1]), line=dict(color=TINTA2, dash="dot", width=1),
                          annotation_text=f"mínimo {int(g['minimo'].iloc[-1])}", annotation_position="bottom left")
        _layout(fig, 240, "Semillas adaptables: cuántas entrenó cada mes", leyenda=False)
        fig.update_yaxes(range=[0, int(sem["maximo"].max()) + 1])
        oper.append("<div class='panel'>" + _html_fig(fig) + "</div>")
        tabla = pd.DataFrame({
            "mes": sem["mes"], "estrategia": sem["estrategia"], "semillas": sem["semillas"], "mínimo": sem["minimo"],
            "máximo": sem["maximo"], "minutos de entrenamiento": sem["minutos_entreno"].map(num_es),
            "segundos por semilla": sem["segundos_por_semilla"].map(lambda x: num_es(x, 0)),
            "minuto del mes al terminar": sem["minutos_al_terminar"].map(num_es),
            "reserva (min)": sem["reserva_minutos"].map(num_es), "por qué se cortó": sem["motivo"].map(decimales_es)})
        oper.append(_plegable("Semillas por mes: entrenamiento, reserva y por qué se cortó", _tabla(tabla)))
    if not alertas.empty:
        oper.append(_plegable(f"Todas las alertas ({len(alertas)})", _tabla(alertas)))
    hora = lambda t: "" if pd.isna(t) else f"{pd.Timestamp(t):%d/%m %H:%M:%S}"
    if not registro.empty:
        registro = pd.DataFrame({
            "mes": registro["mes"], "archivo": registro["archivo"], "filas": registro["filas"].map(lambda x: num_es(x, 0)),
            "inicio": registro["inicio"].map(hora), "fin": registro["fin"].map(hora), "estado": registro["estado"],
            "minutos": (registro["segundos"] / 60).map(num_es)})
    oper.append(_plegable("Archivos procesados", _tabla(registro)))
    if not modelos.empty:
        modelos = pd.DataFrame({
            "estrategia": modelos["estrategia"], "versión": modelos["version"], "meses de entrenamiento": modelos["meses"],
            "filas": modelos["filas"].map(lambda x: num_es(x, 0)), "minutos": modelos["minutos"].map(num_es),
            "creado": modelos["creado"].map(hora)})
    oper.append(_plegable("Modelos entrenados", _tabla(modelos)))
    return [("estrategias", "Estrategias", estr), ("datos", "Datos y drift", datos), ("operacion", "Operación", oper)]


# ---------------------------------------------------------------------------------------------
AVISO_TIEMPO_MARGEN = 0.5  # minutos antes del límite desde los que el aviso de tiempo sí cuenta para el semáforo


def _tiempo_informativo(alertas):
    """El aviso "la corrida va en X min" salta desde el 80 % del límite (12 min), pero B está hecho para usar el tiempo
    que sobra (apunta a 14 min), así que saltaba todos los meses y dejaba el semáforo siempre en "Con avisos". En el
    reporte cuenta como informativo (baja) salvo que la corrida quede a menos de medio minuto del límite."""
    if alertas.empty:
        return alertas
    alertas = alertas.copy()
    minutos = pd.to_numeric(alertas["mensaje"].str.extract(r"^la corrida va en ([\d.]+) min")[0], errors="coerce")
    tranquila = (alertas["paso"] == "operacion") & (alertas["severidad"] == "media") & \
        (minutos < CFG["limite_minutos"] - AVISO_TIEMPO_MARGEN)
    alertas.loc[tranquila, "severidad"] = "baja"
    orden = alertas["severidad"].map({"alta": 0, "media": 1, "baja": 2}).fillna(3)
    return alertas.assign(_o=orden).sort_values(["mes", "_o"], ascending=[False, True], kind="stable").drop(columns="_o")


def generar(con=None):
    from .db import conectar
    propia = con is None
    con = con or conectar()
    q = lambda sql: con.execute(sql).df()
    estrategias = sorted(CFG["estrategias"])  # A, B, C: mismo orden en leyendas y barras

    registro = q("SELECT * FROM registro WHERE estado <> 'bootstrap' ORDER BY mes")
    decisiones = q("SELECT * FROM decisiones ORDER BY mes")
    alertas = q("SELECT * FROM alertas WHERE mes >= 202001 ORDER BY mes DESC, CASE severidad WHEN 'alta' THEN 0 WHEN 'media' THEN 1 ELSE 2 END")
    metricas = q("SELECT * FROM metricas ORDER BY mes, estrategia")
    chequeos = q("SELECT * FROM chequeos")
    tiempos = q("SELECT * FROM tiempos ORDER BY mes, paso")
    modelos = q("SELECT estrategia, version, meses, filas, round(segundos / 60, 1) AS minutos, creado FROM modelos ORDER BY creado DESC")
    envios = q("SELECT mes, estrategia, sum(enviar) AS envios, count(*) AS clientes FROM predicciones GROUP BY ALL ORDER BY mes, estrategia")
    alertas = _tiempo_informativo(alertas)
    alertas["mensaje"] = alertas["mensaje"].map(decimales_es)
    decisiones["motivo"] = decisiones["motivo"].map(decimales_es)

    datos = _datos_tablero(q, estrategias, registro, decisiones, alertas, metricas, chequeos, envios)
    pestañas = _detalle(q, estrategias, registro, decisiones, alertas, metricas, chequeos, tiempos, modelos, envios)
    if propia:
        con.close()

    botones = "".join(f"<button class='tab{' activa' if i == 0 else ''}' data-tab='{k}'>{n}</button>" for i, (k, n, _) in enumerate(pestañas))
    cuerpos = "".join(f"<section id='{k}' class='pestana{' activa' if i == 0 else ''}'>{''.join(c)}</section>" for i, (k, _, c) in enumerate(pestañas))
    leyenda = "".join(f"<span class='leg'><span class='chip' style='background:{datos['col'][e]}'></span><b>{e}</b> {html.escape(datos['desc'][e])}</span>"
                      for e in estrategias)
    json_datos = json.dumps(datos, ensure_ascii=False).replace("</", "<\\/")
    css = CSS.replace("$NAVY", NAVY).replace("$ORO", ORO).replace("$TINTA2", TINTA2).replace("$TINTA", TINTA) \
             .replace("$FONDO", FONDO).replace("$GRILLA", GRILLA).replace("$FUENTE", FUENTE)
    for k, v in ESTADO.items():
        css = css.replace(f"$E_{k}", v)

    js = (JS.replace("$ESTADO", json.dumps(ESTADO)).replace("$TINTA2", TINTA2).replace("$TINTA", TINTA)
            .replace("$GRILLA", GRILLA).replace("$EJE", EJE).replace("$FUENTE", FUENTE.replace('"', "'")))
    js = js.replace("$DATOS", json_datos)
    partes = {"CSS": css, "PLOTLY": get_plotlyjs(), "ACTUALIZADO": f"{datetime.now():%d/%m/%Y %H:%M}", "LEYENDA": leyenda,
              "BOTONES": botones, "CUERPOS": cuerpos, "JS": js}
    pagina = re.sub(r"\$(CSS|PLOTLY|ACTUALIZADO|LEYENDA|BOTONES|CUERPOS|JS)\b", lambda x: partes[x.group(1)], PAGINA)
    P.reporte.mkdir(parents=True, exist_ok=True)
    tmp = P.reporte / "index.html.tmp"
    tmp.write_text(pagina, encoding="utf-8")
    tmp.replace(P.reporte / "index.html")


CSS = """
*{box-sizing:border-box;min-width:0}
body{background:$FONDO;color:$TINTA;font:14px/1.45 $FUENTE;margin:0;font-variant-numeric:tabular-nums}
.banda{background:$NAVY;color:#fff;padding:16px max(3vw,16px) 14px}
.banda .in{max-width:1280px;margin:0 auto;display:flex;flex-wrap:wrap;align-items:flex-end;gap:10px 24px}
h1{font-size:24px;line-height:1.15;margin:0;font-weight:600;letter-spacing:-.01em}
.sub{font-size:13px;color:#b9c4d6;margin-top:3px}
.ctl{margin-left:auto;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.ctl label{font-size:13px;color:#b9c4d6}
select{font:inherit;font-size:16px;padding:6px 10px;border-radius:6px;border:1px solid #3a557a;background:#12325a;color:#fff;min-height:40px}
.estado{display:inline-flex;align-items:center;gap:6px;font-size:13px;font-weight:600;padding:5px 10px;border-radius:999px;background:#fff;color:$NAVY}
.wrap{max-width:1280px;margin:0 auto;padding:12px max(3vw,16px) 40px}
.aviso{font-size:12.5px;color:$TINTA2;margin-bottom:4px}
.leyenda{font-size:12.5px;color:$TINTA2;margin-bottom:10px;display:flex;flex-wrap:wrap;align-items:center;gap:4px 24px}
.leg{white-space:nowrap}
.chip{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px}
.kpi{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:10px 12px 10px 14px;position:relative;overflow:hidden}
.kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--k,#dde1e7)}
.kpi .l{font-size:12.5px;color:$TINTA2;display:flex;gap:6px;align-items:center}
.kpi .v{font-size:25px;font-weight:600;line-height:1.2;white-space:nowrap}
.kpi .s{font-size:12.5px;color:$TINTA2}
.up{color:$E_ok}.dn{color:$E_alta}
.i{display:inline-grid;place-items:center;width:16px;height:16px;border-radius:50%;border:1px solid #c9ced6;font-size:10px;font-weight:600;color:$TINTA2;cursor:help;flex:none}
.paso{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:8px 14px;margin:10px 0;font-size:14px;display:grid;gap:3px}
.paso div{display:flex;gap:8px;align-items:baseline}
.mk{width:8px;height:8px;border-radius:50%;flex:none;display:inline-block;transform:translateY(-1px)}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.panel{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:10px 12px 6px;margin-bottom:10px}
.grid .panel{margin-bottom:0}
.ph{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.ph h2{font-size:14.5px;margin:0;font-weight:600}
.seg{margin-left:auto;display:inline-flex;border:1px solid #dde1e7;border-radius:6px;overflow:hidden}
.seg button{font:inherit;font-size:12.5px;border:0;background:transparent;color:$TINTA2;padding:4px 9px;cursor:pointer;min-height:28px}
.seg button.on{background:$NAVY;color:#fff}
.q{font-size:12.5px;color:$TINTA2;margin:2px 0 0}
.fig{height:240px}
.meses{margin-top:10px;background:#fff;border:1px solid #dde1e7;border-radius:8px;overflow-x:auto}
.meses table{border-collapse:collapse;width:100%;font-size:13.5px}
.meses th,.meses td{padding:7px 12px;border-bottom:1px solid $GRILLA;text-align:right;white-space:nowrap}
.meses th:first-child,.meses td:first-child{text-align:left}
.meses th{font-weight:600;color:$TINTA2;font-size:12.5px}
.meses tbody tr{cursor:pointer}
.meses tbody tr:hover{background:#eef0f3}
.meses tbody tr.sel{background:color-mix(in srgb,$ORO 14%,transparent)}
.meses tbody tr.fut{opacity:.35}
.vacio{background:#fff;border:1px dashed #c9ced6;border-radius:8px;padding:20px;color:$TINTA2;margin-bottom:10px}
h3.det{font-size:15px;margin:26px 0 0;font-weight:600}
.tabs{display:flex;gap:4px;border-bottom:1px solid #dde1e7;margin:6px 0 12px;flex-wrap:wrap}
.tab{background:none;border:none;padding:9px 14px;font:inherit;font-size:14px;color:$TINTA2;cursor:pointer;border-bottom:2px solid transparent}
.tab.activa{color:$TINTA;border-bottom-color:$NAVY;font-weight:600}
.pestana{display:none}.pestana.activa{display:block}
.nota{color:$TINTA2;font-size:12.5px;margin:4px 0}
details{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:10px 16px;margin-bottom:10px}
summary{cursor:pointer;font-weight:600;font-size:14px}
table.tabla{border-collapse:collapse;font-size:12.5px;margin:10px 0;display:block;overflow-x:auto}
table.tabla th,table.tabla td{padding:4px 10px;border-bottom:1px solid #eee;text-align:right;white-space:nowrap}
table.tabla th{background:#f3f5f8;position:sticky;top:0}
code{font-size:12px;background:#eef0f3;padding:1px 4px;border-radius:4px}
@media(max-width:1100px){.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:680px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.grid{grid-template-columns:minmax(0,1fr)}.ctl{margin-left:0}}
"""

PAGINA = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Monitoreo del modelo de churn</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap" rel="stylesheet">
<script>$PLOTLY</script>
<style>$CSS</style></head><body>
<div class="banda"><div class="in">
  <div><h1>Monitoreo del modelo de churn</h1><div class="sub" id="sub"></div></div>
  <div class="ctl"><span class="estado" id="estado"></span><label for="mes">Mes procesado</label><select id="mes"></select></div>
</div></div>
<div class="wrap">
<div class="aviso">Actualizado $ACTUALIZADO. La ganancia, el AUC y la precisión llegan con 2 meses de rezago.</div>
<div class="leyenda">$LEYENDA</div>
<div id="tablero">
<div class="kpis" id="kpis"></div>
<div class="paso" id="paso"></div>
<div class="grid">
  <div class="panel"><div class="ph"><h2>Ganancia real</h2><span class="i" title="Lo que se habría ganado con los clientes marcados con enviar = 1. En millones, o como % del techo: la ganancia del mejor corte posible ese mes. El % permite comparar meses con distinta cantidad de bajas.">i</span>
    <div class="seg" data-g="gan"><button class="on" data-v="m">Millones</button><button data-v="p">% del techo</button></div></div>
    <p class="q">¿Cuánta plata generó cada estrategia?</p><div class="fig" id="f_gan"></div></div>
  <div class="panel"><div class="ph"><h2>AUC</h2><span class="i" title="Qué tan bien ordena el modelo a los clientes, sin importar el corte. 0,5 es azar, 1 es perfecto.">i</span></div>
    <p class="q">¿Ordena bien a los clientes, más allá del corte?</p><div class="fig" id="f_auc"></div></div>
  <div class="panel"><div class="ph"><h2>Precisión y cobertura</h2><span class="i" title="Precisión: de los contactados, % que fue BAJA+2. Cobertura: de todas las BAJA+2 del mes, % que quedó entre los contactados.">i</span>
    <div class="seg" data-g="pc"><button class="on" data-v="p">Precisión</button><button data-v="c">Cobertura</button></div></div>
    <p class="q">¿Acertamos con los que llamamos? ¿A cuántos de los que se iban llegamos?</p><div class="fig" id="f_pc"></div></div>
  <div class="panel"><div class="ph"><h2>¿Sirvió elegir campeona?</h2><span class="i" title="Cada mes se entrega una sola estrategia. Punto lleno: la entregada. Círculo vacío: la mejor de ese mes, que solo se sabe dos meses después.">i</span></div>
    <p class="q" id="q_dec"></p><div class="fig" id="f_dec"></div></div>
  <div class="panel"><div class="ph"><h2>Estabilidad del score</h2><span class="i" title="PSI de las probabilidades de cada estrategia. A y C (congeladas): contra los meses puntuados en el bootstrap (201911-201912). B (reentrena cada mes, su score se corre aunque los datos estén bien): contra su propio mes anterior. Menos de 0,10 estable; más de 0,25 cambio fuerte. No necesita la clase: avisa el mismo día que llega el archivo.">i</span></div>
    <p class="q">¿El modelo puntúa distinto que antes? (escala logarítmica)</p><div class="fig" id="f_psi"></div></div>
  <div class="panel"><div class="ph"><h2>Salud de los datos</h2><span class="i" title="Las 10 variables más importantes del modelo. Gris: estable. Ámbar: a vigilar (PSI > 0,10). Dorado: drift fuerte (PSI > 0,25). Rojo: vino rota y se anuló ese mes.">i</span></div>
    <p class="q">¿Vienen bien las variables que más pesan?</p><div class="fig" id="f_dat"></div></div>
</div>
<div class="meses"><table><thead><tr><th>Mes</th><th>Estado</th><th>Entregada</th><th>Clientes</th><th>A contactar</th><th>Variables rotas</th><th title="PSI de las probabilidades de la estrategia entregada: A y C contra 201911-201912, B contra su mes anterior (igual que el gráfico Estabilidad del score). El aviso &quot;el score cambió mucho contra el mes anterior&quot; es otra comparación: siempre contra el mes anterior.">PSI del score <span class="i">i</span></th><th>Minutos</th></tr></thead><tbody id="filas"></tbody></table></div>
</div>
<h3 class="det">Detalle</h3>
<nav class="tabs">$BOTONES</nav>
$CUERPOS
</div>
<script>$JS</script>
</body></html>"""

JS = r"""
{
const D = $DATOS;
const E = D.E, ESTADO = $ESTADO, TINTA = "$TINTA", TINTA2 = "$TINTA2", GRILLA = "$GRILLA", EJE = "$EJE", ORO = "#a07d3b";
const PROD = Object.keys(D.reg).map(Number).sort((a, b) => a - b);
const MESES = ["ENE", "FEB", "MAR", "ABR", "MAY", "JUN", "JUL", "AGO", "SEP", "OCT", "NOV", "DIC"];
const mtxt = m => `${MESES[+m % 100 - 1]}-${Math.floor(+m / 100)}`;   // 201911 -> NOV-2019
const per = m => Math.floor(m / 100) * 12 + (m % 100) - 1, mesDe = p => Math.floor(p / 12) * 100 + (p % 12) + 1, sumar = (m, k) => mesDe(per(m) + k);
const fmt = (v, d = 1) => v == null || isNaN(v) ? "–" : v.toLocaleString("es-AR", {minimumFractionDigits: d, maximumFractionDigits: d});
const ent0 = v => (v || 0).toLocaleString("es-AR");
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"}[c]));
const met = (mes, e) => D.met.find(r => r.mes === mes && r.e === e);
const entregada = mes => D.dec[mes] ? D.dec[mes][0] : D.inicial;
const fallo = mes => D.reg[mes] && D.reg[mes][2].startsWith("error");
const sev = mes => { const a = D.al[mes] || []; return fallo(mes) || a.some(x => x[0] === "alta") ? "alta" : a.some(x => x[0] === "media") ? "media" : "ok"; };
const envDe = (mes, e) => (D.env[mes] && D.env[mes][e]) || [0, D.n[mes] || 0];
const psiDe = (e, mes) => D.psi[e] && D.psi[e][mes] != null ? D.psi[e][mes] : null;
const estadoTxt = {alta: "Revisar", media: "Con avisos", ok: "OK"};
const vista = {gan: "m", pc: "p"};
const prec = r => r && r.env ? r.b2env / r.env * 100 : null, cob = r => r && r.b2 ? r.b2env / r.b2 * 100 : null;
let M = PROD[PROD.length - 1];

if (!PROD.length) {
  document.getElementById("tablero").innerHTML = '<div class="vacio">Todavía no se procesó ningún mes. Copiar un archivo en <code>input/</code> y correr <code>uv run churn run</code>.</div>';
  document.getElementById("mes").hidden = true;
}
const sel = document.getElementById("mes");
sel.innerHTML = PROD.slice().reverse().map(m => `<option value="${m}">${mtxt(m)}</option>`).join("");
sel.addEventListener("change", () => { M = +sel.value; pintar(); });
document.querySelectorAll(".seg").forEach(g => g.addEventListener("click", ev => {
  const b = ev.target.closest("button"); if (!b) return;
  g.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
  vista[g.dataset.g] = b.dataset.v; pintar();
}));

function layout(extra) {
  return Object.assign({margin: {l: 42, r: 8, t: 6, b: 28}, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", separators: ",.",
    font: {family: "$FUENTE", size: 12, color: TINTA2}, showlegend: true,
    legend: {orientation: "h", y: -0.2, x: 0, font: {size: 12}}, hovermode: "x unified",
    xaxis: {type: "category", gridcolor: "rgba(0,0,0,0)", linecolor: EJE, tickfont: {size: 11}},
    yaxis: {gridcolor: GRILLA, zeroline: false, tickfont: {size: 11}}}, extra);
}
const CONF = {displayModeBar: false, responsive: true};
const dibujar = (id, trazas, extra) => Plotly.react(id, trazas, layout(extra), CONF);
const linea = (e, x, y, hover) => ({x, y, name: e, mode: "lines+markers", line: {color: D.col[e], width: 2.5},
  marker: {size: 8, symbol: D.sim[e], color: D.col[e]}, hovertemplate: hover});

function pintar() {
  sel.value = M;
  const L = sumar(M, -2);                                   // último mes con clase conocida ese día
  const lab = [...new Set(D.met.map(r => r.mes))].filter(m => m <= L).sort((a, b) => a - b);
  const prod = PROD.filter(m => m <= M);
  const ent = entregada(M), antes = PROD.includes(sumar(M, -1)) ? entregada(sumar(M, -1)) : null;
  const [env, n] = envDe(M, ent);
  const s = sev(M);

  document.getElementById("sub").textContent = fallo(M) ? `La corrida de ${M} falló: no hay salida de este mes`
    : `Estrategia entregada: ${ent}${antes && antes !== ent ? ` (cambió desde ${antes})` : ""} · ${ent0(env)} de ${ent0(n)} clientes a contactar · output/churn_${M}.csv`;
  document.getElementById("estado").innerHTML = `<span class="mk" style="background:${ESTADO[s]}"></span>${estadoTxt[s]}`;

  // indicadores: de la estrategia entregada en el último mes con clase conocida
  const eL = entregada(L), r = met(L, eL);
  const Lp = lab.length > 1 ? lab[lab.length - 2] : null, rp = Lp ? met(Lp, entregada(Lp)) : null;
  const delta = (a, b, d = 1, suf = "") => a == null || b == null ? "" : `<span class="${a >= b ? "up" : "dn"}">${a >= b ? "▲" : "▼"} ${fmt(Math.abs(a - b), d)}${suf}</span> vs mes anterior`;
  const al = D.al[M] || [], [rotas] = D.cnt[M] || [0, 0, 0];
  const min = D.reg[M][1] || 0, lim = D.limite;
  const sinClase = "llega 2 meses después";
  const k = [
    ["Estado del mes", estadoTxt[s], `${al.filter(a => a[0] === "alta").length} alta · ${al.filter(a => a[0] === "media").length} media · ${rotas} variables rotas`, ESTADO[s],
     "Semáforo según las alertas del mes: rojo si la corrida falló o hay alguna alerta alta (por ejemplo, variables importantes rotas)."],
    [`Ganancia real ${mtxt(L)}`, r ? `${fmt(r.g)} M` : "–", r ? `entregó ${eL} · ${delta(r.g, rp && rp.g, 1, " M")}` : sinClase, null,
     "Ganancia de la estrategia entregada en el último mes con clase conocida (dos meses antes del elegido)."],
    ["% del techo", r && r.opt ? `${fmt(r.g / r.opt * 100, 0)} %` : "–", r ? `techo ${fmt(r.opt)} M con ${ent0(r.kopt)} envíos` : sinClase, null,
     "Ganancia real sobre la ganancia del mejor corte posible ese mes."],
    ["AUC", r ? fmt(r.auc, 3) : "–", r ? delta(r.auc, rp && rp.auc, 3) : sinClase, null, "Calidad del orden de los clientes, independiente del corte."],
    ["Precisión · cobertura", r ? `${fmt(prec(r))} %` : "–", r ? `cobertura ${fmt(cob(r), 0)} % de ${ent0(r.b2)} BAJA+2` : sinClase, null,
     "Precisión: BAJA+2 entre los contactados. Cobertura: BAJA+2 alcanzadas sobre el total del mes."],
    ["Tiempo de la corrida", `${fmt(min)} min`, `<span style="display:block;height:5px;background:${GRILLA};border-radius:3px;margin-top:6px"><span style="display:block;height:5px;width:${Math.min(100, min / lim * 100)}%;background:${min > lim ? ESTADO.alta : ESTADO.ok};border-radius:3px"></span></span>límite ${lim} min`,
     min > lim ? ESTADO.alta : ESTADO.ok, "Desde que se tomó el archivo hasta que están la salida y el reporte."],
  ];
  document.getElementById("kpis").innerHTML = k.map(([l, v, sub, c, t]) =>
    `<div class="kpi" style="${c ? `--k:${c}` : ""}"><div class="l">${l}<span class="i" title="${esc(t)}">i</span></div><div class="v">${v}</div><div class="s">${sub}</div></div>`).join("");

  // qué pasó: hasta 3 hechos, el más grave primero
  const hechos = [];
  if (fallo(M)) hechos.push([ESTADO.alta, `La corrida falló (${D.reg[M][2]}). Ver alertas en Operación.`]);
  al.filter(a => a[0] !== "baja").forEach(a => hechos.push([a[0] === "alta" ? ESTADO.alta : ESTADO.media, a[1].length > 130 ? a[1].slice(0, 128) + "…" : a[1]]));
  if (antes && antes !== ent) hechos.push([ORO, `Cambio de estrategia: ${antes} → ${ent}. ${D.dec[M] ? D.dec[M][1] : ""}`]);
  const psiEnt = psiDe(ent, M);
  if (psiEnt != null && psiEnt > D.psi_alerta) hechos.push([ESTADO.alta, `El score de ${ent} cambió fuerte (PSI ${fmt(psiEnt, 2)}): revisar antes de usar la salida`]);
  if (!hechos.length) hechos.push([ESTADO.ok, "Sin alertas altas ni medias. La salida se puede usar."]);
  document.getElementById("paso").innerHTML = hechos.slice(0, 3).map(([c, t]) => `<div><span class="mk" style="background:${c}"></span><span>${esc(t)}</span></div>`).join("");

  const x = lab.map(mtxt);
  const vacio = {annotations: lab.length ? [] : [{text: "Sin meses con clase todavía", showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5, font: {color: TINTA2}}]};

  // ganancia
  const tr = E.map(e => linea(e, x, lab.map(m => { const q = met(m, e); return !q ? null : vista.gan === "m" ? q.g : q.opt ? q.g / q.opt * 100 : null; }),
    vista.gan === "m" ? "%{y:.1f} M" : "%{y:.0f} %"));
  if (vista.gan === "m") tr.push({x, y: lab.map(m => Math.max(...E.map(e => (met(m, e) || {}).opt || -Infinity))), name: "techo", mode: "lines",
    line: {color: TINTA2, dash: "dot", width: 1.5}, hovertemplate: "%{y:.1f} M"});
  dibujar("f_gan", tr, Object.assign({yaxis: {gridcolor: GRILLA, ticksuffix: vista.gan === "m" ? "" : " %", zeroline: false}}, vacio));

  dibujar("f_auc", E.map(e => linea(e, x, lab.map(m => (met(m, e) || {}).auc), "%{y:.3f}")),
    Object.assign({yaxis: {gridcolor: GRILLA, tickformat: ".2f", zeroline: false}}, vacio));

  const pc = E.map(e => ({x, y: lab.map(m => vista.pc === "p" ? prec(met(m, e)) : cob(met(m, e))), name: e, type: "bar",
    marker: {color: D.col[e], cornerradius: 2}, hovertemplate: "%{y:.1f} %"}));
  if (vista.pc === "p") pc.push({x, y: lab.map(m => { const q = met(m, E[0]); return q && D.n[m] ? q.b2 / D.n[m] * 100 : null; }), name: "al azar", mode: "lines",
    line: {color: TINTA2, width: 1.5, dash: "dot"}, hovertemplate: "%{y:.2f} %"});
  dibujar("f_pc", pc, Object.assign({barmode: "group", bargap: 0.3, bargroupgap: 0.06, yaxis: {gridcolor: GRILLA, ticksuffix: " %", zeroline: false}}, vacio));

  // decisión: entregada contra la mejor de cada mes, mirando hacia atrás
  const dm = lab.filter(m => D.dec[m] && met(m, D.dec[m][0]));
  const mejorE = dm.map(m => E.filter(e => met(m, e)).reduce((b, e) => met(m, e).g > met(m, b).g ? e : b));
  const ganE = dm.map(m => met(m, D.dec[m][0]).g), ganM = dm.map((m, i) => met(m, mejorE[i]).g);
  const perdido = ganM.reduce((a, v, i) => a + v - ganE[i], 0), acert = ganE.filter((v, i) => v >= ganM[i]).length;
  const total = ganE.reduce((a, v) => a + v, 0);
  const fijas = E.map(e => `siempre ${e} ${fmt(dm.reduce((a, m) => a + ((met(m, e) || {}).g || 0), 0))}`).join(", ");
  document.getElementById("q_dec").textContent = dm.length
    ? `Acertó ${acert} de ${dm.length} ${dm.length === 1 ? "mes" : "meses"} · entregado ${fmt(total)} M (${fijas})`
    : "Aparece cuando un mes con estrategia elegida tiene clase (dos meses después)";
  dibujar("f_dec", [
    {x: dm.map(mtxt), y: ganM, name: "mejor del mes", mode: "markers", marker: {size: 14, color: "#fff", line: {color: TINTA, width: 2}},
     text: mejorE, hovertemplate: "mejor: %{text} %{y:.1f} M"},
    {x: dm.map(mtxt), y: ganE, name: "entregada", mode: "markers", marker: {size: 10, color: dm.map(m => D.col[D.dec[m][0]]), line: {color: TINTA, width: 1}},
     text: dm.map(m => D.dec[m][0]), hovertemplate: "entregada: %{text} %{y:.1f} M"}],
    {xaxis: {type: "category", gridcolor: "rgba(0,0,0,0)", linecolor: EJE, tickfont: {size: 11}},
     annotations: dm.length ? [] : [{text: "Sin meses elegidos con clase todavía", showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5, font: {color: TINTA2}}]});

  // PSI del score
  const xp = prod.map(mtxt), ys = E.flatMap(e => prod.map(m => psiDe(e, m))).filter(v => v != null);
  const techo = Math.max(1, ...ys) * 1.3;
  dibujar("f_psi", E.map(e => linea(e, xp, prod.map(m => { const v = psiDe(e, m); return v == null ? null : Math.max(v, 0.001); }), "PSI %{y:.3f}")),
    {yaxis: {type: "log", gridcolor: GRILLA, tickvals: [0.001, 0.01, 0.1, 0.25, 1, 4], ticktext: ["0,001", "0,01", "0,10", "0,25", "1", "4"],
             range: [-3.1, Math.log10(techo)], zeroline: false},
     shapes: [D.psi_vigilar, D.psi_alerta].map(v => ({type: "line", xref: "paper", x0: 0, x1: 1, y0: v, y1: v, line: {color: TINTA2, width: 1, dash: "dash"}})),
     annotations: [[D.psi_vigilar, "vigilar"], [D.psi_alerta, "alerta"]].map(([v, t]) => ({xref: "paper", x: 1, xanchor: "right", y: Math.log10(v), yanchor: "bottom",
       text: t, showarrow: false, font: {size: 10, color: TINTA2}}))});

  // salud de datos: mapa por estado
  const niv = {ok: 0, vigilar: 1, drift: 2, rota: 3, faltante: 3};
  const vars = D.vars;
  dibujar("f_dat", [{type: "heatmap", x: prod.map(mtxt), y: vars.map((v, i) => `${i + 1}. ${v.length > 18 ? v.slice(0, 17) + "…" : v}`),
    z: vars.map(v => prod.map(m => niv[((D.chq[v] || {})[m] || [0, "ok"])[1]] || 0)), zmin: 0, zmax: 3, showscale: false, xgap: 2, ygap: 2,
    colorscale: [[0, "#eef0f3"], [0.2, "#eef0f3"], [0.2, "#e3b26b"], [0.5, "#e3b26b"], [0.5, ORO], [0.8, ORO], [0.8, ESTADO.alta], [1, ESTADO.alta]],
    customdata: vars.map(v => prod.map(m => (D.chq[v] || {})[m] || [0, "ok"])), hovertemplate: "%{y} · %{x}<br>PSI %{customdata[0]:.2f} · %{customdata[1]}<extra></extra>"}],
    {showlegend: false, hovermode: "closest", margin: {l: 140, r: 8, t: 6, b: 28}, xaxis: {type: "category", tickfont: {size: 11}, gridcolor: "rgba(0,0,0,0)"},
     yaxis: {autorange: "reversed", tickfont: {size: 11}, gridcolor: "rgba(0,0,0,0)"}});

  // tabla de meses
  document.getElementById("filas").innerHTML = PROD.slice().reverse().map(m => {
    const e = entregada(m), [en, nn] = envDe(m, e), st = sev(m), ps = psiDe(e, m);
    return `<tr data-m="${m}" class="${m === M ? "sel" : ""}${m > M ? " fut" : ""}"><td><b>${m}</b></td>` +
      `<td><span class="mk" style="background:${ESTADO[st]};margin-right:6px"></span>${estadoTxt[st]}</td><td>${fallo(m) ? "–" : e}</td>` +
      `<td>${ent0(nn)}</td><td>${ent0(en)}</td><td>${(D.cnt[m] || [0])[0]}</td>` +
      `<td style="color:${ps != null && ps > D.psi_alerta ? ESTADO.alta : "inherit"}">${fmt(ps, 3)}</td><td>${fmt(D.reg[m][1])}</td></tr>`;
  }).join("");
}
document.getElementById("filas").addEventListener("click", ev => { const tr = ev.target.closest("tr"); if (tr) { M = +tr.dataset.m; pintar(); } });
if (PROD.length) pintar();

document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(x => x.classList.toggle("activa", x === b));
  document.querySelectorAll(".pestana").forEach(s => s.classList.toggle("activa", s.id === b.dataset.tab));
  document.querySelectorAll("#" + b.dataset.tab + " .js-plotly-plot").forEach(p => Plotly.Plots.resize(p));
}));
}
"""
