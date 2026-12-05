"""Dashboard de seguimiento: reporte/index.html, regenerado entero desde la base después de cada mes.

Es un solo archivo HTML (Plotly va adentro), así que se abre sin internet y se puede mandar por mail.
Arriba, los indicadores del último mes y qué pasó; después cuatro pestañas, cada gráfico responde una pregunta:
  Resumen      ¿puedo usar la salida de este mes? ¿funcionaron las recomendaciones? ¿sirvió elegir campeona?
               ¿cuántos de los contactados se iban de verdad?
  Estrategias  ¿cuál gana, por cuánto, y el corte está bien puesto? ¿a quién le estamos hablando?
  Datos        ¿qué variables se rompieron o se movieron, y pesan en el modelo?
  Operación    ¿entramos en el tiempo? ¿qué modelos hay en uso?
"""
import html
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .config import CFG, P
from . import ganancia

# Paleta (categórica en orden fijo, estados reservados), validada para daltonismo.
COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}
ESTADO = {"ok": "#0aac23", "media": "#fbb315", "alta": "#dc3c3d", "baja": "#9c9c9c"}
TINTA, TINTA2, GRILLA, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FUENTE = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _layout(fig, alto=360, titulo=None, leyenda=True):
    fig.update_layout(
        height=alto, margin=dict(l=56, r=24, t=48 if titulo else 16, b=48),
        title=dict(text=titulo, x=0, xanchor="left", font=dict(size=15, color=TINTA)) if titulo else None,
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(family=FUENTE, size=12, color=TINTA2),
        hoverlabel=dict(font=dict(family=FUENTE)), hovermode="x unified",
        showlegend=leyenda, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=EJE, tickfont=dict(color=TINTA2), type="category")
    fig.update_yaxes(gridcolor=GRILLA, zeroline=True, zerolinecolor=EJE, tickfont=dict(color=TINTA2))
    return fig


def _html_fig(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})


def _tabla(df, max_filas=200):
    if df is None or df.empty:
        return "<p class='nota'>Sin datos todavía.</p>"
    return df.head(max_filas).to_html(index=False, classes="tabla", border=0, na_rep="",
                                      float_format=lambda x: f"{x:,.3f}")


def _plegable(titulo, contenido):
    return f"<details><summary>{titulo}</summary>{contenido}</details>"


def _tarjeta(etiqueta, valor, detalle="", estado=None):
    punto = f"<span class='punto' style='background:{ESTADO[estado]}'></span>" if estado else ""
    return f"<div class='tarjeta'><div class='etq'>{etiqueta}</div><div class='valor'>{punto}{valor}</div><div class='det'>{detalle}</div></div>"


def _sin_datos(texto):
    return f"<div class='vacio'>{texto}</div>"



def baja2_enviados(m):
    """BAJA+2 entre los contactados, despejado de la ganancia: g = G2 * k + G_OTRO * (envios - k)."""
    g2, otro = CFG["ganancia"]["baja2"], CFG["ganancia"]["otro"]
    return ((m["ganancia"] - otro * m["envios"]) / (g2 - otro)).round().astype(int)


def _panel_decision(m, decisiones, estrategias):
    """Ganancia de la estrategia entregada contra la mejor de ese mes (en retrospectiva) y contra quedarse con una."""
    if decisiones.empty:
        return ""
    ancha = m.pivot(index="mes", columns="estrategia", values="ganancia")
    ancha = ancha[[e for e in estrategias if e in ancha.columns]].dropna()
    d = decisiones.set_index("mes")["campeona"]
    meses = [x for x in ancha.index if x in d.index and d[x] in ancha.columns]
    if not meses:
        return _sin_datos("La comparación de la regla de decisión aparece cuando un mes elegido tiene ganancia real "
                          "(dos meses después del primer mes procesado).")
    ancha = ancha.loc[meses]
    entregada = pd.Series([ancha.loc[x, d[x]] for x in meses], index=meses)
    mejor, quien = ancha.max(axis=1), ancha.idxmax(axis=1)
    x = [str(v) for v in meses]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=mejor, name="Mejor de ese mes", mode="markers+text",
                             marker=dict(size=13, color="#ffffff", line=dict(color=TINTA, width=2)),
                             customdata=quien, hovertemplate="mejor: %{customdata} %{y:,.1f} M<extra></extra>",
                             text=[f"−{mejor[mm] - entregada[mm]:,.1f}" if mejor[mm] > entregada[mm] else "" for mm in meses],
                             textposition="top center", textfont=dict(color=ESTADO["alta"], size=12)))
    fig.add_trace(go.Scatter(x=x, y=entregada, name="Entregada", mode="markers", marker=dict(size=11, color=TINTA),
                             text=[d[mm] for mm in meses], hovertemplate="entregada: %{text} %{y:,.1f} M<extra></extra>"))
    _layout(fig, 300, "¿Sirvió elegir campeona? Entregada contra la mejor de cada mes (millones)")
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=x)
    lo, hi = min(entregada.min(), mejor.min()), max(entregada.max(), mejor.max())
    margen = max(hi - lo, 1) * 0.15
    fig.update_yaxes(range=[lo - margen, hi + 2 * margen])  # lugar para la etiqueta roja de arriba
    total, perdido = entregada.sum(), (mejor - entregada).sum()
    fijas = ", ".join(f"siempre {e} {ancha[e].sum():,.1f}" for e in ancha.columns)
    acertados = int((entregada >= mejor).sum())
    return ("<div class='panel'>" + _html_fig(fig) +
            f"<p class='nota'>En {len(meses)} meses con ganancia real: lo entregado sumó <b>{total:,.1f} M</b> "
            f"({fijas}). Se eligió la mejor en {acertados} de {len(meses)} meses; elegir mal costó {perdido:,.1f} M. "
            "La mejor de cada mes solo se sabe mirando hacia atrás: "
            "sirve de techo, no de alternativa real. En rojo, lo que se dejó de ganar ese mes.</p></div>")


def _panel_precision(m, envios, estrategias):
    """% de BAJA+2 entre los contactados, por mes y estrategia, contra la tasa de BAJA+2 de toda la cartera."""
    p = m.assign(baja2_env=baja2_enviados(m))
    p["precision"] = p["baja2_env"] / p["envios"].clip(lower=1)
    clientes = envios.drop_duplicates("mes").set_index("mes")["clientes"]
    base = (m.drop_duplicates("mes").set_index("mes")["baja2"] / clientes).dropna()
    fig = go.Figure()
    for e in estrategias:
        g = p[p["estrategia"] == e]
        if not g.empty:
            fig.add_trace(go.Bar(x=g["mes_txt"], y=g["precision"], name=e, marker=dict(color=COLOR.get(e), cornerradius=4),
                                 customdata=np.stack([g["baja2_env"], g["envios"]], axis=1),
                                 hovertemplate="%{y:.1%} (%{customdata[0]:,} de %{customdata[1]:,})<extra></extra>"))
    if not base.empty:
        fig.add_trace(go.Scatter(x=[str(v) for v in base.index], y=base.values, name="Al azar (tasa de BAJA+2)",
                                 mode="lines+markers", line=dict(color="#9c9c9c", dash="dot", width=2),
                                 hovertemplate="%{y:.2%}<extra></extra>"))
    _layout(fig, 300, "¿Cuántos de los contactados se iban de verdad? % de BAJA+2 entre los clientes con enviar = 1")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(bargap=0.3, bargroupgap=0.08)
    veces = (p.groupby("mes")["precision"].max() / base).dropna()
    extra = (f" En promedio, la mejor estrategia del mes acierta {veces.mean():.0f} veces más que contactar al azar."
             if len(veces) else "")
    return ("<div class='panel'>" + _html_fig(fig) +
            "<p class='nota'>Es la métrica que entiende marketing: de cada 100 clientes contactados, cuántos se iban a ir."
            + extra + "</p></div>")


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
    rotas = set(q(f"SELECT variable FROM anuladas WHERE mes = {mes}")["variable"])
    filas = pd.DataFrame({
        "variable": [PERFIL[v] + (" (vino rota este mes)" if v in rotas else "") for v in vars_],
        f"contactados {mes}": [cont[v] for v in vars_],
        f"contactados {ant}": [cont_ant[v] if cont_ant is not None else None for v in vars_],
        f"toda la cartera {mes}": [cartera[v] for v in vars_],
    })
    for c in filas.columns[1:]:
        filas[c] = filas[c].map(lambda x: "-" if pd.isna(x) else f"{x:,.0f}")
    nota = ("<p class='nota'>Mediana de cada variable entre los clientes con enviar = 1 de la estrategia entregada, contra el "
            "mes anterior y contra toda la cartera. Sirve a marketing para armar el mensaje y para ver si cambió a quién "
            "se contacta.</p>")
    return _plegable(f"Perfil de los clientes contactados en {mes} (estrategia {dec[mes]})", nota + _tabla(filas))


# ---------------------------------------------------------------------------------------------
def generar(con=None):
    from .db import conectar
    propia = con is None
    con = con or conectar()
    q = lambda sql: con.execute(sql).df()
    limite = CFG["limite_minutos"]
    estrategias = list(CFG["estrategias"])

    registro = q("SELECT * FROM registro WHERE estado <> 'bootstrap' ORDER BY mes")
    prod = registro["mes"].tolist()
    decisiones = q("SELECT * FROM decisiones ORDER BY mes")
    alertas = q("SELECT * FROM alertas WHERE mes >= 202001 ORDER BY mes DESC, CASE severidad WHEN 'alta' THEN 0 WHEN 'media' THEN 1 ELSE 2 END")
    metricas = q("SELECT * FROM metricas ORDER BY mes, estrategia")
    chequeos = q("SELECT * FROM chequeos")
    tiempos = q("SELECT * FROM tiempos ORDER BY mes, paso")
    modelos = q("SELECT estrategia, version, meses, filas, round(segundos / 60, 1) AS minutos, creado FROM modelos ORDER BY creado DESC")
    envios = q("SELECT mes, estrategia, sum(enviar) AS envios, count(*) AS clientes, avg(probabilidad) AS prob_media FROM predicciones GROUP BY ALL ORDER BY mes, estrategia")

    # ---- indicadores del último mes --------------------------------------------------------
    cabecera, que_paso = "", []
    if registro.empty:
        cabecera = _sin_datos("Todavía no se procesó ningún mes. Copiar un archivo en <code>input/</code> y correr <code>uv run churn run</code>.")
        mes = None
    else:
        ult = registro.iloc[-1]
        mes = int(ult["mes"])
        al = alertas[alertas["mes"] == mes]
        error = str(ult["estado"]).startswith("error")
        n_alta, n_media = int((al["severidad"] == "alta").sum()), int((al["severidad"] == "media").sum())
        semaforo = "alta" if error or n_alta else "media" if n_media else "ok"
        texto_sem = {"alta": "Revisar", "media": "Con avisos", "ok": "OK"}[semaforo]
        dec = decisiones[decisiones["mes"] == mes]
        campeona = dec["campeona"].iloc[0] if not dec.empty else "-"
        env = envios[(envios["mes"] == mes) & (envios["estrategia"] == campeona)]
        n_env = int(env["envios"].iloc[0]) if not env.empty else 0
        n_cli = int(env["clientes"].iloc[0]) if not env.empty else 0
        minutos = (ult["segundos"] or 0) / 60
        ch_mes = chequeos[chequeos["mes"] == mes]
        rotas = ch_mes[ch_mes["estado"].isin(["rota", "faltante"])]
        rotas_top = rotas[rotas["importancia_rank"].fillna(999) <= CFG["chequeos"]["top_importantes"]]
        ult_etq = metricas["mes"].max() if not metricas.empty else None
        if ult_etq is not None:
            m_ult = metricas[metricas["mes"] == ult_etq].set_index("estrategia")
            ganadora = m_ult["ganancia"].idxmax()
            gan_txt = f"{m_ult.loc[ganadora, 'ganancia']:,.0f} M"
            gan_det = f"de {ult_etq}, la mejor fue {ganadora}"
        else:
            gan_txt, gan_det = "-", "llega con 2 meses de rezago"

        cabecera = "<div class='tarjetas'>" + "".join([
            _tarjeta(f"Estado de {mes}", texto_sem, f"{n_alta} alertas altas, {n_media} medias" + (" &middot; revisar antes de usar la salida" if semaforo == "alta" else ""), semaforo),
            _tarjeta("Estrategia elegida", campeona, html.escape(CFG["estrategias"].get(campeona, {}).get("descripcion", ""))),
            _tarjeta("Clientes a contactar", f"{n_env:,}", f"{n_env / max(n_cli, 1):.1%} de {n_cli:,} &middot; <code>output/churn_{mes}.csv</code>"),
            _tarjeta("Última ganancia real", gan_txt, gan_det),
            _tarjeta("Variables rotas", f"{len(rotas)}", f"{len(rotas_top)} entre las {CFG['chequeos']['top_importantes']} más importantes",
                     "alta" if len(rotas_top) else "media" if len(rotas) else "ok"),
            _tarjeta("Tiempo de la corrida", f"{minutos:.1f} min", f"límite {limite} min", "alta" if minutos > limite else "ok"),
        ]) + "</div>"

        # qué pasó, en palabras
        if not dec.empty:
            que_paso.append(f"Se recomienda la estrategia <b>{campeona}</b>: {html.escape(dec['motivo'].iloc[0])}.")
            if len(decisiones) > 1 and decisiones["campeona"].iloc[-2] != campeona:
                que_paso.append(f"<b>Cambio de estrategia</b>: el mes anterior mandaba {decisiones['campeona'].iloc[-2]}.")
        prev = envios[(envios["mes"] < mes) & (envios["estrategia"] == campeona)]
        if not prev.empty:
            que_paso.append(f"Clientes en el archivo: {n_cli:,} ({n_cli / prev['clientes'].iloc[-1] - 1:+.1%} contra el mes anterior).")
        if len(rotas):
            nombres = ", ".join(rotas_top["variable"].head(8)) or ", ".join(rotas["variable"].head(5))
            que_paso.append(f"<b>{len(rotas)} variables vinieron rotas o faltantes</b> y se anularon ({len(rotas_top)} importantes: {html.escape(nombres)}). "
                            "La salida se generó igual, pero con menos información que la habitual.")
        drift = ch_mes[ch_mes["estado"] == "drift"].sort_values("importancia_rank")
        if len(drift):
            que_paso.append(f"{len(drift)} variables con drift fuerte (PSI &gt; {CFG['chequeos']['psi_alerta']}); la más importante: "
                            f"<code>{html.escape(drift['variable'].iloc[0])}</code> (PSI {drift['psi'].iloc[0]:.2f}).")
        if ult_etq is not None:
            m_ult = metricas[metricas["mes"] == ult_etq]
            partes = ", ".join(f"{r.estrategia} {r.ganancia:,.1f}" for r in m_ult.itertuples())
            que_paso.append(f"Se conoció la clase de <b>{ult_etq}</b>: ganancia real {partes} millones "
                            f"(el mejor corte posible daba {m_ult['ganancia_optima'].max():,.1f}).")
        que_paso.append(f"La corrida tardó {minutos:.1f} de los {limite} minutos disponibles.")

    # ---- pestaña Resumen -----------------------------------------------------------------
    resumen = []
    if que_paso:
        resumen.append("<div class='panel'><h3>Qué pasó este mes</h3><ul>" + "".join(f"<li>{x}</li>" for x in que_paso) + "</ul></div>")
    if metricas.empty:
        resumen.append(_sin_datos("La ganancia real aparece cuando se conoce la clase de un mes procesado (dos meses después)."))
    else:
        m = metricas.copy()
        m["mes_txt"] = m["mes"].astype(str)
        fig = go.Figure()
        opt = m.groupby("mes_txt")["ganancia_optima"].max()
        fig.add_trace(go.Scatter(x=opt.index, y=opt.values, name="Mejor corte posible", mode="lines",
                                 line=dict(color="#9c9c9c", width=2, dash="dot"), hovertemplate="%{y:,.1f} M"))
        for e in estrategias:
            g = m[m["estrategia"] == e]
            if g.empty:
                continue
            fig.add_trace(go.Scatter(x=g["mes_txt"], y=g["ganancia"], name=f"{e}", mode="lines+markers",
                                     line=dict(color=COLOR.get(e), width=2), marker=dict(size=8),
                                     hovertemplate="%{y:,.1f} M"))
        elegida = m.merge(decisiones.rename(columns={"campeona": "estrategia"}), on=["mes", "estrategia"])
        if not elegida.empty:
            fig.add_trace(go.Scatter(x=elegida["mes_txt"], y=elegida["ganancia"], name="Recomendada ese mes", mode="markers",
                                     marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=TINTA, width=2)),
                                     hovertemplate="recomendada: %{y:,.1f} M"))
        _layout(fig, 400, "Ganancia real por estrategia (millones), por mes predicho")
        fig.update_yaxes(title=dict(text="millones", font=dict(color=TINTA2)))
        resumen.append("<div class='panel'>" + _html_fig(fig) +
                       "<p class='nota'>Cada punto es lo que se habría ganado contactando a los clientes que esa estrategia marcó con "
                       f"<code>enviar = 1</code> (+{CFG['ganancia']['baja2']} M por BAJA+2, {CFG['ganancia']['otro']} M por cualquier otro). "
                       "Se conoce dos meses después de la predicción. El círculo negro marca la estrategia que se entregó ese mes; "
                       "la línea punteada, el máximo alcanzable con el mejor corte de ese mes.</p></div>")
        # ganancia acumulada
        acum = m.sort_values("mes").copy()
        acum["acum"] = acum.groupby("estrategia")["ganancia"].cumsum()
        fig = go.Figure()
        for e in estrategias:
            g = acum[acum["estrategia"] == e]
            if not g.empty:
                fig.add_trace(go.Scatter(x=g["mes_txt"], y=g["acum"], name=e, mode="lines+markers",
                                         line=dict(color=COLOR.get(e), width=2), marker=dict(size=8), hovertemplate="%{y:,.1f} M"))
        _layout(fig, 320, "Ganancia acumulada (millones): ¿qué estrategia habría convenido sostener?")
        resumen.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        # ¿sirvió elegir campeona? lo entregado contra la mejor estrategia de cada mes, mirando hacia atrás
        resumen.append(_panel_decision(m, decisiones, estrategias))
        # precisión en el top: de los contactados, cuántos fueron BAJA+2
        resumen.append(_panel_precision(m, envios, estrategias))

    # ---- pestaña Estrategias --------------------------------------------------------------
    estr = []
    if not metricas.empty:
        m = metricas.copy()
        m["mes_txt"] = m["mes"].astype(str)
        m["perdida_corte"] = m["ganancia_optima"] - m["ganancia"]
        fig = go.Figure()
        for e in estrategias:
            g = m[m["estrategia"] == e]
            if not g.empty:
                fig.add_trace(go.Bar(x=g["mes_txt"], y=g["perdida_corte"], name=e, marker=dict(color=COLOR.get(e), cornerradius=4),
                                     hovertemplate="%{y:,.1f} M"))
        _layout(fig, 320, "Plata que se dejó por el corte (mejor corte posible − ganancia real, millones)")
        fig.update_layout(bargap=0.3, bargroupgap=0.08)
        estr.append("<div class='panel'>" + _html_fig(fig) +
                    "<p class='nota'>Si es grande, el problema no es el orden de los clientes sino cuántos se contactan. "
                    "Comparar con la cantidad de envíos óptima en la tabla de abajo.</p></div>")

        # curva de ganancia del último mes etiquetado
        ult_etq = int(m["mes"].max())
        pred = q(f"""SELECT p.estrategia, p.probabilidad, p.enviar, c.clase_ternaria FROM predicciones p
                     JOIN clase c USING (numero_de_cliente, mes) WHERE p.mes = {ult_etq}""")
        fig = go.Figure()
        for e in estrategias:
            g = pred[pred["estrategia"] == e]
            if g.empty:
                continue
            curva = ganancia.curva((g["clase_ternaria"] == "BAJA+2").to_numpy(), g["probabilidad"].to_numpy())
            tope = min(len(curva), int(g["enviar"].sum() * 3))
            xs = np.arange(1, tope + 1, max(1, tope // 300))
            fig.add_trace(go.Scatter(x=xs, y=curva[xs - 1], name=e, mode="lines", line=dict(color=COLOR.get(e), width=2),
                                     hovertemplate="%{x:,} envíos: %{y:,.1f} M"))
        corte = int(pred[pred["estrategia"] == estrategias[0]]["enviar"].sum()) if not pred.empty else 0
        _layout(fig, 340, f"Curva de ganancia de {ult_etq}: ganancia según cuántos clientes se contactan")
        fig.update_xaxes(type="linear", title=dict(text="clientes contactados (ordenados por probabilidad)", font=dict(color=TINTA2)))
        fig.update_layout(hovermode="closest")
        if corte:
            fig.add_vline(x=corte, line=dict(color=TINTA2, dash="dash", width=1),
                          annotation_text=f"corte usado: {corte:,}", annotation_position="top left")
        estr.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        fig = go.Figure()
        for e in estrategias:
            g = m[m["estrategia"] == e]
            if not g.empty:
                fig.add_trace(go.Scatter(x=g["mes_txt"], y=g["auc"], name=e, mode="lines+markers",
                                         line=dict(color=COLOR.get(e), width=2), marker=dict(size=8), hovertemplate="%{y:.3f}"))
        _layout(fig, 280, "AUC por mes: ¿la estrategia ordena bien a los clientes, independientemente del corte?")
        estr.append("<div class='panel'>" + _html_fig(fig) + "</div>")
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
            solap["mes_txt"] = solap["mes"].astype(str)
            fig = go.Figure()
            for i, (par, g) in enumerate(solap.groupby("par")):
                fig.add_trace(go.Scatter(x=g["mes_txt"], y=g["coincidencia"], name=par, mode="lines+markers",
                                         line=dict(color=["#6a4ce2", "#ee7fac", "#008a17"][i % 3], width=2), marker=dict(size=8),
                                         hovertemplate="%{y:.0%}"))
            _layout(fig, 300, "¿Coinciden las estrategias? % de clientes contactados en común (no necesita clase)")
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            estr.append("<div class='panel'>" + _html_fig(fig) +
                        "<p class='nota'>Una caída brusca indica que algo en los datos del mes afectó a una estrategia y no a la otra: "
                        "es una alarma temprana, antes de conocer la ganancia.</p></div>")
    if mes is not None:
        estr.append(_perfil_contactados(q, mes, decisiones))
    if not metricas.empty:
        tabla = metricas.assign(perdida_por_corte=metricas["ganancia_optima"] - metricas["ganancia"])
        estr.append(_plegable("Tabla de métricas por mes y estrategia", _tabla(tabla)))
    if not decisiones.empty:
        estr.append(_plegable("Historial de decisiones", _tabla(decisiones)))

    # ---- pestaña Datos ---------------------------------------------------------------------
    datos = []
    ch = chequeos[chequeos["mes"].isin(prod)] if prod else chequeos.iloc[0:0]
    if not ch.empty:
        top_n = 25
        orden = (chequeos.dropna(subset=["importancia_rank"]).drop_duplicates("variable")
                 .sort_values("importancia_rank")["variable"].head(top_n).tolist())
        mapa = ch[ch["variable"].isin(orden)].pivot(index="variable", columns="mes", values="psi").reindex(orden)
        estado = ch[ch["variable"].isin(orden)].pivot(index="variable", columns="mes", values="estado").reindex(orden)
        texto = estado.map(lambda s: "rota" if s in ("rota", "faltante") else "")
        fig = go.Figure(go.Heatmap(
            z=mapa.values.clip(0, 1), x=[str(c) for c in mapa.columns], y=[f"{i + 1}. {v}" for i, v in enumerate(mapa.index)],
            text=texto.values, texttemplate="%{text}", textfont=dict(color="#ffffff", size=11),
            zmin=0, zmax=0.5, colorscale=[[0, "#f4f8fe"], [0.2, "#9dc8f7"], [0.5, "#338ced"], [1, "#0e3d7e"]],
            colorbar=dict(title="PSI", thickness=12), xgap=2, ygap=2,
            hovertemplate="%{y}<br>%{x}: PSI %{z:.2f} %{text}<extra></extra>"))
        _layout(fig, 640, f"Drift de las {top_n} variables más importantes (PSI contra 2019)", leyenda=False)
        fig.update_layout(hovermode="closest")
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", zeroline=False)
        datos.append("<div class='panel'>" + _html_fig(fig) +
                     f"<p class='nota'>Ordenadas por importancia en el modelo A. PSI menor a {CFG['chequeos']['psi_vigilar']}: estable; "
                     f"mayor a {CFG['chequeos']['psi_alerta']}: cambio fuerte. <b>rota</b> = vino casi toda en cero o vacía y se anuló ese mes.</p></div>")

        conteo = ch.groupby(["mes", "estado"]).size().unstack(fill_value=0).reindex(columns=["rota", "faltante", "drift", "vigilar"], fill_value=0)
        fig = go.Figure()
        for est, color, nombre in (("rota", "#dc3c3d", "rotas"), ("faltante", "#f18a59", "faltantes"),
                                   ("drift", "#fbb315", "drift fuerte"), ("vigilar", "#c2c2c2", "a vigilar")):
            fig.add_trace(go.Bar(x=[str(c) for c in conteo.index], y=conteo[est], name=nombre, marker=dict(color=color),
                                 hovertemplate="%{y} variables"))
        _layout(fig, 300, "Cantidad de variables con problemas, por mes")
        fig.update_layout(barmode="stack", bargap=0.35)
        datos.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        clientes = envios.drop_duplicates("mes")[["mes", "clientes"]]
        clientes = clientes[clientes["mes"].isin(prod)]
        if not clientes.empty:
            fig = go.Figure(go.Bar(x=clientes["mes"].astype(str), y=clientes["clientes"], marker=dict(color="#84b9f3", cornerradius=4),
                                   hovertemplate="%{y:,} clientes<extra></extra>"))
            _layout(fig, 260, "Clientes en cada archivo", leyenda=False)
            datos.append("<div class='panel'>" + _html_fig(fig) + "</div>")

        problemas = ch[ch["estado"].isin(["rota", "faltante", "drift"])].sort_values(["mes", "importancia_rank"], ascending=[False, True])
        datos.append(_plegable("Detalle de variables rotas, faltantes o con drift",
                               _tabla(problemas[["mes", "variable", "estado", "importancia_rank", "psi", "nulos", "nulos_ref", "ceros", "ceros_ref"]])))
    else:
        datos.append(_sin_datos("Sin chequeos todavía."))

    # ---- pestaña Operación -----------------------------------------------------------------
    oper = []
    t = tiempos[tiempos["mes"].isin(prod)].copy()
    if not t.empty:
        t["minutos"] = t["segundos"] / 60
        fig = go.Figure()
        pasos = list(dict.fromkeys(t["paso"]))
        tonos = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#0b2a57"]
        for i, p in enumerate(pasos):
            g = t[t["paso"] == p]
            fig.add_trace(go.Bar(x=g["mes"].astype(str), y=g["minutos"], name=p, marker=dict(color=tonos[i % len(tonos)]),
                                 hovertemplate="%{y:.1f} min"))
        fig.add_hline(y=limite, line=dict(color="#dc3c3d", dash="dash", width=1.5), annotation_text=f"límite {limite} min",
                      annotation_position="top left")
        _layout(fig, 340, "Minutos por paso y por mes")
        fig.update_layout(barmode="stack", bargap=0.35)
        fig.update_yaxes(range=[0, limite * 1.1])
        oper.append("<div class='panel'>" + _html_fig(fig) + "</div>")
    if not alertas.empty:
        conteo = alertas.groupby(["mes", "severidad"]).size().unstack(fill_value=0)
        oper.append(_plegable(f"Todas las alertas ({len(alertas)})", _tabla(alertas)))
    oper.append(_plegable("Archivos procesados", _tabla(registro)))
    oper.append(_plegable("Modelos entrenados", _tabla(modelos)))

    if propia:
        con.close()

    pestañas = [("resumen", "Resumen", resumen), ("estrategias", "Estrategias", estr),
                ("datos", "Datos y drift", datos), ("operacion", "Operación", oper)]
    botones = "".join(f"<button class='tab{' activa' if i == 0 else ''}' data-tab='{k}'>{n}</button>" for i, (k, n, _) in enumerate(pestañas))
    cuerpos = "".join(f"<section id='{k}' class='pestana{' activa' if i == 0 else ''}'>{''.join(c)}</section>" for i, (k, _, c) in enumerate(pestañas))
    leyenda_estr = " &middot; ".join(f"<span class='chip' style='background:{COLOR.get(k, '#999')}'></span><b>{k}</b> {html.escape(v['descripcion'])}"
                                     for k, v in CFG["estrategias"].items())

    pagina = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pipeline de churn</title>
<script>{get_plotlyjs()}</script>
<style>
 :root {{ --tinta: {TINTA}; --tinta2: {TINTA2}; --plano: #f9f9f9; --borde: rgba(11,11,11,0.10); }}
 * {{ box-sizing: border-box; }}
 body {{ font-family: {FUENTE}; margin: 0; background: var(--plano); color: var(--tinta); }}
 header {{ background: #fff; border-bottom: 1px solid var(--borde); padding: 16px 24px; }}
 header h1 {{ font-size: 20px; margin: 0 0 4px; }}
 .sub {{ color: var(--tinta2); font-size: 13px; }}
 main {{ max-width: 1200px; margin: 0 auto; padding: 16px 24px 48px; }}
 .tarjetas {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 8px 0 16px; }}
 .tarjeta {{ background: #fff; border: 1px solid var(--borde); border-radius: 10px; padding: 12px 14px; }}
 .etq {{ font-size: 12px; color: var(--tinta2); text-transform: uppercase; letter-spacing: .03em; }}
 .valor {{ font-size: 24px; font-weight: 650; margin: 4px 0; display: flex; align-items: center; gap: 8px; }}
 .det {{ font-size: 12px; color: var(--tinta2); }}
 .punto {{ width: 12px; height: 12px; border-radius: 50%; display: inline-block; flex: none; }}
 .tabs {{ display: flex; gap: 4px; border-bottom: 1px solid var(--borde); margin: 8px 0 16px; flex-wrap: wrap; }}
 .tab {{ background: none; border: none; padding: 10px 14px; font: inherit; font-size: 14px; color: var(--tinta2); cursor: pointer; border-bottom: 2px solid transparent; }}
 .tab.activa {{ color: var(--tinta); border-bottom-color: #257de0; font-weight: 600; }}
 .pestana {{ display: none; }} .pestana.activa {{ display: block; }}
 .panel {{ background: #fff; border: 1px solid var(--borde); border-radius: 10px; padding: 12px 16px; margin-bottom: 16px; }}
 .panel h3 {{ margin: 4px 0 8px; font-size: 15px; }}
 .panel ul {{ margin: 0; padding-left: 20px; line-height: 1.6; }}
 .nota {{ color: var(--tinta2); font-size: 13px; margin: 4px 0; }}
 .vacio {{ background: #fff; border: 1px dashed #c2c2c2; border-radius: 10px; padding: 24px; color: var(--tinta2); margin-bottom: 16px; }}
 .chip {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; }}
 details {{ background: #fff; border: 1px solid var(--borde); border-radius: 10px; padding: 10px 16px; margin-bottom: 12px; }}
 summary {{ cursor: pointer; font-weight: 600; font-size: 14px; }}
 table.tabla {{ border-collapse: collapse; font-size: 12.5px; margin: 10px 0; display: block; overflow-x: auto; font-variant-numeric: tabular-nums; }}
 table.tabla th, table.tabla td {{ padding: 4px 10px; border-bottom: 1px solid #eee; text-align: right; white-space: nowrap; }}
 table.tabla th {{ background: #f5f5f5; position: sticky; top: 0; }}
 code {{ font-size: 12px; background: #f1f1f1; padding: 1px 4px; border-radius: 4px; }}
</style></head><body>
<header><h1>Pipeline de churn: seguimiento mensual</h1>
<div class="sub">Actualizado {datetime.now():%d/%m/%Y %H:%M}{f" &middot; último mes procesado: <b>{mes}</b>" if mes else ""} &middot; {leyenda_estr}</div></header>
<main>
{cabecera}
<nav class="tabs">{botones}</nav>
{cuerpos}
</main>
<script>
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('activa', x === b));
  document.querySelectorAll('.pestana').forEach(s => s.classList.toggle('activa', s.id === b.dataset.tab));
  document.querySelectorAll('#' + b.dataset.tab + ' .js-plotly-plot').forEach(p => Plotly.Plots.resize(p));
}}));
</script>
</body></html>"""
    P.reporte.mkdir(parents=True, exist_ok=True)
    tmp = P.reporte / "index.html.tmp"
    tmp.write_text(pagina, encoding="utf-8")
    tmp.replace(P.reporte / "index.html")
