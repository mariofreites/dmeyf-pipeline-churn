"""Reporte acumulativo: reporte/index.html, regenerado entero desde la base después de cada mes.

Orden pensado como una historia: 1) ¿puedo usar la salida de este mes? 2) ¿funcionaron las
recomendaciones pasadas? 3) ¿qué está cambiando en los datos? 4) ¿cómo anduvo la operación?
"""
import html
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs


def plotly_js():
    """Plotly va dentro del HTML: el reporte se abre igual sin internet."""
    return get_plotlyjs()

from .config import CFG, P

COLORES = {"A": "#7f7f7f", "B": "#1f77b4", "C": "#2ca02c", "D": "#9467bd"}


def _fig(fig, alto=380):
    fig.update_layout(height=alto, margin=dict(l=40, r=20, t=40, b=40), template="plotly_white",
                      legend=dict(orientation="h", y=-0.2))
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _tabla(df, max_filas=60):
    if df.empty:
        return "<p class='nota'>Sin datos todavía.</p>"
    return df.head(max_filas).to_html(index=False, classes="tabla", border=0, float_format=lambda x: f"{x:,.3f}")


def generar(con=None):
    from .db import conectar
    propia = con is None
    con = con or conectar()
    q = lambda sql: con.execute(sql).df()

    registro = q("SELECT * FROM registro WHERE estado <> 'bootstrap' ORDER BY mes")
    decisiones = q("SELECT * FROM decisiones ORDER BY mes")
    alertas = q("SELECT * FROM alertas ORDER BY mes DESC, CASE severidad WHEN 'alta' THEN 0 WHEN 'media' THEN 1 ELSE 2 END")
    metricas = q("SELECT * FROM metricas ORDER BY mes, estrategia")
    chequeos = q("SELECT * FROM chequeos")
    tiempos = q("SELECT * FROM tiempos ORDER BY mes, paso")
    modelos = q("SELECT * FROM modelos ORDER BY creado")
    envios = q("SELECT mes, estrategia, sum(enviar) AS envios, count(*) AS clientes, avg(probabilidad) AS prob_media FROM predicciones GROUP BY ALL ORDER BY mes, estrategia")

    partes = []

    # 1. Semáforo del último mes -----------------------------------------------------------
    if not registro.empty:
        ult = registro.iloc[-1]
        mes = int(ult["mes"])
        al = alertas[alertas["mes"] == mes]
        color = "rojo" if (al["severidad"] == "alta").any() or str(ult["estado"]).startswith("error") else \
                "amarillo" if (al["severidad"] == "media").any() else "verde"
        dec = decisiones[decisiones["mes"] == mes]
        campeona = dec["campeona"].iloc[0] if not dec.empty else "-"
        motivo = dec["motivo"].iloc[0] if not dec.empty else ""
        env = envios[(envios["mes"] == mes) & (envios["estrategia"] == campeona)]
        n_env = int(env["envios"].iloc[0]) if not env.empty else 0
        n_cli = int(env["clientes"].iloc[0]) if not env.empty else 0
        minutos = (ult["segundos"] or 0) / 60
        partes.append(f"""
        <section><h2>1. ¿Puedo usar la salida de {mes}?</h2>
        <div class='semaforo {color}'>{color.upper()}</div>
        <ul>
          <li><b>Estado de la corrida:</b> {html.escape(str(ult['estado']))}, {minutos:.1f} min (límite {CFG['limite_minutos']}).</li>
          <li><b>Estrategia elegida:</b> {campeona}. {html.escape(motivo)}.</li>
          <li><b>Envíos:</b> {n_env:,} de {n_cli:,} clientes. Archivo: <code>output/churn_{mes}.csv</code>.</li>
          <li><b>Alertas del mes:</b> {(al['severidad'] == 'alta').sum()} altas, {(al['severidad'] == 'media').sum()} medias, {(al['severidad'] == 'baja').sum()} bajas.</li>
        </ul>
        {_tabla(al[['paso', 'severidad', 'mensaje']])}
        </section>""")
    else:
        partes.append("<section><h2>1. Todavía no se procesó ningún mes</h2><p>Copiar un archivo en input/ y correr <code>uv run churn run</code>.</p></section>")

    # 2. Ganancia real con rezago ----------------------------------------------------------
    s = ["<section><h2>2. ¿Funcionaron las recomendaciones pasadas?</h2>",
         "<p class='nota'>La clase de un mes se conoce dos meses después (el cliente estaba en M+1 y no está en M+2). "
         "Por eso la ganancia real llega con rezago. Ganancia en millones: +"
         f"{CFG['ganancia']['baja2']} por BAJA+2 contactado, {CFG['ganancia']['otro']} por cualquier otro.</p>"]
    if metricas.empty:
        s.append("<p class='nota'>Todavía no hay ningún mes con clase conocida y predicciones.</p>")
    else:
        m = metricas.copy()
        m["mes"] = m["mes"].astype(str)
        fig = go.Figure()
        for e, g in m.groupby("estrategia"):
            fig.add_trace(go.Scatter(x=g["mes"], y=g["ganancia"], mode="lines+markers", name=f"{e} ganancia real",
                                     line=dict(color=COLORES.get(e))))
        optimo = m.groupby("mes")["ganancia_optima"].max().reset_index()
        fig.add_trace(go.Scatter(x=optimo["mes"], y=optimo["ganancia_optima"], mode="lines", name="mejor corte posible (la mejor estrategia)",
                                 line=dict(color="#bbbbbb", dash="dot")))
        fig.update_layout(title="Ganancia real por estrategia (millones)", xaxis_type="category")
        s.append(_fig(fig))
        m["perdida_por_corte"] = m["ganancia_optima"] - m["ganancia"]
        s.append("<p class='nota'><b>perdida_por_corte</b>: cuánto más se hubiera ganado con el mejor corte de ese mes. "
                 "Si es grande y siempre del mismo lado, la regla de corte está mal calibrada.</p>")
        s.append(_tabla(m[["mes", "estrategia", "envios", "ganancia", "ganancia_optima", "envios_optimos", "perdida_por_corte", "auc", "baja2"]]))
    if not decisiones.empty:
        s.append("<h3>Historial de decisiones</h3>" + _tabla(decisiones))
    s.append("</section>")
    partes.append("".join(s))

    # 3. Comparación de estrategias sin esperar la clase ---------------------------------
    s = ["<section><h2>3. ¿Las estrategias coinciden? (no necesita clase)</h2>"]
    if not envios.empty:
        e = envios.copy()
        e["mes"] = e["mes"].astype(str)
        fig = px.line(e, x="mes", y="prob_media", color="estrategia", markers=True, color_discrete_map=COLORES,
                      title="Probabilidad media por estrategia: un salto sin cambio en los datos es sospechoso")
        fig.update_layout(xaxis_type="category")
        s.append(_fig(fig, 320))
        solap = con.execute("""
            WITH env AS (SELECT mes, estrategia, numero_de_cliente FROM predicciones WHERE enviar = 1)
            SELECT a.mes, a.estrategia || ' vs ' || b.estrategia AS par,
                   count(*) FILTER (WHERE b2.numero_de_cliente IS NOT NULL) * 1.0 /
                   count(DISTINCT a.numero_de_cliente) AS coincidencia
            FROM (SELECT DISTINCT mes, estrategia FROM env) b
            JOIN env a ON a.mes = b.mes AND a.estrategia < b.estrategia
            LEFT JOIN env b2 ON b2.mes = a.mes AND b2.estrategia = b.estrategia AND b2.numero_de_cliente = a.numero_de_cliente
            GROUP BY ALL ORDER BY 1, 2""").df()
        if not solap.empty:
            solap["mes"] = solap["mes"].astype(str)
            fig = px.line(solap, x="mes", y="coincidencia", color="par", markers=True,
                          title="Proporción de clientes enviados que comparten dos estrategias")
            fig.update_layout(xaxis_type="category", yaxis_tickformat=".0%")
            s.append(_fig(fig, 320))
    s.append("</section>")
    partes.append("".join(s))

    # 4. Calidad de datos y drift ----------------------------------------------------------
    s = ["<section><h2>4. ¿Qué está cambiando en los datos?</h2>",
         f"<p class='nota'>PSI de cada variable contra 2019 (meses {CFG['datos']['meses_referencia']}). "
         f"Menos de {CFG['chequeos']['psi_vigilar']}: estable. Más de {CFG['chequeos']['psi_alerta']}: cambio fuerte. "
         "Las variables están ordenadas por importancia en el baseline (arriba, las que más pesan).</p>"]
    if not chequeos.empty:
        top = chequeos.dropna(subset=["importancia_rank"]).sort_values("importancia_rank")
        nombres = top.drop_duplicates("variable").head(30)["variable"].tolist()
        mapa = chequeos[chequeos["variable"].isin(nombres)].pivot(index="variable", columns="mes", values="psi").reindex(nombres)
        fig = go.Figure(go.Heatmap(z=mapa.values, x=[str(c) for c in mapa.columns], y=mapa.index, zmin=0, zmax=0.5,
                                   colorscale=[[0, "#f7f7f7"], [0.2, "#fde0a5"], [0.5, "#f4a259"], [1, "#c0392b"]],
                                   colorbar=dict(title="PSI")))
        fig.update_layout(title="PSI de las 30 variables más importantes", xaxis_type="category", yaxis_autorange="reversed")
        s.append(_fig(fig, 700))
        resumen = chequeos.groupby(["mes", "estado"]).size().unstack(fill_value=0).reset_index()
        s.append("<h3>Variables por estado y mes</h3>" + _tabla(resumen))
        problemas = chequeos[chequeos["estado"].isin(["rota", "faltante"])].sort_values(["mes", "importancia_rank"])
        s.append("<h3>Variables rotas o faltantes (se anularon ese mes)</h3>" +
                 _tabla(problemas[["mes", "variable", "estado", "nulos", "nulos_ref", "ceros", "ceros_ref", "psi", "importancia_rank"]]))
        drift = chequeos[chequeos["estado"] == "drift"].sort_values(["mes", "importancia_rank"])
        s.append("<h3>Variables con drift fuerte</h3>" + _tabla(drift[["mes", "variable", "psi", "importancia_rank"]]))
    else:
        s.append("<p class='nota'>Sin chequeos todavía.</p>")
    s.append("</section>")
    partes.append("".join(s))

    # 5. Operación -------------------------------------------------------------------------
    s = ["<section><h2>5. ¿Cómo anduvo la operación?</h2>"]
    if not tiempos.empty:
        t = tiempos.copy()
        t["mes"] = t["mes"].astype(str)
        t["minutos"] = t["segundos"] / 60
        fig = px.bar(t, x="mes", y="minutos", color="paso", title=f"Minutos por paso (límite {CFG['limite_minutos']})")
        fig.add_hline(y=CFG["limite_minutos"], line_dash="dash", line_color="#c0392b")
        fig.update_layout(xaxis_type="category")
        s.append(_fig(fig, 340))
    s.append("<h3>Archivos procesados</h3>" + _tabla(registro))
    s.append("<h3>Modelos entrenados</h3>" + _tabla(modelos))
    s.append("<h3>Todas las alertas</h3>" + _tabla(alertas, 200))
    s.append("</section>")
    partes.append("".join(s))

    if propia:
        con.close()
    pagina = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pipeline de churn</title>
<script>{plotly_js()}</script>
<style>
 body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 0 auto; padding: 16px; color: #222; background: #fff; }}
 section {{ border-top: 1px solid #ddd; padding: 8px 0 24px; }}
 .nota {{ color: #555; font-size: 0.92em; }}
 .semaforo {{ display: inline-block; padding: 6px 16px; border-radius: 6px; font-weight: 700; color: #fff; }}
 .verde {{ background: #2e7d32; }} .amarillo {{ background: #f9a825; color: #222; }} .rojo {{ background: #c62828; }}
 table.tabla {{ border-collapse: collapse; font-size: 0.85em; margin: 8px 0; display: block; overflow-x: auto; }}
 table.tabla th, table.tabla td {{ padding: 4px 8px; border-bottom: 1px solid #eee; text-align: right; }}
 table.tabla th {{ background: #f5f5f5; }}
</style></head><body>
<h1>Pipeline de churn: seguimiento mensual</h1>
<p class="nota">Actualizado {datetime.now():%Y-%m-%d %H:%M}. Estrategias: {"; ".join(f"<b>{k}</b> {v['descripcion']}" for k, v in CFG['estrategias'].items())}.</p>
{"".join(partes)}
</body></html>"""
    P.reporte.mkdir(parents=True, exist_ok=True)
    tmp = P.reporte / "index.html.tmp"
    tmp.write_text(pagina, encoding="utf-8")
    tmp.replace(P.reporte / "index.html")
