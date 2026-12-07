"""Semillerío: ganancia del promedio de 1, 5, 10 y 20 semillas, con las predicciones de la variante base de wf.py
(correr antes `WF_VARIANTES=base WF_SEMILLAS=20 wf.py correr`). Para n < 20 promedia los grupos disjuntos de n semillas.

    CHURN_HOME=~/lab_wf uv run python experimentos/walk_forward/semillerio.py
"""
import numpy as np, pandas as pd, pyarrow.parquet as pq, duckdb
from churn import ganancia
from churn.config import P
from churn.db import get_meta
con=duckdb.connect(str(P.db),read_only=True); fr=get_meta(con,"fraccion_envios")
cl=con.execute("SELECT numero_de_cliente, mes, clase_ternaria FROM clase WHERE mes BETWEEN 201906 AND 201910").df(); con.close()
S=[101737,303011,602909,707717,906007,568318,641463,591763,616818,193376,100003,200003,300007,400009,500009,600011,700001,800011,900001,999983]
filas=[]
for t in range(201906,201911):
    ids=pq.read_table(P.variables/"base"/f"{t}.parquet",columns=["numero_de_cliente"]).column(0).to_numpy()
    ct=cl[cl.mes==t].set_index("numero_de_cliente")["clase_ternaria"].reindex(ids).to_numpy()
    b2=ct=="BAJA+2"; k=round(fr*len(ct)); ps=np.array([np.load(P.data/f"prob_base_{t}_{s}.npy") for s in S])
    for n in (1,5,10,20):
        gs=[ganancia.curva(b2,ps[i:i+n].mean(0))[k-1] for i in range(0,20,n)]
        aucs=[ganancia.auc(np.isin(ct,["BAJA+1","BAJA+2"]),ps[i:i+n].mean(0)) for i in range(0,20,n)]
        filas.append(dict(mes=t,n=n,ganancia=np.mean(gs),min=min(gs),max=max(gs),grupos=len(gs),auc=np.mean(aucs)))
d=pd.DataFrame(filas); d.to_csv(P.data/"semillerio.csv",index=False)
print(d.pivot(index="mes",columns="n",values="ganancia").round(1))
print(d.pivot(index="mes",columns="n",values="auc").round(4))
r=d.pivot(index="mes",columns="n",values="ganancia")
for n in (5,10,20): dd=r[n]-r[1]; print(n,"semillas: dif media %+.2f (%+.1f%%), gana en %d de 5 meses"%(dd.mean(),dd.mean()/r[1].mean()*100,(dd>0).sum()))
print("rango entre grupos (max-min):"); print(d.assign(r=d["max"]-d["min"]).pivot(index="mes",columns="n",values="r").round(1))
