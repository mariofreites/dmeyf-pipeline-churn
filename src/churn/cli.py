"""Comando `churn`. Ejemplos:

  uv run churn bootstrap              una sola vez: carga 2019, entrena A, B y C, puntúa 201911-201912
  uv run churn run                    procesa los CSV nuevos de input/
  uv run churn watch                  igual que run, cada 10 segundos (detecta archivos solo)
  uv run churn report                 regenera reporte/index.html
  uv run churn serve --port 8080      sirve el reporte en http://<IP>:8080
  uv run churn exportar 202001 202006 arma input de prueba desde el dataset (sin clase)
  uv run churn simular 202001 202006  copia esos meses de a uno en input/ y procesa cada uno
  uv run churn reset --desde 202003   borra lo procesado desde ese mes (para reprocesar)
  uv run churn reset --todo           borra todo (después hay que volver a correr bootstrap)
  uv run churn snapshot guardar       copia data/ y modelos/ al bucket (en lugar de repetir el bootstrap)
  uv run churn snapshot listar        muestra los snapshots del bucket
  uv run churn snapshot restaurar X   trae el snapshot X a esta VM (--forzar si ya hay un pipeline)
  uv run churn lab experimentos/baseline_fiel.yaml [--solo nombre]   laboratorio walk-forward con 2019 (ver README)
"""
import argparse
import shutil
import time
from pathlib import Path

from .config import P, CFG, rango, filtro_muestra


def exportar(desde, hasta, destino):
    import duckdb
    from .pipeline import dataset
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    meses = [m for m in rango(desde, hasta) if not (destino / f"{m}.csv").exists()]
    if not meses:
        return
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE t AS SELECT * FROM read_csv('{dataset().as_posix()}', sample_size = -1)
                    WHERE foto_mes IN ({", ".join(map(str, meses))}) AND {filtro_muestra()}""")
    for m in meses:
        archivo = destino / f"{m}.csv"
        con.execute(f"COPY (SELECT * FROM t WHERE foto_mes = {m}) TO '{archivo.as_posix()}' (HEADER, DELIMITER ',')")
        print("escrito", archivo, flush=True)


def simular(desde, hasta, origen):
    from .pipeline import run
    exportar(desde, hasta, origen)
    for m in rango(desde, hasta):  # que no queden copias viejas de estos meses en input/
        (P.input / f"{m}.csv").unlink(missing_ok=True)
    for m in rango(desde, hasta):
        destino = P.input / f"{m}.csv"
        shutil.copy(Path(origen) / f"{m}.csv", destino)
        destino.touch()  # el reloj de 15 minutos arranca acá
        run()


def main():
    ap = argparse.ArgumentParser(prog="churn", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap")
    sub.add_parser("run")
    w = sub.add_parser("watch"); w.add_argument("--intervalo", type=int, default=10)
    sub.add_parser("report")
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8080)
    for nombre in ("exportar", "simular"):
        e = sub.add_parser(nombre)
        e.add_argument("desde", type=int); e.add_argument("hasta", type=int)
        e.add_argument("--carpeta", default=str(P.data / "meses_prueba"))
    r = sub.add_parser("reset"); g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--desde", type=int); g.add_argument("--todo", action="store_true")
    sn = sub.add_parser("snapshot").add_subparsers(dest="accion", required=True)
    sn.add_parser("guardar").add_argument("--nombre")
    sr = sn.add_parser("restaurar"); sr.add_argument("nombre"); sr.add_argument("--forzar", action="store_true")
    sn.add_parser("listar")
    lb = sub.add_parser("lab"); lb.add_argument("experimentos"); lb.add_argument("--solo")
    a = ap.parse_args()

    from . import pipeline, reporte
    if a.cmd == "bootstrap":
        pipeline.bootstrap()
    elif a.cmd == "run":
        pipeline.run()
    elif a.cmd == "watch":
        pipeline.watch(a.intervalo)
    elif a.cmd == "report":
        reporte.generar()
    elif a.cmd == "serve":
        import functools, http.server
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(P.reporte))
        ip = "IP_EXTERNA_DE_LA_VM"
        try:  # en GCP la IP externa sale del servidor de metadata
            from urllib.request import Request, urlopen
            url = "http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip"
            ip = urlopen(Request(url, headers={"Metadata-Flavor": "Google"}), timeout=2).read().decode()
        except Exception:
            pass
        print(f"Reporte en http://{ip}:{a.port}/ (Ctrl+C para salir). Si no carga, ver 'Ver el reporte' en el README.")
        http.server.ThreadingHTTPServer(("0.0.0.0", a.port), handler).serve_forever()
    elif a.cmd == "exportar":
        exportar(a.desde, a.hasta, a.carpeta)
    elif a.cmd == "simular":
        simular(a.desde, a.hasta, a.carpeta)
    elif a.cmd == "reset":
        pipeline.reset(desde=a.desde, todo=a.todo)
    elif a.cmd == "lab":
        from . import lab
        try:
            print(lab.correr(a.experimentos, a.solo).T.to_string())
        except lab.ErrorLab as ex:
            raise SystemExit(f"Error en el laboratorio: {ex}")
    elif a.cmd == "snapshot":
        from . import snapshot
        if a.accion == "guardar":
            snapshot.guardar(a.nombre)
        elif a.accion == "restaurar":
            snapshot.restaurar(a.nombre, a.forzar)
        else:
            snapshot.listar()


if __name__ == "__main__":
    main()
