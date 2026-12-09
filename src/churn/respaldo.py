"""Respaldo al bucket: después de cada mes, copia la salida, el reporte y la base; y una copia de cada snapshot.

Es solo una copia de seguridad (si la VM se pierde, lo entregado no se pierde). Si el bucket no está montado o la copia
falla, el mes NO falla: queda un aviso en el log y una alerta baja en el reporte. Cómo restaurar en otra VM: README,
"Respaldo en el bucket".

config.yaml, respaldo:
  carpeta: dónde copiar (CHURN_RESPALDO la reemplaza; vacío = sin respaldo)
  montaje: carpeta donde tiene que estar montado el bucket. Si no está montada, no se copia (si no, se escribiría en el
           disco de la VM creyendo que es el bucket).
"""
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

from .config import CFG, P


def carpeta():
    valor = os.environ.get("CHURN_RESPALDO") or (CFG.get("respaldo") or {}).get("carpeta") or ""
    return Path(valor).expanduser() if valor else None


def _chequear():
    destino = carpeta()
    if destino is None:
        return None
    montaje = (CFG.get("respaldo") or {}).get("montaje")
    if montaje and not os.environ.get("CHURN_RESPALDO") and not os.path.ismount(Path(montaje).expanduser()):
        raise RuntimeError(f"el bucket no está montado en {montaje}")
    return destino


def _copiar(origen, destino):
    """Copia a un temporal y renombra: en el bucket nunca queda un archivo a medias con el nombre final."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(f".{destino.name}.tmp")
    shutil.copyfile(origen, tmp)
    os.replace(tmp, destino)


def respaldar_mes(mes, log=print, alertar=None):
    """Copia output/churn_<mes>.csv, reporte/index.html y data/pipeline.duckdb. Devuelve True si salió bien.
    La base tiene que estar con CHECKPOINT hecho (procesar_mes lo hace antes de llamar acá)."""
    t = time.perf_counter()
    try:
        destino = _chequear()
        if destino is None:
            return False
        for origen, rel in ((P.output / f"churn_{mes}.csv", f"output/churn_{mes}.csv"),
                            (P.reporte / "index.html", "reporte/index.html"),
                            (P.db, f"data/{P.db.name}")):
            if origen.exists():
                _copiar(origen, destino / rel)
        (destino / "ULTIMO.txt").write_text(f"mes {mes} respaldado {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        log(f"   respaldo en {destino} ({time.perf_counter() - t:.0f} s)")
        return True
    except Exception as e:
        log(f"   AVISO: no se pudo respaldar en el bucket ({e}). El mes quedó bien procesado en esta VM.")
        if alertar:
            alertar(f"no se pudo respaldar el mes en el bucket: {e}")
        return False


def respaldar_snapshot(tar, info, log=print):
    """Copia un snapshot recién guardado (tar y json) a <respaldo>/snapshots, si no se guardó ya ahí."""
    try:
        destino = _chequear()
        if destino is None:
            return False
        carpeta_snap = destino / "snapshots"
        if carpeta_snap.resolve() == tar.parent.resolve():
            return True
        log(f"Copiando el snapshot a {carpeta_snap}...")
        _copiar(tar, carpeta_snap / tar.name)
        _copiar(info, carpeta_snap / info.name)   # el json al final: si está, el tar está completo
        log(f"Snapshot respaldado en {carpeta_snap}")
        return True
    except Exception as e:
        log(f"AVISO: el snapshot quedó guardado en {tar.parent}, pero no se pudo copiar al bucket ({e}).")
        return False
