"""Snapshot del estado: copia de data/ y modelos/ en el bucket, para no repetir el bootstrap en cada VM.

El bucket guarda copias, no la base viva: DuckDB admite un solo escritor y el bucket montado (gcsfuse) no soporta
bien escrituras parciales. Solo una VM corre el pipeline con estado a la vez.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

from .config import CFG, P, RAIZ, MUESTRA
from .db import conectar, get_meta

REPO = Path(__file__).resolve().parents[2]


def carpeta():
    """config.yaml snapshot.carpeta, o CHURN_SNAPSHOTS (por ejemplo, en una VM sin bucket: CHURN_SNAPSHOTS=~/snapshots)."""
    defecto = CFG.get("snapshot", {}).get("carpeta", "~/buckets/b1/pipeline/snapshots")
    return Path(os.environ.get("CHURN_SNAPSHOTS", defecto)).expanduser()


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _sha_config():
    return hashlib.sha256((RAIZ / "config.yaml").read_bytes()).hexdigest()


def _excluir(info):
    """Filtro de tarfile.add: deja afuera lo que no es estado (meses de prueba, temporales y el lock)."""
    rel = Path(info.name)
    if rel.parts[:2] == ("data", "meses_prueba") or rel.name.endswith(".tmp") or rel.as_posix() == "data/.lock":
        return None
    return info


def guardar(nombre=None):
    if not P.db.exists():
        raise SystemExit("No hay pipeline en data/: no hay nada que guardar")
    if P.lock.exists():
        raise SystemExit(f"Hay una corrida en curso (o quedó colgada: borrar {P.lock}). No se guarda a la mitad.")
    P.lock.write_text(str(os.getpid()))  # que nadie arranque un run mientras se arma la copia
    try:
        con = conectar()
        con.execute("CHECKPOINT")  # todo lo pendiente del WAL queda en el archivo de la base
        muestra = get_meta(con, "muestra", MUESTRA)
        meses = [r[0] for r in con.execute(
            "SELECT mes FROM registro WHERE estado IN ('ok', 'bootstrap') ORDER BY mes").fetchall()]
        con.close()

        commit = _git("rev-parse", "--short", "HEAD") or "sincommit"
        nombre = nombre or f"{datetime.now():%Y%m%d_%H%M}_{commit}_m{muestra:g}"
        destino = carpeta()
        destino.mkdir(parents=True, exist_ok=True)
        if (destino / f"{nombre}.tar").exists():
            raise SystemExit(f"Ya existe el snapshot {nombre}: elegir otro con --nombre")

        with tempfile.TemporaryDirectory(dir=RAIZ, prefix=".snapshot_") as tmp:
            local = Path(tmp) / f"{nombre}.tar"
            print(f"Armando {local.name} en el disco local...", flush=True)
            with tarfile.open(local, "w") as tar:
                for d in (P.data, P.modelos):
                    tar.add(d, arcname=d.relative_to(RAIZ).as_posix(), filter=_excluir)
            tamanio = local.stat().st_size
            print(f"Copiando {tamanio / 1e6:.0f} MB a {destino}...", flush=True)
            parcial = destino / f"{nombre}.tar.tmp"
            shutil.copyfile(local, parcial)
            parcial.replace(destino / f"{nombre}.tar")

        info = {"nombre": nombre, "creado": datetime.now().isoformat(timespec="seconds"),
                "commit": _git("rev-parse", "HEAD"), "cambios_sin_commit": bool(_git("status", "--porcelain")),
                "config_sha256": _sha_config(), "muestra": muestra, "meses": meses, "bytes": tamanio}
        # el .json se escribe al final: si está, el .tar está completo
        (destino / f"{nombre}.json.tmp").write_text(json.dumps(info, indent=2))
        (destino / f"{nombre}.json.tmp").replace(destino / f"{nombre}.json")
        print(f"Snapshot guardado: {destino / nombre}.tar")
        from .respaldo import respaldar_snapshot
        respaldar_snapshot(destino / f"{nombre}.tar", destino / f"{nombre}.json")
        if info["cambios_sin_commit"]:
            print("Aviso: el repo tenía cambios sin commitear; el commit del snapshot no describe todo el código.")
    finally:
        P.lock.unlink(missing_ok=True)


def restaurar(nombre, forzar=False):
    origen = carpeta() / f"{nombre}.tar"
    info_ruta = carpeta() / f"{nombre}.json"
    if not origen.exists() or not info_ruta.exists():
        raise SystemExit(f"No está el snapshot {nombre} en {carpeta()} (ver `uv run churn snapshot listar`)")
    if P.lock.exists():
        raise SystemExit(f"Hay una corrida en curso (o quedó colgada: borrar {P.lock})")
    if P.db.exists() and not forzar:
        raise SystemExit("Ya hay un pipeline en data/. Para reemplazarlo por el snapshot: --forzar")
    info = json.loads(info_ruta.read_text())
    # Primero se copia y se extrae todo en una carpeta temporal; recién si eso sale bien se borra el estado actual.
    # Así, si la copia falla a la mitad (disco lleno, bucket caído), el pipeline queda como estaba.
    with tempfile.TemporaryDirectory(dir=RAIZ, prefix=".snapshot_") as tmp:
        local = Path(tmp) / origen.name
        print(f"Copiando {origen} al disco local...", flush=True)
        shutil.copyfile(origen, local)
        extraido = Path(tmp) / "extraido"
        with tarfile.open(local) as tar:
            tar.extractall(extraido, filter="data")
        local.unlink()
        if not (extraido / "data" / P.db.name).exists():
            raise SystemExit(f"El snapshot {nombre} no tiene data/{P.db.name}: no se toca el pipeline actual")
        # sin mezclar archivos viejos con los del snapshot (data/meses_prueba no es estado: se conserva)
        shutil.rmtree(P.modelos, ignore_errors=True)
        P.data.mkdir(parents=True, exist_ok=True)
        for p in P.data.iterdir():
            if p.name != "meses_prueba":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        for p in (extraido / "data").iterdir():
            if p.name != "meses_prueba":
                shutil.move(str(p), str(P.data / p.name))
        if (extraido / "modelos").exists():
            shutil.move(str(extraido / "modelos"), str(P.modelos))
    P.crear()  # input/, output/, reporte/ y lo que el snapshot no traiga (en un clon nuevo no existen)
    print(f"Restaurado {nombre} en {RAIZ}: meses {info['meses'][0]}-{info['meses'][-1]}, muestra {info['muestra']:g}")
    if info["config_sha256"] != _sha_config():
        print("AVISO: config.yaml cambió desde que se guardó el snapshot. Si cambiaron estrategias, hiperparámetros "
              "o meses, los modelos restaurados no corresponden a esta configuración: regenerar el snapshot.")
    if info["muestra"] != MUESTRA:
        print(f"AVISO: el snapshot es de una muestra de {info['muestra']:g} y CHURN_MUESTRA es {MUESTRA:g}.")


def listar():
    infos = sorted(carpeta().glob("*.json"))
    if not infos:
        print(f"No hay snapshots en {carpeta()}")
    for p in infos:
        info = json.loads(p.read_text())
        print(f"{info['nombre']}  ({info['bytes'] / 1e6:.0f} MB)")
        for clave, valor in info.items():
            if clave != "nombre":
                print(f"   {clave}: {valor}")
